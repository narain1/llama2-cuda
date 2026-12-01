// selftest.cu - checks every kernel in llama2.cuh against a plain C reference on random data,
// then runs a small random model end to end on GPU and CPU and compares the logits.
#include <string.h>
#include "llama2.cuh"

static unsigned int seed = 12345;
static float frand(void) { seed = seed * 1664525u + 1013904223u; return ((seed >> 8) / 16777216.0f) * 2.f - 1.f; }

// host fp16 <-> fp32 (round to nearest even)
static unsigned short f2h(float f) {
    unsigned int x; memcpy(&x, &f, 4);
    unsigned int sign = (x >> 16) & 0x8000, mant = x & 0x7fffff;
    int exp = ((x >> 23) & 0xff) - 127 + 15;
    if (exp <= 0) return (unsigned short)sign;
    if (exp >= 31) return (unsigned short)(sign | 0x7c00);
    unsigned int h = sign | (exp << 10) | (mant >> 13);
    unsigned int rem = mant & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) h++;
    return (unsigned short)h;
}
static float h2f(unsigned short h) {
    unsigned int sign = (h & 0x8000) << 16, exp = (h >> 10) & 0x1f, mant = h & 0x3ff, x;
    if (exp == 0) { float f = mant / 1024.f / 16384.f; return sign ? -f : f; }
    x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    float f; memcpy(&f, &x, 4); return f;
}

static unsigned short *rand_h(size_t n, float scale) {
    unsigned short *p = (unsigned short *)malloc(n * 2);
    for (size_t i = 0; i < n; i++) p[i] = f2h(frand() * scale);
    return p;
}
static float *rand_f(size_t n, float scale) {
    float *p = (float *)malloc(n * 4);
    for (size_t i = 0; i < n; i++) p[i] = frand() * scale;
    return p;
}
template <typename T> static T *to_dev(const T *h, size_t n) {
    T *d; CUDA_CHECK(cudaMalloc(&d, n * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice)); return d;
}
static float *from_dev(const float *d, size_t n) {
    float *h = (float *)malloc(n * 4);
    CUDA_CHECK(cudaMemcpy(h, d, n * 4, cudaMemcpyDeviceToHost)); return h;
}

static int failures = 0;
static void report(const char *name, const float *got, const float *want, size_t n, float tol) {
    float worst = 0.f, scale = 1e-6f;
    for (size_t i = 0; i < n; i++) scale = fmaxf(scale, fabsf(want[i]));
    for (size_t i = 0; i < n; i++) worst = fmaxf(worst, fabsf(got[i] - want[i]) / scale);
    int ok = worst <= tol;
    failures += !ok;
    printf("%-12s max rel err %.2e  %s\n", name, worst, ok ? "PASS" : "FAIL");
}

// ------------------------------- CPU reference -------------------------------
static void ref_rmsnorm(float *o, const float *x, const unsigned short *w, int n, float eps) {
    double ss = 0; for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = 1.f / sqrtf((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) o[i] = x[i] * inv * h2f(w[i]);
}
static void ref_matvec(float *o, const unsigned short *W, const float *x, int rows, int n, int add) {
    for (int r = 0; r < rows; r++) {
        double s = 0; for (int c = 0; c < n; c++) s += (double)h2f(W[(size_t)r * n + c]) * x[c];
        o[r] = add ? o[r] + (float)s : (float)s;
    }
}
static void ref_rope(float *v, int n_heads, int hd, int pos, float theta) {
    for (int h = 0; h < n_heads; h++)
        for (int i = 0; i < hd / 2; i++) {
            float freq = powf(theta, -2.f * i / hd), c = cosf(pos * freq), s = sinf(pos * freq);
            float *p = v + h * hd, a = p[i], b = p[i + hd / 2];
            p[i] = a * c - b * s; p[i + hd / 2] = a * s + b * c;
        }
}
static void ref_attention(float *out, const float *q, const float *kc, const float *vc, int pos,
                          int nh, int nkv, int hd) {
    int kvd = nkv * hd;
    float *sc = (float *)malloc((pos + 1) * 4);
    for (int h = 0; h < nh; h++) {
        int kh = h / (nh / nkv);
        float m = -INFINITY;
        for (int t = 0; t <= pos; t++) {
            double s = 0; for (int d = 0; d < hd; d++) s += (double)q[h * hd + d] * kc[t * kvd + kh * hd + d];
            sc[t] = (float)s / sqrtf((float)hd); m = fmaxf(m, sc[t]);
        }
        double sum = 0; for (int t = 0; t <= pos; t++) { sc[t] = expf(sc[t] - m); sum += sc[t]; }
        for (int d = 0; d < hd; d++) {
            double a = 0; for (int t = 0; t <= pos; t++) a += sc[t] * vc[t * kvd + kh * hd + d];
            out[h * hd + d] = (float)(a / sum);
        }
    }
    free(sc);
}

int main(void) {
    int dev; CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    // ---- kernel unit tests at TinyLlama 1.1B shapes ----
    const int D = 2048, H = 5632, NH = 32, NKV = 4, HD = 64, KVD = NKV * HD, POS = 300;
    float *x = rand_f(D, 1.f);
    unsigned short *w = rand_h(D, 1.f);
    float *dx = to_dev(x, D), *dout; unsigned short *dw = to_dev(w, D);
    CUDA_CHECK(cudaMalloc(&dout, H * 4));
    float *want = (float *)malloc(H * 4), *got;

    k_rmsnorm<<<1, 512>>>(dout, dx, dw, D, 1e-5f);
    ref_rmsnorm(want, x, w, D, 1e-5f);
    got = from_dev(dout, D); report("rmsnorm", got, want, D, 1e-3f); free(got);

    unsigned short *W = rand_h((size_t)H * D, 0.05f), *dW = to_dev(W, (size_t)H * D);
    launch_matvec(dout, dW, dx, H, D, 0, 0);
    ref_matvec(want, W, x, H, D, 0);
    got = from_dev(dout, H); report("matvec", got, want, H, 1e-4f); free(got);

    unsigned short *W3 = rand_h((size_t)H * D, 0.05f), *dW3 = to_dev(W3, (size_t)H * D);
    k_swiglu<<<ceil_div(H, 8), 256>>>(dout, dW, dW3, dx, H, D);
    float *b3 = (float *)malloc(H * 4); ref_matvec(b3, W3, x, H, D, 0);
    for (int i = 0; i < H; i++) want[i] = want[i] / (1.f + expf(-want[i])) * b3[i];
    got = from_dev(dout, H); report("swiglu", got, want, H, 1e-3f); free(got);

    // rope + kv write, then attention over POS+1 cached positions
    float *q = rand_f(D, 1.f), *k = rand_f(KVD, 1.f), *v = rand_f(KVD, 1.f);
    float *kc = rand_f((size_t)(POS + 1) * KVD, 1.f), *vc = rand_f((size_t)(POS + 1) * KVD, 1.f);
    float *dq = to_dev(q, D), *dk = to_dev(k, KVD), *dv = to_dev(v, KVD);
    float *dkc = to_dev(kc, (size_t)(POS + 1) * KVD), *dvc = to_dev(vc, (size_t)(POS + 1) * KVD);
    int nthr = (NH + NKV) * (HD / 2) + KVD;
    k_rope_kv<<<ceil_div(nthr, 256), 256>>>(dq, dk, dv, dkc, dvc, POS, NH, NKV, HD, 10000.f);
    ref_rope(q, NH, HD, POS, 10000.f); ref_rope(k, NKV, HD, POS, 10000.f);
    memcpy(kc + (size_t)POS * KVD, k, KVD * 4); memcpy(vc + (size_t)POS * KVD, v, KVD * 4);
    got = from_dev(dq, D); report("rope q", got, q, D, 1e-4f); free(got);
    got = from_dev(dkc, (size_t)(POS + 1) * KVD); report("rope k+cache", got, kc, (size_t)(POS + 1) * KVD, 1e-4f); free(got);

    k_attention<<<NH, ATT_THREADS, (POS + 1) * sizeof(float)>>>(dout, dq, dkc, dvc, POS, NH, NKV);
    ref_attention(want, q, kc, vc, POS, NH, NKV, HD);
    got = from_dev(dout, D); report("attention", got, want, D, 1e-3f); free(got);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- end-to-end: tiny random model, 8 decode steps, GPU vs CPU logits ----
    Config c = {256, 512, 2, 4, 2, 512, 16, 10000.f, 1e-5f};
    int hd = c.dim / c.n_heads, kvd = c.n_kv_heads * hd;
    size_t L = c.n_layers, cd = c.dim, ch = c.hidden_dim, cv = c.vocab_size, ckv = kvd;
    size_t counts[12] = {cv * cd, L * cd, L * cd * cd, L * ckv * cd, L * ckv * cd, L * cd * cd, L * cd,
                         L * ch * cd, L * cd * ch, L * ch * cd, cd, cv * cd};
    size_t total = 0; for (int i = 0; i < 12; i++) total += counts[i];
    unsigned short *hw = rand_h(total, 0.08f);
    for (size_t i = counts[0], j = 0; j < counts[1]; j++) hw[i + j] = f2h(1.f + 0.1f * frand());  // norm weights ~1
    unsigned short *dwt = to_dev(hw, total);
    const unsigned short *hp[12], *dp[12];
    { size_t off = 0; for (int i = 0; i < 12; i++) { hp[i] = hw + off; dp[i] = dwt + off; off += counts[i]; } }
    for (size_t l = 0, o = counts[0] + counts[1] + counts[2] + counts[3] + counts[4] + counts[5]; l < counts[6]; l++)
        hw[o + l] = f2h(1.f + 0.1f * frand());
    for (size_t l = 0, o = total - counts[11] - counts[10]; l < counts[10]; l++) hw[o + l] = f2h(1.f);
    CUDA_CHECK(cudaMemcpy(dwt, hw, total * 2, cudaMemcpyHostToDevice));
    Weights wt = {dp[0], dp[1], dp[2], dp[3], dp[4], dp[5], dp[6], dp[7], dp[8], dp[9], dp[10], dp[11]};

    State st;
    size_t cache = L * c.seq_len * kvd;
    CUDA_CHECK(cudaMalloc(&st.x, cd * 4)); CUDA_CHECK(cudaMalloc(&st.xb, cd * 4)); CUDA_CHECK(cudaMalloc(&st.xb2, cd * 4));
    CUDA_CHECK(cudaMalloc(&st.hb, ch * 4)); CUDA_CHECK(cudaMalloc(&st.q, cd * 4)); CUDA_CHECK(cudaMalloc(&st.k, ckv * 4));
    CUDA_CHECK(cudaMalloc(&st.v, ckv * 4)); CUDA_CHECK(cudaMalloc(&st.logits, cv * 4));
    CUDA_CHECK(cudaMalloc(&st.kcache, cache * 4)); CUDA_CHECK(cudaMalloc(&st.vcache, cache * 4));

    float *rx = (float *)malloc(cd * 4), *rxb = (float *)malloc(cd * 4), *rxb2 = (float *)malloc(cd * 4);
    float *rq = (float *)malloc(cd * 4), *rk = (float *)malloc(ckv * 4), *rv = (float *)malloc(ckv * 4);
    float *rhb = (float *)malloc(ch * 4), *rh3 = (float *)malloc(ch * 4), *rlog = (float *)malloc(cv * 4);
    float *rkc = (float *)calloc(cache, 4), *rvc = (float *)calloc(cache, 4);
    int tokens[8] = {1, 17, 300, 42, 511, 7, 99, 256};
    float worst = 0.f;
    for (int pos = 0; pos < 8; pos++) {
        forward(&c, &wt, &st, tokens[pos], pos, 0);
        for (int i = 0; i < c.dim; i++) rx[i] = h2f(hp[0][(size_t)tokens[pos] * cd + i]);
        for (size_t l = 0; l < L; l++) {
            float *kc_l = rkc + l * c.seq_len * kvd, *vc_l = rvc + l * c.seq_len * kvd;
            ref_rmsnorm(rxb, rx, hp[1] + l * cd, c.dim, c.norm_eps);
            ref_matvec(rq, hp[2] + l * cd * cd, rxb, c.dim, c.dim, 0);
            ref_matvec(rk, hp[3] + l * ckv * cd, rxb, kvd, c.dim, 0);
            ref_matvec(rv, hp[4] + l * ckv * cd, rxb, kvd, c.dim, 0);
            ref_rope(rq, c.n_heads, hd, pos, c.rope_theta); ref_rope(rk, c.n_kv_heads, hd, pos, c.rope_theta);
            memcpy(kc_l + pos * kvd, rk, kvd * 4); memcpy(vc_l + pos * kvd, rv, kvd * 4);
            ref_attention(rxb2, rq, kc_l, vc_l, pos, c.n_heads, c.n_kv_heads, hd);
            ref_matvec(rx, hp[5] + l * cd * cd, rxb2, c.dim, c.dim, 1);
            ref_rmsnorm(rxb, rx, hp[6] + l * cd, c.dim, c.norm_eps);
            ref_matvec(rhb, hp[7] + l * ch * cd, rxb, c.hidden_dim, c.dim, 0);
            ref_matvec(rh3, hp[9] + l * ch * cd, rxb, c.hidden_dim, c.dim, 0);
            for (int i = 0; i < c.hidden_dim; i++) rhb[i] = rhb[i] / (1.f + expf(-rhb[i])) * rh3[i];
            ref_matvec(rx, hp[8] + l * cd * ch, rhb, c.dim, c.hidden_dim, 1);
        }
        ref_rmsnorm(rxb, rx, hp[10], c.dim, c.norm_eps);
        ref_matvec(rlog, hp[11], rxb, c.vocab_size, c.dim, 0);
        float *g = from_dev(st.logits, cv), sc = 1e-6f, e = 0.f;
        for (size_t i = 0; i < cv; i++) sc = fmaxf(sc, fabsf(rlog[i]));
        for (size_t i = 0; i < cv; i++) e = fmaxf(e, fabsf(g[i] - rlog[i]) / sc);
        worst = fmaxf(worst, e); free(g);
    }
    int ok = worst <= 2e-3f; failures += !ok;
    printf("%-12s max rel err %.2e  %s\n", "end-to-end", worst, ok ? "PASS" : "FAIL");
    printf(failures ? "%d test(s) failed\n" : "all tests passed\n", failures);
    return failures != 0;
}
