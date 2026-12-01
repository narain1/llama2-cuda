// llama2.cuh - single-token (decode) Llama-2 forward pass in C-style CUDA with inline PTX.
//
// Inline PTX is used for: warp shuffles (shfl.sync.bfly), fp16 -> fp32 conversion (cvt.f32.f16),
// 128-bit read-only global loads (ld.global.nc.v4), fused multiply-add (fma.rn.f32),
// exp2 / rsqrt approximations (ex2.approx.ftz, rsqrt.approx.ftz) and a fast reciprocal (rcp.approx.ftz).
//
// Weights are fp16, activations and the KV cache are fp32. Matrix rows must be a multiple of 256 elements.
#pragma once
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                              \
    do {                                                                              \
        cudaError_t e_ = (call);                                                      \
        if (e_ != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),       \
                    __FILE__, __LINE__);                                              \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

#define WARP 32
#define LOG2E 1.4426950408889634f

typedef struct {
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len;
    float rope_theta, norm_eps;
} Config;

// ----------------------------------------------------------------------------------------------
// PTX helpers
// ----------------------------------------------------------------------------------------------
__device__ __forceinline__ float ptx_shfl_xor(float v, int mask) {
    float r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(mask));
    return r;
}
__device__ __forceinline__ float ptx_fma(float a, float b, float c) {
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}
__device__ __forceinline__ float ptx_exp(float x) {  // e^x via 2^(x*log2e)
    float r;
    asm("{ .reg .f32 t; mul.f32 t, %1, 0f3FB8AA3B; ex2.approx.ftz.f32 %0, t; }" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float ptx_rsqrt(float x) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float ptx_rcp(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
// two packed fp16 -> two fp32
__device__ __forceinline__ void ptx_unpack_h2(uint32_t p, float &a, float &b) {
    asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }"
        : "=f"(a), "=f"(b) : "r"(p));
}
// 128-bit read-only load of 8 fp16 values
__device__ __forceinline__ uint4 ptx_ld_nc_v4(const void *p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
// round-to-nearest fp32 -> fp16 bits (used by the self-test and the embedding path)
__device__ __forceinline__ unsigned short ptx_f2h(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += ptx_shfl_xor(v, m);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, ptx_shfl_xor(v, m));
    return v;
}

// Block-wide sum. `red` must hold 32 floats of shared memory. Safe to call repeatedly.
__device__ float block_sum(float v, float *red) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    v = lane < nw ? red[lane] : 0.f;
    return warp_sum(v);
}
__device__ float block_max(float v, float *red) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    v = lane < nw ? red[lane] : -INFINITY;
    return warp_max(v);
}

// ----------------------------------------------------------------------------------------------
// Kernels
// ----------------------------------------------------------------------------------------------

// x[i] = fp16 embedding row -> fp32
__global__ void k_embed(float *x, const unsigned short *table, int token, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(table[(size_t)token * dim + i]));
    x[i] = f;
}

// out = x * rsqrt(mean(x^2) + eps) * w     (one block, any blockDim multiple of 32 up to 1024)
__global__ void k_rmsnorm(float *out, const float *x, const unsigned short *w, int dim, float eps) {
    __shared__ float red[32];
    float ss = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss = ptx_fma(x[i], x[i], ss);
    ss = block_sum(ss, red);
    float inv = ptx_rsqrt(ss / dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float wf;
        asm("cvt.f32.f16 %0, %1;" : "=f"(wf) : "h"(w[i]));
        out[i] = x[i] * inv * wf;
    }
}

// One warp per output row: dot(W[row,:], x). W is fp16 [rows, n], n % 256 == 0.
// Each lane loads 8 halves (16 bytes) per step, so a warp covers 256 columns per iteration.
__device__ __forceinline__ float row_dot(const unsigned short *wrow, const float *x, int n, int lane) {
    float acc = 0.f;
    for (int c = lane * 8; c < n; c += WARP * 8) {
        uint4 w = ptx_ld_nc_v4(wrow + c);
        float4 x0 = *(const float4 *)(x + c);
        float4 x1 = *(const float4 *)(x + c + 4);
        float a, b;
        ptx_unpack_h2(w.x, a, b); acc = ptx_fma(a, x0.x, acc); acc = ptx_fma(b, x0.y, acc);
        ptx_unpack_h2(w.y, a, b); acc = ptx_fma(a, x0.z, acc); acc = ptx_fma(b, x0.w, acc);
        ptx_unpack_h2(w.z, a, b); acc = ptx_fma(a, x1.x, acc); acc = ptx_fma(b, x1.y, acc);
        ptx_unpack_h2(w.w, a, b); acc = ptx_fma(a, x1.z, acc); acc = ptx_fma(b, x1.w, acc);
    }
    return warp_sum(acc);
}

// out[row] = dot(W[row], x)            (add == 0)   or   out[row] += dot(W[row], x)   (add == 1)
__global__ void k_matvec(float *out, const unsigned short *W, const float *x, int rows, int n, int add) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    float s = row_dot(W + (size_t)row * n, x, n, lane);
    if (lane == 0) out[row] = add ? out[row] + s : s;
}

// hb[row] = silu(W1[row] . x) * (W3[row] . x)
__global__ void k_swiglu(float *hb, const unsigned short *W1, const unsigned short *W3,
                         const float *x, int rows, int n) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    float a = row_dot(W1 + (size_t)row * n, x, n, lane);
    float b = row_dot(W3 + (size_t)row * n, x, n, lane);
    if (lane == 0) {
        float sig = ptx_rcp(1.f + ptx_exp(-a));
        hb[row] = a * sig * b;
    }
}

// RoPE (HF "rotate_half" layout: element i pairs with i + head_dim/2) on q and k, then store k and v
// at position `pos` of this layer's KV cache. One thread per rotation pair / value element.
__global__ void k_rope_kv(float *q, const float *k, const float *v, float *kcache, float *vcache,
                          int pos, int n_heads, int n_kv_heads, int head_dim, float theta) {
    int kv_dim = n_kv_heads * head_dim;
    int half = head_dim / 2;
    int total_q = n_heads * half, total_k = n_kv_heads * half;
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < total_q + total_k) {
        bool is_q = t < total_q;
        int idx = is_q ? t : t - total_q;
        int h = idx / half, i = idx % half;
        float freq = exp2f(-(2.f * i / head_dim) * log2f(theta));
        float s, c;
        sincosf(pos * freq, &s, &c);
        if (is_q) {
            float *p = q + h * head_dim;
            float a = p[i], b = p[i + half];
            p[i] = a * c - b * s;
            p[i + half] = a * s + b * c;
        } else {
            const float *p = k + h * head_dim;
            float a = p[i], b = p[i + half];
            kcache[(size_t)pos * kv_dim + h * head_dim + i] = a * c - b * s;
            kcache[(size_t)pos * kv_dim + h * head_dim + i + half] = a * s + b * c;
        }
    } else if (t < total_q + total_k + kv_dim) {
        int j = t - total_q - total_k;
        vcache[(size_t)pos * kv_dim + j] = v[j];
    }
}

// Attention for one decoded token. grid = n_heads, block = 256 threads (8 warps). Requires head_dim == 64.
// Dynamic shared memory: (pos + 1) floats of scores.
#define ATT_THREADS 256
__global__ void k_attention(float *out, const float *q, const float *kcache, const float *vcache,
                            int pos, int n_heads, int n_kv_heads) {
    extern __shared__ float scores[];
    __shared__ float red[32];
    __shared__ float part[4][64];
    const int HD = 64;
    int h = blockIdx.x;
    int kvh = h / (n_heads / n_kv_heads);
    int kv_dim = n_kv_heads * HD;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float *qh = q + h * HD;
    float scale = 0.125f;  // 1/sqrt(64)

    // 1) scores: one warp per timestep, each lane handles 2 of the 64 dims
    float2 qv = *(const float2 *)(qh + lane * 2);
    for (int t = warp; t <= pos; t += ATT_THREADS / WARP) {
        float2 kv = *(const float2 *)(kcache + (size_t)t * kv_dim + kvh * HD + lane * 2);
        float s = ptx_fma(qv.x, kv.x, qv.y * kv.y);
        s = warp_sum(s);
        if (lane == 0) scores[t] = s * scale;
    }
    __syncthreads();

    // 2) softmax over scores[0..pos]
    float m = -INFINITY;
    for (int t = threadIdx.x; t <= pos; t += blockDim.x) m = fmaxf(m, scores[t]);
    m = block_max(m, red);
    float sum = 0.f;
    for (int t = threadIdx.x; t <= pos; t += blockDim.x) {
        float e = ptx_exp(scores[t] - m);
        scores[t] = e;
        sum += e;
    }
    sum = block_sum(sum, red);
    float inv = ptx_rcp(sum);
    __syncthreads();

    // 3) weighted sum of values: 4 groups of 64 threads split the timesteps, one thread per dim
    int d = threadIdx.x & 63, g = threadIdx.x >> 6;
    float acc = 0.f;
    for (int t = g; t <= pos; t += 4)
        acc = ptx_fma(scores[t], vcache[(size_t)t * kv_dim + kvh * HD + d], acc);
    part[g][d] = acc;
    __syncthreads();
    if (g == 0) out[h * HD + d] = (part[0][d] + part[1][d] + part[2][d] + part[3][d]) * inv;
}

// ----------------------------------------------------------------------------------------------
// Model state and forward pass
// ----------------------------------------------------------------------------------------------
typedef struct {
    // all fp16, device pointers into one big allocation
    const unsigned short *tok_emb, *rms_att, *wq, *wk, *wv, *wo, *rms_ffn, *w1, *w2, *w3, *rms_final, *wcls;
} Weights;

typedef struct {
    float *x, *xb, *xb2, *hb, *q, *k, *v, *logits;
    float *kcache, *vcache;  // [n_layers, seq_len, kv_dim]
} State;

static inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

static void launch_matvec(float *out, const unsigned short *W, const float *x, int rows, int n, int add,
                          cudaStream_t s) {
    const int warps = 8;  // rows per block
    k_matvec<<<ceil_div(rows, warps), warps * WARP, 0, s>>>(out, W, x, rows, n, add);
}

// Runs one token through the network at position `pos`; logits end up in st->logits (device).
static void forward(const Config *c, const Weights *w, State *st, int token, int pos, cudaStream_t s) {
    int dim = c->dim, hd = dim / c->n_heads, kv_dim = c->n_kv_heads * hd;
    k_embed<<<ceil_div(dim, 256), 256, 0, s>>>(st->x, w->tok_emb, token, dim);
    for (int l = 0; l < c->n_layers; l++) {
        size_t lk = (size_t)l * c->seq_len * kv_dim;
        k_rmsnorm<<<1, 512, 0, s>>>(st->xb, st->x, w->rms_att + (size_t)l * dim, dim, c->norm_eps);
        launch_matvec(st->q, w->wq + (size_t)l * dim * dim, st->xb, dim, dim, 0, s);
        launch_matvec(st->k, w->wk + (size_t)l * kv_dim * dim, st->xb, kv_dim, dim, 0, s);
        launch_matvec(st->v, w->wv + (size_t)l * kv_dim * dim, st->xb, kv_dim, dim, 0, s);
        int nthreads = (c->n_heads + c->n_kv_heads) * (hd / 2) + kv_dim;
        k_rope_kv<<<ceil_div(nthreads, 256), 256, 0, s>>>(st->q, st->k, st->v, st->kcache + lk,
                                                          st->vcache + lk, pos, c->n_heads,
                                                          c->n_kv_heads, hd, c->rope_theta);
        k_attention<<<c->n_heads, ATT_THREADS, (pos + 1) * sizeof(float), s>>>(
            st->xb2, st->q, st->kcache + lk, st->vcache + lk, pos, c->n_heads, c->n_kv_heads);
        launch_matvec(st->x, w->wo + (size_t)l * dim * dim, st->xb2, dim, dim, 1, s);

        k_rmsnorm<<<1, 512, 0, s>>>(st->xb, st->x, w->rms_ffn + (size_t)l * dim, dim, c->norm_eps);
        k_swiglu<<<ceil_div(c->hidden_dim, 8), 256, 0, s>>>(
            st->hb, w->w1 + (size_t)l * c->hidden_dim * dim, w->w3 + (size_t)l * c->hidden_dim * dim,
            st->xb, c->hidden_dim, dim);
        launch_matvec(st->x, w->w2 + (size_t)l * dim * c->hidden_dim, st->hb, dim, c->hidden_dim, 1, s);
    }
    k_rmsnorm<<<1, 512, 0, s>>>(st->xb, st->x, w->rms_final, dim, c->norm_eps);
    launch_matvec(st->logits, w->wcls, st->xb, c->vocab_size, dim, 0, s);
}
