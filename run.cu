// run.cu - Llama-2-architecture text generation on one GPU. C-style host code, inline-PTX kernels
// (see llama2.cuh). Targets TinyLlama 1.1B but reads the shape from the model header.
//
//   ./run model.bin -z tokenizer.bin -i "Once upon a time" -n 128 -t 0.8 -p 0.9
//   ./run model.bin -z tokenizer.bin -i "The capital of France is" -l logits.bin   (dump prompt logits for reference.py)
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include "llama2.cuh"

#define MAGIC 0x5543324c  // "L2CU"

// ---------------------------------------------------------------------------------------------
// Model loading
// ---------------------------------------------------------------------------------------------
typedef struct {
    Config cfg;
    Weights w;
    unsigned short *dev_weights;
    size_t n_bytes;
} Model;

static void load_model(Model *m, const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); exit(1); }
    struct stat sb;
    fstat(fd, &sb);
    uint8_t *map = (uint8_t *)mmap(NULL, sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); exit(1); }

    int32_t *h = (int32_t *)map;
    if (h[0] != MAGIC || h[1] != 1) { fprintf(stderr, "%s: bad magic or version\n", path); exit(1); }
    Config *c = &m->cfg;
    c->dim = h[2]; c->hidden_dim = h[3]; c->n_layers = h[4]; c->n_heads = h[5];
    c->n_kv_heads = h[6]; c->vocab_size = h[7]; c->seq_len = h[8];
    memcpy(&c->rope_theta, &h[9], 4);
    memcpy(&c->norm_eps, &h[10], 4);
    const size_t header_bytes = 64;

    int hd = c->dim / c->n_heads;
    if (hd != 64) { fprintf(stderr, "attention kernel needs head_dim 64, got %d\n", hd); exit(1); }
    if (c->dim % 256 || c->hidden_dim % 256) { fprintf(stderr, "dim and hidden_dim must be multiples of 256\n"); exit(1); }
    size_t kv = (size_t)c->n_kv_heads * hd, D = c->dim, H = c->hidden_dim, L = c->n_layers, V = c->vocab_size;
    size_t counts[12] = {V * D, L * D, L * D * D, L * kv * D, L * kv * D, L * D * D, L * D,
                         L * H * D, L * D * H, L * H * D, D, V * D};
    size_t total = 0;
    for (int i = 0; i < 12; i++) total += counts[i];
    m->n_bytes = total * 2;
    if (header_bytes + m->n_bytes != (size_t)sb.st_size) {
        fprintf(stderr, "%s: size mismatch, expected %zu bytes, file has %zu\n", path,
                header_bytes + m->n_bytes, (size_t)sb.st_size);
        exit(1);
    }
    CUDA_CHECK(cudaMalloc(&m->dev_weights, m->n_bytes));
    CUDA_CHECK(cudaMemcpy(m->dev_weights, map + header_bytes, m->n_bytes, cudaMemcpyHostToDevice));
    munmap(map, sb.st_size);
    close(fd);

    const unsigned short *p = m->dev_weights;
    const unsigned short **dst[12] = {&m->w.tok_emb, &m->w.rms_att, &m->w.wq, &m->w.wk, &m->w.wv, &m->w.wo,
                                      &m->w.rms_ffn, &m->w.w1, &m->w.w2, &m->w.w3, &m->w.rms_final, &m->w.wcls};
    for (int i = 0; i < 12; i++) { *dst[i] = p; p += counts[i]; }
}

static void alloc_state(State *s, const Config *c) {
    int kv_dim = c->n_kv_heads * (c->dim / c->n_heads);
    size_t cache = (size_t)c->n_layers * c->seq_len * kv_dim * sizeof(float);
    CUDA_CHECK(cudaMalloc(&s->x, c->dim * 4));
    CUDA_CHECK(cudaMalloc(&s->xb, c->dim * 4));
    CUDA_CHECK(cudaMalloc(&s->xb2, c->dim * 4));
    CUDA_CHECK(cudaMalloc(&s->hb, c->hidden_dim * 4));
    CUDA_CHECK(cudaMalloc(&s->q, c->dim * 4));
    CUDA_CHECK(cudaMalloc(&s->k, kv_dim * 4));
    CUDA_CHECK(cudaMalloc(&s->v, kv_dim * 4));
    CUDA_CHECK(cudaMalloc(&s->logits, (size_t)c->vocab_size * 4));
    CUDA_CHECK(cudaMalloc(&s->kcache, cache));
    CUDA_CHECK(cudaMalloc(&s->vcache, cache));
}

// ---------------------------------------------------------------------------------------------
// Tokenizer (SentencePiece BPE exported by export_tokenizer.py; same algorithm as llama2.c)
// ---------------------------------------------------------------------------------------------
typedef struct { char *str; int id; } TokenIndex;
typedef struct {
    char **vocab;
    float *scores;
    TokenIndex *sorted;
    int vocab_size, max_len;
    unsigned char byte_pieces[512];
} Tokenizer;

static int cmp_tok(const void *a, const void *b) { return strcmp(((TokenIndex *)a)->str, ((TokenIndex *)b)->str); }

static void load_tokenizer(Tokenizer *t, const char *path, int vocab_size) {
    t->vocab_size = vocab_size;
    t->vocab = (char **)malloc(vocab_size * sizeof(char *));
    t->scores = (float *)malloc(vocab_size * sizeof(float));
    t->sorted = NULL;
    for (int i = 0; i < 256; i++) { t->byte_pieces[i * 2] = (unsigned char)i; t->byte_pieces[i * 2 + 1] = 0; }
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    if (fread(&t->max_len, 4, 1, f) != 1) { fprintf(stderr, "bad tokenizer\n"); exit(1); }
    for (int i = 0; i < vocab_size; i++) {
        int len;
        if (fread(&t->scores[i], 4, 1, f) != 1 || fread(&len, 4, 1, f) != 1) { fprintf(stderr, "bad tokenizer\n"); exit(1); }
        t->vocab[i] = (char *)malloc(len + 1);
        if (fread(t->vocab[i], 1, len, f) != (size_t)len) { fprintf(stderr, "bad tokenizer\n"); exit(1); }
        t->vocab[i][len] = 0;
    }
    fclose(f);
}

static int str_lookup(const char *s, TokenIndex *sorted, int n) {
    TokenIndex key = {(char *)s, 0};
    TokenIndex *r = (TokenIndex *)bsearch(&key, sorted, n, sizeof(TokenIndex), cmp_tok);
    return r ? r->id : -1;
}

static char *decode_piece(Tokenizer *t, int prev, int tok) {
    char *piece = t->vocab[tok];
    if (prev == 1 && piece[0] == ' ') piece++;  // strip the dummy-prefix space after BOS
    unsigned int byte;
    if (sscanf(piece, "<0x%02X>", &byte) == 1) piece = (char *)t->byte_pieces + byte * 2;
    return piece;
}

// text -> tokens, optional BOS. Returns token count.
static int encode(Tokenizer *t, const char *text, int bos, int *tokens) {
    if (!t->sorted) {
        t->sorted = (TokenIndex *)malloc(t->vocab_size * sizeof(TokenIndex));
        for (int i = 0; i < t->vocab_size; i++) { t->sorted[i].str = t->vocab[i]; t->sorted[i].id = i; }
        qsort(t->sorted, t->vocab_size, sizeof(TokenIndex), cmp_tok);
    }
    char *buf = (char *)malloc(t->max_len * 2 + 3);
    int n = 0;
    if (bos) tokens[n++] = 1;
    if (text[0] != 0) {  // dummy prefix space, as SentencePiece does
        int id = str_lookup(" ", t->sorted, t->vocab_size);
        tokens[n++] = id;
    }
    size_t blen = 0;
    buf[0] = 0;
    for (const char *c = text; *c; c++) {
        // start of a new UTF-8 code point: flush the previous one
        if ((*c & 0xC0) != 0x80) blen = 0;
        buf[blen++] = *c;
        buf[blen] = 0;
        if ((c[1] & 0xC0) == 0x80 && blen < 4) continue;  // continuation bytes follow
        int id = str_lookup(buf, t->sorted, t->vocab_size);
        if (id != -1) tokens[n++] = id;
        else for (size_t i = 0; i < blen; i++) tokens[n++] = (unsigned char)buf[i] + 3;  // byte fallback
        blen = 0;
    }
    // greedy BPE merges: repeatedly merge the adjacent pair with the best score
    for (;;) {
        float best = -1e10f;
        int best_id = -1, best_i = -1;
        for (int i = 0; i + 1 < n; i++) {
            snprintf(buf, t->max_len * 2 + 3, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i + 1]]);
            int id = str_lookup(buf, t->sorted, t->vocab_size);
            if (id != -1 && t->scores[id] > best) { best = t->scores[id]; best_id = id; best_i = i; }
        }
        if (best_i == -1) break;
        tokens[best_i] = best_id;
        for (int i = best_i + 1; i + 1 < n; i++) tokens[i] = tokens[i + 1];
        n--;
    }
    free(buf);
    return n;
}

// ---------------------------------------------------------------------------------------------
// Sampling (host)
// ---------------------------------------------------------------------------------------------
static uint64_t rng_state;
static uint32_t rng_u32(void) {
    rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25; rng_state ^= rng_state >> 27;
    return (uint32_t)((rng_state * 0x2545F4914F6CDD1Dull) >> 32);
}
static float rng_f32(void) { return (rng_u32() >> 8) / 16777216.0f; }

static int argmax(const float *p, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (p[i] > p[best]) best = i;
    return best;
}

typedef struct { float p; int i; } ProbIndex;
static int cmp_prob(const void *a, const void *b) {
    float x = ((ProbIndex *)a)->p, y = ((ProbIndex *)b)->p;
    return x < y ? 1 : x > y ? -1 : 0;
}

static int sample(float *logits, int n, float temperature, float topp, ProbIndex *tmp) {
    if (temperature == 0.f) return argmax(logits, n);
    float mx = logits[argmax(logits, n)], sum = 0.f;
    for (int i = 0; i < n; i++) { logits[i] = expf((logits[i] - mx) / temperature); sum += logits[i]; }
    for (int i = 0; i < n; i++) logits[i] /= sum;
    float coin = rng_f32();
    if (topp <= 0.f || topp >= 1.f) {
        float cdf = 0.f;
        for (int i = 0; i < n; i++) { cdf += logits[i]; if (coin < cdf) return i; }
        return n - 1;
    }
    int m = 0;
    float cutoff = (1.f - topp) / (n - 1);
    for (int i = 0; i < n; i++) if (logits[i] >= cutoff) { tmp[m].i = i; tmp[m].p = logits[i]; m++; }
    qsort(tmp, m, sizeof(ProbIndex), cmp_prob);
    float cum = 0.f;
    int last = m - 1;
    for (int i = 0; i < m; i++) { cum += tmp[i].p; if (cum > topp) { last = i; break; } }
    float r = coin * cum, cdf = 0.f;
    for (int i = 0; i <= last; i++) { cdf += tmp[i].p; if (r < cdf) return tmp[i].i; }
    return tmp[last].i;
}

// ---------------------------------------------------------------------------------------------
int main(int argc, char **argv) {
    const char *model_path = NULL, *tok_path = "tokenizer.bin", *prompt = "", *dump_path = NULL;
    float temperature = 0.8f, topp = 0.9f;
    int steps = 128;
    uint64_t seed = (uint64_t)time(NULL);
    if (argc < 2) {
        fprintf(stderr, "usage: %s model.bin [-z tokenizer.bin] [-i prompt] [-n steps] [-t temp] [-p topp] [-s seed] [-l logits.bin]\n", argv[0]);
        return 1;
    }
    model_path = argv[1];
    for (int i = 2; i + 1 < argc; i += 2) {
        if (argv[i][0] != '-' || argv[i][2]) { fprintf(stderr, "bad argument %s\n", argv[i]); return 1; }
        switch (argv[i][1]) {
            case 'z': tok_path = argv[i + 1]; break;
            case 'i': prompt = argv[i + 1]; break;
            case 'n': steps = atoi(argv[i + 1]); break;
            case 't': temperature = (float)atof(argv[i + 1]); break;
            case 'p': topp = (float)atof(argv[i + 1]); break;
            case 's': seed = strtoull(argv[i + 1], NULL, 10); break;
            case 'l': dump_path = argv[i + 1]; break;
            default: fprintf(stderr, "unknown flag %s\n", argv[i]); return 1;
        }
    }
    rng_state = seed ? seed : 1;

    Model model;
    load_model(&model, model_path);
    const Config *c = &model.cfg;
    if (steps <= 0 || steps > c->seq_len) steps = c->seq_len;
    State st;
    alloc_state(&st, c);
    Tokenizer tok;
    load_tokenizer(&tok, tok_path, c->vocab_size);

    int *ptoks = (int *)malloc((strlen(prompt) + 3) * sizeof(int));
    int np = encode(&tok, prompt, 1, ptoks);
    if (np < 1) { fprintf(stderr, "empty prompt\n"); return 1; }

    float *logits = (float *)malloc((size_t)c->vocab_size * sizeof(float));
    ProbIndex *tmp = (ProbIndex *)malloc((size_t)c->vocab_size * sizeof(ProbIndex));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    if (dump_path) {  // logits at every prompt position, for reference.py
        FILE *f = fopen(dump_path, "wb");
        if (!f) { perror(dump_path); return 1; }
        int hdr[2] = {np, c->vocab_size};
        fwrite(hdr, 4, 2, f);
        fwrite(ptoks, 4, np, f);
        for (int pos = 0; pos < np; pos++) {
            forward(c, &model.w, &st, ptoks[pos], pos, stream);
            CUDA_CHECK(cudaMemcpyAsync(logits, st.logits, (size_t)c->vocab_size * 4, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            fwrite(logits, 4, c->vocab_size, f);
        }
        fclose(f);
        fprintf(stderr, "wrote logits for %d prompt tokens to %s\n", np, dump_path);
        return 0;
    }

    // warm-up run so the timings below do not include module load and first-launch costs
    forward(c, &model.w, &st, ptoks[0], 0, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    struct timespec t0, t1, t2;
    int token = ptoks[0], next, pos = 0, gen = 0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    t1 = t0;
    while (pos < steps) {
        forward(c, &model.w, &st, token, pos, stream);
        if (pos < np - 1) {
            next = ptoks[pos + 1];  // still consuming the prompt
        } else {
            CUDA_CHECK(cudaMemcpyAsync(logits, st.logits, (size_t)c->vocab_size * 4, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (pos == np - 1) clock_gettime(CLOCK_MONOTONIC, &t1);  // prompt done
            next = sample(logits, c->vocab_size, temperature, topp, tmp);
            gen++;
        }
        pos++;
        if (next == 1 || next == 2) break;  // BOS / EOS ends generation
        if (pos >= np) { printf("%s", decode_piece(&tok, token, next)); fflush(stdout); }
        token = next;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    clock_gettime(CLOCK_MONOTONIC, &t2);
    double prompt_s = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    double decode_s = (t2.tv_sec - t1.tv_sec) + (t2.tv_nsec - t1.tv_nsec) * 1e-9;
    // the first generated token's forward pass belongs to the prompt phase
    int decode_tokens = gen > 1 ? gen - 1 : 0;
    fprintf(stderr, "\n[prompt: %d tokens in %.1f ms | decode: %d tokens in %.1f ms, %.1f tok/s, %.2f ms/token]\n",
            np, prompt_s * 1e3, decode_tokens, decode_s * 1e3,
            decode_tokens ? decode_tokens / decode_s : 0.0, decode_tokens ? decode_s * 1e3 / decode_tokens : 0.0);
    return 0;
}
