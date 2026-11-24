#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE 1
#endif

#include "dit.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <pthread.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define D_NEON 1
#endif

#define MAX_THREADS 8
static int g_threads = 1;
static void (*g_dump)(const char *, const float *, int, int, void *) = NULL;
static void *g_dump_ctx = NULL;

void dit_set_threads(int n) { g_threads = (n < 1 ? 1 : (n > MAX_THREADS ? MAX_THREADS : n)); }
void dit_set_dump(void (*fn)(const char *, const float *, int, int, void *), void *ctx)
{ g_dump = fn; g_dump_ctx = ctx; }

static void *xmalloc(size_t n)
{
    void *p = malloc(n);
    if (!p) { fprintf(stderr, "OOM %zu\n", n); exit(1); }
    return p;
}

static inline float fp16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F, mant = h & 0x3FF, bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 127 - 15 + 1;
            while (!(mant & 0x400)) { mant <<= 1; exp--; }
            mant &= 0x3FF;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) bits = sign | 0x7F800000 | (mant << 13);
    else bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    float f; memcpy(&f, &bits, 4); return f;
}

int dit_load(dmodel *m, const char *path)
{
    memset(m, 0, sizeof(*m));
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "cannot open %s\n", path); return 0; }
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return 0; }
    size_t size = (size_t)st.st_size;
    uint8_t *map = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { close(fd); return 0; }

    char *p = (char *)map, *end = (char *)map + size;
    if (size < 6 || memcmp(p, "DIT1\n", 5) != 0) { fprintf(stderr, "not a DIT1 file\n"); return 0; }
    p += 5;

    dtensor *ts = NULL;
    int cap = 0, n = 0;
    while (p < end) {
        char *nl = memchr(p, '\n', (size_t)(end - p));
        if (!nl) { fprintf(stderr, "no DATA in header\n"); return 0; }
        size_t len = (size_t)(nl - p);
        if (len >= 4 && memcmp(p, "DATA", 4) == 0) { p = nl + 1; break; }
        if (len > 7 && memcmp(p, "tensor ", 7) == 0) {
            char name[96], dt[16] = {0};
            int rows, cols;
            if (sscanf(p, "tensor %95s %d %d %15s", name, &rows, &cols, dt) != 4) return 0;
            if (n == cap) {
                cap = cap ? cap * 2 : 700;
                dtensor *g = realloc(ts, (size_t)cap * sizeof(dtensor));
                if (!g) return 0;
                ts = g;
            }
            dtensor *t = &ts[n++];
            snprintf(t->name, sizeof(t->name), "%s", name);
            t->rows = rows; t->cols = cols;
            t->dtype = !strcmp(dt, "f32") ? DT_F32 : !strcmp(dt, "q8_0") ? DT_Q8_0 : DT_Q4_0;
            size_t e = (size_t)rows * cols;
            t->nbytes = t->dtype == DT_F32 ? e * 4
                      : t->dtype == DT_Q8_0 ? (e / 32) * 34 : (e / 32) * 18;
            t->off = 0;
        } else {
            char key[64]; double val;
            if (sscanf(p, "%63s %lf", key, &val) == 2) {
                if      (!strcmp(key, "n_layer"))     m->n_layer = (int)val;
                else if (!strcmp(key, "dim"))         m->dim = (int)val;
                else if (!strcmp(key, "heads"))       m->heads = (int)val;
                else if (!strcmp(key, "head_dim"))    m->head_dim = (int)val;
                else if (!strcmp(key, "ca_heads"))    m->ca_heads = (int)val;
                else if (!strcmp(key, "ca_head_dim")) m->ca_head_dim = (int)val;
                else if (!strcmp(key, "caption_dim")) m->caption_dim = (int)val;
                else if (!strcmp(key, "ffn"))         m->ffn = (int)val;
                else if (!strcmp(key, "latent_ch"))   m->latent_ch = (int)val;
                else if (!strcmp(key, "eps"))         m->eps = (float)val;
                else if (!strcmp(key, "rms_eps"))     m->rms_eps = (float)val;
            }
        }
        p = nl + 1;
    }

    size_t off = (size_t)(p - (char *)map);
    for (int i = 0; i < n; i++) { ts[i].off = off; off += ts[i].nbytes; }
    if (off > size) { fprintf(stderr, "data region too short\n"); return 0; }

    m->map = map; m->map_size = size; m->fd = fd;
    m->tensors = ts; m->n_tensor = n;
    return 1;
}

void dit_free(dmodel *m)
{
    if (m->map) munmap(m->map, m->map_size);
    if (m->fd >= 0) close(m->fd);
    free(m->tensors);
    memset(m, 0, sizeof(*m));
    m->fd = -1;
}

const dtensor *dit_find(const dmodel *m, const char *name)
{
    for (int i = 0; i < m->n_tensor; i++)
        if (!strcmp(m->tensors[i].name, name)) return &m->tensors[i];
    fprintf(stderr, "tensor not found: %s\n", name);
    exit(1);
}

static const dtensor *dit_find_opt(const dmodel *m, const char *name)
{
    for (int i = 0; i < m->n_tensor; i++)
        if (!strcmp(m->tensors[i].name, name)) return &m->tensors[i];
    return NULL;
}

static inline const uint8_t *td(const dmodel *m, const dtensor *t) { return m->map + t->off; }

#define OB 4
#define TV 4

typedef struct {
    const dmodel  *m;
    const dtensor *w;
    const float   *x;
    float         *out;
    int            seq, in_dim, out_dim;
    int            t0, t1;
} mm_ctx;

static void transpose_xt(const float *x, float *xt, int K, int seq)
{
    const int B = 32;
    for (int k0 = 0; k0 < K; k0 += B) {
        const int km = k0 + B < K ? k0 + B : K;
        for (int t0 = 0; t0 < seq; t0 += B) {
            const int tm = t0 + B < seq ? t0 + B : seq;
            for (int k = k0; k < km; k++)
                for (int t = t0; t < tm; t++)
                    xt[(size_t)t * K + k] = x[(size_t)k * seq + t];
        }
    }
}

static void mm4x4(const float *ws, const float *xt, float *out, int K, int seq, int o)
{
    const float *w0 = ws, *w1 = ws + K, *w2 = ws + 2 * K, *w3 = ws + 3 * K;
    int t0 = 0;
    for (; t0 + 4 <= seq; t0 += 4) {
        const float *x0 = xt + (size_t)(t0 + 0) * K;
        const float *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K;
        float32x4_t a00 = vdupq_n_f32(0.f), a01 = a00, a02 = a00, a03 = a00;
        float32x4_t a10 = a00, a11 = a00, a12 = a00, a13 = a00;
        float32x4_t a20 = a00, a21 = a00, a22 = a00, a23 = a00;
        float32x4_t a30 = a00, a31 = a00, a32 = a00, a33 = a00;
        int k = 0;
        for (; k + 4 <= K; k += 4) {
            float32x4_t xa = vld1q_f32(x0 + k), xb = vld1q_f32(x1 + k);
            float32x4_t xc = vld1q_f32(x2 + k), xd = vld1q_f32(x3 + k);
            float32x4_t wa = vld1q_f32(w0 + k), wb = vld1q_f32(w1 + k);
            float32x4_t wc = vld1q_f32(w2 + k), wd = vld1q_f32(w3 + k);
            a00 = vmlaq_f32(a00, wa, xa); a01 = vmlaq_f32(a01, wa, xb);
            a02 = vmlaq_f32(a02, wa, xc); a03 = vmlaq_f32(a03, wa, xd);
            a10 = vmlaq_f32(a10, wb, xa); a11 = vmlaq_f32(a11, wb, xb);
            a12 = vmlaq_f32(a12, wb, xc); a13 = vmlaq_f32(a13, wb, xd);
            a20 = vmlaq_f32(a20, wc, xa); a21 = vmlaq_f32(a21, wc, xb);
            a22 = vmlaq_f32(a22, wc, xc); a23 = vmlaq_f32(a23, wc, xd);
            a30 = vmlaq_f32(a30, wd, xa); a31 = vmlaq_f32(a31, wd, xb);
            a32 = vmlaq_f32(a32, wd, xc); a33 = vmlaq_f32(a33, wd, xd);
        }
        float r0[4] = {0,0,0,0}; float r1[4] = {0,0,0,0};
        float r2[4] = {0,0,0,0}; float r3[4] = {0,0,0,0};
        for (; k < K; k++) {
            float u0 = x0[k], u1 = x1[k], u2 = x2[k], u3 = x3[k];
            r0[0] += w0[k]*u0; r0[1] += w0[k]*u1; r0[2] += w0[k]*u2; r0[3] += w0[k]*u3;
            r1[0] += w1[k]*u0; r1[1] += w1[k]*u1; r1[2] += w1[k]*u2; r1[3] += w1[k]*u3;
            r2[0] += w2[k]*u0; r2[1] += w2[k]*u1; r2[2] += w2[k]*u2; r2[3] += w2[k]*u3;
            r3[0] += w3[k]*u0; r3[1] += w3[k]*u1; r3[2] += w3[k]*u2; r3[3] += w3[k]*u3;
        }
        float *p0 = out + (size_t)(o + 0) * seq + t0;
        float *p1 = out + (size_t)(o + 1) * seq + t0;
        float *p2 = out + (size_t)(o + 2) * seq + t0;
        float *p3 = out + (size_t)(o + 3) * seq + t0;
        p0[0] = vaddvq_f32(a00) + r0[0]; p0[1] = vaddvq_f32(a01) + r0[1];
        p0[2] = vaddvq_f32(a02) + r0[2]; p0[3] = vaddvq_f32(a03) + r0[3];
        p1[0] = vaddvq_f32(a10) + r1[0]; p1[1] = vaddvq_f32(a11) + r1[1];
        p1[2] = vaddvq_f32(a12) + r1[2]; p1[3] = vaddvq_f32(a13) + r1[3];
        p2[0] = vaddvq_f32(a20) + r2[0]; p2[1] = vaddvq_f32(a21) + r2[1];
        p2[2] = vaddvq_f32(a22) + r2[2]; p2[3] = vaddvq_f32(a23) + r2[3];
        p3[0] = vaddvq_f32(a30) + r3[0]; p3[1] = vaddvq_f32(a31) + r3[1];
        p3[2] = vaddvq_f32(a32) + r3[2]; p3[3] = vaddvq_f32(a33) + r3[3];
    }
    for (; t0 < seq; t0++) {
        const float *xr = xt + (size_t)t0 * K;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int k = 0; k < K; k++) {
            float v = xr[k];
            s0 += w0[k] * v; s1 += w1[k] * v; s2 += w2[k] * v; s3 += w3[k] * v;
        }
        out[(size_t)(o + 0) * seq + t0] = s0;
        out[(size_t)(o + 1) * seq + t0] = s1;
        out[(size_t)(o + 2) * seq + t0] = s2;
        out[(size_t)(o + 3) * seq + t0] = s3;
    }
}

static void load_row(const dmodel *m, const dtensor *wt, int r, int K, float *dst)
{
    if (wt->dtype == DT_F32) {
        memcpy(dst, (const float *)td(m, wt) + (size_t)r * K, (size_t)K * sizeof(float));
        return;
    }
    const uint8_t *w = td(m, wt);
    const int nbk = K / 32;
    const int q8 = (wt->dtype == DT_Q8_0);
    const int bsz = q8 ? 34 : 18;
    for (int kb = 0; kb < nbk; kb++) {
        const uint8_t *b = w + ((size_t)r * nbk + kb) * bsz;
        float d = fp16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
        for (int j = 0; j < 32; j++) {
            float qv;
            if (q8) qv = (float)(int8_t)b[2 + j];
            else { int by = b[2 + (j & 15)]; qv = (float)(((j < 16) ? (by & 0x0F) : (by >> 4)) - 8); }
            dst[kb * 32 + j] = d * qv;
        }
    }
}

typedef struct {
    const dmodel *m; const dtensor *wt; const float *xt; float *out;
    int seq, in_dim, out_dim, o0, o1;
} mtask;

static void matmul_opart(mtask *tk)
{
    const int seq = tk->seq, K = tk->in_dim;
    float *ws = malloc((size_t)4 * K * sizeof(float));
    if (!ws) { fprintf(stderr, "OOM\n"); exit(1); }
    int o = tk->o0;
    for (; o + OB <= tk->o1; o += OB) {
        for (int r = 0; r < OB; r++) load_row(tk->m, tk->wt, o + r, K, ws + (size_t)r * K);
        mm4x4(ws, tk->xt, tk->out, K, seq, o);
    }
    for (; o < tk->o1; o++) {
        load_row(tk->m, tk->wt, o, K, ws);
        for (int t = 0; t < seq; t++) {
            const float *xr = tk->xt + (size_t)t * K;
            float acc = 0.f;
            for (int k = 0; k < K; k++) acc += ws[k] * xr[k];
            tk->out[(size_t)o * seq + t] = acc;
        }
    }
    free(ws);
}

static void *matmul_tramp(void *arg) { matmul_opart((mtask *)arg); return NULL; }

static void matmul(const dmodel *m, const char *name, const float *x, float *out,
                   int out_dim, int in_dim, int seq)
{
    const dtensor *wt = dit_find(m, name);
    float *xt = malloc((size_t)seq * in_dim * sizeof(float));
    if (!xt) { fprintf(stderr, "OOM xt\n"); exit(1); }
    transpose_xt(x, xt, in_dim, seq);

    mtask base = { m, wt, xt, out, seq, in_dim, out_dim, 0, out_dim };
    int chunks = (out_dim + OB - 1) / OB;
    int nt = g_threads;
    if (nt > chunks) nt = chunks;
    if (nt <= 1) { matmul_opart(&base); free(xt); return; }

    pthread_t th[MAX_THREADS];
    mtask tk[MAX_THREADS];
    int per = ((chunks + nt - 1) / nt) * OB, started = 0;
    for (int i = 0; i < nt; i++) {
        int b = i * per, e = b + per;
        if (b >= out_dim) break;
        if (e > out_dim) e = out_dim;
        tk[i] = base; tk[i].o0 = b; tk[i].o1 = e;
        if (i == 0) continue;
        pthread_create(&th[i], NULL, matmul_tramp, &tk[i]);
        started = i;
    }
    matmul_opart(&tk[0]);
    for (int i = 1; i <= started; i++) pthread_join(th[i], NULL);
    free(xt);
}

static void layernorm_cols(float *x, int dim, int seq, float eps)
{
    float *mu = xmalloc((size_t)seq * sizeof(float));
    float *va = xmalloc((size_t)seq * sizeof(float));
    for (int t = 0; t < seq; t++) { mu[t] = 0; va[t] = 0; }
    for (int d = 0; d < dim; d++) {
        const float *r = x + (size_t)d * seq;
        for (int t = 0; t < seq; t++) mu[t] += r[t];
    }
    float inv = 1.0f / (float)dim;
    for (int t = 0; t < seq; t++) mu[t] *= inv;
    for (int d = 0; d < dim; d++) {
        const float *r = x + (size_t)d * seq;
        for (int t = 0; t < seq; t++) { float v = r[t] - mu[t]; va[t] += v * v; }
    }
    for (int t = 0; t < seq; t++) va[t] = 1.0f / sqrtf(va[t] * inv + eps);
    for (int d = 0; d < dim; d++) {
        float *r = x + (size_t)d * seq;
        for (int t = 0; t < seq; t++) r[t] = (r[t] - mu[t]) * va[t];
    }
    free(mu); free(va);
}

static void rmsnorm_cols(float *x, const float *w, const float *b, int dim, int seq, float eps)
{
    float *iv = xmalloc((size_t)seq * sizeof(float));
    for (int t = 0; t < seq; t++) iv[t] = 0;
    for (int d = 0; d < dim; d++) {
        const float *r = x + (size_t)d * seq;
        for (int t = 0; t < seq; t++) iv[t] += r[t] * r[t];
    }
    float s = 1.0f / (float)dim;
    for (int t = 0; t < seq; t++) iv[t] = 1.0f / sqrtf(iv[t] * s + eps);
    for (int d = 0; d < dim; d++) {
        float g = w ? w[d] : 1.0f, bb = b ? b[d] : 0.0f;
        float *r = x + (size_t)d * seq;
        for (int t = 0; t < seq; t++) r[t] = r[t] * iv[t] * g + bb;
    }
    free(iv);
}

static void modulate(float *x, const float *scale, const float *shift, int dim, int seq)
{
    for (int d = 0; d < dim; d++) {
        float g = 1.0f + scale[d], s = shift[d];
        float *r = x + (size_t)d * seq;
        for (int t = 0; t < seq; t++) r[t] = r[t] * g + s;
    }
}

static void gelu_tanh(float *x, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    }
}

static void sinusoidal(float t, int dim, float *out)
{
    int half = dim / 2;
    for (int i = 0; i < half; i++) {
        float freq = expf(-logf(10000.0f) * (float)i / (float)half);
        float a = t * freq;
        out[i] = sinf(a);
        out[half + i] = cosf(a);
    }

    float tmp[512];
    for (int i = 0; i < half; i++) tmp[i] = out[half + i];
    for (int i = 0; i < half; i++) tmp[half + i] = out[i];
    for (int i = 0; i < dim; i++) out[i] = tmp[i];
}

static void mlp_256_to_dim(const dmodel *m, const char *p1, const char *p2,
                           const float *in, float *out, float *tmp)
{

    char nm[160];
    snprintf(nm, sizeof(nm), "%s.weight", p1);
    const dtensor *w1 = dit_find(m, nm);
    snprintf(nm, sizeof(nm), "%s.bias", p1);
    const dtensor *b1 = dit_find(m, nm);
    (void)w1; (void)b1;

    int d = m->dim;
    for (int o = 0; o < d; o++) {
        float acc = ((const float *)td(m, b1))[o];
        const dtensor *tt = dit_find(m, nm); (void)tt;
        for (int i = 0; i < 256; i++) acc += ((const float *)td(m, w1))[(size_t)o * 256 + i] * in[i];
        tmp[o] = acc / (1.0f + expf(-acc));
    }
    snprintf(nm, sizeof(nm), "%s.weight", p2);
    const dtensor *w2 = dit_find(m, nm);
    snprintf(nm, sizeof(nm), "%s.bias", p2);
    const dtensor *b2 = dit_find(m, nm);
    for (int o = 0; o < d; o++) {
        float acc = ((const float *)td(m, b2))[o];
        const float *row = (const float *)td(m, w2) + (size_t)o * d;
        for (int i = 0; i < d; i++) acc += row[i] * tmp[i];
        out[o] = acc;
    }
}

void dit_forward(const dmodel *m, const float *x, int H, int W,
                 const float *enc, const int *mask, int enc_seq,
                 float scm_t, float guidance, float *out)
{
    const int D = m->dim, seq = H * W;
    const int NH = m->heads, HD = m->head_dim;
    const int CAH = m->ca_heads, CAHD = m->ca_head_dim;
    const int FF = m->ffn, LC = m->latent_ch;

    float *h  = xmalloc((size_t)D * seq * sizeof(float));
    float *n1 = xmalloc((size_t)D * seq * sizeof(float));
    float *qkv = xmalloc((size_t)3 * D * seq * sizeof(float));
    float *att = xmalloc((size_t)D * seq * sizeof(float));
    size_t tmp_n = (size_t)(FF * 2 > D ? FF * 2 : D) * (seq > enc_seq ? seq : enc_seq);
    float *tmp = xmalloc(tmp_n * sizeof(float));
    float *enth = xmalloc((size_t)D * (enc_seq > seq ? enc_seq : seq) * sizeof(float));
    float *ek = xmalloc((size_t)D * enc_seq * sizeof(float));
    float *ev = xmalloc((size_t)D * enc_seq * sizeof(float));
    float *probs = xmalloc((size_t)(enc_seq > seq ? enc_seq : seq) * sizeof(float));
    float *sc = xmalloc((size_t)seq * sizeof(float));

    {
        const dtensor *w = dit_find(m, "patch_embed.proj.weight");
        const dtensor *b = dit_find(m, "patch_embed.proj.bias");
        matmul(m, "patch_embed.proj.weight", x, h, D, LC, seq);
        const float *bb = (const float *)td(m, b);
        (void)w;
        for (int d = 0; d < D; d++)
            for (int t = 0; t < seq; t++) h[(size_t)d * seq + t] += bb[d];
    }
    if (g_dump) g_dump("patch_embed", h, D, seq, g_dump_ctx);

    float *mod = xmalloc((size_t)6 * D * sizeof(float));
    float *embedded = xmalloc((size_t)D * sizeof(float));
    {
        float se[256], ge[256], te[D], gemb[D], cond[D], tmpd[D];
        sinusoidal(scm_t, 256, se);
        sinusoidal(guidance, 256, ge);
        mlp_256_to_dim(m, "time_embed.timestep_embedder.linear_1",
                       "time_embed.timestep_embedder.linear_2", se, te, tmpd);
        mlp_256_to_dim(m, "time_embed.guidance_embedder.linear_1",
                       "time_embed.guidance_embedder.linear_2", ge, gemb, tmpd);
        for (int i = 0; i < D; i++) cond[i] = te[i] + gemb[i];
        for (int i = 0; i < D; i++) embedded[i] = cond[i];

        const float *wl = (const float *)td(m, dit_find(m, "time_embed.linear.weight"));
        const float *bl = (const float *)td(m, dit_find(m, "time_embed.linear.bias"));
        float sil[D];
        for (int i = 0; i < D; i++) sil[i] = cond[i] / (1.0f + expf(-cond[i]));
        for (int o = 0; o < 6 * D; o++) {
            float acc = bl[o];
            const float *row = wl + (size_t)o * D;
            for (int i = 0; i < D; i++) acc += row[i] * sil[i];
            mod[o] = acc;
        }
    }
    if (g_dump) { g_dump("mod", mod, 6 * D, 1, g_dump_ctx); g_dump("embedded_timestep", embedded, D, 1, g_dump_ctx); }

    {
        matmul(m, "caption_projection.linear_1.weight", enc, enth, D, m->caption_dim, enc_seq);
        const float *b1 = (const float *)td(m, dit_find(m, "caption_projection.linear_1.bias"));
        for (int d = 0; d < D; d++) for (int t = 0; t < enc_seq; t++) enth[(size_t)d * enc_seq + t] += b1[d];
        gelu_tanh(enth, (size_t)D * enc_seq);
        matmul(m, "caption_projection.linear_2.weight", enth, tmp, D, D, enc_seq);
        const float *b2 = (const float *)td(m, dit_find(m, "caption_projection.linear_2.bias"));
        for (int d = 0; d < D; d++) for (int t = 0; t < enc_seq; t++) tmp[(size_t)d * enc_seq + t] += b2[d];
        {
            const dtensor *cb = dit_find_opt(m, "caption_norm.bias");
            rmsnorm_cols(tmp, (const float *)td(m, dit_find(m, "caption_norm.weight")),
                         cb ? (const float *)td(m, cb) : NULL, D, enc_seq, m->rms_eps);
        }
        memcpy(enth, tmp, (size_t)D * enc_seq * sizeof(float));
    }
    if (g_dump) g_dump("caption", enth, D, enc_seq, g_dump_ctx);

    char nm[160];
    for (int li = 0; li < m->n_layer; li++) {
        const float *sst = (const float *)td(m, dit_find(m,
            (snprintf(nm, sizeof(nm), "transformer_blocks.%d.scale_shift_table", li), nm)));

        const float *msh = mod, *msc = mod + D, *mga = mod + 2 * D;
        const float *msh2 = mod + 3 * D, *msc2 = mod + 4 * D, *mga2 = mod + 5 * D;
        float *ssh = xmalloc((size_t)D * sizeof(float)), *ssc = xmalloc((size_t)D * sizeof(float));
        float *sga = xmalloc((size_t)D * sizeof(float)), *ssh2 = xmalloc((size_t)D * sizeof(float));
        float *ssc2 = xmalloc((size_t)D * sizeof(float)), *sga2 = xmalloc((size_t)D * sizeof(float));
        for (int i = 0; i < D; i++) {
            ssh[i] = sst[i] + msh[i];        ssc[i] = sst[D + i] + msc[i];
            sga[i] = sst[2 * D + i] + mga[i];
            ssh2[i] = sst[3 * D + i] + msh2[i]; ssc2[i] = sst[4 * D + i] + msc2[i];
            sga2[i] = sst[5 * D + i] + mga2[i];
        }

        memcpy(n1, h, (size_t)D * seq * sizeof(float));
        layernorm_cols(n1, D, seq, m->eps);
        modulate(n1, ssc, ssh, D, seq);

        snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn1.to_q.weight", li);
        matmul(m, nm, n1, qkv, D, D, seq);
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn1.to_k.weight", li);
        matmul(m, nm, n1, qkv + (size_t)D * seq, D, D, seq);
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn1.to_v.weight", li);
        matmul(m, nm, n1, qkv + (size_t)2 * D * seq, D, D, seq);

        snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn1.norm_q.weight", li);
        rmsnorm_cols(qkv, (const float *)td(m, dit_find(m, nm)), NULL, D, seq, m->rms_eps);
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn1.norm_k.weight", li);
        rmsnorm_cols(qkv + (size_t)D * seq, (const float *)td(m, dit_find(m, nm)), NULL, D, seq, m->rms_eps);

        for (size_t i = 0; i < (size_t)2 * D * seq; i++) if (qkv[i] < 0.0f) qkv[i] = 0.0f;

        for (int gh = 0; gh < NH; gh++) {
            const int base = gh * HD;
            float *scores = xmalloc((size_t)(HD + 1) * HD * sizeof(float));
            float *o = xmalloc((size_t)(HD + 1) * seq * sizeof(float));
            for (int i = 0; i <= HD; i++) {
                const float *vp = (i < HD) ? qkv + (size_t)(2 * D + base + i) * seq : NULL;
                for (int j = 0; j < HD; j++) {
                    const float *kp = qkv + (size_t)(D + base + j) * seq;
                    float s = 0.0f;
                    if (i < HD) for (int n = 0; n < seq; n++) s += vp[n] * kp[n];
                    else        for (int n = 0; n < seq; n++) s += kp[n];
                    scores[(size_t)i * HD + j] = s;
                }
            }
            for (int i = 0; i <= HD; i++)
                for (int n = 0; n < seq; n++) {
                    float s = 0.0f;
                    const float *qrow = qkv + (size_t)(base) * seq;
                    for (int j = 0; j < HD; j++)
                        s += scores[(size_t)i * HD + j] * qrow[(size_t)j * seq + n];
                    o[(size_t)i * seq + n] = s;
                }
            for (int n = 0; n < seq; n++) {
                float den = o[(size_t)HD * seq + n] + 1e-15f;
                for (int i = 0; i < HD; i++)
                    att[(size_t)(base + i) * seq + n] = o[(size_t)i * seq + n] / den;
            }
            free(scores); free(o);
        }

        snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn1.to_out.0.weight", li);
        matmul(m, nm, att, tmp, D, D, seq);
        {
            snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn1.to_out.0.bias", li);
            const float *b = (const float *)td(m, dit_find(m, nm));
            for (int d = 0; d < D; d++) for (int t = 0; t < seq; t++) tmp[(size_t)d * seq + t] += b[d];
        }
        for (int d = 0; d < D; d++) {
            float g = sga[d];
            for (int t = 0; t < seq; t++) h[(size_t)d * seq + t] += g * tmp[(size_t)d * seq + t];
        }

        snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn2.to_q.weight", li);
        matmul(m, nm, h, att, D, D, seq);
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn2.to_k.weight", li);
        matmul(m, nm, enth, ek, D, D, enc_seq);
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn2.to_v.weight", li);
        matmul(m, nm, enth, ev, D, D, enc_seq);
        {
            const float *b;
            snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn2.to_q.bias", li);
            b = (const float *)td(m, dit_find(m, nm));
            for (int d = 0; d < D; d++) for (int t = 0; t < seq; t++) att[(size_t)d * seq + t] += b[d];
            snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn2.to_k.bias", li);
            b = (const float *)td(m, dit_find(m, nm));
            for (int d = 0; d < D; d++) for (int t = 0; t < enc_seq; t++) ek[(size_t)d * enc_seq + t] += b[d];
            snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn2.to_v.bias", li);
            b = (const float *)td(m, dit_find(m, nm));
            for (int d = 0; d < D; d++) for (int t = 0; t < enc_seq; t++) ev[(size_t)d * enc_seq + t] += b[d];
        }
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn2.norm_q.weight", li);
        rmsnorm_cols(att, (const float *)td(m, dit_find(m, nm)), NULL, D, seq, m->rms_eps);
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn2.norm_k.weight", li);
        rmsnorm_cols(ek, (const float *)td(m, dit_find(m, nm)), NULL, D, enc_seq, m->rms_eps);

        {
            const float scale = 1.0f / sqrtf((float)CAHD);
            for (int gh = 0; gh < CAH; gh++) {
                const int qb = gh * CAHD;
                for (int t1 = 0; t1 < seq; t1++) {
                    float mx = -INFINITY;
                    for (int t2 = 0; t2 < enc_seq; t2++) {
                        float s = 0.0f;
                        for (int d = 0; d < CAHD; d++)
                            s += att[(size_t)(qb + d) * seq + t1] * ek[(size_t)(qb + d) * enc_seq + t2];
                        s *= scale;
                        if (!mask[t2]) s = -INFINITY;
                        probs[t2] = s;
                        if (s > mx) mx = s;
                    }
                    float sum = 0.0f;
                    for (int t2 = 0; t2 < enc_seq; t2++) {
                        float e = (probs[t2] == -INFINITY) ? 0.0f : expf(probs[t2] - mx);
                        probs[t2] = e; sum += e;
                    }
                    float iv = sum > 0 ? 1.0f / sum : 0.0f;
                    for (int d = 0; d < CAHD; d++) {
                        float acc = 0.0f;
                        for (int t2 = 0; t2 < enc_seq; t2++)
                            acc += probs[t2] * ev[(size_t)(qb + d) * enc_seq + t2];
                        att[(size_t)(qb + d) * seq + t1] = acc * iv;
                    }
                }
            }
        }
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn2.to_out.0.weight", li);
        matmul(m, nm, att, tmp, D, D, seq);
        {
            snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn2.to_out.0.bias", li);
            const float *b = (const float *)td(m, dit_find(m, nm));
            for (int d = 0; d < D; d++)
                for (int t = 0; t < seq; t++) h[(size_t)d * seq + t] += tmp[(size_t)d * seq + t] + b[d];
        }

        memcpy(n1, h, (size_t)D * seq * sizeof(float));
        layernorm_cols(n1, D, seq, m->eps);
        modulate(n1, ssc2, ssh2, D, seq);

        snprintf(nm, sizeof(nm), "transformer_blocks.%d.ff.conv_inverted.weight", li);
        matmul(m, nm, n1, tmp, 2 * FF, D, seq);
        {
            snprintf(nm, sizeof(nm), "transformer_blocks.%d.ff.conv_inverted.bias", li);
            const float *b = (const float *)td(m, dit_find(m, nm));
            for (int d = 0; d < 2 * FF; d++)
                for (int t = 0; t < seq; t++) {
                    float v = tmp[(size_t)d * seq + t] + b[d];
                    tmp[(size_t)d * seq + t] = v / (1.0f + expf(-v));
                }
        }

        {
            const int wp = W + 2, hp = H + 2;
            float *pad = xmalloc((size_t)2 * FF * hp * wp * sizeof(float));
            memset(pad, 0, (size_t)2 * FF * hp * wp * sizeof(float));
            for (int c = 0; c < 2 * FF; c++)
                for (int y = 0; y < H; y++)
                    memcpy(pad + ((size_t)c * hp + (y + 1)) * wp + 1,
                           tmp + (size_t)c * seq + (size_t)y * W, (size_t)W * sizeof(float));
            snprintf(nm, sizeof(nm), "transformer_blocks.%d.ff.conv_depth.weight", li);
            const float *dw = (const float *)td(m, dit_find(m, nm));
            snprintf(nm, sizeof(nm), "transformer_blocks.%d.ff.conv_depth.bias", li);
            const float *db = (const float *)td(m, dit_find(m, nm));
            for (int c = 0; c < 2 * FF; c++) {
                const float *k9 = dw + (size_t)c * 9;
                const float *src = pad + (size_t)c * hp * wp;
                float *dst = tmp + (size_t)c * seq;
                for (int y = 0; y < H; y++)
                    for (int x = 0; x < W; x++) {
                        const float *p = src + (size_t)y * wp + x;
                        float acc = db[c]
                            + p[0] * k9[0] + p[1] * k9[1] + p[2] * k9[2]
                            + p[wp] * k9[3] + p[wp + 1] * k9[4] + p[wp + 2] * k9[5]
                            + p[2 * wp] * k9[6] + p[2 * wp + 1] * k9[7] + p[2 * wp + 2] * k9[8];
                        dst[(size_t)y * W + x] = acc;
                    }
            }
            free(pad);
        }

        for (int c = 0; c < FF; c++)
            for (int t = 0; t < seq; t++) {
                float g = tmp[(size_t)(FF + c) * seq + t];
                tmp[(size_t)c * seq + t] *= g / (1.0f + expf(-g));
            }
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.ff.conv_point.weight", li);
        matmul(m, nm, tmp, att, D, FF, seq);
        for (int d = 0; d < D; d++) {
            float g = sga2[d];
            for (int t = 0; t < seq; t++) h[(size_t)d * seq + t] += g * att[(size_t)d * seq + t];
        }

        free(ssh); free(ssc); free(sga); free(ssh2); free(ssc2); free(sga2);

        if (g_dump && li < 3) {
            char dn[32]; snprintf(dn, sizeof(dn), "block%d", li);
            g_dump(dn, h, D, seq, g_dump_ctx);
        }
    }

    layernorm_cols(h, D, seq, m->eps);
    {
        const float *sst = (const float *)td(m, dit_find(m, "scale_shift_table"));
        float *shf = xmalloc((size_t)D * sizeof(float));
        float *scl = xmalloc((size_t)D * sizeof(float));
        for (int i = 0; i < D; i++) {
            shf[i] = sst[i] + embedded[i];
            scl[i] = sst[D + i] + embedded[i];
        }
        modulate(h, scl, shf, D, seq);
        free(shf); free(scl);
    }
    if (g_dump) g_dump("norm_out", h, D, seq, g_dump_ctx);
    matmul(m, "proj_out.weight", h, out, LC, D, seq);
    {
        const float *b = (const float *)td(m, dit_find(m, "proj_out.bias"));
        for (int d = 0; d < LC; d++) for (int t = 0; t < seq; t++) out[(size_t)d * seq + t] += b[d];
    }

    free(h); free(n1); free(qkv); free(att); free(tmp); free(enth); free(ek); free(ev);
    free(probs); free(sc); free(mod); free(embedded);
}

void dit_sample(const dmodel *m, float *latents, int H, int W,
                const float *enc, const int *mask, int enc_seq, int steps)
{
    const int LC = m->latent_ch, seq = H * W;
    const float SIG = 0.5f, MAXT = 1.57080f, INTER = 1.3f;
    const float guidance = 4.5f * 0.1f;

    float ts[8];
    int nts;
    if (steps == 2) { ts[0] = MAXT; ts[1] = INTER; ts[2] = 0.0f; nts = 3; }
    else { nts = steps + 1; for (int i = 0; i < nts; i++) ts[i] = MAXT + (0.0f - MAXT) * (float)i / (float)steps; }

    float *lin = xmalloc((size_t)LC * seq * sizeof(float));
    float *mi  = xmalloc((size_t)LC * seq * sizeof(float));
    float *dout = xmalloc((size_t)LC * seq * sizeof(float));
    float *np  = xmalloc((size_t)LC * seq * sizeof(float));
    float *den = xmalloc((size_t)LC * seq * sizeof(float));

    for (int i = 0; i < nts - 1; i++) {
        float t = ts[i];
        float scm = sinf(t) / (cosf(t) + sinf(t));
        float nrm = sqrtf(scm * scm + (1 - scm) * (1 - scm));
        for (size_t j = 0; j < (size_t)LC * seq; j++) {
            lin[j] = latents[j] / SIG;
            mi[j] = lin[j] * nrm;
        }
        dit_forward(m, mi, H, W, enc, mask, enc_seq, scm, guidance, dout);

        float c0 = 1.0f - 2.0f * scm;
        float c1 = 1.0f - 2.0f * scm + 2.0f * scm * scm;
        for (size_t j = 0; j < (size_t)LC * seq; j++)
            np[j] = (c0 * mi[j] + c1 * dout[j]) / nrm * SIG;
        float s = ts[i], tn = ts[i + 1];
        for (size_t j = 0; j < (size_t)LC * seq; j++)
            den[j] = cosf(s) * latents[j] - sinf(s) * np[j];
        for (size_t j = 0; j < (size_t)LC * seq; j++) latents[j] = cosf(tn) * den[j];
    }

    free(lin); free(mi); free(dout); free(np); free(den);
}
