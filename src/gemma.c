#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE 1
#endif

#include "gemma.h"
#include "quant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>

#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define G_NEON 1
#endif

#define MAX_THREADS 8
static int g_threads = 1;
static void (*g_dump)(const char *, const float *, int, int, void *) = NULL;
static void *g_dump_ctx = NULL;

void gemma_set_threads(int n) { g_threads = (n < 1 ? 1 : (n > MAX_THREADS ? MAX_THREADS : n)); }
void gemma_set_dump(void (*fn)(const char *, const float *, int, int, void *), void *ctx)
{ g_dump = fn; g_dump_ctx = ctx; }

int gemma_load(gmodel *m, const char *path)
{
    memset(m, 0, sizeof(*m));
    m->fd = -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "cannot open %s\n", path); return 0; }
    struct stat st;
    if (fstat(fd, &st) != 0) { fprintf(stderr, "fstat failed: %s\n", path); close(fd); return 0; }
    size_t size = (size_t)st.st_size;
    uint8_t *map = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { fprintf(stderr, "mmap failed: %s\n", path); close(fd); return 0; }

    gtensor *ts = NULL;
    int cap = 0, n = 0;
    char *p = (char *)map, *end = (char *)map + size;
    if (size < 8 || memcmp(p, "GEMMA1\n", 7) != 0) { fprintf(stderr, "not a GEMMA1 file: %s\n", path); goto fail; }
    p += 7;

    while (p < end) {
        char *nl = memchr(p, '\n', (size_t)(end - p));
        if (!nl) { fprintf(stderr, "no DATA in header\n"); goto fail; }
        size_t len = (size_t)(nl - p);
        if (len >= 4 && memcmp(p, "DATA", 4) == 0) { p = nl + 1; break; }

        if (len > 7 && memcmp(p, "tensor ", 7) == 0) {
            char name[96];
            int rows, cols;
            char dt[16] = {0};
            if (sscanf(p, "tensor %95s %d %d %15s", name, &rows, &cols, dt) != 4) {
                fprintf(stderr, "failed to parse tensor line\n"); goto fail;
            }
            if (n == cap) {
                cap = cap ? cap * 2 : 320;
                gtensor *g = realloc(ts, (size_t)cap * sizeof(gtensor));
                if (!g) { fprintf(stderr, "OOM header\n"); goto fail; }
                ts = g;
            }
            gtensor *t = &ts[n++];
            snprintf(t->name, sizeof(t->name), "%s", name);
            t->rows = rows; t->cols = cols;
            t->dtype = !strcmp(dt, "f32") ? GT_F32 : !strcmp(dt, "q8_0") ? GT_Q8_0 : GT_Q4_0;
            if (t->dtype != GT_F32 && !quant_geometry_ok(rows, cols)) {
                fprintf(stderr, "tensor %s: %dx%d is not 32-block aligned, refused\n",
                        name, rows, cols);
                goto fail;
            }
            size_t elems = (size_t)rows * cols;
            t->nbytes = t->dtype == GT_F32 ? elems * 4
                      : t->dtype == GT_Q8_0 ? (elems / 32) * 34
                                            : (elems / 32) * 18;
            t->off = 0;
        } else {
            char key[64]; double val;
            if (sscanf(p, "%63s %lf", key, &val) == 2) {
                if      (!strcmp(key, "n_layer"))    m->n_layer = (int)val;
                else if (!strcmp(key, "hidden"))     m->hidden = (int)val;
                else if (!strcmp(key, "n_head"))     m->n_head = (int)val;
                else if (!strcmp(key, "n_kv_head"))  m->n_kv_head = (int)val;
                else if (!strcmp(key, "head_dim"))   m->head_dim = (int)val;
                else if (!strcmp(key, "ffn"))        m->ffn = (int)val;
                else if (!strcmp(key, "vocab"))      m->vocab = (int)val;
                else if (!strcmp(key, "rms_eps"))    m->rms_eps = (float)val;
                else if (!strcmp(key, "rope_theta")) m->rope_theta = (float)val;
                else if (!strcmp(key, "softcap"))    m->softcap = (float)val;
                else if (!strcmp(key, "attn_scale")) m->attn_scale = (float)val;
            }
        }
        p = nl + 1;
    }

    size_t data_start = (size_t)(p - (char *)map);
    size_t off = data_start, data_end = off;
    for (int i = 0; i < n; i++) {
        ts[i].off = off;
        data_end = off + ts[i].nbytes;
        /* every tensor starts on a 4-byte boundary so f32 data can be cast */
        off = (data_end + 3) & ~(size_t)3;
    }
    if (data_end > size) { fprintf(stderr, "data region too short: need %zu, file %zu\n", data_end, size); goto fail; }

    m->map = map; m->map_size = size; m->fd = fd;
    m->tensors = ts; m->n_tensor = n;
    return 1;

fail:
    free(ts);
    munmap(map, size);
    close(fd);
    return 0;
}

void gemma_free(gmodel *m)
{
    if (m->map) munmap(m->map, m->map_size);
    if (m->fd >= 0) close(m->fd);
    free(m->tensors);
    memset(m, 0, sizeof(*m));
    m->fd = -1;
}

const gtensor *gemma_find(const gmodel *m, const char *name)
{
    for (int i = 0; i < m->n_tensor; i++)
        if (!strcmp(m->tensors[i].name, name)) return &m->tensors[i];
    return NULL;
}

/* Same lookup, but a missing tensor is fatal. Used by the engine itself. */
static const gtensor *gemma_req(const gmodel *m, const char *name)
{
    const gtensor *t = gemma_find(m, name);
    if (!t) { fprintf(stderr, "tensor not found: %s\n", name); exit(1); }
    return t;
}

static inline const uint8_t *tdata(const gmodel *m, const gtensor *t)
{ return m->map + t->off; }

#define OB 4

typedef struct {
    const gmodel  *m;
    const gtensor *w;
    const float   *x;
    const float   *xt;
    float         *out;
    int            seq, in_dim, out_dim;
    int            o0, o1;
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

static void load_row(const gmodel *m, const gtensor *wt, int r, int K, float *dst)
{
    if (wt->dtype == GT_F32) {
        memcpy(dst, (const float *)tdata(m, wt) + (size_t)r * K, (size_t)K * sizeof(float));
        return;
    }
    dequant_row(tdata(m, wt), r, K, wt->dtype == GT_Q8_0, dst);
}

static void matmul_range(mm_ctx *c)
{
    const int seq = c->seq, K = c->in_dim;
    const float *xt = c->xt;
    float *out = c->out;
    float *ws = malloc((size_t)4 * K * sizeof(float));
    if (!ws) { fprintf(stderr, "OOM\n"); exit(1); }

    int o = c->o0;
    for (; o + OB <= c->o1; o += OB) {
        for (int r = 0; r < OB; r++) load_row(c->m, c->w, o + r, K, ws + (size_t)r * K);
        mm4x4(ws, xt, out, K, seq, o);
    }
    for (; o < c->o1; o++) {
        load_row(c->m, c->w, o, K, ws);
        for (int t = 0; t < seq; t++) {
            const float *xr = xt + (size_t)t * K;
            float acc = 0.f;
            for (int k = 0; k < K; k++) acc += ws[k] * xr[k];
            out[(size_t)o * seq + t] = acc;
        }
    }
    free(ws);
}

typedef struct { mm_ctx *c; int b, e; } mm_task;

static void *mm_tramp(void *arg)
{
    mm_task *t = arg;
    mm_ctx copy = *t->c;
    copy.o0 = t->b; copy.o1 = t->e;
    matmul_range(&copy);
    return NULL;
}

static void matmul(const gmodel *m, const gtensor *w, const float *x, float *out,
                   int out_dim, int in_dim, int seq)
{

    float *xt = malloc((size_t)seq * in_dim * sizeof(float));
    if (!xt) { fprintf(stderr, "OOM xt\n"); exit(1); }
    transpose_xt(x, xt, in_dim, seq);

    mm_ctx c = { m, w, x, xt, out, seq, in_dim, out_dim, 0, out_dim };
    int nt = g_threads;
    int chunks = (out_dim + OB - 1) / OB;
    if (nt > chunks) nt = chunks;
    if (nt <= 1) { matmul_range(&c); free(xt); return; }

    pthread_t th[MAX_THREADS];
    mm_task tk[MAX_THREADS];
    int per = ((chunks + nt - 1) / nt) * OB;
    int started = 0;
    for (int i = 0; i < nt; i++) {
        int b = i * per, e = b + per;
        if (b >= out_dim) break;
        if (e > out_dim) e = out_dim;
        tk[i] = (mm_task){ &c, b, e };
        if (i == 0) continue;
        pthread_create(&th[i], NULL, mm_tramp, &tk[i]);
        started = i;
    }
    { mm_ctx main_c = c; main_c.o0 = tk[0].b; main_c.o1 = tk[0].e; matmul_range(&main_c); }
    for (int i = 1; i <= started; i++) pthread_join(th[i], NULL);
    free(xt);
}

static void rms_norm_cols(float *x, const float *gain, int dim, int seq, float eps)
{
    float *inv = calloc((size_t)seq, sizeof(float));
    for (int d = 0; d < dim; d++) {
        const float *r = x + (size_t)d * seq;
#ifdef G_NEON
        int t = 0;
        for (; t + 4 <= seq; t += 4)
            vst1q_f32(inv + t, vmlaq_f32(vld1q_f32(inv + t), vld1q_f32(r + t), vld1q_f32(r + t)));
        for (; t < seq; t++) inv[t] += r[t] * r[t];
#else
        for (int t = 0; t < seq; t++) inv[t] += r[t] * r[t];
#endif
    }
    float s = 1.0f / (float)dim;
    for (int t = 0; t < seq; t++) inv[t] = 1.0f / sqrtf(inv[t] * s + eps);
    for (int d = 0; d < dim; d++) {

        float g = 1.0f + gain[d];
        float *r = x + (size_t)d * seq;
#ifdef G_NEON
        int t = 0;
        float32x4_t vg = vdupq_n_f32(g);
        for (; t + 4 <= seq; t += 4)
            vst1q_f32(r + t, vmulq_f32(vmulq_f32(vld1q_f32(r + t), vld1q_f32(inv + t)), vg));
        for (; t < seq; t++) r[t] = r[t] * inv[t] * g;
#else
        for (int t = 0; t < seq; t++) r[t] = r[t] * inv[t] * g;
#endif
    }
    free(inv);
}

static void add_inplace(float *dst, const float *src, size_t n)
{
    size_t i = 0;
#ifdef G_NEON
    for (; i + 4 <= n; i += 4)
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
#endif
    for (; i < n; i++) dst[i] += src[i];
}

void gemma_encode(const gmodel *m, const int *ids, const int *mask, int seq, float *out)
{
    const int H = m->hidden, NH = m->n_head, NKV = m->n_kv_head, HD = m->head_dim;
    const int F = m->ffn, L = m->n_layer;
    const int qdim = NH * HD, kdim = NKV * HD;

    float *buf = malloc((size_t)H * seq * sizeof(float));
    float *nrm = malloc((size_t)H * seq * sizeof(float));
    float *qkv = malloc((size_t)(qdim + 2 * kdim) * seq * sizeof(float));
    float *att = malloc((size_t)qdim * seq * sizeof(float));
    float *tmp = malloc((size_t)(F > H ? F : H) * seq * sizeof(float));
    float *gate = malloc((size_t)F * seq * sizeof(float));
    float *probs = malloc((size_t)seq * sizeof(float));
    float *vt = malloc((size_t)kdim * seq * sizeof(float));
    if (!buf || !nrm || !qkv || !att || !tmp || !gate || !probs || !vt) {
        fprintf(stderr, "failed to allocate activations\n"); exit(1);
    }

    const gtensor *emb = gemma_req(m, "embed_tokens.weight");
    const uint8_t *embw = tdata(m, emb);
    const float embed_scale = sqrtf((float)H);
    float *embrow = malloc((size_t)H * sizeof(float));
    if (!embrow) { fprintf(stderr, "failed to allocate embed row\n"); exit(1); }
    for (int t = 0; t < seq; t++) {
        const int row = ids[t];
        if (emb->dtype == GT_F32) {
            const float *r = (const float *)embw + (size_t)row * H;
            for (int d = 0; d < H; d++) buf[(size_t)d * seq + t] = r[d] * embed_scale;
        } else {
            dequant_row(embw, row, H, emb->dtype == GT_Q8_0, embrow);
            for (int d = 0; d < H; d++) buf[(size_t)d * seq + t] = embrow[d] * embed_scale;
        }
    }
    free(embrow);

    if (g_dump) g_dump("embed", buf, H, seq, g_dump_ctx);

    const int half = HD / 2;
    float *cos_tab = malloc((size_t)seq * half * sizeof(float));
    float *sin_tab = malloc((size_t)seq * half * sizeof(float));
    for (int t = 0; t < seq; t++)
        for (int i = 0; i < half; i++) {
            float freq = powf(m->rope_theta, -2.0f * (float)i / (float)HD);
            float ang = (float)t * freq;
            cos_tab[(size_t)t * half + i] = cosf(ang);
            sin_tab[(size_t)t * half + i] = sinf(ang);
        }

    char name[128];

    for (int li = 0; li < L; li++) {

        memcpy(nrm, buf, (size_t)H * seq * sizeof(float));
        snprintf(name, sizeof(name), "layers.%d.input_layernorm.weight", li);
        rms_norm_cols(nrm, (const float *)tdata(m, gemma_req(m, name)), H, seq, m->rms_eps);
        if (g_dump) {
            char nm[32]; snprintf(nm, sizeof(nm), "in_%d", li);
            g_dump(nm, buf, H, seq, g_dump_ctx);
        }

        snprintf(name, sizeof(name), "layers.%d.self_attn.q_proj.weight", li);
        matmul(m, gemma_req(m, name), nrm, qkv, qdim, H, seq);
        snprintf(name, sizeof(name), "layers.%d.self_attn.k_proj.weight", li);
        matmul(m, gemma_req(m, name), nrm, qkv + (size_t)qdim * seq, kdim, H, seq);
        snprintf(name, sizeof(name), "layers.%d.self_attn.v_proj.weight", li);
        matmul(m, gemma_req(m, name), nrm, qkv + (size_t)(qdim + kdim) * seq, kdim, H, seq);

        for (int h = 0; h < NH; h++) {
            float *qh = qkv + (size_t)h * HD * seq;
            for (int t = 0; t < seq; t++)
                for (int i = 0; i < half; i++) {
                    float c = cos_tab[(size_t)t * half + i], s = sin_tab[(size_t)t * half + i];
                    float a = qh[(size_t)i * seq + t], b = qh[(size_t)(i + half) * seq + t];
                    qh[(size_t)i * seq + t] = a * c - b * s;
                    qh[(size_t)(i + half) * seq + t] = a * s + b * c;
                }
        }
        for (int h = 0; h < NKV; h++) {
            float *kh = qkv + (size_t)(qdim + h * HD) * seq;
            for (int t = 0; t < seq; t++)
                for (int i = 0; i < half; i++) {
                    float c = cos_tab[(size_t)t * half + i], s = sin_tab[(size_t)t * half + i];
                    float a = kh[(size_t)i * seq + t], b = kh[(size_t)(i + half) * seq + t];
                    kh[(size_t)i * seq + t] = a * c - b * s;
                    kh[(size_t)(i + half) * seq + t] = a * s + b * c;
                }
        }

        if (g_dump && li == 0) g_dump("d0_qkv", qkv, qdim + 2 * kdim, seq, g_dump_ctx);

        for (int t = 0; t < seq; t++)
            for (int d = 0; d < kdim; d++)
                vt[(size_t)t * kdim + d] = qkv[(size_t)(qdim + kdim + d) * seq + t];

        const int group = NH / NKV;
        for (int h = 0; h < NH; h++) {
            const int kh = h / group;
            float *qh = qkv + (size_t)h * HD * seq;
            const float *kk = qkv + (size_t)(qdim + kh * HD) * seq;
            float *oh = att + (size_t)h * HD * seq;

            for (int t1 = 0; t1 < seq; t1++) {
                int n = t1 + 1;

                for (int t2 = 0; t2 < n; t2++) probs[t2] = 0.0f;
                for (int d = 0; d < HD; d++) {
                    float qv = qh[(size_t)d * seq + t1];
                    if (qv == 0.0f) continue;
                    const float *kr = kk + (size_t)d * seq;
#ifdef G_NEON
                    int t2 = 0; float32x4_t qvv = vdupq_n_f32(qv);
                    for (; t2 + 4 <= n; t2 += 4)
                        vst1q_f32(probs + t2, vmlaq_f32(vld1q_f32(probs + t2), qvv, vld1q_f32(kr + t2)));
                    for (; t2 < n; t2++) probs[t2] += qv * kr[t2];
#else
                    for (int t2 = 0; t2 < n; t2++) probs[t2] += qv * kr[t2];
#endif
                }
                for (int t2 = 0; t2 < n; t2++) probs[t2] *= m->attn_scale;

                float mx = -INFINITY;
                for (int t2 = 0; t2 < n; t2++) {
                    float v = tanhf(probs[t2] / m->softcap) * m->softcap;
                    if (!mask[t2]) v = -INFINITY;
                    probs[t2] = v;
                    if (v > mx) mx = v;
                }
                float sum = 0.0f;
                for (int t2 = 0; t2 < n; t2++) {
                    float e = (probs[t2] == -INFINITY) ? 0.0f : expf(probs[t2] - mx);
                    probs[t2] = e; sum += e;
                }
                float invsum = sum > 0 ? 1.0f / sum : 0.0f;
                for (int t2 = 0; t2 < n; t2++) probs[t2] *= invsum;

                const float *vb = vt + (size_t)kh * HD;
                for (int d = 0; d < HD; d++) {
                    float acc = 0.0f;
                    for (int t2 = 0; t2 < n; t2++)
                        acc += probs[t2] * vb[(size_t)t2 * kdim + d];
                    oh[(size_t)d * seq + t1] = acc;
                }
            }
        }

        if (g_dump && li == 0) g_dump("d0_attn_ctx", att, qdim, seq, g_dump_ctx);

        snprintf(name, sizeof(name), "layers.%d.self_attn.o_proj.weight", li);
        matmul(m, gemma_req(m, name), att, tmp, H, qdim, seq);
        if (g_dump && li == 0) g_dump("d0_o_proj", tmp, H, seq, g_dump_ctx);
        snprintf(name, sizeof(name), "layers.%d.post_attention_layernorm.weight", li);
        rms_norm_cols(tmp, (const float *)tdata(m, gemma_req(m, name)), H, seq, m->rms_eps);
        if (g_dump && li == 0) g_dump("d0_post_attn_norm", tmp, H, seq, g_dump_ctx);
        add_inplace(buf, tmp, (size_t)H * seq);
        if (g_dump && li == 0) g_dump("d0_h_after_attn", buf, H, seq, g_dump_ctx);

        memcpy(nrm, buf, (size_t)H * seq * sizeof(float));
        snprintf(name, sizeof(name), "layers.%d.pre_feedforward_layernorm.weight", li);
        rms_norm_cols(nrm, (const float *)tdata(m, gemma_req(m, name)), H, seq, m->rms_eps);

        snprintf(name, sizeof(name), "layers.%d.mlp.gate_proj.weight", li);
        matmul(m, gemma_req(m, name), nrm, gate, F, H, seq);
        snprintf(name, sizeof(name), "layers.%d.mlp.up_proj.weight", li);
        matmul(m, gemma_req(m, name), nrm, tmp, F, H, seq);
        if (g_dump && li == 0) {
            float *dbg = malloc((size_t)F * seq * sizeof(float));
            memcpy(dbg, gate, (size_t)F * seq * sizeof(float));
            memcpy(gate, tmp, (size_t)F * seq * sizeof(float));
            g_dump("d0_up", gate, F, seq, g_dump_ctx);
            memcpy(gate, dbg, (size_t)F * seq * sizeof(float));
            free(dbg);
        }

        for (int d = 0; d < F; d++) {
            float *g = gate + (size_t)d * seq;
            const float *u = tmp + (size_t)d * seq;
            for (int t = 0; t < seq; t++) {
                float x = g[t];
                g[t] = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))) * u[t];
            }
        }

        if (g_dump && li == 0) g_dump("d0_act", gate, F, seq, g_dump_ctx);
        snprintf(name, sizeof(name), "layers.%d.mlp.down_proj.weight", li);
        matmul(m, gemma_req(m, name), gate, tmp, H, F, seq);
        if (g_dump && li == 0) g_dump("d0_mlp_out", tmp, H, seq, g_dump_ctx);
        snprintf(name, sizeof(name), "layers.%d.post_feedforward_layernorm.weight", li);
        rms_norm_cols(tmp, (const float *)tdata(m, gemma_req(m, name)), H, seq, m->rms_eps);
        add_inplace(buf, tmp, (size_t)H * seq);

        if (g_dump) {
            char nm[32]; snprintf(nm, sizeof(nm), "out_%d", li);
            g_dump(nm, buf, H, seq, g_dump_ctx);
        }
    }

    memcpy(out, buf, (size_t)H * seq * sizeof(float));
    rms_norm_cols(out, (const float *)tdata(m, gemma_req(m, "norm.weight")), H, seq, m->rms_eps);
    if (g_dump) g_dump("final_norm", out, H, seq, g_dump_ctx);

    free(buf); free(nrm); free(qkv); free(att); free(tmp); free(gate);
    free(probs); free(vt); free(cos_tab); free(sin_tab);
}
