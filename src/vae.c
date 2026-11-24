#include "vae.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define VAE_NEON 1
#endif

#include <pthread.h>

#define MAX_THREADS 8

static int    g_num_threads = 1;
static int    g_timing      = 0;
static double g_stage_ms[64];
static const char *g_stage_name[64];
static int    g_stage_count = 0;

void vae_set_threads(int n)
{
    if (n < 1) n = 1;
    if (n > MAX_THREADS) n = MAX_THREADS;
    g_num_threads = n;
}

void vae_set_timing(int on) { g_timing = on; }

double vae_stage_ms(int i) { return (i >= 0 && i < g_stage_count) ? g_stage_ms[i] : 0.0; }
const char *vae_stage_label(int i) { return (i >= 0 && i < g_stage_count) ? g_stage_name[i] : ""; }

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static void stage_begin(int *slot, const char *name, double *t0)
{
    if (!g_timing) return;
    if (*slot < 0) {
        *slot = g_stage_count++;
        g_stage_name[*slot] = name;
        g_stage_ms[*slot] = 0.0;
    }
    *t0 = now_ms();
}

static void stage_end(int slot, double t0)
{
    if (g_timing && slot >= 0) g_stage_ms[slot] += now_ms() - t0;
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n);
    if (!p) { fprintf(stderr, "OOM: %zu bytes\n", n); exit(1); }
    return p;
}

typedef void (*range_fn)(void *ctx, int begin, int end);

typedef struct {
    range_fn fn;
    void    *ctx;
    int      begin, end;
} range_task;

static void *range_trampoline(void *arg)
{
    range_task *t = arg;
    t->fn(t->ctx, t->begin, t->end);
    return NULL;
}

static void parallel_for(int total, range_fn fn, void *ctx)
{
    int nt = g_num_threads;
    if (nt > total) nt = total;
    if (nt <= 1) { fn(ctx, 0, total); return; }

    pthread_t  th[MAX_THREADS];
    range_task tasks[MAX_THREADS];
    int chunk = (total + nt - 1) / nt;

    for (int i = 1; i < nt; i++) {
        int b = i * chunk;
        int e = b + chunk > total ? total : b + chunk;
        if (b >= total) { tasks[i].fn = NULL; continue; }
        tasks[i] = (range_task){ fn, ctx, b, e };
        pthread_create(&th[i], NULL, range_trampoline, &tasks[i]);
    }
    int e0 = chunk > total ? total : chunk;
    fn(ctx, 0, e0);
    for (int i = 1; i < nt; i++)
        if (tasks[i].fn) pthread_join(th[i], NULL);
}

int vae_load(vae_model *m, const char *path)
{
    memset(m, 0, sizeof(*m));

    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open model file: %s\n", path); return 0; }

    char line[512];
    vae_tensor *tensors = NULL;
    int cap = 0, count = 0;
    size_t total = 0;

    if (!fgets(line, sizeof(line), f) || strncmp(line, "VAE1", 4) != 0) {
        fprintf(stderr, "not a VAE1 file: %s\n", path);
        goto fail;
    }

    for (;;) {
        if (!fgets(line, sizeof(line), f)) { fprintf(stderr, "no DATA line\n"); goto fail; }
        if (strncmp(line, "DATA", 4) == 0) break;

        if (strncmp(line, "tensor", 6) == 0) {
            char name[96] = {0};
            int d[4] = {0};
            int n = sscanf(line, "tensor %95s %d %d %d %d", name, &d[0], &d[1], &d[2], &d[3]);
            if (n < 5 || d[0] <= 0 || d[1] <= 0 || d[2] <= 0 || d[3] <= 0) {
                fprintf(stderr, "unparseable tensor line: %s", line);
                goto fail;
            }
            if (count == cap) {
                cap = cap ? cap * 2 : 64;
                vae_tensor *g = realloc(tensors, (size_t)cap * sizeof(vae_tensor));
                if (!g) goto fail;
                tensors = g;
            }
            vae_tensor *t = &tensors[count++];
            snprintf(t->name, sizeof(t->name), "%s", name);
            for (int k = 0; k < 4; k++) t->d[k] = d[k];
            t->offset = total;
            total += (size_t)d[0] * d[1] * d[2] * d[3];
            continue;
        }
    }

    long data_off = ftell(f);
    struct stat sb;
    if (fstat(fileno(f), &sb) != 0 || sb.st_size < data_off + (long)(total * sizeof(float))) {
        fprintf(stderr, "data region size mismatch: %s\n", path);
        goto fail;
    }
    void *map = mmap(NULL, (size_t)sb.st_size, PROT_READ, MAP_PRIVATE, fileno(f), 0);
    if (map == MAP_FAILED) { fprintf(stderr, "mmap failed: %s\n", path); goto fail; }
    fclose(f);

    m->tensors = tensors;
    m->tensor_count = count;
    m->data = (float *)((char *)map + data_off);
    m->data_count = total;
    m->map = map;
    m->map_size = (size_t)sb.st_size;
    return 1;

fail:
    free(tensors);
    fclose(f);
    return 0;
}

void vae_free(vae_model *m)
{
    free(m->tensors);
    if (m->map) munmap(m->map, m->map_size);
    m->tensors = NULL;
    m->data = NULL;
    m->map = NULL;
}

float *vae_get(vae_model *m, const char *name)
{
    for (int i = 0; i < m->tensor_count; i++)
        if (strcmp(m->tensors[i].name, name) == 0)
            return m->data + m->tensors[i].offset;
    fprintf(stderr, "tensor not found: %s\n", name);
    exit(1);
}

static const float *wg(vae_model *m, const char *prefix, const char *suffix)
{
    char buf[160];
    snprintf(buf, sizeof(buf), "%s%s", prefix, suffix);
    return vae_get(m, buf);
}

static inline void axpy3(float *out, const float *p, float k0, float k1, float k2, int w)
{
#ifdef VAE_NEON
    int x = 0;
    for (; x + 4 <= w; x += 4) {
        float32x4_t a = vld1q_f32(out + x);
        a = vmlaq_n_f32(a, vld1q_f32(p + x), k0);
        a = vmlaq_n_f32(a, vld1q_f32(p + x + 1), k1);
        a = vmlaq_n_f32(a, vld1q_f32(p + x + 2), k2);
        vst1q_f32(out + x, a);
    }
    for (; x < w; x++) out[x] += k0 * p[x] + k1 * p[x + 1] + k2 * p[x + 2];
#else
    for (int x = 0; x < w; x++) out[x] += k0 * p[x] + k1 * p[x + 1] + k2 * p[x + 2];
#endif
}

static inline void axpy3_x4(float *a0, float *a1, float *a2, float *a3, const float *p,
                            float k00, float k01, float k02,
                            float k10, float k11, float k12,
                            float k20, float k21, float k22,
                            float k30, float k31, float k32, int w)
{
#ifdef VAE_NEON
    int x = 0;
    for (; x + 4 <= w; x += 4) {
        float32x4_t p0 = vld1q_f32(p + x);
        float32x4_t p1 = vld1q_f32(p + x + 1);
        float32x4_t p2 = vld1q_f32(p + x + 2);
        float32x4_t v0 = vld1q_f32(a0 + x), v1 = vld1q_f32(a1 + x);
        float32x4_t v2 = vld1q_f32(a2 + x), v3 = vld1q_f32(a3 + x);
        v0 = vmlaq_n_f32(v0, p0, k00);
        v0 = vmlaq_n_f32(v0, p1, k01);
        v0 = vmlaq_n_f32(v0, p2, k02);
        v1 = vmlaq_n_f32(v1, p0, k10);
        v1 = vmlaq_n_f32(v1, p1, k11);
        v1 = vmlaq_n_f32(v1, p2, k12);
        v2 = vmlaq_n_f32(v2, p0, k20);
        v2 = vmlaq_n_f32(v2, p1, k21);
        v2 = vmlaq_n_f32(v2, p2, k22);
        v3 = vmlaq_n_f32(v3, p0, k30);
        v3 = vmlaq_n_f32(v3, p1, k31);
        v3 = vmlaq_n_f32(v3, p2, k32);
        vst1q_f32(a0 + x, v0); vst1q_f32(a1 + x, v1);
        vst1q_f32(a2 + x, v2); vst1q_f32(a3 + x, v3);
    }
    for (; x < w; x++) {
        float q0 = p[x], q1 = p[x + 1], q2 = p[x + 2];
        a0[x] += k00 * q0 + k01 * q1 + k02 * q2;
        a1[x] += k10 * q0 + k11 * q1 + k12 * q2;
        a2[x] += k20 * q0 + k21 * q1 + k22 * q2;
        a3[x] += k30 * q0 + k31 * q1 + k32 * q2;
    }
#else
    for (int x = 0; x < w; x++) {
        float q0 = p[x], q1 = p[x + 1], q2 = p[x + 2];
        a0[x] += k00 * q0 + k01 * q1 + k02 * q2;
        a1[x] += k10 * q0 + k11 * q1 + k12 * q2;
        a2[x] += k20 * q0 + k21 * q1 + k22 * q2;
        a3[x] += k30 * q0 + k31 * q1 + k32 * q2;
    }
#endif
}

typedef struct {
    const float *pad, *wt, *b;
    float       *out;
    int          in_c, out_c, h, w, hp, wp, in_pg, groups;
    int          oy0, oy1;
    int          ocb;
} c3_ctx;

static void conv3x3_rows(void *vctx, int dummy0, int dummy1)
{
    c3_ctx *c = vctx;
    const int w = c->w, wp = c->wp, hp = c->hp, out_c = c->out_c, in_pg = c->in_pg;
    const int groups = c->groups;
    const int ocb = c->ocb;

    float *acc = xmalloc((size_t)ocb * w * sizeof(float));

    for (int oy = c->oy0; oy < c->oy1; oy++) {
        for (int ob = 0; ob < out_c; ob += ocb) {
            int nb = out_c - ob < ocb ? out_c - ob : ocb;

            for (int i = 0; i < nb; i++) {
                float bv = c->b ? c->b[ob + i] : 0.0f;
                float *ap = acc + (size_t)i * w;
                for (int x = 0; x < w; x++) ap[x] = bv;
            }

            if (groups == 1) {

                int i = 0;
                for (; i + 4 <= nb; i += 4) {
                    float *a0 = acc + (size_t)i * w, *a1 = a0 + w;
                    float *a2 = a1 + w, *a3 = a2 + w;
                    const float *w0 = c->wt + (size_t)(ob + i) * in_pg * 9;
                    const float *w1 = w0 + (size_t)in_pg * 9;
                    const float *w2 = w1 + (size_t)in_pg * 9;
                    const float *w3 = w2 + (size_t)in_pg * 9;
                    for (int ic = 0; ic < in_pg; ic++) {
                        const float *base = c->pad + (size_t)ic * hp * wp;
                        const float *b0 = w0 + ic * 9, *b1 = w1 + ic * 9;
                        const float *b2 = w2 + ic * 9, *b3 = w3 + ic * 9;
                        for (int ky = 0; ky < 3; ky++) {
                            const float *p = base + (size_t)(oy + ky) * wp;
                            axpy3_x4(a0, a1, a2, a3, p,
                                     b0[ky*3], b0[ky*3+1], b0[ky*3+2],
                                     b1[ky*3], b1[ky*3+1], b1[ky*3+2],
                                     b2[ky*3], b2[ky*3+1], b2[ky*3+2],
                                     b3[ky*3], b3[ky*3+1], b3[ky*3+2], w);
                        }
                    }
                }
                for (; i < nb; i++) {
                    for (int ic = 0; ic < in_pg; ic++) {
                        const float *base = c->pad + (size_t)ic * hp * wp;
                        for (int ky = 0; ky < 3; ky++) {
                            const float *kk = c->wt + ((size_t)(ob + i) * in_pg + ic) * 9 + ky * 3;
                            const float *p = base + (size_t)(oy + ky) * wp;
                            axpy3(acc + (size_t)i * w, p, kk[0], kk[1], kk[2], w);
                        }
                    }
                }
            } else {
                for (int i = 0; i < nb; i++) {
                    int oc = ob + i;
                    int g = oc;
                    for (int ic = 0; ic < in_pg; ic++) {
                        const float *base = c->pad + ((size_t)g * in_pg + ic) * hp * wp;
                        for (int ky = 0; ky < 3; ky++) {
                            const float *kk = c->wt + ((size_t)oc * in_pg + ic) * 9 + ky * 3;
                            const float *p = base + (size_t)(oy + ky) * wp;
                            axpy3(acc + (size_t)i * w, p, kk[0], kk[1], kk[2], w);
                        }
                    }
                }
            }

            for (int i = 0; i < nb; i++)
                memcpy(c->out + (size_t)(ob + i) * c->h * w + (size_t)oy * w,
                       acc + (size_t)i * w, (size_t)w * sizeof(float));
        }
    }
    free(acc);
}

#define C3A(ch, v) acc[(ch) * 4 + (v)]
#define C3_LOAD(t)                                                    \
    float32x4_t s0 = vld1q_f32(q + (t));                              \
    float32x4_t s1 = vld1q_f32(q + 4 + (t));                          \
    float32x4_t s2 = vld1q_f32(q + 8 + (t));                          \
    float32x4_t s3 = vld1q_f32(q + 12 + (t))

#define C3_A(ch, ky, t)                                               \
    do {                                                              \
        float w_ = kp[ch][(ky) * 3 + (t)];                            \
        C3A(ch, 0) = vmlaq_n_f32(C3A(ch, 0), s0, w_);                 \
        C3A(ch, 1) = vmlaq_n_f32(C3A(ch, 1), s1, w_);                 \
        C3A(ch, 2) = vmlaq_n_f32(C3A(ch, 2), s2, w_);                 \
        C3A(ch, 3) = vmlaq_n_f32(C3A(ch, 3), s3, w_);                 \
    } while (0)
#define C3_T(ky, t) do { C3_A(0, ky, t); C3_A(1, ky, t); C3_A(2, ky, t); C3_A(3, ky, t); } while (0)
#define C3_KY(ky)                                                     \
    do {                                                              \
        const float *q = base + (size_t)(oy + (ky)) * wp + x0;         \
        { C3_LOAD(0); C3_T(ky, 0); }                                   \
        { C3_LOAD(1); C3_T(ky, 1); }                                   \
        { C3_LOAD(2); C3_T(ky, 2); }                                   \
    } while (0)

static void conv3x3_rows16(void *vctx, int dummy0, int dummy1)
{
    c3_ctx *c = vctx;
    const int w = c->w, wp = c->wp, out_c = c->out_c, in_pg = c->in_pg;

    for (int oy = c->oy0; oy < c->oy1; oy++) {
        const int nfull = w & ~15;
        for (int x0 = 0; x0 < nfull; x0 += 16) {
            for (int ob = 0; ob < out_c; ob += 4) {
                const int nb = out_c - ob < 4 ? out_c - ob : 4;
                float32x4_t acc[16];
                float bv[4];
                for (int ch = 0; ch < 4; ch++) {
                    bv[ch] = (ch < nb && c->b) ? c->b[ob + ch] : 0.0f;
                    float32x4_t bi = vdupq_n_f32(bv[ch]);
                    C3A(ch, 0) = bi; C3A(ch, 1) = bi;
                    C3A(ch, 2) = bi; C3A(ch, 3) = bi;
                }

                if (nb == 4) {
                    for (int ic = 0; ic < in_pg; ic++) {
                        const float *base = c->pad + (size_t)ic * c->hp * wp;
                        const float *kk = c->wt + ((size_t)ob * in_pg + ic) * 9;
                        const float *kp[4];
                        kp[0] = kk;
                        kp[1] = kk + (size_t)in_pg * 9;
                        kp[2] = kp[1] + (size_t)in_pg * 9;
                        kp[3] = kp[2] + (size_t)in_pg * 9;
                        C3_KY(0); C3_KY(1); C3_KY(2);
                    }
                } else {

                    for (int ch = 0; ch < nb; ch++) {
                        for (int ic = 0; ic < in_pg; ic++) {
                            const float *base = c->pad + (size_t)ic * c->hp * wp;
                            const float *kk = c->wt + ((size_t)(ob + ch) * in_pg + ic) * 9;
                            for (int ky = 0; ky < 3; ky++) {
                                const float *q = base + (size_t)(oy + ky) * wp + x0;
                                for (int t = 0; t < 3; t++) {
                                    float32x4_t s0 = vld1q_f32(q + t);
                                    float32x4_t s1 = vld1q_f32(q + 4 + t);
                                    float32x4_t s2 = vld1q_f32(q + 8 + t);
                                    float32x4_t s3 = vld1q_f32(q + 12 + t);
                                    float wv = kk[ky * 3 + t];
                                    C3A(ch, 0) = vmlaq_n_f32(C3A(ch, 0), s0, wv);
                                    C3A(ch, 1) = vmlaq_n_f32(C3A(ch, 1), s1, wv);
                                    C3A(ch, 2) = vmlaq_n_f32(C3A(ch, 2), s2, wv);
                                    C3A(ch, 3) = vmlaq_n_f32(C3A(ch, 3), s3, wv);
                                }
                            }
                        }
                    }
                }

                for (int ch = 0; ch < 4; ch++) {
                    if (ch >= nb) break;
                    float *o = c->out + (size_t)(ob + ch) * c->h * w + (size_t)oy * w + x0;
                    vst1q_f32(o,      C3A(ch, 0));
                    vst1q_f32(o + 4,  C3A(ch, 1));
                    vst1q_f32(o + 8,  C3A(ch, 2));
                    vst1q_f32(o + 12, C3A(ch, 3));
                }
            }
        }

        if (nfull < w) {
            const int ocb = c->ocb > 8 ? c->ocb : 8;
            for (int ob = 0; ob < out_c; ob += ocb) {
                const int nb = out_c - ob < ocb ? out_c - ob : ocb;
                for (int ch = 0; ch < nb; ch++) {
                    float *o = c->out + (size_t)(ob + ch) * c->h * w + (size_t)oy * w;
                    for (int x = nfull; x < w; x++) o[x] = c->b ? c->b[ob + ch] : 0.0f;
                    for (int ic = 0; ic < in_pg; ic++) {
                        const float *base = c->pad + (size_t)ic * c->hp * wp;
                        const float *kk = c->wt + ((size_t)(ob + ch) * in_pg + ic) * 9;
                        for (int ky = 0; ky < 3; ky++) {
                            const float *p = base + (size_t)(oy + ky) * wp;
                            for (int x = nfull; x < w; x++)
                                o[x] += kk[ky*3] * p[x] + kk[ky*3+1] * p[x+1] + kk[ky*3+2] * p[x+2];
                        }
                    }
                }
            }
        }
    }
}

static void gemm4x4_tm(const float *wt, const float *col, const float *bias,
                       float *out, size_t ld, int out_c, int K, int tb)
{
    for (int o = 0; o < out_c; o += 4) {
        const int nb = out_c - o < 4 ? out_c - o : 4;
        const float *wp_[4];
        float *op_[4];
        float bv[4];
        for (int ch = 0; ch < 4; ch++) {
            const int oo = ch < nb ? o + ch : o;
            wp_[ch] = wt + (size_t)oo * K;
            bv[ch] = bias ? bias[oo] : 0.0f;
            op_[ch] = out + (size_t)oo * ld;
        }
        const float *w0 = wp_[0], *w1 = wp_[1], *w2 = wp_[2], *w3 = wp_[3];
        float *o0 = op_[0], *o1 = op_[1], *o2 = op_[2], *o3 = op_[3];
        const float b0 = bv[0], b1 = bv[1], b2 = bv[2], b3 = bv[3];
        int t = 0;
        for (; t + 4 <= tb; t += 4) {
            const float *x0 = col + (size_t)t * K;
            const float *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K;
            float32x4_t a00 = vdupq_n_f32(0.f), a01 = a00, a02 = a00, a03 = a00;
            float32x4_t a10 = a00, a11 = a00, a12 = a00, a13 = a00;
            float32x4_t a20 = a00, a21 = a00, a22 = a00, a23 = a00;
            float32x4_t a30 = a00, a31 = a00, a32 = a00, a33 = a00;
            for (int k = 0; k + 4 <= K; k += 4) {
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
            o0[t]     = vaddvq_f32(a00) + b0; o0[t + 1] = vaddvq_f32(a01) + b0;
            o0[t + 2] = vaddvq_f32(a02) + b0; o0[t + 3] = vaddvq_f32(a03) + b0;
            if (nb > 1) {
                o1[t]     = vaddvq_f32(a10) + b1; o1[t + 1] = vaddvq_f32(a11) + b1;
                o1[t + 2] = vaddvq_f32(a12) + b1; o1[t + 3] = vaddvq_f32(a13) + b1;
            }
            if (nb > 2) {
                o2[t]     = vaddvq_f32(a20) + b2; o2[t + 1] = vaddvq_f32(a21) + b2;
                o2[t + 2] = vaddvq_f32(a22) + b2; o2[t + 3] = vaddvq_f32(a23) + b2;
            }
            if (nb > 3) {
                o3[t]     = vaddvq_f32(a30) + b3; o3[t + 1] = vaddvq_f32(a31) + b3;
                o3[t + 2] = vaddvq_f32(a32) + b3; o3[t + 3] = vaddvq_f32(a33) + b3;
            }
        }
        for (; t < tb; t++) {
            const float *x0 = col + (size_t)t * K;
            float s0 = b0, s1 = b1, s2 = b2, s3 = b3;
            for (int k = 0; k < K; k++) {
                const float xv = x0[k];
                s0 += w0[k] * xv; s1 += w1[k] * xv;
                s2 += w2[k] * xv; s3 += w3[k] * xv;
            }
            o0[t] = s0;
            if (nb > 1) o1[t] = s1;
            if (nb > 2) o2[t] = s2;
            if (nb > 3) o3[t] = s3;
        }
    }
}

static void conv3x3_gemm_rows(void *vctx, int dummy0, int dummy1)
{
    c3_ctx *c = vctx;
    const int w = c->w, wp = c->wp, hp = c->hp, out_c = c->out_c, in_pg = c->in_pg;
    const int h = c->h;
    const int K = in_pg * 9;

    int TB = (int)(262144 / ((size_t)K * sizeof(float))) & ~3;
    { const char *e = getenv("VAETB"); if (e && atoi(e) > 0) TB = atoi(e) & ~3; }
    if (TB < 16) TB = 16;
    if (TB > w) TB = w;

    float *col = xmalloc((size_t)TB * K * sizeof(float));

    for (int oy = c->oy0; oy < c->oy1; oy++) {
        for (int t0 = 0; t0 < w; t0 += TB) {
            const int tb = w - t0 < TB ? w - t0 : TB;

            for (int ic = 0; ic < in_pg; ic++) {
                const float *py = c->pad + (size_t)ic * hp * wp + (size_t)oy * wp + t0;
                const float *p0 = py, *p1 = py + wp, *p2 = p1 + wp;
                float *dst = col + ic * 9;
                for (int t = 0; t < tb; t++) {
                    float *q = dst + (size_t)t * K;
                    q[0] = p0[t]; q[1] = p0[t + 1]; q[2] = p0[t + 2];
                    q[3] = p1[t]; q[4] = p1[t + 1]; q[5] = p1[t + 2];
                    q[6] = p2[t]; q[7] = p2[t + 1]; q[8] = p2[t + 2];
                }
            }

            gemm4x4_tm(c->wt, col, c->b, c->out + (size_t)oy * w + t0,
                       (size_t)h * w, out_c, K, tb);
        }
    }
    free(col);
}

static void conv3x3_pad1(float *out, const float *in, const float *wt, const float *b,
                         int in_c, int out_c, int h, int w, int groups)
{
    int in_pg = in_c / groups;
    int hp = h + 2, wp = w + 4;

    float *pad = xmalloc(((size_t)in_c * hp * wp + 8) * sizeof(float));
    for (int c = 0; c < in_c; c++) {
        float *dst = pad + (size_t)c * hp * wp;
        memset(dst, 0, (size_t)hp * wp * sizeof(float));
        const float *src = in + (size_t)c * h * w;
        for (int y = 0; y < h; y++)
            memcpy(dst + (size_t)(y + 1) * wp + 1, src + (size_t)y * w, (size_t)w * sizeof(float));
    }
    memset(pad + (size_t)in_c * hp * wp, 0, 8 * sizeof(float));

    c3_ctx c = { pad, wt, b, out, in_c, out_c, h, w, hp, wp, in_pg, groups, 0, 0, 0 };

    int use16 = (groups == 1 && w >= 16 && getenv("VAEK16"));

    int use_gemm = (groups == 1 && in_pg <= 512 && out_c >= 4 && !getenv("VAEKOLD"));
    range_fn kern = use16 ? (range_fn)conv3x3_rows16
                          : (use_gemm ? (range_fn)conv3x3_gemm_rows : (range_fn)conv3x3_rows);

    int ocb = (int)(32768 / ((size_t)w * sizeof(float)));
    { const char *e = getenv("VAE_OCB"); if (e && atoi(e) > 0) ocb = atoi(e); }
    if (ocb < 8) ocb = 8;
    if (ocb > 256) ocb = 256;
    if (ocb > out_c) ocb = out_c;
    c.ocb = ocb;
    int nt = g_num_threads;
    if (nt > h) nt = h;
    if (nt < 1) nt = 1;
    int chunk = (h + nt - 1) / nt;

    pthread_t  th[MAX_THREADS];
    c3_ctx     jobs[MAX_THREADS];
    range_task tasks[MAX_THREADS];
    int        used = 0;
    for (int i = 0; i < nt; i++) {
        int y0 = i * chunk, y1 = y0 + chunk;
        if (y0 >= h) break;
        if (y1 > h) y1 = h;
        jobs[i] = c;
        jobs[i].oy0 = y0; jobs[i].oy1 = y1;
        used++;
    }

    for (int i = 1; i < used; i++) {
        tasks[i] = (range_task){ kern, &jobs[i], 0, 1 };
        pthread_create(&th[i], NULL, range_trampoline, &tasks[i]);
    }
    kern(&jobs[0], 0, 1);
    for (int i = 1; i < used; i++) pthread_join(th[i], NULL);

    free(pad);
}

typedef struct {
    const float *a;
    const float *b;
    const float *bias;
    float       *c;
    int          m, k, n;
} g1_ctx;

#define G1_NB 32
#define G1_MB 64

static void conv1x1_range(void *vctx, int n0, int n1)
{
    g1_ctx *g = vctx;
    const int K = g->k, M = g->m, N = g->n;
    float acc[G1_NB * G1_MB];

    for (int m0 = 0; m0 < M; m0 += G1_NB) {
        int mb = M - m0 < G1_NB ? M - m0 : G1_NB;
        for (int p0 = n0; p0 < n1; p0 += G1_MB) {
            int pb = n1 - p0 < G1_MB ? n1 - p0 : G1_MB;

            for (int i = 0; i < mb; i++) {
                float bv = g->bias ? g->bias[m0 + i] : 0.0f;
                float *ap = acc + i * G1_MB;
                for (int j = 0; j < pb; j++) ap[j] = bv;
            }

            for (int k = 0; k < K; k++) {
                const float *brow = g->b + (size_t)k * N + p0;
                const float *arow = g->a + (size_t)m0 * K + k;
                for (int i = 0; i < mb; i++) {
                    float wv = arow[(size_t)i * K];
                    float *ap = acc + i * G1_MB;
#ifdef VAE_NEON
                    int j = 0;
                    float32x4_t wvec = vdupq_n_f32(wv);
                    for (; j + 4 <= pb; j += 4)
                        vst1q_f32(ap + j, vmlaq_f32(vld1q_f32(ap + j), wvec, vld1q_f32(brow + j)));
                    for (; j < pb; j++) ap[j] += wv * brow[j];
#else
                    for (int j = 0; j < pb; j++) ap[j] += wv * brow[j];
#endif
                }
            }

            for (int i = 0; i < mb; i++)
                memcpy(g->c + (size_t)(m0 + i) * N + p0, acc + i * G1_MB, (size_t)pb * sizeof(float));
        }
    }
}

static void conv1x1_range_tm(void *vctx, int n0, int n1)
{
    g1_ctx *g = vctx;
    const int K = g->k, M = g->m, N = g->n;

    int TB = (int)(262144 / ((size_t)K * sizeof(float))) & ~3;
    if (TB < 16) TB = 16;
    float *xt = xmalloc((size_t)TB * K * sizeof(float));

    for (int p0 = n0; p0 < n1; p0 += TB) {
        const int pb = n1 - p0 < TB ? n1 - p0 : TB;
        for (int k0 = 0; k0 + 4 <= K; k0 += 4) {
            const float *r0 = g->b + (size_t)k0 * N + p0, *r1 = r0 + N;
            const float *r2 = r1 + N, *r3 = r2 + N;
            float *dst = xt + k0;
            for (int t = 0; t < pb; t++) {
                float *q = dst + (size_t)t * K;
                q[0] = r0[t]; q[1] = r1[t]; q[2] = r2[t]; q[3] = r3[t];
            }
        }
        gemm4x4_tm(g->a, xt, g->bias, g->c + p0, N, M, K, pb);
    }
    free(xt);
}

static void conv1x1(float *out, const float *in, const float *wt, const float *b,
                    int in_c, int out_c, int h, int w, int groups)
{
    int in_pg = in_c / groups, out_pg = out_c / groups, n = h * w;

    range_fn kern = (!getenv("VAEK1OLD") && n >= 16 && in_pg % 4 == 0)
                        ? (range_fn)conv1x1_range_tm : (range_fn)conv1x1_range;
    for (int grp = 0; grp < groups; grp++) {
        g1_ctx g = {
            wt + (size_t)grp * out_pg * in_pg,
            in + (size_t)grp * in_pg * n,
            b ? b + (size_t)grp * out_pg : NULL,
            out + (size_t)grp * out_pg * n,
            out_pg, in_pg, n
        };
        parallel_for(n, kern, &g);
    }
}

static void conv2d(float *out, const float *in, const float *wt, const float *b,
                   int in_c, int out_c, int h, int w, int kh, int kw,
                   int stride, int pad, int groups)
{
    int oh = (h + 2 * pad - kh) / stride + 1;
    int ow = (w + 2 * pad - kw) / stride + 1;
    int in_pg = in_c / groups;

    for (int oc = 0; oc < out_c; oc++) {
        int g = oc / (out_c / groups);
        float bias = b ? b[oc] : 0.0f;
        for (int oy = 0; oy < oh; oy++) {
            for (int ox = 0; ox < ow; ox++) {
                float acc = bias;
                int iy0 = oy * stride - pad, ix0 = ox * stride - pad;
                for (int ic = 0; ic < in_pg; ic++) {
                    int c = g * in_pg + ic;
                    const float *ip = in + (size_t)c * h * w;
                    const float *wp = wt + ((size_t)oc * in_pg + ic) * kh * kw;
                    for (int ky = 0; ky < kh; ky++) {
                        int iy = iy0 + ky;
                        if (iy < 0 || iy >= h) continue;
                        for (int kx = 0; kx < kw; kx++) {
                            int ix = ix0 + kx;
                            if (ix < 0 || ix >= w) continue;
                            acc += ip[iy * w + ix] * wp[ky * kw + kx];
                        }
                    }
                }
                out[(size_t)oc * oh * ow + oy * ow + ox] = acc;
            }
        }
    }
}

static void rms_norm_channels(float *x, const float *gain, const float *bias,
                              int c, int n, float eps)
{
    float *inv = xmalloc((size_t)n * sizeof(float));
    for (int p = 0; p < n; p++) inv[p] = 0.0f;

    for (int i = 0; i < c; i++) {
        const float *xp = x + (size_t)i * n;
#ifdef VAE_NEON
        int p = 0;
        for (; p + 4 <= n; p += 4)
            vst1q_f32(inv + p, vmlaq_f32(vld1q_f32(inv + p), vld1q_f32(xp + p), vld1q_f32(xp + p)));
        for (; p < n; p++) inv[p] += xp[p] * xp[p];
#else
        for (int p = 0; p < n; p++) inv[p] += xp[p] * xp[p];
#endif
    }

    float scale = 1.0f / (float)c;
#ifdef VAE_NEON
    int p = 0;
    float32x4_t vscale = vdupq_n_f32(scale), veps = vdupq_n_f32(eps);
    for (; p + 4 <= n; p += 4) {
        float32x4_t s = vmulq_f32(vld1q_f32(inv + p), vscale);
        s = vaddq_f32(s, veps);
        s = vdivq_f32(vdupq_n_f32(1.0f), vsqrtq_f32(s));
        vst1q_f32(inv + p, s);
    }
    for (; p < n; p++) inv[p] = 1.0f / sqrtf(inv[p] * scale + eps);
#else
    for (int p = 0; p < n; p++) inv[p] = 1.0f / sqrtf(inv[p] * scale + eps);
#endif

    for (int i = 0; i < c; i++) {
        float g = gain[i], b = bias ? bias[i] : 0.0f;
        float *xp = x + (size_t)i * n;
#ifdef VAE_NEON
        p = 0;
        float32x4_t vg = vdupq_n_f32(g), vb = vdupq_n_f32(b);
        for (; p + 4 <= n; p += 4)
            vst1q_f32(xp + p, vaddq_f32(vmulq_f32(vmulq_f32(vld1q_f32(xp + p), vld1q_f32(inv + p)), vg), vb));
        for (; p < n; p++) xp[p] = xp[p] * inv[p] * g + b;
#else
        for (p = 0; p < n; p++) xp[p] = xp[p] * inv[p] * g + b;
#endif
    }
    free(inv);
}

#ifdef VAE_NEON
static inline float32x4_t expf4(float32x4_t x)
{
    x = vminq_f32(x, vdupq_n_f32(88.3762626647949f));
    x = vmaxq_f32(x, vdupq_n_f32(-88.3762626647949f));

    float32x4_t fx = vmulq_f32(x, vdupq_n_f32(1.44269504088896341f));
    int32x4_t emm0 = vcvtq_s32_f32(fx);
    float32x4_t n = vcvtq_f32_s32(emm0);

    x = vmlsq_n_f32(x, n, 0.693359375f);
    x = vmlsq_n_f32(x, n, -2.12194440e-4f);

    float32x4_t y = vdupq_n_f32(1.9875691500E-4f);
    y = vmlaq_f32(vdupq_n_f32(1.3981999507E-3f), y, x);
    y = vmlaq_f32(vdupq_n_f32(8.3334519073E-3f), y, x);
    y = vmlaq_f32(vdupq_n_f32(4.1665795894E-2f), y, x);
    y = vmlaq_f32(vdupq_n_f32(1.6666665459E-1f), y, x);
    y = vmlaq_f32(vdupq_n_f32(5.0000001201E-1f), y, x);
    y = vmlaq_f32(x, y, vmulq_f32(x, x));
    y = vaddq_f32(y, vdupq_n_f32(1.0f));

    emm0 = vaddq_s32(emm0, vdupq_n_s32(127));
    emm0 = vshlq_n_s32(emm0, 23);
    return vmulq_f32(y, vreinterpretq_f32_s32(emm0));
}

static inline float32x4_t silu4(float32x4_t x)
{
    float32x4_t e = expf4(vnegq_f32(x));
    return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), e));
}
#endif

static void silu(float *x, int n)
{
    int i = 0;
#ifdef VAE_NEON
    for (; i + 4 <= n; i += 4)
        vst1q_f32(x + i, silu4(vld1q_f32(x + i)));
#endif
    for (; i < n; i++) x[i] = x[i] / (1.0f + expf(-x[i]));
}

static void relu(float *x, int n)
{
    for (int i = 0; i < n; i++) if (x[i] < 0.0f) x[i] = 0.0f;
}

static void nearest_2x(float *out, const float *in, int c, int h, int w)
{
    for (int ci = 0; ci < c; ci++) {
        const float *src = in + (size_t)ci * h * w;
        float *dst = out + (size_t)ci * (4 * h * w);
        for (int y = 0; y < h; y++) {
            const float *s = src + (size_t)y * w;
            float *d0 = dst + (size_t)(2 * y) * (2 * w);
            float *d1 = d0 + 2 * w;
            for (int x = 0; x < w; x++) {
                float v = s[x];
                d0[2 * x] = v; d0[2 * x + 1] = v;
                d1[2 * x] = v; d1[2 * x + 1] = v;
            }
        }
    }
}

static void pixel_shuffle(float *out, const float *in, int c, int h, int w)
{
    for (int cc = 0; cc < c; cc++)
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) {
                const float *src = in + ((size_t)cc * 4 + i * 2 + j) * h * w;
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++)
                        out[(size_t)cc * (4 * h * w) + (size_t)(2 * y + i) * (2 * w) + (2 * x + j)] =
                            src[(size_t)y * w + x];
            }
}

static void repeat_interleave(float *out, const float *in, int c, int h, int w, int repeats)
{
    for (int ci = 0; ci < c; ci++)
        for (int r = 0; r < repeats; r++)
            memcpy(out + ((size_t)ci * repeats + r) * h * w, in + (size_t)ci * h * w,
                   (size_t)h * w * sizeof(float));
}

static void resblock(float *out, const float *in, vae_model *m, const char *p,
                     int c, int h, int w)
{
    const float *c1w = wg(m, p, ".conv1.weight"), *c1b = wg(m, p, ".conv1.bias");
    const float *c2w = wg(m, p, ".conv2.weight");
    const float *nw = wg(m, p, ".norm.weight"), *nb = wg(m, p, ".norm.bias");
    int n = h * w;
    static int g_dbg = -1;
    if (g_dbg < 0) g_dbg = getenv("VAE_DBG") ? 1 : 0;
    double t0 = now_ms(), t1_, t2_, t3_;

    float *t1 = xmalloc((size_t)c * n * sizeof(float));
    conv3x3_pad1(t1, in, c1w, c1b, c, c, h, w, 1);
    t1_ = now_ms();
    silu(t1, c * n);
    t2_ = now_ms();

    float *t2 = xmalloc((size_t)c * n * sizeof(float));
    conv3x3_pad1(t2, t1, c2w, NULL, c, c, h, w, 1);
    free(t1);
    t3_ = now_ms();
    rms_norm_channels(t2, nw, nb, c, n, 1e-5f);
    for (int i = 0; i < c * n; i++) out[i] = t2[i] + in[i];
    free(t2);
    if (g_dbg)
        fprintf(stderr, "  [dbg] res %s c=%d h=%d: conv1=%.0f silu=%.0f conv2=%.0f rms=%.0f\n",
                p, c, h, t1_ - t0, t2_ - t1_, t3_ - t2_, now_ms() - t3_);
}

static void glumb_conv(float *out, const float *in, vae_model *m, const char *p,
                       int c, int h, int w)
{
    const float *ci_w = wg(m, p, ".conv_out.conv_inverted.weight");
    const float *ci_b = wg(m, p, ".conv_out.conv_inverted.bias");
    const float *cd_w = wg(m, p, ".conv_out.conv_depth.weight");
    const float *cd_b = wg(m, p, ".conv_out.conv_depth.bias");
    const float *cp_w = wg(m, p, ".conv_out.conv_point.weight");
    const float *nw = wg(m, p, ".conv_out.norm.weight");
    const float *nb = wg(m, p, ".conv_out.norm.bias");
    int n = h * w, hc = 4 * c;
    static int g_dbg3 = -1;
    if (g_dbg3 < 0) g_dbg3 = getenv("VAE_DBG") ? 1 : 0;
    double t0 = now_ms(), t1_, t2_, t3_;

    float *t1 = xmalloc((size_t)2 * hc * n * sizeof(float));
    conv1x1(t1, in, ci_w, ci_b, c, 2 * hc, h, w, 1);
    silu(t1, 2 * hc * n);
    t1_ = now_ms();

    float *t2 = xmalloc((size_t)2 * hc * n * sizeof(float));
    conv3x3_pad1(t2, t1, cd_w, cd_b, 2 * hc, 2 * hc, h, w, 2 * hc);
    free(t1);
    t2_ = now_ms();

    {
        float *xv = t2;
        const float *gv = t2 + (size_t)hc * n;
        int i = 0;
#ifdef VAE_NEON
        for (; i + 4 <= hc * n; i += 4)
            vst1q_f32(xv + i, vmulq_f32(vld1q_f32(xv + i), silu4(vld1q_f32(gv + i))));
#endif
        for (; i < hc * n; i++) {
            float g = gv[i];
            xv[i] *= g / (1.0f + expf(-g));
        }
    }
    conv1x1(out, t2, cp_w, NULL, hc, c, h, w, 1);
    free(t2);
    t3_ = now_ms();
    rms_norm_channels(out, nw, nb, c, n, 1e-5f);
    for (int i = 0; i < c * n; i++) out[i] += in[i];
    if (g_dbg3)
        fprintf(stderr, "  [dbg] glumb %s c=%d h=%d: inv+silu=%.0f dw=%.0f gate+point=%.0f rms=%.0f\n",
                p, c, h, t1_ - t0, t2_ - t1_, t3_ - t2_, now_ms() - t3_);
}

typedef struct {
    const float *cat;
    float       *scores, *attn_out;
    int          d, d3, N;
} attn_ctx;

static void attn_linear_group(void *vctx, int g0, int g1)
{
    attn_ctx *ac = vctx;
    const int d = ac->d, d3 = ac->d3, N = ac->N;

    for (int g = g0; g < g1; g++) {
        const float *cg = ac->cat + (size_t)g * d3 * N;
        float *sg = ac->scores + (size_t)g * (d + 1) * d;
        for (int i = 0; i <= d; i++) {
            const float *vp = (i < d) ? cg + (size_t)(2 * d + i) * N : NULL;
            for (int j = 0; j < d; j++) {
                const float *kp = cg + (size_t)(d + j) * N;
                float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0, s2 = s0, s3 = s0;
                int n = 0;
                if (vp) {
                    for (; n + 16 <= N; n += 16) {
                        s0 = vmlaq_f32(s0, vld1q_f32(vp + n),      vld1q_f32(kp + n));
                        s1 = vmlaq_f32(s1, vld1q_f32(vp + n + 4),  vld1q_f32(kp + n + 4));
                        s2 = vmlaq_f32(s2, vld1q_f32(vp + n + 8),  vld1q_f32(kp + n + 8));
                        s3 = vmlaq_f32(s3, vld1q_f32(vp + n + 12), vld1q_f32(kp + n + 12));
                    }
                    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
                    for (; n < N; n++) s += vp[n] * kp[n];
                    sg[i * d + j] = s;
                } else {
                    for (; n + 16 <= N; n += 16) {
                        s0 = vaddq_f32(s0, vld1q_f32(kp + n));
                        s1 = vaddq_f32(s1, vld1q_f32(kp + n + 4));
                        s2 = vaddq_f32(s2, vld1q_f32(kp + n + 8));
                        s3 = vaddq_f32(s3, vld1q_f32(kp + n + 12));
                    }
                    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
                    for (; n < N; n++) s += kp[n];
                    sg[i * d + j] = s;
                }
            }
        }
        for (int i = 0; i <= d; i++) {
            const float *sc = sg + i * d;
            float *o = ac->attn_out + ((size_t)g * (d + 1) + i) * N;
            int n = 0;
            for (; n + 4 <= N; n += 4) {
                float32x4_t a = vdupq_n_f32(0.f);
                for (int j = 0; j < d; j++)
                    a = vmlaq_n_f32(a, vld1q_f32(cg + (size_t)j * N + n), sc[j]);
                vst1q_f32(o + n, a);
            }
            for (; n < N; n++) {
                float s = 0.0f;
                for (int j = 0; j < d; j++) s += sc[j] * cg[(size_t)j * N + n];
                o[n] = s;
            }
        }
    }
}

static void ms_attn(float *out, const float *in, vae_model *m, const char *p,
                    int C, int H, int W)
{
    const int d = 32, nh = C / d, N = H * W, C3 = 3 * C, ngrp = 2 * nh, d3 = 3 * d;
    const float eps = 1e-15f;

    const int use_linear = (N > d);

    const float *wq = wg(m, p, ".attn.to_q.weight");
    const float *wk = wg(m, p, ".attn.to_k.weight");
    const float *wv = wg(m, p, ".attn.to_v.weight");
    const float *wpin = wg(m, p, ".attn.to_qkv_multiscale.0.proj_in.weight");
    const float *wpout = wg(m, p, ".attn.to_qkv_multiscale.0.proj_out.weight");
    const float *wo = wg(m, p, ".attn.to_out.weight");
    const float *nw = wg(m, p, ".attn.norm_out.weight");
    const float *nb = wg(m, p, ".attn.norm_out.bias");

    float *qkv = xmalloc((size_t)C3 * N * sizeof(float));
    static int g_dbg4 = -1;
    if (g_dbg4 < 0) g_dbg4 = getenv("VAE_DBG") ? 1 : 0;
    double t0 = now_ms(), t1_, t2_;
    conv1x1(qkv, in, wq, NULL, C, C, H, W, 1);
    conv1x1(qkv + (size_t)C * N, in, wk, NULL, C, C, H, W, 1);
    conv1x1(qkv + (size_t)2 * C * N, in, wv, NULL, C, C, H, W, 1);
    t1_ = now_ms();

    float *tmp = xmalloc((size_t)C3 * N * sizeof(float));
    float *ms = xmalloc((size_t)C3 * N * sizeof(float));
    conv2d(tmp, qkv, wpin, NULL, C3, C3, H, W, 5, 5, 1, 2, C3);
    conv1x1(ms, tmp, wpout, NULL, C3, C3, H, W, 3 * nh);
    free(tmp);
    t2_ = now_ms();

    float *cat = xmalloc((size_t)2 * C3 * N * sizeof(float));
    memcpy(cat, qkv, (size_t)C3 * N * sizeof(float));
    memcpy(cat + (size_t)C3 * N, ms, (size_t)C3 * N * sizeof(float));
    free(qkv); free(ms);

    for (int c = 0; c < 2 * C3; c++) {
        if (c % d3 < 2 * d) {
            float *ptr = cat + (size_t)c * N;
            int n = 0;
            const float32x4_t z4 = vdupq_n_f32(0.f);
            for (; n + 4 <= N; n += 4)
                vst1q_f32(ptr + n, vmaxq_f32(vld1q_f32(ptr + n), z4));
            for (; n < N; n++) if (ptr[n] < 0.0f) ptr[n] = 0.0f;
        }
    }

    float *scores = xmalloc((size_t)ngrp * (d + 1) * d * sizeof(float));
    float *attn_out = xmalloc((size_t)ngrp * (d + 1) * N * sizeof(float));

    if (use_linear) {
        attn_ctx ac = { cat, scores, attn_out, d, d3, N };
        parallel_for(ngrp, attn_linear_group, &ac);
    } else {

        float *sc = xmalloc((size_t)N * N * sizeof(float));
        for (int g = 0; g < ngrp; g++) {
            const float *qg = cat + (size_t)(g * d3) * N;
            const float *kg = qg + (size_t)d * N;
            const float *vg = kg + (size_t)d * N;
            for (int n1 = 0; n1 < N; n1++) {
                for (int n2 = 0; n2 < N; n2++) {
                    float s = 0.0f;
                    for (int i = 0; i < d; i++) s += kg[(size_t)i * N + n1] * qg[(size_t)i * N + n2];
                    sc[(size_t)n1 * N + n2] = s;
                }
            }
            for (int n2 = 0; n2 < N; n2++) {
                float sum = 0.0f;
                for (int n1 = 0; n1 < N; n1++) sum += sc[(size_t)n1 * N + n2];
                sum += eps;
                for (int n1 = 0; n1 < N; n1++) sc[(size_t)n1 * N + n2] /= sum;
            }
            for (int i = 0; i < d; i++)
                for (int n2 = 0; n2 < N; n2++) {
                    float s = 0.0f;
                    for (int n1 = 0; n1 < N; n1++) s += vg[(size_t)i * N + n1] * sc[(size_t)n1 * N + n2];
                    attn_out[((size_t)g * (d + 1) + i) * N + n2] = s;
                }
        }
        free(sc);

        float *resq = xmalloc((size_t)ngrp * d * N * sizeof(float));
        for (int g = 0; g < ngrp; g++)
            for (int i = 0; i < d; i++)
                memcpy(resq + ((size_t)g * d + i) * N,
                       attn_out + ((size_t)g * (d + 1) + i) * N, (size_t)N * sizeof(float));
        free(attn_out);
        free(scores);
        free(cat);
        conv1x1(out, resq, wo, NULL, 2 * C, C, H, W, 1);
        free(resq);
        rms_norm_channels(out, nw, nb, C, N, 1e-5f);
        for (int n = 0; n < C * N; n++) out[n] += in[n];
        if (g_dbg4)
            fprintf(stderr, "  [dbg] attn %s C=%d H=%d quad: qkv=%.0f dw5+proj=%.0f core+out=%.0f\n",
                    p, C, H, t1_ - t0, t2_ - t1_, now_ms() - t2_);
        return;
    }
    free(scores);

    float *res = xmalloc((size_t)ngrp * d * N * sizeof(float));
    for (int g = 0; g < ngrp; g++) {
        const float *an = attn_out + ((size_t)g * (d + 1) + d) * N;
        float *rg = res + (size_t)g * d * N;
        const float *ao = attn_out + (size_t)g * (d + 1) * N;
        int n = 0;
        for (; n + 4 <= N; n += 4) {
            float32x4_t inv = vdivq_f32(vdupq_n_f32(1.0f),
                                        vaddq_f32(vld1q_f32(an + n), vdupq_n_f32(eps)));
            for (int i = 0; i < d; i++)
                vst1q_f32(rg + (size_t)i * N + n,
                          vmulq_f32(vld1q_f32(ao + (size_t)i * N + n), inv));
        }
        for (; n < N; n++) {
            float norm = an[n] + eps;
            for (int i = 0; i < d; i++)
                rg[(size_t)i * N + n] = ao[(size_t)i * N + n] / norm;
        }
    }
    free(attn_out);
    free(cat);

    conv1x1(out, res, wo, NULL, 2 * C, C, H, W, 1);
    free(res);
    rms_norm_channels(out, nw, nb, C, N, 1e-5f);
    for (int n = 0; n < C * N; n++) out[n] += in[n];
    if (g_dbg4)
        fprintf(stderr, "  [dbg] attn %s C=%d H=%d lin: qkv=%.0f dw5+proj=%.0f core+out=%.0f\n",
                p, C, H, t1_ - t0, t2_ - t1_, now_ms() - t2_);
}

static void efficientvit_block(float *out, const float *in, vae_model *m, const char *p,
                               int c, int h, int w)
{
    float *a = xmalloc((size_t)c * h * w * sizeof(float));
    ms_attn(a, in, m, p, c, h, w);
    glumb_conv(out, a, m, p, c, h, w);
    free(a);
}

static void up_block(float *out, const float *in, vae_model *m, const char *p,
                     int in_c, int out_c, int h, int w)
{
    int h2 = 2 * h, w2 = 2 * w, repeats = out_c * 4 / in_c;
    static int g_dbg2 = -1;
    if (g_dbg2 < 0) g_dbg2 = getenv("VAE_DBG") ? 1 : 0;
    double t0 = now_ms(), t1_, t2_;

    float *x2 = xmalloc((size_t)in_c * h2 * w2 * sizeof(float));
    nearest_2x(x2, in, in_c, h, w);
    t1_ = now_ms();

    const float *cw = wg(m, p, ".conv.weight"), *cb = wg(m, p, ".conv.bias");
    conv3x3_pad1(out, x2, cw, cb, in_c, out_c, h2, w2, 1);
    free(x2);
    t2_ = now_ms();

    float *rep = xmalloc((size_t)in_c * repeats * h * w * sizeof(float));
    repeat_interleave(rep, in, in_c, h, w, repeats);
    float *sh = xmalloc((size_t)out_c * h2 * w2 * sizeof(float));
    pixel_shuffle(sh, rep, out_c, h, w);
    free(rep);

    for (int n = 0; n < out_c * h2 * w2; n++) out[n] += sh[n];
    free(sh);
    if (g_dbg2)
        fprintf(stderr, "  [dbg] up %s %d->%d @%d: near=%.0f conv=%.0f shuf=%.0f\n",
                p, in_c, out_c, h2, t1_ - t0, t2_ - t1_, now_ms() - t2_);
}

static void (*g_dump)(const char *, const float *, int, int, int, void *) = NULL;
static void *g_ctx = NULL;

void vae_decode(vae_model *m, const float *z, int z_c, int z_h, int z_w,
                float *out,
                void (*dump)(const char *, const float *, int, int, int, void *),
                void *ctx)
{
    static const int CH[6] = {128, 256, 512, 512, 1024, 1024};
    static const int TYPES[6] = {0, 0, 0, 1, 1, 1};

    if (z_c != 32) { fprintf(stderr, "latent_channels must be 32, got %d\n", z_c); exit(1); }

    g_dump = dump; g_ctx = ctx;
    int H = z_h, W = z_w;
    double t0;
    int slot;

    if (dump) dump("in", z, z_c, H, W, ctx);

    slot = -1; stage_begin(&slot, "conv_in", &t0);

    const float *ci_w = vae_get(m, "decoder.conv_in.weight");
    const float *ci_b = vae_get(m, "decoder.conv_in.bias");
    float *x = xmalloc((size_t)1024 * H * W * sizeof(float));
    float *rep = xmalloc((size_t)1024 * H * W * sizeof(float));
    conv3x3_pad1(x, z, ci_w, ci_b, 32, 1024, H, W, 1);
    repeat_interleave(rep, z, 32, H, W, 32);
    for (int n = 0; n < 1024 * H * W; n++) x[n] += rep[n];
    free(rep);
    stage_end(slot, t0);
    if (dump) dump("conv_in", x, 1024, H, W, ctx);

    for (int i = 5; i >= 0; i--) {
        int C = CH[i];
        if (i < 5) {
            char p[64];
            snprintf(p, sizeof(p), "decoder.up_blocks.%d.0", i);
            slot = -1; stage_begin(&slot, "up", &t0);
            float *up = xmalloc((size_t)C * 4 * H * W * sizeof(float));
            up_block(up, x, m, p, CH[i + 1], C, H, W);
            stage_end(slot, t0);
            free(x);
            x = up;
            H *= 2; W *= 2;
            if (dump) {
                char nm[32];
                snprintf(nm, sizeof(nm), "up.%d.0", i);
                dump(nm, x, C, H, W, ctx);
            }
        }
        for (int l = 0; l < 3; l++) {
            int idx = (i < 5) ? l + 1 : l;
            char p[64], nm[32];
            snprintf(p, sizeof(p), "decoder.up_blocks.%d.%d", i, idx);
            snprintf(nm, sizeof(nm), "up.%d.%d", i, idx);
            slot = -1;
            stage_begin(&slot, TYPES[i] == 0 ? "resblock" : "vitblock", &t0);
            float *nb = xmalloc((size_t)C * H * W * sizeof(float));
            if (TYPES[i] == 0) resblock(nb, x, m, p, C, H, W);
            else efficientvit_block(nb, x, m, p, C, H, W);
            stage_end(slot, t0);
            free(x);
            x = nb;
            if (dump) dump(nm, x, C, H, W, ctx);
        }
    }

    slot = -1; stage_begin(&slot, "norm_out", &t0);
    rms_norm_channels(x, vae_get(m, "decoder.norm_out.weight"),
                      vae_get(m, "decoder.norm_out.bias"), CH[0], H * W, 1e-5f);
    stage_end(slot, t0);
    if (dump) dump("norm_out", x, CH[0], H, W, ctx);
    relu(x, CH[0] * H * W);

    slot = -1; stage_begin(&slot, "conv_out", &t0);
    conv3x3_pad1(out, x, vae_get(m, "decoder.conv_out.weight"),
                 vae_get(m, "decoder.conv_out.bias"), CH[0], 3, H, W, 1);
    stage_end(slot, t0);
    if (dump) dump("conv_out", out, 3, H, W, ctx);
    free(x);
}

void vae_print_timing(void)
{
    if (!g_timing) return;
    double total = 0;
    for (int i = 0; i < g_stage_count; i++) total += g_stage_ms[i];
    fprintf(stderr, "%-12s %10s %8s\n", "stage", "ms", "%");
    for (int i = 0; i < g_stage_count; i++)
        fprintf(stderr, "%-12s %10.1f %7.1f%%\n", g_stage_name[i], g_stage_ms[i],
                total > 0 ? 100.0 * g_stage_ms[i] / total : 0.0);
    fprintf(stderr, "%-12s %10.1f\n", "TOTAL", total);
}

typedef struct {
    float *data;
    int    h, w;
} tile_buf;

static void blend_v(const tile_buf *a, tile_buf *b, int extent)
{
    if (extent > a->h) extent = a->h;
    if (extent > b->h) extent = b->h;
    if (extent <= 0) return;
    for (int y = 0; y < extent; y++) {
        float wa = 1.0f - (float)y / (float)extent;
        float wb = (float)y / (float)extent;
        int sy = a->h - extent + y;
        for (int c = 0; c < 3; c++) {
            const float *ap = a->data + ((size_t)c * a->h + sy) * a->w;
            float *bp = b->data + ((size_t)c * b->h + y) * b->w;
            for (int x = 0; x < b->w; x++) bp[x] = ap[x] * wa + bp[x] * wb;
        }
    }
}

static void blend_h(const tile_buf *a, tile_buf *b, int extent)
{
    if (extent > a->w) extent = a->w;
    if (extent > b->w) extent = b->w;
    if (extent <= 0) return;
    for (int x = 0; x < extent; x++) {
        float wa = 1.0f - (float)x / (float)extent;
        float wb = (float)x / (float)extent;
        int sx = a->w - extent + x;
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < b->h; y++) {
                const float *ap = a->data + ((size_t)c * a->h + y) * a->w;
                float *bp = b->data + ((size_t)c * b->h + y) * b->w;
                bp[x] = ap[sx] * wa + bp[x] * wb;
            }
    }
}

static int blit_tile(const tile_buf *t, float *out, int out_h, int out_w,
                     int y0, int x0, int st_h, int st_w)
{
    int th = t->h < st_h ? t->h : st_h;
    int tw = t->w < st_w ? t->w : st_w;
    for (int c = 0; c < 3; c++)
        for (int y = 0; y < th; y++) {
            const float *src = t->data + ((size_t)c * t->h + y) * t->w;
            float *dst = out + ((size_t)c * out_h + (y0 + y)) * out_w + x0;
            memcpy(dst, src, (size_t)tw * sizeof(float));
        }
    return tw;
}

void vae_decode_tiled(vae_model *m, const float *z, int z_c, int z_h, int z_w,
                      float *out, int tile_px, int stride_px)
{
    if (tile_px <= 0 || stride_px <= 0 || stride_px > tile_px || (tile_px % 32) || (stride_px % 32)) {
        fprintf(stderr, "tile/stride must be positive multiples of 32 with stride <= tile\n");
        exit(1);
    }

    const int tl_h = tile_px / 32, tl_w = tile_px / 32;
    const int st_h = stride_px / 32, st_w = stride_px / 32;
    const int blend_px = tile_px - stride_px;
    const int out_h = z_h * 32, out_w = z_w * 32;

    int ncols = 1, nrows = 1;
    if (z_w > tl_w) ncols += (z_w - tl_w + st_w - 1) / st_w;
    if (z_h > tl_h) nrows += (z_h - tl_h + st_h - 1) / st_h;

    fprintf(stderr, "tiled decode: tile=%dpx stride=%dpx -> %dx%d tiles (%dx%d latent each)\n",
            tile_px, stride_px, nrows, ncols, tl_h, tl_w);

    tile_buf *prev = calloc((size_t)ncols, sizeof(tile_buf));
    tile_buf *curr = calloc((size_t)ncols, sizeof(tile_buf));
    if (!prev || !curr) { fprintf(stderr, "OOM\n"); exit(1); }

    int y_out = 0;
    const int i_max = z_h > tl_h ? z_h - tl_h : 0;
    const int j_max = z_w > tl_w ? z_w - tl_w : 0;
    for (int ri = 0; ri < nrows; ri++) {
        int i = ri * st_h; if (i > i_max) i = i_max;
        int th = z_h - i < tl_h ? z_h - i : tl_h;

        for (int cj = 0; cj < ncols; cj++) {
            int j = cj * st_w; if (j > j_max) j = j_max;
            int tw = z_w - j < tl_w ? z_w - j : tl_w;

            float *sub = xmalloc((size_t)z_c * th * tw * sizeof(float));
            for (int c = 0; c < z_c; c++)
                for (int y = 0; y < th; y++)
                    memcpy(sub + ((size_t)c * th + y) * tw,
                           z + ((size_t)c * z_h + (i + y)) * z_w + j,
                           (size_t)tw * sizeof(float));

            tile_buf *t = &curr[cj];
            t->h = th * 32; t->w = tw * 32;
            t->data = xmalloc((size_t)3 * t->h * t->w * sizeof(float));
            vae_decode(m, sub, z_c, th, tw, t->data, NULL, NULL);
            free(sub);
        }

        int x_out = 0, row_h = 0;
        for (int cj = 0; cj < ncols; cj++) {
            tile_buf *t = &curr[cj];
            if (ri > 0) blend_v(&prev[cj], t, blend_px);
            if (cj > 0) blend_h(&curr[cj - 1], t, blend_px);
            int w = blit_tile(t, out, out_h, out_w, y_out, x_out, stride_px, stride_px);
            x_out += w;
            row_h = t->h < stride_px ? t->h : stride_px;
        }
        y_out += row_h;

        tile_buf *tmp = prev; prev = curr; curr = tmp;
    }

    for (int cj = 0; cj < ncols; cj++) {
        free(prev[cj].data);
        free(curr[cj].data);
    }
    free(prev);
    free(curr);
}
