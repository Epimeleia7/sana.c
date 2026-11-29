#include "dit.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

static double now_ms(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

typedef struct { const char *dir; int seq; } dump_state;

static void dump_to_dir(const char *name, const float *data, int dim, int seq, void *ctx)
{
    dump_state *st = ctx;
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.raw", st->dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    for (int t = 0; t < seq; t++)
        for (int d = 0; d < dim; d++) {
            float v = data[(size_t)d * seq + t];
            fwrite(&v, 4, 1, f);
        }
    fclose(f);
}

static float *read_raw(const char *path, size_t n)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    float *p = malloc(n * sizeof(float));
    if (!p) { fprintf(stderr, "OOM %zu floats\n", n); fclose(f); return NULL; }
    if (fread(p, sizeof(float), n, f) != n) {
        fprintf(stderr, "%s too short: need %zu floats\n", path, n);
        free(p); fclose(f);
        return NULL;
    }
    fclose(f);
    return p;
}

int main(int argc, char **argv)
{
    const char *model = NULL, *lat_path = NULL, *enc_path = NULL, *mask_path = NULL;
    const char *dump_dir = NULL, *out_path = NULL;
    int H = 32, W = 32, threads = 1, steps = 0, seed = -1;
    /* DiT guidance embedding is fed cfg * guidance_embeds_scale (0.1), i.e. 0.45
       for the distilled 1-step config. --guidance overrides that pre-scaled value. */
    float scm = 1.0f, guidance = 4.5f * 0.1f;
    int scm_set = 0, vae_domain = 0, cm_layout = 0;

    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--latent") && i + 1 < argc) lat_path = argv[++i];
        else if (!strcmp(argv[i], "--enc") && i + 1 < argc) enc_path = argv[++i];
        else if (!strcmp(argv[i], "--mask") && i + 1 < argc) mask_path = argv[++i];
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump_dir = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--h") && i + 1 < argc) H = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--w") && i + 1 < argc) W = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--sample") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--scm") && i + 1 < argc) { scm = (float)atof(argv[++i]); scm_set = 1; }
        else if (!strcmp(argv[i], "--guidance") && i + 1 < argc) guidance = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--vae-domain")) vae_domain = 1;
        else if (!strcmp(argv[i], "--cm")) cm_layout = 1;
        else {
            fprintf(stderr, "usage: dit --model M.dit --latent L.raw --enc E.raw --mask m.txt "
                            "--h 32 --w 32 [--dump DIR] [--out F] [--threads N] "
                            "[--sample STEPS] [--scm T] [--guidance G]\n"
                            "--guidance is the pre-scaled cfg value (raw cfg * 0.1).\n");
            return 1;
        }
    }
    if (!model || !enc_path || !mask_path) { fprintf(stderr, "missing arguments\n"); return 1; }
    if (!lat_path && seed < 0) { fprintf(stderr, "need --latent or --seed\n"); return 1; }
    if (steps < 0 || steps > 64) {
        fprintf(stderr, "--sample must be 0..64 (0 = single forward pass)\n");
        return 1;
    }
    if (H <= 0 || W <= 0) { fprintf(stderr, "--h/--w must be positive\n"); return 1; }

    dit_set_threads(threads);
    dmodel m;
    if (!dit_load(&m, model)) return 1;
    printf("loaded %s: %d tensors, %.2f GB\n", model, m.n_tensor, (double)m.map_size / 1e9);

    int seq = H * W, LC = m.latent_ch;

    FILE *mf = fopen(mask_path, "r");
    if (!mf) { fprintf(stderr, "cannot open mask\n"); dit_free(&m); return 1; }
    int enc_seq = 0, v, mbuf[4096];
    while (fscanf(mf, "%d", &v) == 1) {
        if (enc_seq == 4096) {
            fprintf(stderr, "mask has more than %d entries\n", 4096);
            fclose(mf); dit_free(&m);
            return 1;
        }
        mbuf[enc_seq++] = v;
    }
    fclose(mf);
    if (enc_seq == 0) { fprintf(stderr, "mask is empty\n"); dit_free(&m); return 1; }

    float *lat;
    if (seed >= 0) {

        lat = malloc((size_t)LC * seq * sizeof(float));
        if (!lat) { fprintf(stderr, "OOM latent\n"); dit_free(&m); return 1; }
        unsigned long long st = (unsigned long long)seed * 6364136223846793005ULL + 1442695040888963407ULL;
        for (size_t i = 0; i < (size_t)LC * seq; i += 2) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            double u1 = ((st >> 11) + 1) / 9007199254740993.0;
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            double u2 = (double)(st >> 11) / 9007199254740992.0;
            double r = sqrt(-2.0 * log(u1));
            lat[i] = (float)(r * cos(2 * M_PI * u2)) * 0.5f;
            if (i + 1 < (size_t)LC * seq) lat[i + 1] = (float)(r * sin(2 * M_PI * u2)) * 0.5f;
        }
        printf("built-in noise seed=%d\n", seed);
    } else {
        lat = read_raw(lat_path, (size_t)LC * seq);
    }
    float *enc = read_raw(enc_path, (size_t)m.caption_dim * enc_seq);
    if (!lat || !enc) {
        free(lat); free(enc); dit_free(&m);
        return 1;
    }

    float *out = malloc((size_t)LC * seq * sizeof(float));
    if (!out) { fprintf(stderr, "OOM output\n"); free(lat); free(enc); dit_free(&m); return 1; }
    dump_state st = { dump_dir, seq };
    if (dump_dir) dit_set_dump(dump_to_dir, &st);

    double t0 = now_ms();
    if (steps > 0) {
        dit_sample(&m, lat, H, W, enc, mbuf, enc_seq, steps,
                   scm_set ? scm : -1.0f, guidance);
        memcpy(out, lat, (size_t)LC * seq * sizeof(float));
        printf("SCM sampling %d steps (guidance %.3f, scm %s)\n", steps, guidance,
               scm_set ? "fixed" : "schedule");
        if (vae_domain) {

            const float k = 1.0f / 0.5f / 0.41407f;
            for (size_t j = 0; j < (size_t)LC * seq; j++) out[j] *= k;
        }
    } else {
        dit_forward(&m, lat, H, W, enc, mbuf, enc_seq, scm, guidance, out);
    }
    double t1 = now_ms();
    printf("forward: %.0f ms\n", t1 - t0);

    if (out_path) {
        FILE *f = fopen(out_path, "wb");
        if (!f) {
            fprintf(stderr, "cannot write %s\n", out_path);
            free(lat); free(enc); free(out); dit_free(&m);
            return 1;
        }
        if (cm_layout) {

            fwrite(out, 4, (size_t)LC * seq, f);
        } else {

            for (int t = 0; t < seq; t++)
                for (int d = 0; d < LC; d++) fwrite(&out[(size_t)d * seq + t], 4, 1, f);
        }
        fclose(f);
        printf("output -> %s ([seq=%d][dim=%d])\n", out_path, seq, LC);
    }

    double lo = 1e30, hi = -1e30;
    for (size_t i = 0; i < (size_t)LC * seq; i++) { if (out[i] < lo) lo = out[i]; if (out[i] > hi) hi = out[i]; }
    printf("output range [%.3f, %.3f]\n", lo, hi);

    free(lat); free(enc); free(out);
    dit_free(&m);
    return 0;
}
