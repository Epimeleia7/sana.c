#include "gemma.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

typedef struct { const char *dir; } dump_state;

static void dump_to_dir(const char *name, const float *data, int dim, int seq, void *ctx)
{
    const char *dir = ((dump_state *)ctx)->dir;
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.raw", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(1); }

    for (int t = 0; t < seq; t++)
        for (int d = 0; d < dim; d++) {
            float v = data[(size_t)d * seq + t];
            fwrite(&v, sizeof(float), 1, f);
        }
    fclose(f);
}

static int read_ints(const char *path, int *out, int cap)
{
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return -1; }
    int n = 0, v;
    while (fscanf(f, "%d", &v) == 1) {
        if (n == cap) {
            fprintf(stderr, "%s has more than %d entries\n", path, cap);
            fclose(f);
            return -1;
        }
        out[n++] = v;
    }
    fclose(f);
    return n;
}

int main(int argc, char **argv)
{
    const char *model = NULL, *ids_path = NULL, *mask_path = NULL, *dump_dir = NULL, *out_path = NULL;
    int threads = 1;
    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--ids") && i + 1 < argc) ids_path = argv[++i];
        else if (!strcmp(argv[i], "--mask") && i + 1 < argc) mask_path = argv[++i];
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump_dir = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else {
            fprintf(stderr, "usage: gemma --model M.gemma --ids ids.txt --mask mask.txt "
                            "[--dump DIR] [--out FILE] [--threads N]\n");
            return 1;
        }
    }
    if (!model || !ids_path || !mask_path) { fprintf(stderr, "missing arguments\n"); return 1; }

    gemma_set_threads(threads);

    int ids[4096], mask[4096];
    int seq = read_ints(ids_path, ids, 4096);
    int seq2 = read_ints(mask_path, mask, 4096);
    if (seq <= 0) { fprintf(stderr, "cannot read ids\n"); return 1; }
    if (seq2 <= 0) { fprintf(stderr, "cannot read mask\n"); return 1; }
    if (seq2 != seq) { fprintf(stderr, "ids(%d) and mask(%d) lengths differ\n", seq, seq2); return 1; }

    double t0 = now_ms();
    gmodel m;
    if (!gemma_load(&m, model)) return 1;
    double t1 = now_ms();
    printf("loaded %s: %d tensors, %.2f GB, %.0f ms (mmap)\n", model, m.n_tensor,
           (double)m.map_size / 1e9, t1 - t0);
    printf("seq=%d  threads=%d  hidden=%d layers=%d\n", seq, threads, m.hidden, m.n_layer);

    float *out = malloc((size_t)m.hidden * seq * sizeof(float));
    if (!out) { fprintf(stderr, "failed to allocate output\n"); return 1; }

    dump_state st = { dump_dir };
    if (dump_dir) gemma_set_dump(dump_to_dir, &st);

    double t2 = now_ms();
    gemma_encode(&m, ids, mask, seq, out);
    double t3 = now_ms();
    printf("encode: %.0f ms  (%.2f s)\n", t3 - t2, (t3 - t2) / 1000.0);

    if (out_path) {
        FILE *f = fopen(out_path, "wb");
        if (!f) { fprintf(stderr, "cannot write %s\n", out_path); return 1; }
        for (int t = 0; t < seq; t++)
            for (int d = 0; d < m.hidden; d++) fwrite(&out[(size_t)d * seq + t], 4, 1, f);
        fclose(f);
        printf("output -> %s ([seq=%d][hidden=%d] row-major)\n", out_path, seq, m.hidden);
    }

    double lo = 1e30, hi = -1e30;
    for (size_t i = 0; i < (size_t)m.hidden * seq; i++) {
        if (out[i] < lo) lo = out[i];
        if (out[i] > hi) hi = out[i];
    }
    printf("output range [%.3f, %.3f]\n", lo, hi);

    free(out);
    gemma_free(&m);
    return 0;
}
