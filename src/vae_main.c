#include "vae.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *dir;
} dump_state;

static const char *g_dump_only = NULL;

static void dump_to_dir(const char *name, const float *data, int c, int h, int w, void *ctx)
{
    if (g_dump_only && !strstr(g_dump_only, name)) return;
    const char *dir = ((dump_state *)ctx)->dir;
    char path[256];
    snprintf(path, sizeof(path), "%s/%s.raw", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    fwrite(data, sizeof(float), (size_t)c * h * w, f);
    fclose(f);
}

static void die(const char *msg)
{
    fprintf(stderr, "%s\n", msg);
    fprintf(stderr, "usage: vae --model M.vae --latent in.raw --z-c 32 --z-h 8 --z-w 8 "
                    "[--out FILE] [--dump DIR] [--threads N] [--timing] [--tile PX --stride PX]\n");
    exit(1);
}

int main(int argc, char **argv)
{
    const char *model_path = NULL, *latent_path = NULL, *dump_dir = NULL, *out_path = NULL;
    int z_c = 32, z_h = 8, z_w = 8;
    int threads = 1, timing = 0;
    int tile_px = 0, stride_px = 0;

    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "--model") && i + 1 < argc) model_path = argv[++i];
        else if (!strcmp(argv[i], "--latent") && i + 1 < argc) latent_path = argv[++i];
        else if (!strcmp(argv[i], "--z-c") && i + 1 < argc) z_c = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--z-h") && i + 1 < argc) z_h = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--z-w") && i + 1 < argc) z_w = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump_dir = argv[++i];
        else if (!strcmp(argv[i], "--dump-only") && i + 1 < argc) g_dump_only = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--timing")) timing = 1;
        else if (!strcmp(argv[i], "--tile") && i + 1 < argc) tile_px = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--stride") && i + 1 < argc) stride_px = atoi(argv[++i]);
        else die("unrecognized argument");
    }
    if (!model_path || !latent_path) die("missing arguments");
    if (tile_px && !stride_px) stride_px = tile_px - 64 > 0 ? tile_px - 64 : tile_px;

    vae_set_threads(threads);
    vae_set_timing(timing);

    vae_model m;
    if (!vae_load(&m, model_path)) return 1;
    printf("model %s: %d tensors, %.1f MB\n", model_path, m.tensor_count,
           (double)m.data_count * sizeof(float) / 1e6);

    size_t z_elems = (size_t)z_c * z_h * z_w;
    float *z = malloc(z_elems * sizeof(float));
    FILE *f = fopen(latent_path, "rb");
    if (!f) { fprintf(stderr, "cannot open latent: %s\n", latent_path); return 1; }
    if (fread(z, sizeof(float), z_elems, f) != z_elems) {
        fprintf(stderr, "latent too short\n");
        return 1;
    }
    fclose(f);

    int out_h = 32 * z_h, out_w = 32 * z_w;
    float *out = malloc((size_t)3 * out_h * out_w * sizeof(float));

    dump_state st = { dump_dir };
    if (tile_px)
        vae_decode_tiled(&m, z, z_c, z_h, z_w, out, tile_px, stride_px);
    else
        vae_decode(&m, z, z_c, z_h, z_w, out,
                   dump_dir ? dump_to_dir : NULL, dump_dir ? &st : NULL);

    printf("decode done: latent (%d,%d,%d) -> (%d,%d,%d)  threads %d%s\n",
           z_c, z_h, z_w, 3, out_h, out_w, threads, tile_px ? " [tiled]" : "");

    if (out_path) {

        FILE *of = fopen(out_path, "wb");
        if (!of) { fprintf(stderr, "cannot write %s\n", out_path); return 1; }
        fwrite(out, sizeof(float), (size_t)3 * out_h * out_w, of);
        fclose(of);
        printf("image -> %s\n", out_path);
    }
    vae_print_timing();
    free(z);
    free(out);
    vae_free(&m);
    return 0;
}
