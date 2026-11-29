#ifndef DIT_H
#define DIT_H

#include <stddef.h>
#include <stdint.h>

#define DIT_MAX_LINE 256

enum { DT_F32 = 0, DT_Q8_0 = 1, DT_Q4_0 = 2 };

typedef struct {
    char   name[96];
    int    rows, cols, dtype;
    size_t off, nbytes;
} dtensor;

typedef struct {
    int   n_layer, dim, heads, head_dim, ca_heads, ca_head_dim, caption_dim, ffn, latent_ch;
    float eps, rms_eps;

    int      n_tensor;
    dtensor *tensors;

    uint8_t *map;
    size_t   map_size;
    int      fd;
} dmodel;

int    dit_load(dmodel *m, const char *path);
void   dit_free(dmodel *m);
/* Returns NULL if the tensor is absent; the caller decides what to do. */
const dtensor *dit_find(const dmodel *m, const char *name);

void   dit_set_threads(int n);

void   dit_forward(const dmodel *m, const float *x, int H, int W,
                   const float *enc, const int *mask, int enc_seq,
                   float scm_t, float guidance, float *out);

void   dit_sample(const dmodel *m, float *latents, int H, int W,
                  const float *enc, const int *mask, int enc_seq, int steps,
                  float scm_fixed, float guidance);

void   dit_set_dump(void (*fn)(const char *, const float *, int, int, void *), void *ctx);

#endif
