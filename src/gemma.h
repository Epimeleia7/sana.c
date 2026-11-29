#ifndef GEMMA_H
#define GEMMA_H

#include <stddef.h>
#include <stdint.h>

enum { GT_F32 = 0, GT_Q8_0 = 1, GT_Q4_0 = 2 };

typedef struct {
    char     name[96];
    int      rows;
    int      cols;
    int      dtype;
    size_t   off;
    size_t   nbytes;
} gtensor;

typedef struct {
    int   n_layer, hidden, n_head, n_kv_head, head_dim, ffn, vocab;
    float rms_eps, rope_theta, softcap, attn_scale;

    int      n_tensor;
    gtensor *tensors;

    uint8_t *map;
    size_t   map_size;
    int      fd;
} gmodel;

int    gemma_load(gmodel *m, const char *path);
void   gemma_free(gmodel *m);
/* Returns NULL if the tensor is absent; the caller decides what to do. */
const gtensor *gemma_find(const gmodel *m, const char *name);

void   gemma_set_threads(int n);

void   gemma_encode(const gmodel *m, const int *ids, const int *mask, int seq, float *out);

void   gemma_set_dump(void (*fn)(const char *name, const float *data, int dim, int seq, void *ctx),
                      void *ctx);

#endif
