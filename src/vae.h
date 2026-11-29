#ifndef VAE_H
#define VAE_H

#include <stddef.h>

typedef struct {
    char   name[96];
    int    d[4];
    size_t offset;
} vae_tensor;

typedef struct {
    int         tensor_count;
    vae_tensor *tensors;
    float      *data;
    size_t      data_count;
    int         latent_ch;
    void       *map;
    size_t      map_size;
} vae_model;

int    vae_load (vae_model *m, const char *path);
void   vae_free (vae_model *m);
/* Returns NULL if the tensor is absent; vae_get exits on a missing tensor. */
float *vae_find (vae_model *m, const char *name);
float *vae_get  (vae_model *m, const char *name);

void vae_set_threads (int n);
void vae_set_timing  (int on);
void vae_print_timing(void);

void vae_decode(vae_model *m,
                const float *z, int z_c, int z_h, int z_w,
                float *out,
                void (*dump)(const char *name, const float *data, int c, int h, int w, void *ctx),
                void *ctx);

void vae_decode_tiled(vae_model *m, const float *z, int z_c, int z_h, int z_w,
                      float *out, int tile_px, int stride_px);

#endif
