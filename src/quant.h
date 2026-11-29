#ifndef PICO_QUANT_H
#define PICO_QUANT_H

/* Shared Q8_0 / Q4_0 helpers for the gemma and dit engines.
   Block layout is GGUF-style: 2-byte fp16 scale followed by 32 quants
   (34 bytes for Q8_0, 18 bytes for Q4_0). */

#include <stdint.h>
#include <string.h>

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

/* Dequantize one 32-element block into dst[0..31]. */
static inline void dequant_block(const uint8_t *b, int q8, float *dst)
{
    float d = fp16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
    if (q8) {
        for (int j = 0; j < 32; j++) dst[j] = d * (float)(int8_t)b[2 + j];
    } else {
        for (int j = 0; j < 32; j++) {
            int by = b[2 + (j & 15)];
            dst[j] = d * (float)(((j < 16) ? (by & 0x0F) : (by >> 4)) - 8);
        }
    }
}

/* Dequantize row `r` of a K-wide quantized tensor into dst[0..K-1].
   K must be a multiple of 32 (checked at load time). */
static inline void dequant_row(const uint8_t *w, int r, int K, int q8, float *dst)
{
    const int nbk = K / 32;
    const int bsz = q8 ? 34 : 18;
    for (int kb = 0; kb < nbk; kb++)
        dequant_block(w + ((size_t)r * nbk + kb) * bsz, q8, dst + kb * 32);
}

/* A quantized tensor's element count must be a whole number of 32-blocks,
   and every row must be block-aligned, otherwise dequant_row silently
   drops the tail. */
static inline int quant_geometry_ok(int rows, int cols)
{
    if (cols <= 0 || rows <= 0) return 0;
    if (cols % 32 != 0) return 0;
    return (int)(((long long)rows * cols) % 32 == 0);
}

#endif
