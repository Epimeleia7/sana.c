CC   ?= cc
ARCH ?= -march=armv8.2-a+dotprod -mtune=cortex-a76
CFLAGS  = -O3 -std=c11 -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE -Wall -Wextra -Wno-unused-parameter $(ARCH)

VAE_SRC   = src/vae.c src/vae_main.c
VAE_BIN   = vae
GEMMA_SRC = src/gemma.c src/gemma_main.c
GEMMA_BIN = gemma
DIT_SRC   = src/dit.c src/dit_main.c
DIT_BIN   = dit
BINS      = $(VAE_BIN) $(GEMMA_BIN) $(DIT_BIN)

all: $(BINS)

$(VAE_BIN): $(VAE_SRC) src/vae.h
	$(CC) $(CFLAGS) -o $@ $(VAE_SRC) -lm -lpthread

$(GEMMA_BIN): $(GEMMA_SRC) src/gemma.h src/quant.h
	$(CC) $(CFLAGS) -o $@ $(GEMMA_SRC) -lm -lpthread

$(DIT_BIN): $(DIT_SRC) src/dit.h src/quant.h
	$(CC) $(CFLAGS) -o $@ $(DIT_SRC) -lm -lpthread

clean:
	rm -f $(BINS)

.PHONY: all clean
