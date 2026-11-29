#!/usr/bin/env python3
"""Convert DC-AE decoder safetensors weights to vae_decoder.vae."""
import argparse
import json
import os

import numpy as np
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT, "models", "sana-sprint-0.6b", "vae")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC_DIR,
                    help="diffusers vae directory (default: models/sana-sprint-0.6b/vae)")
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "vae_decoder.vae"))
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.src, "config.json")))
    src = os.path.join(args.src, "diffusion_pytorch_model.safetensors")

    with safe_open(src, framework="numpy") as f:
        names = sorted(k for k in f.keys() if k.startswith("decoder."))
        total = 0
        with open(args.out, "wb") as o:
            o.write(b"VAE1\n")
            o.write(f"latent_channels {cfg['latent_channels']}\n".encode())
            for n in names:
                t = f.get_tensor(n)
                shape = list(t.shape) + [1, 1, 1, 1]
                shape = shape[:4]
                o.write(f"tensor {n} {shape[0]} {shape[1]} {shape[2]} {shape[3]}\n".encode())
                total += int(np.prod(shape))
            o.write(b"DATA\n")
            for n in names:
                arr = np.ascontiguousarray(f.get_tensor(n), dtype=np.float32)
                o.write(arr.tobytes())

    print(f"{args.out}: {len(names)} tensors, {total/1e6:.1f}M params ({total*4/1e6:.1f} MB fp32)")

if __name__ == "__main__":
    main()
