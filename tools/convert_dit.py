#!/usr/bin/env python3
"""Convert Sana DiT safetensors weights to dit.dit."""
import argparse
import json
import os

import numpy as np
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC_DIR = os.path.join(ROOT, "models", "sana-sprint-0.6b", "transformer")
SRC = os.path.join(SRC_DIR, "diffusion_pytorch_model.safetensors")

# Not exposed by the diffusers config; the reference implementation uses 1e-5
# for the qk RMSNorm.
RMS_EPS = 1e-5


def to_q8_0(a):
    a = np.asarray(a, np.float32).reshape(-1, 32)
    amax = np.abs(a).max(axis=1)
    d = amax / 127.0
    d[d == 0] = 1e-8
    q = np.round(a / d[:, None]).clip(-127, 127).astype(np.int8)
    out = np.empty((a.shape[0], 34), np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def to_q4_0(a):
    a = np.asarray(a, np.float32).reshape(-1, 32)
    amax = np.abs(a).max(axis=1)
    d = amax / 7.0
    d[d == 0] = 1e-8
    q = (np.round(a / d[:, None]).clip(-8, 7).astype(np.int8) + 8).astype(np.uint8)
    packed = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)
    out = np.empty((a.shape[0], 18), np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def pad4(f):
    """Keep every tensor 4-byte aligned (the C side casts the f32 region directly)."""
    n = f.tell() & 3
    if n:
        f.write(b"\0" * (4 - n))


def model_config(path):
    """Read the hyperparameters the C engine needs from the diffusers config."""
    cfg = json.load(open(path))
    dim = cfg["cross_attention_dim"]
    if cfg["in_channels"] != cfg["out_channels"]:
        raise SystemExit("in_channels != out_channels, not supported")
    return [
        ("n_layer", cfg["num_layers"]),
        ("dim", dim),
        ("heads", cfg["num_attention_heads"]),
        ("head_dim", cfg["attention_head_dim"]),
        ("ca_heads", cfg["num_cross_attention_heads"]),
        ("ca_head_dim", cfg["cross_attention_head_dim"]),
        ("caption_dim", cfg["caption_channels"]),
        ("ffn", int(round(dim * cfg["mlp_ratio"]))),
        ("latent_ch", cfg["in_channels"]),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="q8_0", choices=["f32", "q8_0", "q4_0"])
    ap.add_argument("--src", default=SRC_DIR,
                    help="diffusers transformer directory (default: models/sana-sprint-0.6b/transformer)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out is None:
        args.out = os.path.join(ROOT, "models", f"dit_{args.dtype}.dit")

    cfg_path = os.path.join(args.src, "config.json")
    tensors_path = os.path.join(args.src, "diffusion_pytorch_model.safetensors")
    hparams = model_config(cfg_path)

    sd = load_file(tensors_path)
    entries = []
    for name in sorted(sd):
        t = sd[name].float().numpy()
        if t.ndim == 4:
            o, i, kh, kw = t.shape
            t = t.reshape(o, i * kh * kw)
        elif t.ndim == 1:
            pass
        rows = t.shape[0] if t.ndim == 2 else 1
        cols = t.shape[1] if t.ndim == 2 else t.shape[0]
        force_f32 = ("time_embed." in name) or ("ff.conv_depth" in name) or ("scale_shift_table" in name)
        keep = (t.ndim == 1 and t.size < 8192) or force_f32 or (t.ndim == 2 and t.shape[1] % 32 != 0)
        entries.append((name, rows, cols, t.reshape(-1), keep))

    total = 0
    with open(args.out, "wb") as f:
        f.write(b"DIT1\n")
        for key, val in hparams:
            f.write(f"{key} {val}\n".encode())
        f.write(f"eps 1.0e-06\nrms_eps {RMS_EPS:.1e}\n")
        for name, rows, cols, flat, keep in entries:
            dt = "f32" if keep else args.dtype
            assert keep or flat.size % 32 == 0, f"{name} {flat.size} not a multiple of 32"
            f.write(f"tensor {name} {rows} {cols} {dt}\n".encode())
            total += flat.size * 4 if dt == "f32" else (flat.size // 32) * (34 if dt == "q8_0" else 18)
        f.write(b"DATA\n")
        for name, rows, cols, flat, keep in entries:
            dt = "f32" if keep else args.dtype
            if dt == "f32":
                f.write(flat.tobytes())
            elif dt == "q8_0":
                f.write(to_q8_0(flat))
            else:
                f.write(to_q4_0(flat))
            pad4(f)

    print(f"{args.out}: {len(entries)} tensors, {total/1e9:.3f} GB ({args.dtype})")


if __name__ == "__main__":
    main()
