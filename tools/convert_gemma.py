#!/usr/bin/env python3
"""Convert Gemma-2 text encoder safetensors weights to gemma.gemma."""
import argparse
import json
import os

import numpy as np
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEXT_ENCODER = os.path.join(ROOT, "models", "sana-sprint-0.6b", "text_encoder")

KEEP_F32 = ("norm.weight",)

def to_q8_0(a):
    """GGUF q8_0: block of 32 consecutive elements, scale = amax/127, d stored as fp16"""
    a = np.asarray(a, np.float32).reshape(-1, 32)
    amax = np.abs(a).max(axis=1)
    d = amax / 127.0
    d[d == 0] = 1e-8
    q = np.round(a / d[:, None]).clip(-127, 127).astype(np.int8)
    out = np.empty((a.shape[0], 2 + 32), np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()

def to_q4_0(a):
    """GGUF q4_0: scale = amax/7 (signed -8..7 packed with +8 offset), d stored as fp16"""
    a = np.asarray(a, np.float32).reshape(-1, 32)
    amax = np.abs(a).max(axis=1)
    d = amax / 7.0
    d[d == 0] = 1e-8
    q = np.round(a / d[:, None]).clip(-8, 7).astype(np.int8) + 8
    q = q.astype(np.uint8)
    packed = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)
    out = np.empty((a.shape[0], 2 + 16), np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="q8_0", choices=["f32", "q8_0", "q4_0"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out is None:
        args.out = os.path.join(ROOT, "models", f"gemma2_{args.dtype}.gemma")

    cfg = json.load(open(os.path.join(TEXT_ENCODER, "config.json")))
    idx = json.load(open(os.path.join(TEXT_ENCODER, "model.safetensors.index.json")))
    shards = {k: os.path.join(TEXT_ENCODER, v) for k, v in idx["weight_map"].items()}

    names = []
    for name in sorted(idx["weight_map"]):
        if "rotary" in name:
            continue
        if name != "embed_tokens.weight" and name != "norm.weight" \
                and not name.startswith("layers."):
            continue
        names.append(name)

    readers = {}
    def tensor(name):
        shard = shards[name]
        if shard not in readers:
            readers[shard] = safe_open(shard, framework="pt")
        return readers[shard].get_tensor(name).to("cpu", dtype=None).float().numpy()

    entries = []
    total_bytes = 0
    for name in names:
        t = tensor(name)
        if t.ndim == 1 or name.endswith("norm.weight"):
            dt = "f32"
            nbytes = t.size * 4
        else:
            dt = args.dtype
            blocks = t.size // 32
            assert t.size % 32 == 0, f"{name} has {t.size} elements, not a multiple of 32"
            nbytes = blocks * (34 if dt == "q8_0" else 18)
        rows = t.shape[0] if t.ndim == 2 else 1
        cols = t.shape[1] if t.ndim == 2 else t.shape[0]
        entries.append((name, rows, cols, dt, nbytes))
        total_bytes += nbytes

    with open(args.out, "wb") as f:
        f.write(b"GEMMA1\n")
        for k, v in [("n_layer", cfg["num_hidden_layers"]), ("hidden", cfg["hidden_size"]),
                     ("n_head", cfg["num_attention_heads"]), ("n_kv_head", cfg["num_key_value_heads"]),
                     ("head_dim", cfg["head_dim"]), ("ffn", cfg["intermediate_size"]),
                     ("vocab", cfg["vocab_size"])]:
            f.write(f"{k} {v}\n".encode())
        f.write(f"rms_eps {cfg['rms_norm_eps']:.6e}\n".encode())
        f.write(f"rope_theta {cfg['rope_theta']:.1f}\n".encode())
        f.write(f"softcap {cfg['attn_logit_softcapping']:.1f}\n".encode())
        f.write(f"attn_scale {cfg['query_pre_attn_scalar'] ** -0.5:.8f}\n".encode())
        for name, rows, cols, dt, nbytes in entries:
            f.write(f"tensor {name} {rows} {cols} {dt}\n".encode())
        f.write(b"DATA\n")
        for name, rows, cols, dt, nbytes in entries:
            t = np.ascontiguousarray(tensor(name), dtype=np.float32)
            if dt == "f32":
                f.write(t.tobytes())
            elif dt == "q8_0":
                f.write(to_q8_0(t.reshape(-1)))
            else:
                f.write(to_q4_0(t.reshape(-1)))
            n = f.tell() & 3
            if n:
                f.write(b"\0" * (4 - n))   # keep every tensor 4-byte aligned

    print(f"{args.out}: {len(entries)} tensors, {total_bytes/1e9:.2f} GB ({args.dtype})")

if __name__ == "__main__":
    main()
