#!/usr/bin/env python3
"""Sana Sprint 0.6B end-to-end text-to-image: prompt -> PNG."""
import argparse
import os
import subprocess
import sys
import tempfile
import time

COMPLEX_HUMAN_INSTRUCTION = [
    "Given a user prompt, generate an 'Enhanced prompt' that provides detailed visual "
    "descriptions suitable for image generation. Evaluate the level of detail in the user prompt:",
    "- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, "
    "textures, and spatial relationships to create vivid and concrete scenes.",
    "- If the prompt is already detailed, refine and enhance the existing details slightly "
    "without overcomplicating.",
    "Here are examples of how to transform or refine prompts:",
    "- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat curled up in a round "
    "shape, sleeping peacefully on a warm sunny windowsill, surrounded by pots of blooming red flowers.",
    "- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, "
    "featuring glowing street lamps, a diverse crowd of people in colorful clothing, and a "
    "double-decker bus passing by towering glass skyscrapers.",
    "Please generate only the enhanced description for the prompt below and avoid including "
    "any additional commentary or evaluations:",
    "User Prompt: ",
]
MAX_SEQ_LEN = 300

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def tokenize(prompt, tokenizer_json, workdir):
    """prompt -> ids.txt / mask.txt (gemma binary input format: space-separated ints)."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_json)
    chi = "\n".join(COMPLEX_HUMAN_INSTRUCTION)
    max_length = len(tok.encode(chi).ids) + MAX_SEQ_LEN - 2
    ids = tok.encode(chi + prompt).ids[:max_length]
    mask = [1] * len(ids)
    ids += [0] * (max_length - len(ids))
    mask += [0] * (max_length - len(mask))

    ids_path = os.path.join(workdir, "ids.txt")
    mask_path = os.path.join(workdir, "mask.txt")
    with open(ids_path, "w") as f:
        f.write(" ".join(map(str, ids)))
    with open(mask_path, "w") as f:
        f.write(" ".join(map(str, mask)))
    print(f"tokenize: {sum(mask)} real / {max_length} total tokens")
    return ids_path, mask_path, mask

def select_tail(enc_path, mask, workdir):
    """Official SanaSprintPipeline select_index: BOS + last (MAX_SEQ_LEN-1) tokens.

    Gemma runs on the full instruction+prompt sequence (the instruction shapes the
    prompt's embeddings through causal attention), then only BOS + the tail of the
    sequence is fed to DiT. Returns (enc300_path, mask300_path).
    """
    import numpy as np

    full = np.fromfile(enc_path, np.float32)
    seq = len(mask)
    hidden = full.size // seq
    if full.size != seq * hidden or seq < MAX_SEQ_LEN:
        sys.exit(f"enc shape mismatch: {full.size} floats vs seq={seq}")
    sel = [0] + list(range(seq - MAX_SEQ_LEN + 1, seq))
    emb = full.reshape(seq, hidden)[sel]
    msel = [mask[0]] + mask[-(MAX_SEQ_LEN - 1):]

    enc_path_out = os.path.join(workdir, "enc300.raw")
    mask_path_out = os.path.join(workdir, "mask300.txt")
    np.ascontiguousarray(emb.T).tofile(enc_path_out)
    with open(mask_path_out, "w") as f:
        f.write(" ".join(map(str, msel)))
    print(f"select: BOS + last {MAX_SEQ_LEN - 1} -> {MAX_SEQ_LEN} tokens, "
          f"{sum(msel)} effective")
    return enc_path_out, mask_path_out

def run(cmd):
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"{os.path.basename(cmd[0])} failed with exit code {r.returncode}")
    print(f"[{os.path.basename(cmd[0]):6s}] {time.time() - t0:6.1f} s")

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", default="out.png")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=1,
                    help="SCM sampling steps (Sana Sprint is distilled for 1; more steps break results)")
    ap.add_argument("--size", type=int, default=1024, help="output side length, multiple of 32")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tile", type=int, default=0,
                    help="VAE tiled-decode tile size in px (0 = full-image decode, "
                         "the default; the VAE mmaps its weights so full decode peaks "
                         "at ~2.7 GB RAM. Use e.g. --tile 512 only on very tight RAM)")
    ap.add_argument("--stride", type=int, default=0,
                    help="tile stride in px (default: tile - 64)")
    ap.add_argument("--gemma", default=os.path.join(ROOT, "models", "gemma2_q8_0.gemma"))
    ap.add_argument("--dit", default=os.path.join(ROOT, "models", "dit_q8_0.dit"))
    ap.add_argument("--vae", default=os.path.join(ROOT, "models", "vae_decoder.vae"))
    ap.add_argument("--tokenizer",
                    default=os.path.join(ROOT, "models", "sana-sprint-0.6b", "tokenizer", "tokenizer.json"))
    ap.add_argument("--keep-tmp", action="store_true", help="keep intermediate files (debug)")
    args = ap.parse_args()

    if args.steps < 1 or args.steps > 64:
        sys.exit("--steps must be 1..64; Sana Sprint is distilled for 1 step")
    if args.size % 32:
        sys.exit("--size must be a multiple of 32")
    for flag, path in (("--gemma", args.gemma), ("--dit", args.dit),
                       ("--vae", args.vae), ("--tokenizer", args.tokenizer)):
        if not os.path.isfile(path):
            sys.exit(f"{flag}: no such file: {path}")
    z = args.size // 32

    for exe in ("gemma", "dit", "vae"):
        if not os.path.isfile(os.path.join(ROOT, exe)):
            sys.exit(f"missing binary '{exe}': build first with make "
                     f'(on Pi: make ARCH="-march=armv8.2-a+dotprod -mtune=cortex-a76")')

    workdir = tempfile.mkdtemp(prefix="txt2img_")
    ids, mask, mask_list = tokenize(args.prompt, args.tokenizer, workdir)
    enc = os.path.join(workdir, "enc.raw")
    lat = os.path.join(workdir, "latent.raw")
    img = os.path.join(workdir, "img.raw")

    run(["./gemma", "--model", args.gemma, "--ids", ids, "--mask", mask,
         "--out", enc, "--threads", str(args.threads)])
    enc300, mask300 = select_tail(enc, mask_list, workdir)
    run(["./dit", "--model", args.dit, "--enc", enc300, "--mask", mask300,
         "--h", str(z), "--w", str(z), "--seed", str(args.seed),
         "--sample", str(args.steps), "--vae-domain", "--cm",
         "--out", lat, "--threads", str(args.threads)])
    vae_cmd = ["./vae", "--model", args.vae, "--latent", lat,
               "--z-h", str(z), "--z-w", str(z),
               "--out", img, "--threads", str(args.threads)]
    if args.tile:
        stride = args.stride or (args.tile - 64)
        vae_cmd += ["--tile", str(args.tile), "--stride", str(stride)]
    run(vae_cmd)

    import numpy as np
    from PIL import Image

    px = np.fromfile(img, np.float32).reshape(3, args.size, args.size)
    px = (np.clip(px.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
    Image.fromarray(px).save(args.out)
    print(f"done -> {args.out}")

    if args.keep_tmp:
        print(f"intermediate files kept in {workdir}")
    else:
        for f in os.listdir(workdir):
            os.unlink(os.path.join(workdir, f))
        os.rmdir(workdir)

if __name__ == "__main__":
    main()
