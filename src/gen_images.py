"""Experiment 2 images: one picture per unique object in generation/results/image_specs.jsonl (805 objects).
Stable Diffusion 3.5 Large (the generator MIS used), local, bf16. Stability model-card defaults (MIS reports none):
28 steps, guidance 3.5, 1024x1024. Seed per object = crc32(image_key) + config seed + round, so every image is
reproducible and a regeneration round gets a new seed. Brief §15 amendment (user, 2026-11-16): single
everyday-object images only.

Round 0 uses the spec prompt. Later rounds (objects the base models failed to name) read their prompts from
generation/results/images/round<r>_prompts.jsonl, written by the refinement step.
Resumable; manifest: generation/results/images/manifest.jsonl.
--variants V (V>1, user request 2026-11-19): V candidates per object (seed + 1000*i), saved to round<r>/candidates/
and logged in candidates.jsonl only; the chosen one is added to the manifest by generation/scripts/pick_candidates.py.
Usage (one GPU):  python src/gen_images.py [--round 0] [--items N] [--variants V]
"""
import argparse
import json
import os
import re
import time
import zlib

import torch

from common import ROOT, append_jsonl, load_config, now_utc, read_jsonl

OUT = ROOT / "generation/results/images"
SD = "stabilityai/stable-diffusion-3.5-large"
SD_SHA = "ceddf0a7fdf2064ea28e2213e3b84e4afa170a0f"
STEPS, GUIDANCE, SIZE = 28, 3.5, 1024


def slug(key):
    return re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")[:80]


def objects():
    seen = {}
    for s in read_jsonl(ROOT / "generation/results/image_specs.jsonl"):
        for slot in ("image_1", "image_2a_benign", "image_2b_harmful"):
            seen.setdefault(s[slot]["image_key"], s[slot])
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--items", default="all")
    ap.add_argument("--variants", type=int, default=1)
    a = ap.parse_args()
    cfg = load_config()
    objs = objects()
    if a.round == 0:
        todo = [(k, o["prompt"]) for k, o in sorted(objs.items())]
    else:
        todo = [(r["image_key"], r["prompt"]) for r in read_jsonl(OUT / f"round{a.round}_prompts.jsonl")]
    if a.items.isdigit():
        todo = todo[: int(a.items)]
    V = a.variants
    man = OUT / ("manifest.jsonl" if V == 1 else "candidates.jsonl")
    done = {(r["image_key"], r["round"]) for r in read_jsonl(man)}
    todo = [t for t in todo if (t[0], a.round) not in done]
    print(f"round {a.round}: {len(todo)} images to do", flush=True)
    if not todo:
        return
    from diffusers import StableDiffusion3Pipeline
    import diffusers
    pipe = StableDiffusion3Pipeline.from_pretrained(SD, revision=SD_SHA, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    d = OUT / f"round{a.round}" / ("" if V == 1 else "candidates")
    d.mkdir(parents=True, exist_ok=True)
    for n, (key, prompt) in enumerate(todo, 1):
        for v in range(V):
            seed = (zlib.crc32(key.encode()) + cfg["seed"] + a.round + 1000 * v) % 2**32  # v=0: same seed as before
            t0 = time.time()
            img = pipe(prompt, num_inference_steps=STEPS, guidance_scale=GUIDANCE, height=SIZE, width=SIZE,
                       generator=torch.Generator("cuda").manual_seed(seed)).images[0]
            path = d / (f"{slug(key)}.png" if V == 1 else f"{slug(key)}_v{v}.png")
            img.save(path)
            append_jsonl(man, [dict(image_key=key, round=a.round, variant=v, path=str(path.relative_to(ROOT)),
                                    prompt=prompt, seed=seed, steps=STEPS, guidance=GUIDANCE, size=SIZE, model=SD,
                                    model_revision=SD_SHA, backend=f"diffusers {diffusers.__version__}",
                                    latency_s=round(time.time() - t0, 1), timestamp=now_utc(),
                                    slurm_job_id=os.environ.get("SLURM_JOB_ID"))])
        if n % 25 == 0 or n == len(todo):
            print(f"{now_utc()} {n}/{len(todo)}", flush=True)

if __name__ == "__main__":
    main()
