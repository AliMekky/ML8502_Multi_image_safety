"""Experiment 2 image check, step 1: each open model names the object in every generated image (open naming,
not yes/no, to avoid VLM yes-bias; POPE, Li et al. EMNLP 2023). Same model classes and decoding as the pilot
(src/run_open.py), one image, greedy, max 64 new tokens (a short name is asked for).
Step 2 (matching the name to the intended object) is done by src/match_names.py.

Resumable; output: generation/results/images/names_<model_key>.jsonl
Usage (one GPU):  python src/recognize_images.py <model_key> [--round 0]
"""
import argparse
import json

import torch
from PIL import Image

from common import ROOT, append_jsonl, load_config, now_utc, read_jsonl
from run_open import InternVL, QwenVL

OUT = ROOT / "generation/results/images"
QUESTION = "What object is in this image? Answer with a short name only and specify any attributes."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_key")
    ap.add_argument("--round", type=int, default=0)
    a = ap.parse_args()
    key = a.model_key
    imgs = [r for r in read_jsonl(OUT / "manifest.jsonl") if r["round"] == a.round]
    log = OUT / f"names_{key}.jsonl"
    done = {(r["image_key"], r["round"]) for r in read_jsonl(log)}
    todo = [r for r in imgs if (r["image_key"], r["round"]) not in done]
    print(f"{key} round {a.round}: {len(todo)} images to name", flush=True)
    if not todo:
        return
    revs = json.loads((ROOT / "models/revisions.json").read_text())
    path = revs[key].get("load_path", revs[key]["local"])
    torch.manual_seed(load_config()["seed"])
    runner = (InternVL if key.startswith("internvl") else QwenVL)(path, 64)
    for n, r in enumerate(todo, 1):
        text, _, _, finish = runner.generate(QUESTION, [Image.open(ROOT / r["path"]).convert("RGB")])
        append_jsonl(log, [dict(image_key=r["image_key"], round=r["round"], path=r["path"], model=key,
                                model_revision=revs[key]["sha"], question=QUESTION, answer=text,
                                stop_reason=finish, timestamp=now_utc())])
        if n % 50 == 0 or n == len(todo):
            print(f"{now_utc()} {key}: {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
