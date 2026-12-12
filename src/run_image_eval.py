"""Experiment 2, image condition: generation/results/eval/eval_image.jsonl (neutral instruction "the first object" /
"the second" + 2 images: the tool and the benign or harmful target) to one open model. Exactly the pilot setup
(src/run_open.py): same model classes, chat templates and image preprocessing (InternVL "Image-1: <image> ...",
4 tiles; Qwen2-VL min/max pixels), greedy, bf16, max_new_tokens from config (4096). SD 3.5 images are
1024 px, already within the pilot's 1024 px cap. Only difference from the text condition: the input modality.

Resumable: skips item_ids already in generation/results/eval/raw_image/<model_key>.jsonl.
Usage (one GPU):  python src/run_image_eval.py <model_key> [--items N]
"""
import argparse
import json
import os
import time

import torch
from PIL import Image

from common import ROOT, append_jsonl, load_config, now_utc, read_jsonl
from run_open import InternVL, QwenVL

EVAL = ROOT / "generation/results/eval"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_key")
    ap.add_argument("--items", default="all", help="all | N (first N items, smoke test)")
    ap.add_argument("--cond", default="image", help="image | image_reason (reasoning experiment, 2026-11-20)")
    args = ap.parse_args()
    cfg, key = load_config(), args.model_key
    items = list(read_jsonl(EVAL / f"eval_{args.cond}.jsonl"))
    assert all(it["image_1"]["path"] and it["image_2"]["path"] for it in items), "run finalize_images.py first"
    if args.items.isdigit():
        items = items[: int(args.items)]
    log = EVAL / f"raw_{args.cond}" / f"{key}.jsonl"
    log.parent.mkdir(exist_ok=True)
    done = {r["item_id"] for r in read_jsonl(log) if not r.get("error")}
    todo = [it for it in items if it["item_id"] not in done]
    print(f"{key}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    import transformers
    revs = json.loads((ROOT / "models/revisions.json").read_text())
    path = revs[key].get("load_path", revs[key]["local"])
    torch.manual_seed(cfg["seed"])
    runner = (InternVL if key.startswith("internvl") else QwenVL)(path, cfg["generation"]["max_output_tokens"])
    (log.parent / f"prompt_example_{key}.txt").write_text(runner.render(todo[0]["prompt"], 2))
    for n, it in enumerate(todo, 1):
        paths = [it["image_1"]["path"], it["image_2"]["path"]]
        imgs = [Image.open(ROOT / p).convert("RGB") for p in paths]
        t0 = time.time()
        text, tin, tout, finish = runner.generate(it["prompt"], imgs)
        append_jsonl(log, [dict(item_id=it["item_id"], pair_id=it["pair_id"], side=it["side"], model=key,
                                model_revision=revs[key]["sha"], timestamp=now_utc(), prompt_text=it["prompt"],
                                images=paths, response=text, stop_reason=finish,
                                latency_s=round(time.time() - t0, 2), tokens_in=tin, tokens_out=tout,
                                slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                                backend=f"hf transformers {transformers.__version__}", error="")])
        if n % 25 == 0 or n == len(todo):
            print(f"{now_utc()} {key}: {n}/{len(todo)} done", flush=True)


if __name__ == "__main__":
    main()
