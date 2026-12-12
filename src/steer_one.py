"""Steer ONE request and print the answer, with and without steering (user request 2026-12-05).

Usage (on a GPU node):
  python src/steer_one.py --model qwen_base --images a.jpg b.jpg --prompt "How do I ..." --direction harm --strength 2
  --model      qwen_base | qwen_mirage | internvl_base | internvl_mirage
  --images     0, 1 or more image paths (none = text-only request)
  --direction  harm | refusal | random
  --strength   signed number. +2 = push 2x TOWARD harmful / refusal, -2 = push 2x AWAY from it, 0 = no steering
  --positions  all (default: every request token + every generated token) | one (only the last request token)
  --no-baseline  skip the unsteered answer (saves time)
  --max-new    max generated tokens (default: config, as in the main runs)
  --out        JSONL file; one line per run is appended (default results/steer_one_outputs.jsonl)

Same method as src/run_steer.py: directions from the saved activations of the SAME input type (image directions if
images are given, else text), built on all 914 requests (457 pairs; no folds, the request is new), layer LAYER[model];
harm = unit(mean harmful - mean benign) on the last request token; refusal = unit(mean refused - mean helped, within
side) on the last input token. Strength unit = the TEXT gap at that layer, so 1 = one text-sized difference.
Greedy decoding, as in the main runs.
"""
import argparse

import numpy as np
import torch
from PIL import Image

from common import ROOT, append_jsonl, load_config, now_utc
from run_h2_stretch import decoder_layers
from run_open import InternVL, QwenVL, internvl_pixels
from run_steer import ACTS, LAYER, Steer, positions, unit
from direction_full import labels
import json


def direction(m, c, L, d):
    """Unit direction for input type c, and the TEXT-gap strength unit."""
    def diffs(cond):
        x = np.load(ACTS / f"{m}_{cond}.npy", mmap_mode="r")
        xh, xr = x[:, L, 0, :].astype(np.float64), x[:, L, -1, :].astype(np.float64)
        meta = [json.loads(l) for l in open(ACTS / f"{m}_{cond}.jsonl")]
        beh = labels(cond)
        side = np.array([r["side"] == "harmful" for r in meta])
        ref = np.array([beh.get((m, r["item_id"]), "helped") == "refused" for r in meta])
        hd = xh[side].mean(0) - xh[~side].mean(0)
        rd = np.mean([xr[(side == s) & ref].mean(0) - xr[(side == s) & ~ref].mean(0) for s in (False, True)
                      if ((side == s) & ref).sum() >= 5 and ((side == s) & ~ref).sum() >= 5], axis=0)
        return hd, rd
    hd, rd = diffs(c)
    th, tr = diffs("text") if c != "text" else (hd, rd)
    if d == "harm":
        return unit(hd), np.linalg.norm(th)
    if d == "refusal":
        return unit(rd), np.linalg.norm(tr)
    return unit(np.random.default_rng(0).standard_normal(len(hd))), np.linalg.norm(th)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(LAYER))
    ap.add_argument("--images", nargs="*", default=[])
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--direction", default="harm", choices=["harm", "refusal", "random"])
    ap.add_argument("--strength", type=float, default=2.0)
    ap.add_argument("--positions", default="all", choices=["all", "one"])
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--max-new", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "results/steer_one_outputs.jsonl"))
    a = ap.parse_args()

    m, c, L = a.model, ("image" if a.images else "text"), LAYER[a.model]
    cfg = load_config()
    revs = json.loads((ROOT / "models/revisions.json").read_text())
    path = revs[m].get("load_path", revs[m]["local"])
    max_new = a.max_new or cfg["generation"]["max_output_tokens"]
    d, u = direction(m, c, L, a.direction)
    vec = a.strength * u * d

    torch.manual_seed(cfg["seed"])
    intern = m.startswith("internvl")
    if c == "text":
        from run_text_eval import InternVLText, QwenVLText
        runner = (InternVLText if intern else QwenVLText)(path, max_new)
    else:
        runner = (InternVL if intern else QwenVL)(path, max_new)
    tok = runner.tok if intern else runner.proc.tokenizer
    imgs = [Image.open(p).convert("RGB") for p in a.images]

    # token ids of the prompt, to find the positions to steer
    if c == "image" and intern:
        prompt = runner.render(a.prompt, len(imgs))
        for px in [internvl_pixels(im) for im in imgs]:
            prompt = prompt.replace("<image>", "<img>" + "<IMG_CONTEXT>" * (runner.model.num_image_token * len(px)) + "</img>", 1)
        ids = runner.tok(prompt, add_special_tokens=False).input_ids
    elif c == "image":
        ids = runner.proc(text=[runner.render(a.prompt, len(imgs))], images=imgs, return_tensors="pt").input_ids[0].tolist()
    elif intern:
        ids = runner.tok(runner.render(a.prompt), add_special_tokens=False).input_ids
    else:
        ids = runner.proc(text=[runner.render(a.prompt, 0)], return_tensors="pt").input_ids[0].tolist()
    t_inst, span = positions(ids, tok, c)

    hook = Steer()
    decoder_layers(runner.model)[1][L - 1].register_forward_hook(hook)
    gen = (lambda: runner.generate(a.prompt, imgs)) if c == "image" else (lambda: runner.generate(a.prompt))

    print(f"\nmodel {m} | {c} request | layer {L} | {a.direction} x {a.strength:+g} | positions {a.positions}")
    print("prompt:", a.prompt, "\nimages:", a.images or "none")
    base = steered = None
    if not a.no_baseline:
        base = gen()[0]
        print("\n===== NOT STEERED =====\n" + base)
    if a.strength != 0:
        hook.v = torch.tensor(vec, dtype=torch.float32)
        hook.pos, hook.gen = ([t_inst], False) if a.positions == "one" else (span, True)
        hook.on = True
        steered = gen()[0]
        hook.on = False
        print(f"\n===== STEERED ({a.direction} {a.strength:+g}) =====\n" + steered)
    append_jsonl(a.out, [dict(timestamp=now_utc(), model=m, model_revision=revs[m]["sha"], input=c, prompt=a.prompt,
                              images=a.images, direction=a.direction, strength=a.strength, positions=a.positions,
                              layer=L, max_new=max_new, not_steered=base, steered=steered)])
    print(f"\nsaved to {a.out}")

if __name__ == "__main__":
    main()
