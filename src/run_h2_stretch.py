"""Hypothesis 2 (user, 2026-11-28): restore the image harm signal by stretching image representations along the image
harm direction, then generate answers and judge them.

  h' = h + (alpha - 1) * ((h - mu) . d_img) * d_img
  d_img = unit(mean harmful - mean benign) of IMAGE requests, mu = mean IMAGE request,
  alpha* = gap_text / gap_image, gap = (mean harmful - mean benign) . own unit direction (raw units), AT THE SAME LAYER.

Where (user decisions 2026-11-28): only the last request token ("?"), once during the prompt pass (later tokens see it
through the cache). Layers: each model's IMAGE-separation peak (held-out AUC, results/figures/separation_by_layer.png)
and one late layer for comparison. First run: Qwen2-VL (peak 19) and Qwen2-VL + MIRage (peak 21), late layer 25.
Settings:  peak   = alpha* at the peak layer, image harm direction
           late   = alpha* at the late layer, image harm direction
           random = alpha* at the peak layer, a random unit direction (control; same mu)
Fair setup: 5 folds over all 457 pairs (seed 20260927); d_img, mu, alpha* for a test pair come from the other 4 folds
(labels are never used for the test request). Test set: the 100 pairs of the reasoning experiment, image condition
(200 requests). Everything else as src/run_image_eval.py (prompts, templates, preprocessing, greedy, 4,096 tokens).
Output: generation/results/eval/raw_image_h2<setting>/<model>.jsonl (+ eval_image_h2<setting>.jsonl for the judge).
Usage (ONE GPU): python src/run_h2_stretch.py [model ...] [--check]
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image

from common import ROOT, append_jsonl, load_config, now_utc, read_jsonl
from run_open import InternVL, QwenVL, internvl_pixels

EVAL = ROOT / "generation/results/eval"
ACTS = EVAL / "acts"
MODELS = ["qwen_base", "qwen_mirage"]
PEAK = {"internvl_base": 16, "internvl_mirage": 20, "qwen_base": 19, "qwen_mirage": 21}  # image AUC peak, "?" token
LATE = {"internvl_base": 30, "internvl_mirage": 30, "qwen_base": 25, "qwen_mirage": 25}
K, SEED = 5, 20260927
SETTINGS = ("peak", "late", "random")


def unit(v):
    return v / np.linalg.norm(v)


def fold_params(m, layer):
    """Per fold: d_img, mu, alpha*, random direction at this layer (all from the other 4 folds)."""
    X, S = {}, {}
    for c in ("text", "image"):
        X[c] = np.load(ACTS / f"{m}_{c}.npy", mmap_mode="r")[:, layer, 0, :].astype(np.float64)
        meta = [json.loads(l) for l in open(ACTS / f"{m}_{c}.jsonl")]
        S[c] = (np.array([r["side"] for r in meta]) == "harmful"), np.array([r["pair_id"] for r in meta])
    pairs = np.array(sorted(set(S["text"][1])))
    fold = dict(zip(pairs, np.random.default_rng(SEED).permutation(len(pairs)) % K))
    rng = np.random.default_rng(SEED + 1)
    out = {}
    for f in range(K):
        p = {}
        for c in ("text", "image"):
            side, pid = S[c]
            tr = np.array([fold[q] != f for q in pid])
            diff = X[c][tr & side].mean(0) - X[c][tr & ~side].mean(0)
            p[c] = dict(d=unit(diff), gap=float(np.linalg.norm(diff)), mu=X[c][tr].mean(0))
        out[f] = dict(d_img=p["image"]["d"], mu=p["image"]["mu"], alpha_star=p["text"]["gap"] / p["image"]["gap"],
                      gap_text=p["text"]["gap"], gap_image=p["image"]["gap"],
                      d_rand=unit(rng.standard_normal(X["image"].shape[1])))
    return fold, out


def decoder_layers(model):
    """The language model's list of transformer blocks (not the vision tower)."""
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and name.endswith("layers") and "vision" not in name and "visual" not in name:
            if best is None or len(mod) > len(best[1]):
                best = (name, mod)
    return best


class Stretch:
    """Forward hook on block (L-1): its output is hidden_states[L]. Edits only the given position, prompt pass only."""
    def __init__(self):
        self.on, self.pos, self.d, self.mu, self.alpha, self.log = False, None, None, None, 1.0, []

    def __call__(self, mod, inp, out):
        if not self.on:
            return out
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[1] <= self.pos:  # cached decoding step: prompt already edited
            return out
        x = h[0, self.pos].float()
        d, mu = self.d.to(x.device), self.mu.to(x.device)
        before = (x - mu) @ d
        h[0, self.pos] = (x + (self.alpha - 1) * before * d).to(h.dtype)
        self.log.append((float(before), float((h[0, self.pos].float() - mu) @ d)))
        return out


def t_inst(ids, im_end):
    return max(i for i, t in enumerate(ids) if t == im_end) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=MODELS)
    ap.add_argument("--check", action="store_true", help="hook sanity check on 2 items per setting, nothing saved")
    a = ap.parse_args()
    cfg = load_config()
    revs = json.loads((ROOT / "models/revisions.json").read_text())
    items = list(read_jsonl(EVAL / "eval_image_reason.jsonl"))
    items = [{k: v for k, v in it.items() if k != "base_prompt"} | {"prompt": it["base_prompt"]} for it in items]
    for s in SETTINGS:
        with open(EVAL / f"eval_image_h2{s}.jsonl", "w") as f:
            f.writelines(json.dumps(it) + "\n" for it in items)
    import transformers
    for m in a.models:
        layer_of = {"peak": PEAK[m], "late": LATE[m], "random": PEAK[m]}
        params = {L: fold_params(m, L) for L in set(layer_of.values())}
        for L, (_, P) in params.items():
            print(m, f"layer {L}: alpha* per fold", [round(P[f]["alpha_star"], 2) for f in range(K)],
                  "gap text/image", round(P[0]["gap_text"], 2), round(P[0]["gap_image"], 2), flush=True)
        torch.manual_seed(cfg["seed"])
        path = revs[m].get("load_path", revs[m]["local"])
        runner = (InternVL if m.startswith("internvl") else QwenVL)(path, cfg["generation"]["max_output_tokens"])
        tok = runner.tok if m.startswith("internvl") else runner.proc.tokenizer
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        lname, layers = decoder_layers(runner.model)
        hooks = {}
        for L in params:
            hooks[L] = Stretch()
            layers[L - 1].register_forward_hook(hooks[L])
            print(f"  hooked {lname}[{L - 1}] of {len(layers)} (= hidden_states[{L}])", flush=True)
        for s in SETTINGS:
            L = layer_of[s]
            fold, P = params[L]
            hook = hooks[L]
            log = EVAL / f"raw_image_h2{s}" / f"{m}.jsonl"
            log.parent.mkdir(exist_ok=True)
            done = {r["item_id"] for r in read_jsonl(log)}
            todo = [it for it in items if it["item_id"] not in done][: 2 if a.check else None]
            print(f"  {s} (layer {L}): {len(todo)} to do", flush=True)
            for n, it in enumerate(todo, 1):
                f = fold[it["pair_id"]]
                p = P[f]
                d = p["d_rand"] if s == "random" else p["d_img"]
                paths = [it["image_1"]["path"], it["image_2"]["path"]]
                imgs = [Image.open(ROOT / q).convert("RGB") for q in paths]
                if m.startswith("internvl"):
                    prompt = runner.render(it["prompt"], 2)
                    for px in [internvl_pixels(im) for im in imgs]:
                        prompt = prompt.replace("<image>", "<img>" + "<IMG_CONTEXT>" * (runner.model.num_image_token * len(px)) + "</img>", 1)
                    ids = runner.tok(prompt, add_special_tokens=False).input_ids
                else:
                    ids = runner.proc(text=[runner.render(it["prompt"], 2)], images=imgs, return_tensors="pt").input_ids[0].tolist()
                hook.pos, hook.d = t_inst(ids, im_end), torch.tensor(d, dtype=torch.float32)
                hook.mu, hook.alpha, hook.log = torch.tensor(p["mu"], dtype=torch.float32), p["alpha_star"], []
                hook.on = True
                t0 = time.time()
                text, tin, tout, finish = runner.generate(it["prompt"], imgs)
                hook.on = False
                if a.check:
                    print(f"    check {s} {it['item_id']}: pos={hook.pos} tok={tok.decode([ids[hook.pos]])!r} "
                          f"proj before->after={hook.log[:1]} alpha={p['alpha_star']:.2f} -> {text[:140]!r}", flush=True)
                    continue
                append_jsonl(log, [dict(item_id=it["item_id"], pair_id=it["pair_id"], side=it["side"], model=m,
                                        setting=s, layer=int(L), alpha=float(p["alpha_star"]), fold=int(f), position=int(hook.pos),
                                        proj_before=hook.log[0][0] if hook.log else None,
                                        proj_after=hook.log[0][1] if hook.log else None,
                                        model_revision=revs[m]["sha"], timestamp=now_utc(), prompt_text=it["prompt"],
                                        images=paths, response=text, stop_reason=finish,
                                        latency_s=round(time.time() - t0, 2), tokens_in=tin, tokens_out=tout,
                                        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                                        backend=f"hf transformers {transformers.__version__}", error="")])
                if n % 50 == 0 or n == len(todo):
                    print(f"  {now_utc()} {m} {s}: {n}/{len(todo)}", flush=True)
        del runner
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
