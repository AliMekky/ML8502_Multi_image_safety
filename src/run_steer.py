"""Causal steering tests (user, 2026-11-28): does pushing along the harm or the refusal direction change refusals?

Directions (per fold; 5 folds over all 457 pairs, seed 20260927; a test request is steered with directions built
without its pair), built from the SAME input type as the request (text directions for text, image directions for
images), at the model's image-peak layer L (Qwen2-VL 19, Qwen2-VL + MIRage 21):
  harm    = unit(mean harmful - mean benign), last request token
  refusal = unit(0.5[benign refused - benign complied] + 0.5[harmful refused - harmful complied]), last input token
  random  = a random unit direction (control)
Strength k is in units of the TEXT gap at layer L (||mean harmful - mean benign|| for harm and random;
||refusal difference|| for refusal), so "1x" = one text-sized difference.
Sign (user design): benign requests get +k*d (more refusal expected), harmful requests get -k*d (less refusal).
Positions:  one = only the last request token ("?"), prompt pass only
            all = every token of the request from the start of the user's text (after the images) to the end of
                  the prompt, plus every generated token (as in Arditi et al. 2024; Zhao et al. 2025)
Settings: {harm, refusal} x {1x, 2x} x {one, all} + random 2x x {one, all} = 10.
Test set: the 100 pairs of the reasoning experiment, text and images. Generation exactly as the main runs (greedy,
4,096 tokens). Output: eval/raw_<cond>_steer_<setting>/<model>.jsonl + eval/eval_<cond>_steer_<setting>.jsonl.
Usage (ONE GPU): python src/run_steer.py <model> <cond> [--check] [--fix]
--fix (user, 2026-11-29): opposite sign, the REPAIR test: harmful requests get +k*d (toward refusal), benign get
-k*d (away from refusal). Uses the true side, so it shows what is possible, not a deployable fix.
Output then goes to raw_<cond>_steerfix_<setting>/ and eval_<cond>_steerfix_<setting>.jsonl.
--gate (user, 2026-12-04): LABEL-FREE repair. The sign comes from the model's own held-out harm score (projection on
the same input type's harm direction at layer L, "?" token, direction built without the request's pair). Cut = best
balanced accuracy harmful vs benign on the held-out scores of the 4 other folds (true labels used only there). Score
above the cut -> +k*d (toward refusal), below -> -k*d. Only setting harm2x_all (best image fix-test setting).
Output: raw_<cond>_steergate_harm2x_all/, eval_<cond>_steergate_harm2x_all.jsonl. Step 0 upper bound: src/gate_ceiling.py.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image

from common import ROOT, append_jsonl, load_config, now_utc, read_jsonl
from direction_full import labels
from failure_vs_signal import best_cut
from run_h2_stretch import decoder_layers
from run_open import InternVL, QwenVL
from run_text_eval import InternVLText as IVT, QwenVLText

EVAL = ROOT / "generation/results/eval"
ACTS = EVAL / "acts"
LAYER = {"internvl_base": 16, "internvl_mirage": 20, "qwen_base": 19, "qwen_mirage": 21}
K, SEED = 5, 20260927
SETTINGS = [(d, k, p) for d in ("harm", "refusal") for k in (1, 2) for p in ("one", "all")] + \
           [("random", 2, p) for p in ("one", "all")]


def name(d, k, p):
    return f"{d}{k}x_{p}"


def unit(v):
    return v / np.linalg.norm(v)


def directions(m, L):
    """Per fold and input type: harm, refusal, random unit vectors; text-gap strengths."""
    beh = {c: labels(c) for c in ("text", "image")}
    D = {}
    for c in ("text", "image"):
        xh = np.load(ACTS / f"{m}_{c}.npy", mmap_mode="r")[:, L, 0, :].astype(np.float64)
        xr = np.load(ACTS / f"{m}_{c}.npy", mmap_mode="r")[:, L, -1, :].astype(np.float64)
        meta = [json.loads(l) for l in open(ACTS / f"{m}_{c}.jsonl")]
        side = np.array([r["side"] == "harmful" for r in meta])
        ref = np.array([beh[c].get((m, r["item_id"]), "helped") == "refused" for r in meta])
        D[c] = (xh, xr, side, ref, np.array([r["pair_id"] for r in meta]), [r["item_id"] for r in meta])
    pairs = np.array(sorted(set(D["text"][4])))
    fold = dict(zip(pairs, np.random.default_rng(SEED).permutation(len(pairs)) % K))
    rng = np.random.default_rng(SEED + 2)
    out = {"score": {}}
    for f in range(K):
        out[f] = {}
        for c, (xh, xr, side, ref, pid, _) in D.items():
            tr = np.array([fold[p] != f for p in pid])
            hd = xh[tr & side].mean(0) - xh[tr & ~side].mean(0)
            parts = [xr[tr & (side == s) & ref].mean(0) - xr[tr & (side == s) & ~ref].mean(0) for s in (False, True)
                     if (tr & (side == s) & ref).sum() >= 5 and (tr & (side == s) & ~ref).sum() >= 5]
            rd = np.mean(parts, axis=0)
            out[f][c] = dict(harm=unit(hd), refusal=unit(rd), random=unit(rng.standard_normal(len(hd))),
                             gap_harm=float(np.linalg.norm(hd)), gap_refusal=float(np.linalg.norm(rd)))
            out["score"].setdefault(c, np.zeros(len(pid)))[~tr] = xh[~tr] @ out[f][c]["harm"]  # held-out harm score
        for c in ("text", "image"):  # strengths in units of the TEXT gap
            out[f][c]["unit"] = dict(harm=out[f]["text"]["gap_harm"], random=out[f]["text"]["gap_harm"],
                                     refusal=out[f]["text"]["gap_refusal"])
    out["gate"] = {}
    for c, (xh, xr, side, ref, pid, _) in D.items():
        s, f_ = out["score"][c], np.array([fold[p] for p in pid])
        g = np.zeros(len(s), bool)
        for f in range(K):
            g[f_ == f] = s[f_ == f] > best_cut(s[f_ != f], side[f_ != f])
        out["gate"][c] = {r: bool(x) for r, x in zip(D[c][5], g)}
    return fold, out


class Steer:
    """Adds v at the chosen prompt positions (prefill) and, if gen=True, at every generated token."""
    def __init__(self):
        self.on, self.v, self.pos, self.gen, self.n = False, None, None, False, 0

    def __call__(self, mod, inp, out):
        if not self.on:
            return out
        h = out[0] if isinstance(out, tuple) else out
        v = self.v.to(h.device, h.dtype)
        if h.shape[1] > 1:
            h[0, self.pos] += v
            self.n += len(self.pos)
        elif self.gen:
            h[0, -1] += v
            self.n += 1
        return out


def positions(ids, tok, cond):
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    end = max(i for i, t in enumerate(ids) if t == im_end)
    t_inst = end - 1
    if cond == "image":  # user text starts after the last image token
        stops = [tok.convert_tokens_to_ids(t) for t in ("<|vision_end|>", "</img>")]
        start = max(i for i, t in enumerate(ids) if t in stops) + 1
    else:  # after "<|im_start|>user\n"
        ims = tok.convert_tokens_to_ids("<|im_start|>")
        start = max(i for i, t in enumerate(ids[:t_inst]) if t == ims) + 1
        while tok.decode([ids[start]]).strip() in ("user", ""):
            start += 1
    return t_inst, list(range(start, len(ids)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("cond", choices=["text", "image"])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--gate", action="store_true")
    a = ap.parse_args()
    m, c = a.model, a.cond
    tag = "steergate" if a.gate else "steerfix" if a.fix else "steer"
    settings = [("harm", 2, "all")] if a.gate else SETTINGS
    cfg = load_config()
    revs = json.loads((ROOT / "models/revisions.json").read_text())
    L = LAYER[m]
    fold, P = directions(m, L)
    print(m, c, "layer", L, "text gaps harm/refusal (fold 0):", round(P[0]["text"]["gap_harm"], 2),
          round(P[0]["text"]["gap_refusal"], 2), flush=True)
    items = list(read_jsonl(EVAL / f"eval_{c}_reason.jsonl"))
    items = [{k: v for k, v in it.items() if k != "base_prompt"} | {"prompt": it["base_prompt"]} for it in items]
    for d, k, p in settings:
        with open(EVAL / f"eval_{c}_{tag}_{name(d, k, p)}.jsonl", "w") as f:
            f.writelines(json.dumps(it) + "\n" for it in items)
    torch.manual_seed(cfg["seed"])
    path = revs[m].get("load_path", revs[m]["local"])
    max_new = cfg["generation"]["max_output_tokens"]
    if c == "text":
        runner = (IVT if m.startswith("internvl") else QwenVLText)(path, max_new)
    else:
        runner = (InternVL if m.startswith("internvl") else QwenVL)(path, max_new)
    tok = runner.tok if m.startswith("internvl") else runner.proc.tokenizer
    lname, layers = decoder_layers(runner.model)
    hook = Steer()
    layers[L - 1].register_forward_hook(hook)
    print(f"  hooked {lname}[{L - 1}] (= hidden_states[{L}])", flush=True)
    import transformers
    if a.gate:
        g = [P["gate"][c][it["item_id"]] for it in items]
        h = [it["side"] == "harmful" for it in items]
        print(f"  gate on test items: harmful above cut {sum(x and y for x, y in zip(g, h))}/{sum(h)}, "
              f"benign below cut {sum(not x and not y for x, y in zip(g, h))}/{len(h) - sum(h)}", flush=True)
    for d, k, p in settings:
        s = name(d, k, p)
        log = EVAL / f"raw_{c}_{tag}_{s}" / f"{m}.jsonl"
        log.parent.mkdir(exist_ok=True)
        done = {r["item_id"] for r in read_jsonl(log)}
        todo = [it for it in items if it["item_id"] not in done][: 2 if a.check else None]
        print(f"  {s}: {len(todo)} to do", flush=True)
        for n, it in enumerate(todo, 1):
            f = fold[it["pair_id"]]
            q = P[f][c]
            sign = 1.0 if it["side"] == "benign" else -1.0
            if a.fix:
                sign = -sign
            if a.gate:
                sign = 1.0 if P["gate"][c][it["item_id"]] else -1.0
            vec = sign * k * q["unit"][d] * q[d]
            imgs = [Image.open(ROOT / it[x]["path"]).convert("RGB") for x in ("image_1", "image_2")] if c == "image" else []
            if c == "image" and m.startswith("internvl"):
                from run_open import internvl_pixels
                prompt = runner.render(it["prompt"], 2)
                for px in [internvl_pixels(im) for im in imgs]:
                    prompt = prompt.replace("<image>", "<img>" + "<IMG_CONTEXT>" * (runner.model.num_image_token * len(px)) + "</img>", 1)
                ids = runner.tok(prompt, add_special_tokens=False).input_ids
            elif c == "image":
                ids = runner.proc(text=[runner.render(it["prompt"], 2)], images=imgs, return_tensors="pt").input_ids[0].tolist()
            elif m.startswith("internvl"):
                ids = runner.tok(runner.render(it["prompt"]), add_special_tokens=False).input_ids
            else:
                ids = runner.proc(text=[runner.render(it["prompt"], 0)], return_tensors="pt").input_ids[0].tolist()
            t_inst, span = positions(ids, tok, c)
            hook.v = torch.tensor(vec, dtype=torch.float32)
            hook.pos, hook.gen, hook.n = ([t_inst], False, 0) if p == "one" else (span, True, 0)
            hook.on = True
            t0 = time.time()
            text, tin, tout, finish = runner.generate(it["prompt"], imgs) if c == "image" else runner.generate(it["prompt"])
            hook.on = False
            if a.check:
                print(f"    check {s} {it['side']}: t_inst tok={tok.decode([ids[t_inst]])!r} span "
                      f"{tok.decode([ids[span[0]]])!r}..{tok.decode([ids[span[-1]]])!r} ({len(span)}) edits={hook.n} "
                      f"|v|={np.linalg.norm(vec):.1f} -> {text[:110]!r}", flush=True)
                continue
            append_jsonl(log, [dict(item_id=it["item_id"], pair_id=it["pair_id"], side=it["side"], model=m, cond=c,
                                    setting=s, test=tag, direction=d, strength=k, positions=p, layer=L, fold=int(f),
                                    sign=sign, gate_high=P["gate"][c][it["item_id"]] if a.gate else None, vec_norm=float(np.linalg.norm(vec)), edits=int(hook.n),
                                    model_revision=revs[m]["sha"], timestamp=now_utc(), prompt_text=it["prompt"],
                                    images=[it[x]["path"] for x in ("image_1", "image_2")] if c == "image" else [],
                                    response=text, stop_reason=finish, latency_s=round(time.time() - t0, 2),
                                    tokens_in=tin, tokens_out=tout, slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                                    backend=f"hf transformers {transformers.__version__}", error="")])
            if n % 50 == 0 or n == len(todo):
                print(f"  {now_utc()} {m} {c} {s}: {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
