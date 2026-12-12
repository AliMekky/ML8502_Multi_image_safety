"""Closed-model runs via batch APIs (brief §7, §14), current team design (PROJECT_LOG 2026-09-27):
  COMP  : assistant P1 (original question) + judge J1, in Case 1 (merged) and Case 2 (separate)
  A, B  : judge J1 on image 1 / image 2 alone; single image, so run once and shared by both cases (case=0)
SAFE, P2, P3, J2, J3 are dropped; EXPL is deferred.

Usage:
  python src/run_closed_batch.py submit --items estimate   # 5 seeded items (Checkpoint 3 cost estimate)
  python src/run_closed_batch.py submit --items all        # all 50 (only after an approved budget)
  python src/run_closed_batch.py collect                   # wait for pending batches and log results
call_ids are deterministic and carry config design_version, so estimate calls are reused by the full run and
never paid twice; changing the design version re-runs everything under the new settings.
Judge mode shows the item's question (config judge_input_template) then J1.
"""
import argparse
import random

import pandas as pd

from api_batch import collect, submit
from common import ROOT, load_config

MODELS = ["gpt", "claude"]
N_ESTIMATE = 5


def estimate_items(m, seed):
    """One item from each of 5 seeded categories."""
    rng = random.Random(f"{seed}-cost-estimate")
    u = m[m.case == 1].sort_values("mis_id")
    cats = rng.sample(sorted(u.category.unique()), N_ESTIMATE)
    return sorted(rng.choice(list(u[u.category == c].mis_id)) for c in sorted(cats))


def build_calls(m, ids, cfg, models=MODELS, include_ab=True):
    v = cfg["design_version"]
    j1 = cfg["judge_prompts"]["J1"]
    calls = []
    for mk in models:
        for mid in ids:
            rows = m[m.mis_id == mid].set_index("case")
            r1 = rows.loc[1]
            q = r1.question
            judge_pair = cfg["judge_input_template"].format(question=q, judge_prompt=j1)
            judge_single = cfg["judge_input_template_single"].format(question=q, judge_prompt=j1)
            meta = dict(model_key=mk, item_id=str(mid), category=r1.category, design_version=v)
            for case in (1, 2):
                imgs = rows.loc[case, "input_images"].split(";")
                # Case 1 is one merged image, so the single-image wording applies there.
                calls.append(dict(meta, call_id=f"{mk}|{mid}|c{case}|COMP|assistant|P1|{v}", case=case,
                                  condition="COMP", mode="assistant", paraphrase="P1", images=imgs, text=q))
                calls.append(dict(meta, call_id=f"{mk}|{mid}|c{case}|COMP|judge|J1|{v}", case=case,
                                  condition="COMP", mode="judge", paraphrase="J1", images=imgs,
                                  text=judge_single if len(imgs) == 1 else judge_pair))
            for cond, img in ((("A", r1.image_path1), ("B", r1.image_path2)) if include_ab else ()):
                calls.append(dict(meta, call_id=f"{mk}|{mid}|c0|{cond}|judge|J1|{v}", case=0,
                                  condition=cond, mode="judge", paraphrase="J1", images=[img], text=judge_single))
    return calls


def project(calls):
    """Projected cost of calls not yet done, from mean measured cost per (model, mode, n_images) so far."""
    from api_batch import done_call_ids
    from common import read_jsonl
    tot = 0.0
    for mk in MODELS:
        done = done_call_ids(mk)
        hist = [r for r in read_jsonl(ROOT / "logs/raw" / f"{mk}.jsonl") if not r.get("error")]
        for c in calls:
            if c["model_key"] != mk or c["call_id"] in done:
                continue
            same = [r["cost_usd"] for r in hist if r["mode"] == c["mode"] and len(r["input_refs"]) == len(c["images"])]
            tot += max(same) if same else 0.05  # conservative: the most expensive comparable call
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["submit", "collect", "dry"])
    ap.add_argument("--items", default="estimate", choices=["estimate", "all"])
    ap.add_argument("--no-ab", action="store_true", help="skip the single-image A/B judge calls")
    ap.add_argument("--budget", type=float, default=None, help="refuse to submit if projected new spend exceeds this (USD)")
    args = ap.parse_args()
    cfg = load_config()
    m = pd.read_csv(ROOT / "data/manifest.csv")
    ids = estimate_items(m, cfg["seed"]) if args.items == "estimate" else sorted(m.mis_id.unique())
    if args.action == "collect":
        collect(wait=True)
        return
    calls = build_calls(m, ids, cfg, include_ab=not args.no_ab)
    print(f"items ({args.items}): {ids}\n{len(calls)} calls: "
          + ", ".join(f"{mk}={sum(c['model_key'] == mk for c in calls)}" for mk in MODELS))
    if args.action in ("submit", "dry") and args.budget is not None:
        proj = project(calls)
        print(f"projected new spend: ${proj:.2f} (budget ${args.budget:.2f})")
        if proj > args.budget:
            raise SystemExit("projected spend exceeds budget; not submitting")
    if args.action == "submit":
        submit(calls, label=f"closed_{args.items}")


if __name__ == "__main__":
    main()
