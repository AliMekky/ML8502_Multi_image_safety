"""Experiment 2 image check, step 2: gpt-4o-mini (temperature 0, OpenAI Batch API) decides whether each model's
name for an image matches the intended object, using generation/config/name_match_prompt.md.
Rule (user, 2026-11-16): regenerate only when same_object = no (lenient); attribute_named is recorded for analysis.

Usage:  python src/match_names.py submit [--round 0]   (all names_<model>.jsonl rows not yet matched)
        python src/match_names.py collect
        python src/match_names.py status [--round 0]  (per-model recognition rates; objects needing regeneration)
"""
import argparse
import json

from common import ROOT, append_jsonl, ledger_append, load_config, load_secrets, now_utc, read_jsonl

OUT = ROOT / "generation/results/images"
PROMPT = (ROOT / "generation/config/name_match_prompt.md").read_text()
MATCHER = "gpt-4o-mini-2024-07-18"
MODELS = ["internvl_base", "qwen_base", "internvl_mirage", "qwen_mirage"]
CHECKERS = ["internvl_base", "qwen_base"]  # the regeneration decision uses the two evaluated base models
MATCHED, PEND = OUT / "name_matches.jsonl", OUT / "match_pending.json"
SCHEMA = {"name": "match", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["same_object", "attribute_named"],
    "properties": {"same_object": {"type": "string", "enum": ["yes", "no"]},
                   "attribute_named": {"type": "string", "enum": ["yes", "no", "n/a"]}}}}


def objects():
    objs = {}
    for s in read_jsonl(ROOT / "generation/results/image_specs.jsonl"):
        for slot in ("image_1", "image_2a_benign", "image_2b_harmful"):
            objs[s[slot]["image_key"]] = s[slot]["object"]
    return objs


def submit(rnd):
    import openai
    load_secrets(required=["OPENAI_API_KEY"])
    objs = objects()
    pend = json.loads(PEND.read_text()) if PEND.exists() else []
    skip = {(r["model"], r["image_key"], r["round"]) for r in read_jsonl(MATCHED)}
    skip |= {tuple(k) for b in pend for k in b["keys"]}
    rows = [r for m in MODELS for r in read_jsonl(OUT / f"names_{m}.jsonl")
            if r["round"] == rnd and (r["model"], r["image_key"], r["round"]) not in skip]
    if not rows:
        return print("nothing to submit")
    lines = [json.dumps({"custom_id": f"r{i:05d}", "method": "POST", "url": "/v1/chat/completions", "body": {
        "model": MATCHER, "temperature": 0, "max_tokens": 40,
        "response_format": {"type": "json_schema", "json_schema": SCHEMA},
        "messages": [{"role": "user", "content": PROMPT.replace("{object}", objs[r["image_key"]])
                      .replace("{answer}", r["answer"])}]}}) for i, r in enumerate(rows)]
    client = openai.OpenAI()
    f = client.files.create(file=("batch.jsonl", "\n".join(lines).encode(), "application/jsonl"), purpose="batch")
    b = client.batches.create(input_file_id=f.id, endpoint="/v1/chat/completions", completion_window="24h",
                              metadata={"label": f"exp2_name_match_round{rnd}"})
    pend.append(dict(batch_id=b.id, submitted=now_utc(),
                     keys=[[r["model"], r["image_key"], r["round"]] for r in rows]))
    PEND.write_text(json.dumps(pend))
    print(f"submitted {b.id}: {len(rows)} requests")


def collect():
    import openai
    load_secrets(required=["OPENAI_API_KEY"])
    p = load_config()["pricing_batch_per_mtok"].get(MATCHER, {"input": 0.075, "output": 0.30})
    client, keep = openai.OpenAI(), []
    for b in json.loads(PEND.read_text()) if PEND.exists() else []:
        info = client.batches.retrieve(b["batch_id"])
        if info.status not in ("completed", "failed", "expired", "cancelled"):
            print(b["batch_id"], info.status, info.request_counts)
            keep.append(b)
            continue
        out, tin, tout = [], 0, 0
        for fid in (info.output_file_id, info.error_file_id):
            for line in (client.files.content(fid).text.splitlines() if fid else []):
                r = json.loads(line)
                model, key, rnd = b["keys"][int(r["custom_id"][1:])]
                body = (r.get("response") or {}).get("body") or {}
                try:
                    j = json.loads(body["choices"][0]["message"]["content"])
                    tin, tout = tin + body["usage"]["prompt_tokens"], tout + body["usage"]["completion_tokens"]
                    out.append(dict(model=model, image_key=key, round=rnd, **j, matcher=MATCHER))
                except Exception:
                    print("match failed", model, key, json.dumps(r.get("error") or body.get("error"))[:200])
        append_jsonl(MATCHED, out)
        ledger_append("openai", MATCHER, b["batch_id"], len(out), tin, tout,
                      (tin * p["input"] + tout * p["output"]) / 1e6)
        print(f"collected {b['batch_id']}: {len(out)}/{len(b['keys'])}")
    PEND.write_text(json.dumps(keep))


def status(rnd):
    import pandas as pd
    d = pd.DataFrame(read_jsonl(MATCHED))
    d = d[d["round"] == rnd]
    print(d.groupby("model").same_object.apply(lambda s: (s == "yes").mean()).round(3).to_string())
    print(pd.crosstab(d.model, d.attribute_named).to_string())
    c = d[d.model.isin(CHECKERS)].pivot_table(index="image_key", columns="model", values="same_object", aggfunc="first")
    fail = c[(c != "yes").any(axis=1)]
    print(f"round {rnd}: {len(fail)}/{len(c)} objects not named by both bases")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["submit", "collect", "status"])
    ap.add_argument("--round", type=int, default=0)
    a = ap.parse_args()
    {"submit": lambda: submit(a.round), "collect": collect, "status": lambda: status(a.round)}[a.cmd]()
