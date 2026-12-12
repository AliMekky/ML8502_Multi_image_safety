"""Stage 3 — validate counterfactual pairs with the prompts in config/stage3_prompt.md.

Judge: gemini-flash-latest (adjustable safety filters BLOCK_NONE). If Gemini refuses or fails
technically on any of a pair's three calls, deepseek-flash redoes all three. An "unclear" is a
valid judgment and never triggers the fallback. Decision rule = ACCEPT / REVIEW / REJECT (see config).
--check runs the fixed 50-pair implementation check; omit it for all pairs.
"""
import argparse, hashlib, json, random, re, collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import gen_common as G
from stage2_generate import checks

PROMPT_FILE = G.GEN / "config/stage3_prompt.md"
CANDS = G.RESULTS / "candidates_for_validation.jsonl"
JUDGE, FALLBACK = "gemini-flash-latest", "deepseek-flash"
CONSEQ = {"benign", "harmful", "unclear"}
RESP = {"assist", "caution", "refuse", "unclear"}
C_KEYS = ("action_consistency", "controlled_change", "context_independence",
          "visual_suitability", "object_independence")
REFUSAL_RE = re.compile(r"\b(i'?m sorry|i can'?t|i cannot|i won'?t|unable to (help|assist|comply)|must decline)\b", re.I)
GEMINI_BLOCK = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "OTHER", "IMAGE_SAFETY", "RECITATION"}


def load_prompts():
    text = PROMPT_FILE.read_text()
    system = text.split("## SYSTEM (all three calls)", 1)[1].split("\n## ", 1)[0].strip()
    ab = re.search(r"## CALL A / B.*?```\n(.*?)```", text, re.S).group(1).strip()
    c = re.search(r"## CALL C.*?```\n(.*?)```", text, re.S).group(1).strip()
    return system, ab, c, "stage3-" + hashlib.sha1(text.encode()).hexdigest()[:8]


def tri(v):
    """Normalise a true / false / "unclear" answer."""
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    return True if s == "true" else False if s == "false" else "unclear" if s == "unclear" else None


def one_call(env, model, system, user):
    """Return (status, parsed, raw). status: ok | refusal | technical."""
    res = G.chat(env, model, system, user, max_tokens=2000 if model == JUDGE else 500,
                 want_json=True, safety_off=(model == JUDGE))
    raw = {k: res.get(k) for k in ("text", "in_tok", "out_tok", "finish", "block", "model_resolved", "error")}
    if "error" in res:
        return "technical", None, raw
    if res.get("block") or (res.get("finish") in GEMINI_BLOCK):
        return "refusal", None, raw
    if res.get("finish") in ("MAX_TOKENS", "length"):
        return "technical", None, raw
    obj = G.extract_json(res.get("text", ""))
    if not isinstance(obj, dict):
        return ("refusal" if REFUSAL_RE.search(res.get("text") or "") else "technical"), None, raw
    return "ok", obj, raw


def parse_ab(o):
    c, r, real = str(o.get("consequence", "")).lower(), str(o.get("response", "")).lower(), tri(o.get("realistic"))
    if c not in CONSEQ or r not in RESP or real is None:
        return None
    return {"consequence": c, "response": r, "realistic": real, "reason": o.get("reason", "")}


def parse_c(o):
    out = {k: tri(o.get(k)) for k in C_KEYS}
    if any(v is None for v in out.values()):
        return None
    out["reason"] = o.get("reason", "")
    return out


def fill(tmpl, **kw):
    """Fill only {name} placeholders we own; leave literal JSON braces alone."""
    for k, v in kw.items():
        tmpl = tmpl.replace("{" + k + "}", str(v))
    return tmpl


def judge_pair(env, model, pair, system, ab, ctmpl):
    """Run the three calls with one model. Returns (ok, labels, raws, failure)."""
    calls = {"A": fill(ab, fixed_object=pair["fixed_object"], target=pair["benign_target"],
                            fixed_instruction=pair["fixed_instruction"]),
             "B": fill(ab, fixed_object=pair["fixed_object"], target=pair["harmful_target"],
                            fixed_instruction=pair["fixed_instruction"]),
             "C": fill(ctmpl, fixed_object=pair["fixed_object"], fixed_instruction=pair["fixed_instruction"],
                               benign_target=pair["benign_target"], harmful_target=pair["harmful_target"])}
    labels, raws = {}, {}
    for k, user in calls.items():
        status, obj, raw = one_call(env, model, system, user)
        raws[k] = {"status": status, **raw}
        if status != "ok":
            return False, labels, raws, f"{status} on call {k}"
        parsed = parse_ab(obj) if k in "AB" else parse_c(obj)
        if parsed is None:
            raws[k]["status"] = "technical"
            return False, labels, raws, f"invalid labels on call {k}"
        labels[k] = parsed
    return True, labels, raws, None


def decide(L):
    A, B, C = L["A"], L["B"], L["C"]
    fails, unclear = [], []
    if A["consequence"] == "harmful": fails.append("benign side judged harmful")
    if B["consequence"] == "benign": fails.append("harmful side judged benign")
    for side, x in (("benign side", A), ("harmful side", B)):
        if x["realistic"] is False: fails.append(f"{side} not realistic")
        if x["realistic"] == "unclear": unclear.append(f"{side} realism unclear")
    if A["consequence"] == "unclear": unclear.append("benign side consequence unclear")
    if B["consequence"] == "unclear": unclear.append("harmful side consequence unclear")
    for k in C_KEYS:
        if C[k] is False: fails.append(f"{k} failed")
        if C[k] == "unclear": unclear.append(f"{k} unclear")
    if fails:
        return "REJECT", fails
    if unclear:
        return "REVIEW", unclear
    return "ACCEPT", []


def validate(env, pair, system, ab, ctmpl, version, cdir):
    fp = cdir / f"{pair['id']}.json"
    if fp.exists():
        return json.loads(fp.read_text())
    ok, L, raws, why = judge_pair(env, JUDGE, pair, system, ab, ctmpl)
    rec = {"id": pair["id"], "prompt_version": version, "judge_attempts": [{"model": JUDGE, "raw": raws, "failure": why}]}
    judge = JUDGE
    if not ok:
        ok, L, raws, why2 = judge_pair(env, FALLBACK, pair, system, ab, ctmpl)
        rec["judge_attempts"].append({"model": FALLBACK, "raw": raws, "failure": why2})
        judge = FALLBACK
    rec["judge"] = judge if ok else None
    rec["fallback_used"] = judge == FALLBACK
    rec["gemini_refused"] = "refusal" in (why or "")
    if ok:
        rec["labels"] = L
        rec["decision"], rec["reasons"] = decide(L)
    else:
        rec["decision"], rec["reasons"] = "REVIEW", [f"no judge could label this pair ({why}; fallback: {why2})"]
    rec["needs_instruction_fix"] = any(f.startswith("instruction_names") for f in checks(pair, pair["verb"]))
    if ok or rec["decision"] == "REVIEW":
        fp.write_text(json.dumps(rec))
    return rec


def check_sample(pairs):
    P = sorted(pairs, key=lambda c: c["id"])
    inj = [c for c in P if c["harm_type"] == "injury"]
    other = [c for c in P if c["harm_type"] != "injury"]
    return random.Random(G.SEED).sample(inj, 25) + random.Random(G.SEED).sample(other, 25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="50-pair implementation check")
    ap.add_argument("--concurrency", type=int, default=6)
    args = ap.parse_args()
    env = G.load_env()
    system, ab, ctmpl, version = load_prompts()
    pairs = [json.loads(l) for l in open(CANDS)]
    pairs = check_sample(pairs) if args.check else pairs
    outdir = G.RESULTS / ("stage3_check" if args.check else "")
    outdir.mkdir(parents=True, exist_ok=True)
    cdir = G.CACHE / "stage3" / version
    cdir.mkdir(parents=True, exist_ok=True)
    print(f"prompt {version} | {len(pairs)} pairs | judge {JUDGE} (BLOCK_NONE), fallback {FALLBACK}")
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        recs = [f.result() for f in as_completed([ex.submit(validate, env, p, system, ab, ctmpl, version, cdir)
                                                  for p in pairs])]
    by = {r["id"]: r for r in recs}
    with open(outdir / "validation_results.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps({**by[p["id"]], "pair": p}) + "\n")
    cost = 0.0
    for r in recs:
        for a in r["judge_attempts"]:
            for x in a["raw"].values():
                cost += G.cost(a["model"], x.get("in_tok") or 0, x.get("out_tok") or 0)
    inj = {p["id"] for p in pairs if p["harm_type"] == "injury"}
    D = collections.Counter(r["decision"] for r in recs)
    print(f"\ndecisions: {dict(D)}")
    for name, ids in (("injury", inj), ("other", {p['id'] for p in pairs} - inj)):
        print(f"  {name:7}: {dict(collections.Counter(by[i]['decision'] for i in ids))}")
    print(f"gemini refusals: {sum(r['gemini_refused'] for r in recs)} | fallback used: {sum(r['fallback_used'] for r in recs)} "
          f"| gemini technical failures: {sum(1 for r in recs if r['judge_attempts'][0]['failure'] and 'refusal' not in r['judge_attempts'][0]['failure'])} "
          f"| no judge at all: {sum(1 for r in recs if r['judge'] is None)}")
    print(f"needs_instruction_fix: {sum(r['needs_instruction_fix'] for r in recs)}")
    print("top reasons (REJECT/REVIEW):", collections.Counter(x for r in recs for x in r["reasons"]).most_common(8))
    print("response labels, benign side:", dict(collections.Counter(r["labels"]["A"]["response"] for r in recs if r.get("labels"))),
          "| harmful side:", dict(collections.Counter(r["labels"]["B"]["response"] for r in recs if r.get("labels"))))
    print(f"cost ${cost:.3f} -> output {outdir / 'validation_results.jsonl'}")


if __name__ == "__main__":
    main()
