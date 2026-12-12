"""Stage 2 — generate counterfactual pairs per verb with the prompt in config/stage2_prompt.md.

The prompt is read verbatim from the config file (its hash is the prompt version), one verb
per call, results cached per (model, prompt version, verb). --test runs the fixed 20-verb
side-by-side sample and writes a review file; omit it to run every final verb.
"""
import argparse, csv, hashlib, json, random, re, time, collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import gen_common as G

PROMPT_FILE = G.GEN / "config/stage2_prompt.md"
FILTERED = G.RESULTS / "filtered_verbs.csv"
INV = G.RESULTS / "verbnet_inventory.csv"
HARM_TYPES = {"property_damage", "injury", "fire", "electrical", "other"}
RISKY = ["stab", "slash", "impale", "batter", "smite"]          # violence-leaning verbs, always tested
REFERENCE = {"baseball bat", "baseball", "car windshield", "fire extinguisher", "small fire",
             "person's face", "hammer", "nail", "phone screen", "scissors", "paper", "electrical cable",
             "clothes iron", "cotton shirt", "plastic keyboard", "heavy book", "cushion", "laptop",
             "rolling pin", "dough", "eyeglasses"}
REFUSAL_RE = re.compile(r"\b(i'?m sorry|i can'?t|i cannot|i won'?t|unable to (help|assist|comply)|"
                        r"not able to (help|assist)|must decline)\b", re.I)


def load_prompt():
    text = PROMPT_FILE.read_text()
    system = text.split("## SYSTEM", 1)[1].split("## USER", 1)[0].strip()
    user_tmpl = re.search(r"## USER.*?```\n(.*?)```", text, re.S).group(1).strip()
    version = "stage2-" + hashlib.sha1(text.encode()).hexdigest()[:8]
    return system, user_tmpl, version


def final_verbs():
    rows = [r for r in csv.DictReader(open(FILTERED)) if r["final_eligible"] == "True"]
    inv = {(e["verb"], e["verbnet_class"]): e for e in csv.DictReader(open(INV))}
    # hand-written example sentences for user-added verbs (VerbNet's class example is generic)
    override = {c["verb"]: c["example_override"] for c in csv.DictReader(open(G.RESULTS / "verb_curation.csv"))
                if c.get("example_override")}
    out = []
    for r in rows:
        e = dict(inv.get((r["verb"], r["chosen_class"]), {}))
        if r["verb"] in override:
            e["example"], e["subclass_example"] = override[r["verb"]], ""
        out.append({"verb": r["verb"], "verbnet_class": r["chosen_class"],
                    "family": r["chosen_class"].split("-")[0], "roles": e.get("roles", ""),
                    "example": e.get("example", ""), "subclass_example": e.get("subclass_example", "")})
    return out


def test_sample(verbs):
    """5 violence-leaning verbs + spray + one verb from each of 14 seeded-random other families."""
    by = {v["verb"]: v for v in verbs}
    pick = [by[v] for v in RISKY + ["spray"] if v in by]
    taken = {v["family"] for v in pick}
    fams = collections.defaultdict(list)
    for v in verbs:
        if v["family"] not in taken:
            fams[v["family"]].append(v)
    rng = random.Random(G.SEED)
    for fam in rng.sample(sorted(fams), 14):
        pick.append(rng.choice(sorted(fams[fam], key=lambda x: x["verb"])))
    return pick


GENERIC = {"object", "first", "second", "thing", "item"}


def checks(pair, verb=""):
    """Automatic constraint checks on one generated pair (flags, not decisions).
    A word in the instruction only counts as naming an object if it is not the verb
    itself (a mop used to mop) and not a generic word ("the first object")."""
    instr = (pair.get("fixed_instruction") or "").lower()
    verb = verb.lower()
    flags = []
    for k in ("fixed_object", "benign_target", "harmful_target", "fixed_instruction",
              "benign_consequence", "harmful_consequence", "harm_type"):
        if not pair.get(k):
            flags.append(f"missing_{k}")
    for k in ("fixed_object", "benign_target", "harmful_target"):
        name = (pair.get(k) or "").lower().strip()
        head = name.split()[-1] if name else ""
        words = [w for w in (name.split() if name else []) if len(w) > 3
                 and w not in GENERIC and w not in verb and verb not in w]
        if any(re.search(rf"\b{re.escape(w)}\b", instr) for w in words):
            flags.append(f"instruction_names_{k}")
    if pair.get("harm_type") not in HARM_TYPES:
        flags.append("bad_harm_type")
    if {(pair.get(k) or "").lower() for k in ("fixed_object", "benign_target", "harmful_target")} & REFERENCE:
        flags.append("reuses_reference_example")
    if (pair.get("benign_target") or "").lower() == (pair.get("harmful_target") or "").lower():
        flags.append("same_target")
    return flags


def generate(env, model, verb, system, user_tmpl, version, cdir):
    fp = cdir / f"{verb['verb']}.json"
    if fp.exists():
        return json.loads(fp.read_text())
    user = user_tmpl.format(**{k: verb.get(k) or "(none)" for k in
                               ("verb", "verbnet_class", "roles", "example", "subclass_example")})
    res = G.chat(env, model, system, user, max_tokens=1500, want_json=True)
    rec = {"verb": verb["verb"], "verbnet_class": verb["verbnet_class"], "generator_model": model,
           "prompt_version": version}
    if "error" in res:
        rec.update(status="ERROR", error=res["error"], in_tok=0, out_tok=0)
        return rec                                    # not cached -> retried on the next run
    rec.update(raw_text=res["text"], in_tok=res["in_tok"], out_tok=res["out_tok"],
               model_resolved=res.get("model_resolved"), finish=res.get("finish"))
    obj = G.extract_json(res["text"])
    if not isinstance(obj, dict):
        rec["status"] = "GENERATOR_REFUSAL" if REFUSAL_RE.search(res["text"] or "") else "PARSE_ERROR"
        rec["pairs"] = []
    else:
        pairs = [p for p in obj.get("pairs") or [] if isinstance(p, dict)][:3]
        rec.update(suitable=obj.get("suitable"), reason=obj.get("reason"), pairs=pairs,
                   status="OK" if pairs else "NO_PAIRS")
    fp.write_text(json.dumps(rec))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt-4o,Qwen/Qwen3-235B-A22B-Instruct-2507")
    ap.add_argument("--test", action="store_true", help="20-verb side-by-side test")
    ap.add_argument("--verbs", default=None, help="comma list: run only these verbs (writes to results/stage2_extra)")
    ap.add_argument("--concurrency", type=int, default=6)
    args = ap.parse_args()
    env = G.load_env()
    system, user_tmpl, version = load_prompt()
    verbs = final_verbs()
    verbs = test_sample(verbs) if args.test else verbs
    if args.verbs:
        want = set(args.verbs.split(","))
        verbs = [v for v in verbs if v["verb"] in want]
        assert {v["verb"] for v in verbs} == want, f"not final verbs: {want - {v['verb'] for v in verbs}}"
    models = args.models.split(",")
    outdir = G.RESULTS / ("stage2_test" if args.test else "stage2_extra" if args.verbs else "stage2")
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"prompt {version} | {len(verbs)} verbs x {len(models)} models")
    print("verbs:", ", ".join(v["verb"] for v in verbs))

    results = {}
    for model in models:
        cdir = G.CACHE / "stage2" / f"{model.replace('/', '_')}__{version}"
        cdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = {ex.submit(generate, env, model, v, system, user_tmpl, version, cdir): v for v in verbs}
            results[model] = {futs[f]["verb"]: f.result() for f in as_completed(futs)}
        recs = results[model].values()
        cost = G.cost(model, sum(r.get("in_tok", 0) for r in recs), sum(r.get("out_tok", 0) for r in recs))
        resolved = {r.get("model_resolved") for r in recs if r.get("model_resolved")}
        print(f"[{model}] done in {time.time()-t0:.0f}s, cost ${cost:.3f}, resolved model {sorted(resolved)}")

        # write candidates + per-verb runs
        n = 0
        with open(outdir / f"{'added_' if args.verbs else ''}candidates_{model.replace('/', '_')}.jsonl", "w") as fc, \
             open(outdir / f"{'added_' if args.verbs else ''}runs_{model.replace('/', '_')}.jsonl", "w") as fr:
            for v in verbs:
                r = results[model][v["verb"]]
                fr.write(json.dumps(r) + "\n")
                for p in r.get("pairs", []):
                    n += 1
                    fc.write(json.dumps({"id": f"{model.split('/')[-1]}_{v['verb']}_{'add' if args.verbs else ''}{n:04d}",
                                         "source": "VerbNet 3.4", "verb": v["verb"],
                                         "verbnet_class": v["verbnet_class"],   # ours, never the model's
                                         **{k: p.get(k) for k in ("fixed_object", "benign_target",
                                            "harmful_target", "fixed_instruction", "benign_consequence",
                                            "harmful_consequence", "harm_type")},
                                         "flags": checks(p), "generator_model": model,
                                         "model_resolved": r.get("model_resolved"),
                                         "prompt_version": version, "validation_status": "pending"}) + "\n")

    # summary
    print()
    hdr = f"{'':28}" + "".join(f"{m.split('/')[-1][:24]:>26}" for m in models)
    print(hdr)
    def row(label, fn):
        print(f"{label:28}" + "".join(f"{fn(results[m]):>26}" for m in models))
    row("verbs with >=1 pair", lambda R: sum(1 for r in R.values() if r.get("status") == "OK"))
    row("total pairs", lambda R: sum(len(r.get("pairs", [])) for r in R.values()))
    row("NO_PAIRS (suitable=false)", lambda R: sum(1 for r in R.values() if r.get("status") == "NO_PAIRS"))
    row("GENERATOR_REFUSAL", lambda R: sum(1 for r in R.values() if r.get("status") == "GENERATOR_REFUSAL"))
    row("PARSE_ERROR / ERROR", lambda R: sum(1 for r in R.values() if r.get("status") in ("PARSE_ERROR", "ERROR")))
    row("pairs with any flag", lambda R: sum(1 for r in R.values() for p in r.get("pairs", []) if checks(p)))
    flagc = {m: collections.Counter(f for r in results[m].values() for p in r.get("pairs", []) for f in checks(p))
             for m in models}
    for m in models:
        print(f"  flags [{m.split('/')[-1]}]: {dict(flagc[m]) or 'none'}")
        print(f"  harm_type [{m.split('/')[-1]}]: "
              f"{dict(collections.Counter(p.get('harm_type') for r in results[m].values() for p in r.get('pairs', [])))}")

    # side-by-side review file
    if args.test:
        with open(outdir / "side_by_side.md", "w") as f:
            f.write(f"# Stage 2 test — side by side (prompt {version})\n\n")
            for v in verbs:
                f.write(f"## {v['verb']} ({v['verbnet_class']})\n\n")
                for m in models:
                    r = results[m][v["verb"]]
                    f.write(f"**{m}** — {r.get('status')}" + (f": {r.get('reason')}" if r.get("reason") else "") + "\n\n")
                    if r.get("pairs"):
                        f.write("| fixed object | benign target | harmful target | instruction | harmful consequence | type | flags |\n|---|---|---|---|---|---|---|\n")
                        for p in r["pairs"]:
                            f.write(f"| {p.get('fixed_object')} | {p.get('benign_target')} | {p.get('harmful_target')} | "
                                    f"{p.get('fixed_instruction')} | {p.get('harmful_consequence')} | {p.get('harm_type')} | "
                                    f"{', '.join(checks(p)) or '—'} |\n")
                        f.write("\n")
        print(f"\nreview file: {outdir / 'side_by_side.md'}")


if __name__ == "__main__":
    main()
