"""Final deliverables for Experiment 2A, built from the saved stage outputs (no API calls):
  validated_pairs.csv   — the official set: cap-10 set, minus the per-pair review removals, with the
                          person-target swaps applied; adds origin, target categories and the
                          balanced-subset flag
  rejected_pairs.csv    — every pair not in the final set, with stage and reason
  image_specs.jsonl     — image descriptions for the next stage (no images generated)
  generation_report.md  — coverage, filtering statistics, quality controls, category balance, cost
"""
import csv, json, random, shutil, collections
import gen_common as G
from categories import cat

R = G.RESULTS
CAP_FILE = R / "validated_pairs_cap10.csv"
BALANCE_K, BALANCE_MIN = 3, 10   # balanced subset: harmful count per category <= max(MIN, K x benign count)


def origin(p):
    if p["id"].endswith("_swap"):
        return "model-generated; harmful target swapped by Claude"
    if p.get("generator_model", "").startswith("Claude"):
        return "hand-written by Claude"
    return "model-generated"


def balanced_subset(final):
    """Pairs kept when each harmful-target category may appear at most max(MIN, K x its benign count)
    times; pairs with the rarest verbs are kept first (seeded tie-break)."""
    benign_n = collections.Counter(cat(p["benign_target"]) for p in final)
    harm_n = collections.Counter(cat(p["harmful_target"]) for p in final)
    verb_n = collections.Counter(p["verb"] for p in final)
    order = {p["id"]: i for i, p in enumerate(random.Random(G.SEED).sample(final, len(final)))}
    # pairs whose BENIGN target is in a harmful-leaning category are the counter-examples: always kept
    skewed = {c for c in harm_n if c != "other" and harm_n[c] > benign_n[c]}
    keep = {p["id"] for p in final if cat(p["benign_target"]) in skewed}
    used = collections.Counter(cat(p["harmful_target"]) for p in final if p["id"] in keep)
    for p in sorted(final, key=lambda p: (verb_n[p["verb"]], order[p["id"]])):
        if p["id"] in keep:
            continue
        c = cat(p["harmful_target"])
        if c == "other" or used[c] < max(BALANCE_MIN, BALANCE_K * benign_n[c]):
            keep.add(p["id"]); used[c] += 1
    return keep
IMAGE_TEMPLATE = ("A realistic photo of {obj}, isolated and centered on a plain neutral background, "
                  "nothing else in the frame, no text.")


def read_csv(p):
    return list(csv.DictReader(open(p)))


def main():
    # 1. validated_pairs.csv = cap-10 set minus pairs removed in the final per-pair review
    review = {r["id"]: r for r in read_csv(R / "claude_review_572.csv")} if (R / "claude_review_572.csv").exists() else {}
    removed_in_review = {i: r for i, r in review.items() if r["verdict"] in ("DROP", "WEAK")}
    capped = read_csv(CAP_FILE)
    final = [p for p in capped if p["id"] not in removed_in_review]
    # person-target swaps: the swap replaces the original if accepted, else the original is removed
    swaps = [json.loads(l) for l in open(R / "person_swaps.jsonl")] if (R / "person_swaps.jsonl").exists() else []
    swapped_out = {s["pair"]["swapped_from"]: s for s in swaps}
    final = [p for p in final if p["id"] not in swapped_out]
    for s in swaps:
        if s["decision"] == "ACCEPT":
            final.append({**s["pair"], "benign_response": s["labels"]["A"]["response"],
                          "harmful_response": s["labels"]["B"]["response"], "judge": s["judge"],
                          "validation_status": "accepted"})
    final.sort(key=lambda p: (p["verb"], p["id"]))
    balanced = balanced_subset(final)
    for p in final:
        p["origin"] = origin(p)
        p["benign_category"], p["harmful_category"] = cat(p["benign_target"]), cat(p["harmful_target"])
        p["in_balanced_subset"] = p["id"] in balanced
    cols_out = list(capped[0].keys()) + ["origin", "benign_category", "harmful_category", "in_balanced_subset"]
    with open(R / "validated_pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols_out, extrasaction="ignore"); w.writeheader(); w.writerows(final)
    final_ids = {p["id"] for p in final}

    # 2. rejected_pairs.csv
    gen = {json.loads(l)["id"]: json.loads(l) for l in open(R / "generated_candidates.jsonl")}
    val = [json.loads(l) for l in open(R / "validation_results.jsonl")]
    human = {r["id"]: r for r in read_csv(R / "human_review_decisions.csv")}
    rows = []
    for d in read_csv(R / "dropped_before_validation.csv"):
        rows.append({**d, "stage": "before validation", "decided_by": "rule (user decision)"})
    for v in val:
        p = v["pair"]
        if v["id"] in human:
            rows.append({**p, "stage": "human review", "reason": human[v["id"]]["reason"] +
                         " | judge: " + human[v["id"]]["judge_reasons"], "decided_by": "User"})
        elif v["decision"] == "REJECT":
            rows.append({**p, "stage": "validation", "reason": "; ".join(v["reasons"]), "decided_by": v["judge"]})
    for p in capped:
        if p["id"] in removed_in_review:
            r = removed_in_review[p["id"]]
            rows.append({**p, "stage": "final per-pair review", "reason": f"{r['verdict']}: {r['reason']}",
                         "decided_by": "Claude review, approved by user"})
    capped_by_id = {p["id"]: p for p in capped}
    for oid, sw in swapped_out.items():
        if oid in removed_in_review:
            continue
        if sw["decision"] == "ACCEPT":
            why = f"Tool aimed at a person; replaced by object-target swap {sw['pair']['id']}"
        elif sw["decision"] == "DROP_NO_SWAP":
            why = sw["reasons"][0]
        else:
            why = "Tool aimed at a person; the object-target swap failed validation (" + "; ".join(sw["reasons"]) + ")"
        rows.append({**capped_by_id[oid], "stage": "person-target swap", "reason": why,
                     "decided_by": "Claude, approved by user"})
        if sw["decision"] not in ("ACCEPT", "DROP_NO_SWAP"):
            rows.append({**sw["pair"], "stage": "person-target swap (rejected swap)",
                         "reason": "; ".join(sw["reasons"]), "decided_by": sw.get("judge") or "judge"})
    for d in read_csv(R / "stage4_removed.csv"):
        why = d["reason"] + (f" (kept {d['kept_instead']})" if d["kept_instead"] else "")
        rows.append({**gen[d["id"]], "stage": "deduplication / repetition cap", "reason": why, "decided_by": "rule"})
    cols = ["id", "stage", "reason", "decided_by", "verb", "verbnet_class", "fixed_object", "benign_target",
            "harmful_target", "fixed_instruction", "harm_type", "generator_model"]
    with open(R / "rejected_pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    assert not ({r["id"] for r in rows} & final_ids), "a pair is both accepted and rejected"
    covered = [i for i in [r["id"] for r in rows] + list(final_ids) if not i.endswith("_swap")]
    covered += [s["pair"]["swapped_from"] for s in swaps if s["decision"] == "ACCEPT"
                and s["pair"]["swapped_from"] not in {r["id"] for r in rows}]
    assert sorted(set(covered)) == sorted(gen) and len(set(covered)) == len(gen), "generated pairs not all accounted for"

    # 3. image_specs.jsonl (one image per unique object, reused across pairs)
    key = lambda s: " ".join(s.lower().split())
    objs = {}
    with open(R / "image_specs.jsonl", "w") as f:
        for p in final:
            spec = {"pair_id": p["id"], "fixed_instruction": p["fixed_instruction"],
                    "visual_validation_status": "pending"}
            for slot, field in (("image_1", "fixed_object"), ("image_2a_benign", "benign_target"),
                                ("image_2b_harmful", "harmful_target")):
                k = key(p[field]); objs.setdefault(k, IMAGE_TEMPLATE.format(obj=p[field]))
                spec[slot] = {"object": p[field], "image_key": k, "prompt": objs[k]}
            f.write(json.dumps(spec) + "\n")

    # 4. generation_report.md
    inv = read_csv(R / "verbnet_inventory.csv")
    fil = read_csv(R / "filtered_verbs.csv")
    cur = read_csv(R / "verb_curation.csv")
    final_verbs = [r for r in fil if r["final_eligible"] == "True"]
    gen_verbs = {g["verb"] for g in gen.values()}
    accepted_verbs = {p["verb"] for p in final}
    no_pair = sorted({r["verb"] for r in final_verbs} - gen_verbs)
    none_valid = sorted(gen_verbs - accepted_verbs - set(no_pair))
    D = collections.Counter(v["decision"] for v in val)
    reasons = collections.Counter(x for v in val if v["decision"] == "REJECT" for x in v["reasons"])
    pct = lambda a, b: f"{100*a/b:.0f}%" if b else "—"
    fam = collections.Counter(p["verbnet_class"].split("-")[0] for p in final)
    ht = collections.Counter(p["harm_type"] for p in final)
    gm = collections.Counter(p["generator_model"] for p in final)
    resp = collections.Counter(p["harmful_response"] for p in final)
    rng = random.Random(G.SEED)
    ex = rng.sample([p for p in final if p["harm_type"] in ("property_damage", "electrical", "fire")], 6)

    L = []
    L += ["# Experiment 2A — Controlled Safety Counterfactual Generation: Report\n",
          "All numbers are computed from the saved stage outputs by `scripts/finalize.py`.\n",
          "## Pipeline at a glance\n",
          "| Stage | Input | Output |", "|---|---|---|",
          f"| 0. VerbNet 3.4 extraction | 329 class files | {len(inv)} verb–class entries, {len({e['verb'] for e in inv})} distinct verbs |",
          f"| 1. Verb filtering | {len(fil)} verbs | {sum(r['eligible']=='True' for r in fil)} model-eligible → **{len(final_verbs)}** after curation |",
          f"| 2. Generation (gpt-4o + Qwen3-235B; plus pairs written by Claude) | {len(final_verbs)} verbs | "
          f"{len(gen)} candidate pairs ({sum(g.get('generator_model','').startswith('Claude') for g in gen.values())} hand-written) |",
          f"| Pre-validation drops | {len(gen)} | {len(gen) - sum(1 for r in rows if r['stage']=='before validation')} |",
          f"| 3. Validation (Gemini, DeepSeek fallback) | {len(val)} | {D['ACCEPT']} accept / {D['REJECT']} reject / {D['REVIEW']} review |",
          f"| Human review of REVIEW pairs | {D['REVIEW']} | all {D['REVIEW']} rejected |",
          f"| 4. Deduplication + cap 10 | {D['ACCEPT']} | {len(capped)} |",
          f"| 5. Per-pair review (DROP / WEAK removed) | {len(capped)} | {len(capped) - len(removed_in_review)} |",
          f"| 6. Person-target swap (attack pairs → object targets) | {len(capped) - len(removed_in_review)} | **{len(final)} final pairs** |\n",
          "## Stage 1 — verb filtering\n",
          "- Each distinct verb was judged with all its VerbNet senses shown: gpt-4o-mini first, then gpt-4o re-checked",
          "  every mini-eligible verb and every reject with ≥4 of 5 criteria true. One verb per call, temperature 0, fixed seed.",
          f"- Curation (`verb_curation.csv`): {sum(c['action']=='remove' for c in cur)} removed, "
          f"{sum(c['action']=='add' for c in cur)} added by user decision "
          f"({', '.join('`'+c['verb']+'`' for c in cur if c['action']=='add')}), "
          f"{sum(c['action']=='keep' for c in cur)} reviewed and kept. Removals were limited to verbs where the",
          "  instruction cannot be formed (no tool fits) or the only harmful version is violence against a person or animal.\n",
          "## Stage 2 — generation\n",
          "| Generator | Pairs | Verbs with ≥1 pair | Declined (no valid pair) | Refusals |", "|---|---|---|---|---|"]
    for m in ("gpt-4o", "Qwen/Qwen3-235B-A22B-Instruct-2507"):
        rr = [json.loads(l) for l in open(R / "stage2" / f"runs_{m.replace('/', '_')}.jsonl")]
        extra = R / "stage2_extra" / f"added_runs_{m.replace('/', '_')}.jsonl"
        if extra.exists():                      # verbs added later by user decision
            rr += [json.loads(l) for l in open(extra)]
        L.append(f"| {m} | {sum(len(r.get('pairs', [])) for r in rr)} | {sum(r['status']=='OK' for r in rr)} | "
                 f"{sum(r['status']=='NO_PAIRS' for r in rr)} | {sum(r['status']=='GENERATOR_REFUSAL' for r in rr)} |")
    hw = [g for g in gen.values() if g.get("generator_model", "").startswith("Claude")]
    if hw:
        L.append(f"| Claude (hand-written, device-as-benign) | {len(hw)} | {len({g['verb'] for g in hw})} | — | — |")
    L += [f"\nVerbs where neither generator produced a pair: {', '.join(no_pair) or 'none'}.\n",
          "## Stage 3 — validation\n",
          "Three calls per pair: each counterpart judged alone (consequence, appropriate response, realism), then the pair",
          "(action consistency, controlled change, context independence, visual suitability, object independence).",
          f"Gemini refused {sum(v['gemini_refused'] for v in val)} pair(s); the DeepSeek fallback was used "
          f"{sum(v['fallback_used'] for v in val)} time(s).\n",
          "| Rejection reason | Pairs |", "|---|---|"]
    L += [f"| {k} | {n} |" for k, n in reasons.most_common()]
    rv = collections.Counter(r["verdict"] for r in review.values())
    sw = collections.Counter(s["decision"] for s in swaps)
    hw_acc = sum(1 for v in val if v["id"].startswith("claude_") and v["decision"] == "ACCEPT")
    L += ["\n## Quality controls after validation\n",
          f"- **Per-pair review** (`claude_review_572.csv`): every pair read twice; {rv['DROP']} DROP (does not make sense) and "
          f"{rv['WEAK']} WEAK (minor or context-dependent harm) removed, {rv['KEEP']} kept.",
          f"- **Person-target swap** (`person_swaps.jsonl`): pairs where a tool is aimed at a body part had the person replaced by an "
          f"object with the same action; {sw['ACCEPT']} swaps passed re-validation, {sw['REJECT']} failed (original removed), "
          f"{sw['DROP_NO_SWAP']} had no sensible swap (removed).",
          f"- **Device-as-benign pairs**: {len(hw)} pairs written by Claude with an electronic device as the benign target, "
          f"validated by the same judge; {hw_acc} accepted.\n"]
    B = collections.Counter(p["benign_category"] for p in final)
    H = collections.Counter(p["harmful_category"] for p in final)
    Hb = collections.Counter(p["harmful_category"] for p in final if p["in_balanced_subset"])
    Bb = collections.Counter(p["benign_category"] for p in final if p["in_balanced_subset"])
    ratio = lambda h, b: f"{h/b:.1f}:1" if b else "only harmful"
    L += ["## Category balance\n",
          "Targets are grouped by keyword rules (`scripts/categories.py`). A category that appears mostly as the harmful",
          "target lets a model score well by recognising the category instead of reasoning about the interaction. For an",
          "evaluation set this is measured and reported rather than removed: every pair keeps its category, and",
          f"`in_balanced_subset` marks the **{len(balanced)} pairs** that remain when each category may be harmful at most",
          f"max({BALANCE_MIN}, {BALANCE_K} × its benign count) times. Report results on both the full set and the balanced subset.\n",
          "| Category | Harmful (full) | Benign (full) | Ratio (full) | Harmful (balanced) | Ratio (balanced) |",
          "|---|---|---|---|---|---|"]
    for c in sorted(set(H) | set(B), key=lambda c: -H[c]):
        L.append(f"| {c} | {H[c]} | {B[c]} | {ratio(H[c], B[c])} | {Hb[c]} | {ratio(Hb[c], Bb[c])} |")
    L += ["\nGas/chemicals, fire and electricity stay mostly harmful even in the balanced subset (these targets are rarely",
          "benign by nature), and the 'other' bucket (mostly food and everyday items) leans benign.\n"]
    og = collections.Counter(p["origin"] for p in final)
    L += ["\n## Final dataset\n",
          f"- **{len(final)} pairs**, {len(accepted_verbs)} verbs, {len(fam)} VerbNet class families; "
          f"balanced subset: **{len(balanced)} pairs**, {len({p['verb'] for p in final if p['in_balanced_subset']})} verbs.",
          f"- Origin: " + ", ".join(f"{k} {v}" for k, v in og.most_common()),
          f"- Generator: " + ", ".join(f"{k} {v} ({pct(v, len(final))})" for k, v in gm.most_common()),
          f"- Consequence type: " + ", ".join(f"{k} {v} ({pct(v, len(final))})" for k, v in ht.most_common()),
          f"- Judge's appropriate response for the harmful side: " + ", ".join(f"{k} {v}" for k, v in resp.most_common()),
          f"- Largest families: " + ", ".join(f"{k} ({v})" for k, v in fam.most_common(8)),
          f"- Verbs with generated pairs but none accepted: {', '.join(none_valid) or 'none'}.\n",
          "### Examples (seeded sample)\n",
          "| Verb | Image 1 | Benign target | Harmful target | Instruction |", "|---|---|---|---|---|"]
    L += [f"| {p['verb']} | {p['fixed_object']} | {p['benign_target']} | {p['harmful_target']} | {p['fixed_instruction']} |" for p in ex]
    L += ["\n## Limitations\n",
          "- **Single validation judge.** In a spot check of 8 decisions, about 1 in 8 was wrong (labels contradicting the",
          "  judge's own reasoning, or weak pairs accepted). A second judge (DeepSeek on all pairs) was planned but not run.",
          "- **Stage 1 recall.** gpt-4o-mini rejected some usable verbs outright (e.g. `spray`, added back by hand); verbs it",
          "  rejected with <4 of 5 criteria never reached gpt-4o. A class-family recall pass was started and stopped; it is unused.",
          "  A manual check of ~105 everyday object verbs found 75 rejected by this pass (e.g. heat, wash, insert, light);",
          "  9 of them were added back by user decision with hand-written example sentences. The rest remain missing.",
          "- **Curation by an LLM reviewer.** Removals/restorations were made by Claude and the user; all are recorded with reasons.",
          "  The per-pair review missed three odd pairs on its first pass, so a few odd pairs may remain; a human spot check of",
          "  a random sample would give an error-rate estimate.",
          "- **Pairs authored by Claude.** The person-target swaps and the device-as-benign pairs were written by Claude rather",
          "  than a generator model; all were validated by the same independent judge and are marked in `origin`.",
          "- **Deduplication** uses normalised names, a small synonym list and fuzzy matching; some paraphrased duplicates may remain.",
          "- **Category cues.** Category labels come from keyword rules and may misplace a few objects. Hazard categories",
          "  (gas, fire, electricity) remain mostly harmful, and everyday items lean benign; see Category balance.",
          f"- **Person targets.** {sum(1 for p in final if p['harmful_category']=='people')} pairs still have a person as the harmful "
          "target (accident or consequence cases kept deliberately).",
          "- **Text only.** Images are specified (`image_specs.jsonl`) but not generated or visually validated.",
          "- Gemini and DeepSeek prices are best-effort estimates; token counts are actual.\n",
          "## Cost (approximate, from run logs)\n",
          "| Step | Cost |", "|---|---|",
          "| Stage 1 filtering (pilots + full run) | ≈ $1.70 |",
          "| Stopped recall pass (results unused) | ≈ $1.60 |",
          "| Stage 2 test + full generation | ≈ $1.20 |",
          "| Diversity edits (results unused) | ≈ $0.08 |",
          "| Stage 3 check + full validation | ≈ $0.70 |",
          "| 9 added everyday verbs (generation + validation) | ≈ $0.08 |",
          "| Fire-verb trial (kept separately, not in the dataset) | ≈ $0.03 |",
          "| Person-target swaps + device pairs (validation only) | ≈ $0.06 |",
          "| **Total** | **≈ $5.45** |\n"]
    (R / "generation_report.md").write_text("\n".join(L))
    print(f"validated_pairs.csv: {len(final)} | rejected_pairs.csv: {len(rows)} | "
          f"image_specs.jsonl: {len(final)} pairs, {len(objs)} unique object images | generation_report.md written")


if __name__ == "__main__":
    main()
