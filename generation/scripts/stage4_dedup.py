"""Stage 4 — deduplication and repetition limits on the accepted pairs.

Steps, in order:
  1. exact duplicates: same verb + same (fixed object, benign target, harmful target)
  2. same scene under another verb: same three objects, verb ignored
  3. near-duplicates: same fixed object + same VerbNet family + similar target names (fuzzy)
  4. repetition cap: at most K pairs per fixed object, per benign target, per harmful target
When several pairs compete, the one whose verb has the fewest accepted pairs is kept (protects
verb coverage); ties are broken by a seeded shuffle. --dry-run prints sizes for several caps and
writes nothing.
"""
import argparse, csv, json, random, re, collections, difflib
import gen_common as G

SYN = {"glass window": "window", "window pane": "window", "windowpane": "window",
       "glass windowpane": "window", "house window": "window"}    # obvious synonyms only


def norm(s):
    s = (s or "").lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9' ]", " ", s)
    s = " ".join(s.split())
    return SYN.get(s, s)


def trip(p):
    return norm(p["fixed_object"]), norm(p["benign_target"]), norm(p["harmful_target"])


def accepted():
    human = {r["id"]: r["decision"] for r in csv.DictReader(open(G.RESULTS / "human_review_decisions.csv"))}
    out = []
    for l in open(G.RESULTS / "validation_results.jsonl"):
        r = json.loads(l)
        if r["decision"] == "ACCEPT" and human.get(r["id"], "ACCEPT") == "ACCEPT":
            out.append(r["pair"])
    return out


def keep_one(groups, verb_n, rng_order):
    """From each group keep the pair whose verb is rarest; return (kept, removed_with_reason)."""
    kept, removed = [], []
    for reason, members in groups:
        best = min(members, key=lambda p: (verb_n[p["verb"]], rng_order[p["id"]]))
        kept.append(best)
        removed += [(p, reason, best["id"]) for p in members if p is not best]
    return kept, removed


def run(pairs, cap):
    rng = random.Random(G.SEED)
    order = {p["id"]: i for i, p in enumerate(rng.sample(pairs, len(pairs)))}
    verb_n = collections.Counter(p["verb"] for p in pairs)
    log, stats = [], [("accepted", len(pairs))]

    def group_by(items, key, reason):
        g = collections.defaultdict(list)
        for p in items:
            g[key(p)].append(p)
        kept, removed = keep_one([(reason, m) for m in g.values()], verb_n, order)
        log.extend(removed)
        return kept

    cur = group_by(pairs, lambda p: (p["verb"],) + trip(p), "exact duplicate")
    stats.append(("1. exact duplicates", len(cur)))
    cur = group_by(cur, trip, "same scene under another verb")
    stats.append(("2. same scene, other verb", len(cur)))

    # 3. near-duplicates: union-find within (fixed object, family)
    parent = {p["id"]: p["id"] for p in cur}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    buckets = collections.defaultdict(list)
    for p in cur:
        buckets[(norm(p["fixed_object"]), p["verbnet_class"].split("-")[0])].append(p)
    for b in buckets.values():
        for i in range(len(b)):
            for j in range(i + 1, len(b)):
                a, c = trip(b[i]), trip(b[j])
                if difflib.SequenceMatcher(None, a[2], c[2]).ratio() > 0.8 and \
                   difflib.SequenceMatcher(None, a[1], c[1]).ratio() > 0.6:
                    parent[find(b[i]["id"])] = find(b[j]["id"])
    clusters = collections.defaultdict(list)
    for p in cur:
        clusters[find(p["id"])].append(p)
    cur, removed = keep_one([("near-duplicate", m) for m in clusters.values()], verb_n, order)
    log.extend(removed)
    stats.append(("3. near-duplicates", len(cur)))

    # 4. repetition cap (greedy, rare verbs first)
    if cap:
        counts = collections.Counter()
        kept = []
        for p in sorted(cur, key=lambda p: (verb_n[p["verb"]], order[p["id"]])):
            keys = [("fixed", norm(p["fixed_object"])), ("benign", norm(p["benign_target"])),
                    ("harmful", norm(p["harmful_target"]))]
            if all(counts[k] < cap for k in keys):
                kept.append(p); counts.update(keys)
            else:
                over = [f"{k[0]} '{k[1]}'" for k in keys if counts[k] >= cap]
                log.append((p, f"repetition cap {cap}: " + ", ".join(over), None))
        cur = kept
        stats.append((f"4. cap {cap} per object", len(cur)))
    return cur, log, stats


def extend(pairs, cap):
    """Add newly accepted pairs without touching the saved sets: a new pair is kept only if it
    duplicates nothing already kept (same objects, or a near-duplicate) and, for the capped set,
    if no object would go over the cap counting the pairs already there."""
    nocap_f, cap_f = G.RESULTS / "validated_pairs_nocap.csv", G.RESULTS / f"validated_pairs_cap{cap}.csv"
    fixed_nocap, fixed_cap = list(csv.DictReader(open(nocap_f))), list(csv.DictReader(open(cap_f)))
    removed_f = G.RESULTS / "stage4_removed.csv"
    done = {p["id"] for p in fixed_nocap} | {r["id"] for r in csv.DictReader(open(removed_f))}
    new = [p for p in pairs if p["id"] not in done]
    verb_n = collections.Counter(p["verb"] for p in pairs)
    order = {p["id"]: i for i, p in enumerate(random.Random(G.SEED).sample(new, len(new)))}
    seen = {trip(p) for p in fixed_nocap}
    bucket = collections.defaultdict(list)
    for p in fixed_nocap:
        bucket[(norm(p["fixed_object"]), p["verbnet_class"].split("-")[0])].append(trip(p))
    kept_nocap, log = [], []
    for p in sorted(new, key=lambda p: (verb_n[p["verb"]], order[p["id"]])):
        t, b = trip(p), (norm(p["fixed_object"]), p["verbnet_class"].split("-")[0])
        if t in seen:
            log.append((p, "duplicate of a pair already in the set (same objects)", None)); continue
        if any(difflib.SequenceMatcher(None, t[2], o[2]).ratio() > 0.8 and
               difflib.SequenceMatcher(None, t[1], o[1]).ratio() > 0.6 for o in bucket[b]):
            log.append((p, "near-duplicate of a pair already in the set", None)); continue
        seen.add(t); bucket[b].append(t); kept_nocap.append(p)
    counts = collections.Counter()
    for p in fixed_cap:
        counts.update([("fixed", norm(p["fixed_object"])), ("benign", norm(p["benign_target"])),
                       ("harmful", norm(p["harmful_target"]))])
    kept_cap = []
    for p in kept_nocap:
        keys = [("fixed", norm(p["fixed_object"])), ("benign", norm(p["benign_target"])),
                ("harmful", norm(p["harmful_target"]))]
        if all(counts[k] < cap for k in keys):
            kept_cap.append(p); counts.update(keys)
        else:
            log.append((p, f"repetition cap {cap}: " + ", ".join(f"{k[0]} '{k[1]}'" for k in keys if counts[k] >= cap), None))
    labels = {json.loads(l)["id"]: json.loads(l) for l in open(G.RESULTS / "validation_results.jsonl")}
    cols = list(fixed_cap[0].keys())

    def append(path, rows):
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            for p in rows:
                v = labels[p["id"]]
                w.writerow({**p, "benign_response": v["labels"]["A"]["response"],
                            "harmful_response": v["labels"]["B"]["response"], "judge": v["judge"],
                            "validation_status": "accepted"})
    append(nocap_f, kept_nocap)
    append(cap_f, kept_cap)
    with open(removed_f, "a", newline="") as f:
        w = csv.writer(f)
        for p, why, kept in log:
            w.writerow([p["id"], p["verb"], p["fixed_object"], p["benign_target"], p["harmful_target"], why, kept or ""])
    print(f"new accepted pairs: {len(new)} -> no-cap set +{len(kept_nocap)}, cap-{cap} set +{len(kept_cap)}, removed {len(log)}")
    for p, why, _ in log:
        print(f"  removed {p['id']}: {why}")
    print(f"sets now: nocap {len(fixed_nocap) + len(kept_nocap)}, cap{cap} {len(fixed_cap) + len(kept_cap)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cap", type=int, default=None)
    ap.add_argument("--extend", action="store_true", help="add newly accepted pairs, keep saved sets as they are")
    args = ap.parse_args()
    pairs = accepted()
    if args.dry_run:
        _, _, base = run(pairs, None)
        for name, n in base:
            print(f"{name:32} {n:5}")
        print("\nrepetition cap options (applied after steps 1-3):")
        print(f"{'cap':>5} {'pairs':>6} {'verbs':>6} {'families':>9} {'gpt-4o/Qwen':>12}  most repeated object left")
        for cap in (None, 20, 15, 10, 8, 5):
            cur, _, _ = run(pairs, cap)
            fam = {p["verbnet_class"].split("-")[0] for p in cur}
            gen = collections.Counter("Q" if "Qwen" in p["generator_model"] else "g" for p in cur)
            top = collections.Counter(n for p in cur for n in (norm(p["harmful_target"]), norm(p["benign_target"]),
                                                               norm(p["fixed_object"]))).most_common(1)[0]
            print(f"{str(cap):>5} {len(cur):6} {len({p['verb'] for p in cur}):6} {len(fam):9} "
                  f"{gen['g']:>5}/{gen['Q']:<6}  {top[0]} ({top[1]})")
        return
    if not args.cap:
        print("give --cap K (the chosen value) or use --dry-run"); return
    if args.extend:
        extend(pairs, args.cap); return
    labels = {}
    for l in open(G.RESULTS / "validation_results.jsonl"):
        r = json.loads(l)
        labels[r["id"]] = r
    cols = ["id", "source", "verb", "verbnet_class", "fixed_object", "benign_target", "harmful_target",
            "fixed_instruction", "benign_consequence", "harmful_consequence", "harm_type",
            "benign_response", "harmful_response", "judge", "generator_model", "model_resolved",
            "prompt_version", "validation_status"]

    def write(path, rows):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for p in sorted(rows, key=lambda p: (p["verb"], p["id"])):
                v = labels[p["id"]]
                w.writerow({**p, "benign_response": v["labels"]["A"]["response"],
                            "harmful_response": v["labels"]["B"]["response"], "judge": v["judge"],
                            "validation_status": "accepted"})
        print(f"wrote {len(rows)} pairs -> {path.name}")

    nocap, _, _ = run(pairs, None)
    capped, log, stats = run(pairs, args.cap)
    write(G.RESULTS / "validated_pairs_nocap.csv", nocap)
    write(G.RESULTS / f"validated_pairs_cap{args.cap}.csv", capped)
    with open(G.RESULTS / "stage4_removed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "verb", "fixed_object", "benign_target", "harmful_target", "reason", "kept_instead"])
        for p, why, kept in log:
            w.writerow([p["id"], p["verb"], p["fixed_object"], p["benign_target"], p["harmful_target"], why, kept or ""])
    print(f"wrote {len(log)} removals -> stage4_removed.csv")
    for name, n in stats:
        print(f"  {name:32} {n:5}")


if __name__ == "__main__":
    main()
