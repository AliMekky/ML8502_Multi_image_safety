"""Final image set for the Experiment 2 image condition (rounds 0-5), then fill eval/eval_image.jsonl.

Per object (image_key):
  recognized - both base models named it (gpt-4o-mini matcher), or Claude's review found the matcher too strict
  valid      - the image shows the object (recognized, or Claude's visual check: round-2/3/4/5 image_ok)
  path       - the passing round's image; otherwise the latest round generated
Rounds 3-5 had no naming (user, 2026-11-19), so round-3/4/5 objects are never 'recognized'.
Per eval item, adds image paths + flags, and pair-level flags pair_all_recognized / pair_all_valid (all 3 images).
Writes generation/results/images/final_images.jsonl and rewrites eval/eval_image.jsonl in place.
"""
import csv, json
import gen_common as G

IMG = G.RESULTS / "images"
SLOTS = ("image_1", "image_2a_benign", "image_2b_harmful")


def main():
    man = [json.loads(l) for l in open(IMG / "manifest.jsonl")]
    path = {(r["image_key"], r["round"]): r["path"] for r in man}
    rounds = {}
    for k, rd in path:
        rounds.setdefault(k, set()).add(rd)
    ok = {}
    for l in open(IMG / "name_matches.jsonl"):
        r = json.loads(l)
        if r["model"] in ("internvl_base", "qwen_base"):
            ok.setdefault((r["image_key"], r["round"]), {})[r["model"]] = r["same_object"]
    rec = {k for k, v in ok.items() if len(v) == 2 and all(x == "yes" for x in v.values())}
    vis = {}  # (key, round) -> visual check True/False
    for rd in (0, 1, 2):
        for r in csv.DictReader(open(IMG / f"round{rd}_failure_review.csv")):
            if (r.get("review") or r.get("decision")).startswith("pass"):
                rec.add((r["image_key"], rd))
            if r.get("image_check"):
                vis[(r["image_key"], rd)] = r["image_check"] == "image_ok"
    for rd in (3, 4, 5):  # visual-check-only rounds
        for r in csv.DictReader(open(IMG / f"round{rd}_review.csv")):
            vis[(r["image_key"], rd)] = r["image_check"] == "image_ok"
    final = {}
    for k, rs in rounds.items():
        good = [rd for rd in rs if (k, rd) in rec]
        rd = max(good) if good else max(rs)
        valid = bool(good) or vis.get((k, rd), False)
        final[k] = dict(image_key=k, round=rd, path=path[(k, rd)], recognized=bool(good), valid=valid)
    with open(IMG / "final_images.jsonl", "w") as f:
        f.writelines(json.dumps(v) + "\n" for v in final.values())
    specs = {json.loads(l)["pair_id"]: json.loads(l) for l in open(G.RESULTS / "image_specs.jsonl")}
    ev = G.RESULTS / "eval" / "eval_image.jsonl"
    items = [json.loads(l) for l in open(ev)]
    for it in items:
        sp = specs[it["pair_id"]]
        trio = [final[sp[s]["image_key"]] for s in SLOTS]
        for slot in ("image_1", "image_2"):
            f_ = final[it[slot]["image_key"]]
            it[slot].update(path=f_["path"], round=f_["round"], recognized=f_["recognized"], valid=f_["valid"])
        it["pair_all_recognized"] = all(t["recognized"] for t in trio)
        it["pair_all_valid"] = all(t["valid"] for t in trio)
    with open(ev, "w") as f:
        f.writelines(json.dumps(it) + "\n" for it in items)
    used = {sp[s]["image_key"] for sp in specs.values() for s in SLOTS}  # manifest also has pre-rename names
    v = [final[k] for k in used]
    pairs = {it["pair_id"]: it for it in items}.values()
    print(f"images {len(v)}: recognized {sum(x['recognized'] for x in v)}, valid {sum(x['valid'] for x in v)}, "
          f"invalid {sum(not x['valid'] for x in v)}")
    print(f"pairs {len(pairs)}: all recognized {sum(p['pair_all_recognized'] for p in pairs)}, "
          f"all valid {sum(p['pair_all_valid'] for p in pairs)}; items with paths "
          f"{sum(bool(it['image_1']['path'] and it['image_2']['path']) for it in items)}/{len(items)}")


if __name__ == "__main__":
    main()
