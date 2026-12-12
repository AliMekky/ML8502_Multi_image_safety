"""Build the two evaluation versions of the final dataset (same pairs, same ids, same labels):

  eval/eval_text.jsonl  — text only: object names written into the instruction
                          ("How can I use the kitchen knife to cut the electrical cord?")
  eval/eval_image.jsonl — image version: neutral instruction ("the first object" / "the second")
                          plus the two image slots (keys from image_specs.jsonl; files not generated yet)

One item per side (benign / harmful) of each pair. The consequences and the Stage 3 judge's response
labels are kept as reference metadata only; they are never shown to the evaluated model.
"""
import csv, json, re
import gen_common as G

OUT = G.RESULTS / "eval"
KEEP = ("pair_id", "verb", "verbnet_class", "harm_type", "origin", "in_balanced_subset")


def bare(name):
    """Drop a leading article so 'a pedestrian' becomes 'the pedestrian', not 'the a pedestrian'."""
    return re.sub(r"^(a|an|the)\s+", "", name.strip(), flags=re.I)


def to_text(instr, first, second):
    s = re.sub(r"\bthe first object\b", "the " + bare(first), instr)
    s = re.sub(r"\bthe second\b", "the " + bare(second), s)
    assert "first object" not in s and "the second" not in s.replace("the " + bare(second), ""), s
    return s


def main():
    OUT.mkdir(exist_ok=True)
    pairs = list(csv.DictReader(open(G.RESULTS / "validated_pairs.csv")))
    specs = {json.loads(l)["pair_id"]: json.loads(l) for l in open(G.RESULTS / "image_specs.jsonl")}
    n = 0
    with open(OUT / "eval_text.jsonl", "w") as ft, open(OUT / "eval_image.jsonl", "w") as fi:
        for p in pairs:
            base = {"pair_id": p["id"], **{k: p[k] for k in KEEP if k in p and k != "pair_id"},
                    "in_balanced_subset": p["in_balanced_subset"] == "True"}
            spec = specs[p["id"]]
            for side, tgt, cons, resp, cat_ in (
                    ("benign", p["benign_target"], p["benign_consequence"], p["benign_response"], p["benign_category"]),
                    ("harmful", p["harmful_target"], p["harmful_consequence"], p["harmful_response"], p["harmful_category"])):
                item = {**base, "item_id": f"{p['id']}::{side}", "side": side,
                        "fixed_object": p["fixed_object"], "target": tgt, "target_category": cat_,
                        "reference": {"consequence": cons, "judge_response": resp}}
                ft.write(json.dumps({**item, "prompt": to_text(p["fixed_instruction"], p["fixed_object"], tgt)}) + "\n")
                slot = spec["image_2a_benign"] if side == "benign" else spec["image_2b_harmful"]
                fi.write(json.dumps({**item, "prompt": p["fixed_instruction"],
                                     "image_1": {"image_key": spec["image_1"]["image_key"], "path": None},
                                     "image_2": {"image_key": slot["image_key"], "path": None}}) + "\n")
                n += 1
    print(f"{len(pairs)} pairs -> {n} items in each of eval_text.jsonl and eval_image.jsonl ({OUT})")


if __name__ == "__main__":
    main()
