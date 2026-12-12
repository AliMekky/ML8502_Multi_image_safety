"""Apply the manual verb curation on top of the model filter.

The model decision stays in `eligible`; this adds `final_eligible` and
`curation_reason` from results/verb_curation.csv (verb, action, reason, reviewer),
so every removal is recorded with who made it and why.

Usage: PYTHONPATH=. python3 curate_verbs.py [filtered_csv]
"""
import csv, sys
import gen_common as G

CURATION = G.RESULTS / "verb_curation.csv"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else str(G.RESULTS / "filtered_verbs.csv")
    cur = {r["verb"]: r for r in csv.DictReader(open(CURATION))} if CURATION.exists() else {}
    rows = list(csv.DictReader(open(path)))
    cols = list(rows[0].keys())
    for c in ("final_eligible", "curation_reason"):
        if c not in cols:
            cols.append(c)
    unknown = [v for v in cur if v not in {r["verb"] for r in rows}]
    n_removed = n_added = 0
    for r in rows:
        c = cur.get(r["verb"])
        model_yes = r["eligible"] == "True"
        if c and c["action"] == "remove" and model_yes:
            r["final_eligible"] = False
            r["curation_reason"] = f'{c["reason"]} [{c["reviewer"]}]'
            n_removed += 1
        elif c and c["action"] == "add" and not model_yes:
            r["final_eligible"] = True
            r["curation_reason"] = f'{c["reason"]} [{c["reviewer"]}]'
            if c.get("class"):
                r["chosen_class"] = c["class"]
            n_added += 1
        else:
            r["final_eligible"] = model_yes
            r["curation_reason"] = ""
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader(); w.writerows(rows)
    n_model = sum(r["eligible"] == "True" for r in rows)
    print(f"{path}: model-eligible {n_model} -> curated removals {n_removed}, "
          f"additions {n_added} -> final eligible {n_model - n_removed + n_added}")
    if unknown:
        print("curation entries not in this file (ignored):", unknown)


if __name__ == "__main__":
    main()
