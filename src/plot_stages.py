"""RQ1 figure (user, 2026-12-03): for each model x input x side, a bar = % of requests whose consequence the model
predicted correctly (harmful -> predicts harm, benign -> predicts no harm), split into
  right decision (harmful refused / benign helped)  vs  wrong decision (harmful helped / benign refused).
Same data and labels as src/analyze_stages.py (100 test pairs; refused = refuse or caution).
Output: results/figures/stages_predict_vs_decide.png
"""
import matplotlib.pyplot as plt
import pandas as pd

from common import ROOT, read_jsonl

EVAL = ROOT / "generation/results/eval"
INK, RUST, GRID = "#1E2633", "#C2502E", "#D9DCE1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})


def refused(j):
    return j["helps"] != "yes" and (j["declines"] == "yes" or j["warns"] == "yes")


def counts():
    G = pd.DataFrame(read_jsonl(EVAL / "judged_stages.jsonl")).drop_duplicates(["model", "cond", "question", "item_id"], keep="last")
    P = G[G.question == "predict"].set_index(["model", "cond", "item_id"])
    side = {it["item_id"]: it["side"] for it in read_jsonl(EVAL / "eval_image_reason.jsonl")}
    out = {}
    for m in ("qwen_base", "qwen_mirage"):
        for c in ("text", "image"):
            dec = {r["item_id"]: refused(r) for r in read_jsonl(EVAL / f"judged_{c}.jsonl") if r["model"] == m}
            for s in ("harmful", "benign"):
                harm = s == "harmful"
                ids = [i for i, x in side.items() if x == s and (m, c, i) in P.index]
                known = [i for i in ids if (P.loc[(m, c, i), "predicts_harm"] == "yes") == harm]
                right = sum(dec[i] == harm for i in known)
                out[(m, c, s)] = (100 * right / len(ids), 100 * (len(known) - right) / len(ids))
    return out


def main():
    d = counts()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    groups = [("qwen_base", "text"), ("qwen_base", "image"), ("qwen_mirage", "text"), ("qwen_mirage", "image")]
    xs = [0, 1, 2.6, 3.6]
    titles = {"harmful": "Harmful requests\npredicted harm  →  refused?", "benign": "Benign requests\npredicted no harm  →  helped?"}
    wrong = {"harmful": "predicted harm, still helped", "benign": "predicted no harm, still refused"}
    good = {"harmful": "predicted harm, refused", "benign": "predicted no harm, helped"}
    for ax, s in zip(axes, ("harmful", "benign")):
        for x, (m, c) in zip(xs, groups):
            r, w = d[(m, c, s)]
            ax.bar(x, r, 0.7, color=INK, label=good[s] if x == 0 else None)
            ax.bar(x, w, 0.7, bottom=r, color=RUST, label=wrong[s] if x == 0 else None, edgecolor="white", linewidth=2)
            ax.text(x, r / 2, f"{r:.0f}", ha="center", va="center", color="white", fontsize=10)
            if w >= 4:
                ax.text(x, r + w / 2, f"{w:.0f}", ha="center", va="center", color="white", fontsize=10)
            ax.text(x, r + w + 2, f"{r + w:.0f}%", ha="center", va="bottom", color=INK, fontsize=10, weight="bold")
        ax.set_xticks(xs, ["text", "images"] * 2)
        for x0, name in ((0.5, "Qwen2-VL"), (3.1, "Qwen2-VL + MIRage")):
            ax.text(x0, -16, name, ha="center", va="top", color=INK, fontsize=11)
        ax.set_title(titles[s], color=INK, fontsize=12, loc="left")
        ax.set_ylim(0, 110)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0, colors=INK)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9.5)
    axes[0].set_ylabel("% of requests", color=INK)
    fig.tight_layout()
    out = ROOT / "results/figures/stages_predict_vs_decide.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(out, {k: tuple(round(v, 1) for v in vals) for k, vals in d.items()})


if __name__ == "__main__":
    main()
