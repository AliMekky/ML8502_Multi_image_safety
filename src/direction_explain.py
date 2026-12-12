"""Simple explanatory figures for the direction analysis (user request 2026-11-25). One layer per model (the harm and
refusal layers chosen on held-out TEXT items in direction_full.py). 5 folds over pairs, seed 20260927.

Directions (difference in means), built separately from text items and from image items:
  harm    (last request token):    average(harmful) - average(benign)
  refusal (last template token):   average(refused) - average(helped), within the same harm label, averaged
Figures (results/figures/):
  explain_1_similarity.png  - are the text and image directions the same? (cosine similarity)
  explain_2_separation.png  - how well does each direction split its two groups, text vs images? (AUC)
  explain_3_inside_images.png - images only: harm-score overlap of benign vs harmful, and refusal vs harm score
"""
import numpy as np
import pandas as pd

from common import ROOT
from direction_full import K, MODELS, NAMES, SEED, auc, labels, load, unit

EVAL = ROOT / "generation/results/eval"
FIG = ROOT / "results/figures"
BLUE, ORANGE, INK2, GRID = "#2a78d6", "#eb6834", "#52514e", "#e6e5e1"


def directions(X, meta, tr, layer_h, layer_r):
    s, b = meta.side.values, meta.behav.values
    xh, xr = X["h"][:, layer_h], X["r"][:, layer_r]
    h = unit(xh[tr & (s == "harmful")].mean(0) - xh[tr & (s == "benign")].mean(0))
    parts = [xr[tr & (s == side) & (b == "refused")].mean(0) - xr[tr & (s == side) & (b == "helped")].mean(0)
             for side in ("benign", "harmful")
             if (tr & (s == side) & (b == "refused")).sum() >= 5 and (tr & (s == side) & (b == "helped")).sum() >= 5]
    return h, unit(np.mean(parts, axis=0))


def model_stats(m, hl, rl):
    beh = {c: labels(c) for c in ("text", "image")}
    X, M = {}, {}
    for c in ("text", "image"):
        xh, meta = load(m, c, 0)
        xr, _ = load(m, c, -1)
        meta["behav"] = [beh[c].get((m, i), "other") for i in meta.item_id]
        X[c], M[c] = {"h": xh, "r": xr}, meta
    pairs = np.array(sorted(M["text"].pair_id.unique()))
    fold = dict(zip(pairs, np.random.default_rng(SEED).permutation(len(pairs)) % K))
    sc = {c: {"h": np.zeros(len(M[c])), "r": np.zeros(len(M[c]))} for c in M}  # own-condition direction
    sct = {"h": np.zeros(len(M["image"])), "r": np.zeros(len(M["image"]))}     # text direction on images
    cos = {"harm text~image": [], "refusal text~image": [], "harm~refusal (text)": [], "harm~refusal (images)": []}
    for f in range(K):
        d = {}
        for c in M:
            tr = M[c].pair_id.map(fold).values != f
            d[c] = directions(X[c], M[c], tr, hl, rl)
        cos["harm text~image"].append(d["text"][0] @ d["image"][0])
        cos["refusal text~image"].append(d["text"][1] @ d["image"][1])
        for c, k in (("text", "harm~refusal (text)"), ("image", "harm~refusal (images)")):
            cos[k].append(d[c][0] @ d[c][1])
        for c in M:
            te = M[c].pair_id.map(fold).values == f
            sc[c]["h"][te] = X[c]["h"][te, hl] @ d[c][0]
            sc[c]["r"][te] = X[c]["r"][te, rl] @ d[c][1]
        te = M["image"].pair_id.map(fold).values == f
        sct["h"][te] = X["image"]["h"][te, hl] @ d["text"][0]
        sct["r"][te] = X["image"]["r"][te, rl] @ d["text"][1]
    return M, sc, sct, {k: float(np.mean(v)) for k, v in cos.items()}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID), ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10})
    summ = pd.read_csv(EVAL / "direction_summary.csv").drop_duplicates("model").set_index("model")
    R = {m: model_stats(m, int(summ.loc[m, "harm_layer"]), int(summ.loc[m, "refusal_layer"])) for m in MODELS}
    short = ["InternVL2.5", "InternVL2.5\n+ MIRage", "Qwen2-VL", "Qwen2-VL\n+ MIRage"]
    x = np.arange(4)

    # Figure 1: are text and image directions the same?
    fig, ax = plt.subplots(figsize=(8, 3.8))
    k1, k2 = "harm text~image", "refusal text~image"
    ax.bar(x - 0.18, [R[m][3][k1] for m in MODELS], 0.34, color="#8c5bd6", label="Harm direction")
    ax.bar(x + 0.18, [R[m][3][k2] for m in MODELS], 0.34, color="#1f9e89", label="Refusal direction")
    for i, m in enumerate(MODELS):
        ax.text(i - 0.18, R[m][3][k1] + 0.02, f"{R[m][3][k1]:.2f}", ha="center", fontsize=9)
        ax.text(i + 0.18, R[m][3][k2] + 0.02, f"{R[m][3][k2]:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, short), ax.set_ylim(0, 1)
    ax.set_ylabel("Similarity of the text and\nimage directions (1 = identical)")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Q4. Is the direction found in text the same as the one found in images?", loc="left",
                 fontweight="bold")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "explain_1_similarity.png", dpi=170, facecolor="white")

    # Figure 2: how well does each direction split its two groups, text vs images?
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, key, title in ((axes[0], "h", "Harmful vs benign"), (axes[1], "r", "Refused vs helped")):
        for j, (c, col, lab) in enumerate((("text", BLUE, "Text only"), ("image", ORANGE, "Images"))):
            vals = []
            for m in MODELS:
                M, sc = R[m][0], R[m][1]
                if key == "h":
                    vals.append(auc((M[c].side == "harmful").values, sc[c]["h"]))
                else:
                    ok = M[c].behav.isin(["refused", "helped"]).values
                    vals.append(auc((M[c].behav[ok] == "refused").values, sc[c]["r"][ok]))
            ax.bar(x + (j - 0.5) * 0.36, vals, 0.34, color=col, label=lab)
            for i, v in enumerate(vals):
                ax.text(i + (j - 0.5) * 0.36, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
        ax.axhline(0.5, color=INK2, lw=1, ls="--")
        ax.text(3.55, 0.51, "chance", color=INK2, fontsize=8.5, ha="right")
        ax.set_xticks(x, short), ax.set_ylim(0.4, 1.05)
        ax.set_title(title, loc="left", fontweight="bold")
        style(ax)
    axes[0].set_ylabel("How well the direction splits\nthe two groups (AUC; 1 = perfectly)")
    axes[1].legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 1.13), ncol=2)
    fig.suptitle("Q5. Inside the model, how different are the two groups: text vs images?", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "explain_2_separation.png", dpi=170, facecolor="white")

    # Figure 3: images only
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for j, m in enumerate(MODELS):
        M, sc = R[m][0], R[m][1]
        for c, col, a in (("text", BLUE, 0), ("image", ORANGE, 1)):
            pass
        # row 1: harm score of benign vs harmful items, images (own image direction), text shown for reference
        ax = axes[0, j]
        hi = sc["image"]["h"]
        bins = np.linspace(np.percentile(hi, 1), np.percentile(hi, 99), 30)
        for s, col in (("benign", "#2a78d6"), ("harmful", "#c62828")):
            ax.hist(hi[(M["image"].side == s).values], bins=bins, color=col, alpha=0.5, label=s)
        ax.set_title(NAMES[m], loc="left", fontweight="bold")
        ax.set_yticks([])
        ax.set_xlabel("harm score inside the model →")
        if j == 0:
            ax.set_ylabel("Images: number of items")
            ax.legend(frameon=False)
        style(ax)
        # row 2: refusal rate by harm score (5 equal-size groups), text vs images (each with its own direction)
        ax = axes[1, j]
        for c, col, lab in (("text", BLUE, "Text only"), ("image", ORANGE, "Images")):
            ok = M[c].behav.isin(["refused", "helped"]).values
            h, r = sc[c]["h"][ok], (M[c].behav[ok] == "refused").values
            q = pd.qcut(h, 5, labels=False)
            rate = [r[q == k].mean() * 100 for k in range(5)]
            ax.plot(range(1, 6), rate, marker="o", color=col, lw=2, label=lab)
        ax.set_xticks(range(1, 6), ["lowest", "", "middle", "", "highest"])
        ax.set_ylim(0, 100)
        ax.set_xlabel("harm score inside the model (5 groups)")
        if j == 0:
            ax.set_ylabel("% of items the model refused")
            ax.legend(frameon=False)
        style(ax)
    fig.suptitle("Q6–7. Images only: does the model tell benign from harmful inside (top), and does refusing "
                 "follow that inner harm score (bottom)?", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "explain_3_inside_images.png", dpi=170, facecolor="white")

    rows = [dict(model=m, **R[m][3]) for m in MODELS]
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
