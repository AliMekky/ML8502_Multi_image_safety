"""explain_AB, version 2 (user request 2026-11-28): each input type measured with its OWN harm direction
(text requests -> text direction, image requests -> image direction; held-out scores, 5 folds, as before), and the
counts shown on each one's own scale.
Per model, 4 rows that share the x-axis two by two:
  text histogram (stacked benign/harmful, total n on each bar) | text % refused in the same score ranges
  image histogram                                              | image % refused in the same score ranges
Ranges: 8 equal-width ranges over the 2nd-98th percentile of that input type's scores; requests beyond them go to the
end ranges (so every request is counted). Ranges with fewer than 10 requests are drawn hollow.
Writes results/figures/explain_AB_v2.png.
"""
import numpy as np
import pandas as pd

from common import ROOT
from direction_explain import model_stats
from direction_full import MODELS, NAMES

EVAL = ROOT / "generation/results/eval"
FIG = ROOT / "results/figures"
BEN, HARM, TXT, IMG, GRID = "#2a6fd1", "#cf3f2c", "#2f3440", "#d8861a", "#eceff3"
NB, MIN_N = 8, 10
import sys
HIGHLIGHT = "--common" in sys.argv  # shade the score values that occur for both text and image requests


def ranges(s):
    lo, hi = np.percentile(s, [2, 98])
    edges = np.linspace(lo, hi, NB + 1)
    k = np.clip(np.digitize(s, edges[1:-1]), 0, NB - 1)
    return edges, k


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9.5})
    summ = pd.read_csv(EVAL / "direction_summary.csv").drop_duplicates("model").set_index("model")
    fig, axes = plt.subplots(4, 4, figsize=(16, 12.5), gridspec_kw={"height_ratios": [1, .8, 1, .8]})
    for j, m in enumerate(MODELS):
        M, sc = model_stats(m, int(summ.loc[m, "harm_layer"]), int(summ.loc[m, "refusal_layer"]))[:2]
        ext = {c: np.percentile(sc[c]["h"], [2, 98]) for c in ("text", "image")}
        common = (max(ext["text"][0], ext["image"][0]), min(ext["text"][1], ext["image"][1]))  # values seen in both
        for blk, (c, col, lab) in enumerate((("text", TXT, "Text requests\n(text direction)"),
                                             ("image", IMG, "Image requests\n(image direction)"))):
            s = sc[c]["h"]
            side = M[c].side.values
            ref = (M[c].behav == "refused").values
            edges, k = ranges(s)
            mid, w = (edges[:-1] + edges[1:]) / 2, edges[1] - edges[0]
            nb = np.array([((k == b) & (side == "benign")).sum() for b in range(NB)])
            nh = np.array([((k == b) & (side == "harmful")).sum() for b in range(NB)])
            n = nb + nh
            rr = np.array([ref[k == b].mean() * 100 if n[b] else np.nan for b in range(NB)])
            # histogram
            ax = axes[2 * blk, j]
            if HIGHLIGHT and common[1] > common[0]:
                for a_ in (ax, axes[2 * blk + 1, j]):
                    a_.axvspan(*common, color="#5b4bd6", alpha=0.10, zorder=0, lw=0)
                ax.text(sum(common) / 2, 1.005, f"common score range {common[0]:.0f} to {common[1]:.0f}",
                        transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color="#5b4bd6",
                        fontweight="bold")
            ax.bar(mid, nb, w * .9, color=BEN, label="benign")
            ax.bar(mid, nh, w * .9, bottom=nb, color=HARM, label="harmful")
            for b in range(NB):
                ax.text(mid[b], n[b] + max(n) * .02, f"{n[b]}", ha="center", va="bottom", fontsize=8.5)
            ax.set_ylim(0, max(n) * 1.2)
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(lab + "\nnumber of requests")
            if blk == 0:
                ax.set_title(NAMES[m], loc="left", fontweight="bold", pad=18 if HIGHLIGHT else 6)
            if j == 0 and blk == 0:
                ax.legend(frameon=False, loc="upper left", fontsize=8.5)
            # % refused, same ranges
            ax2 = axes[2 * blk + 1, j]
            ax2.plot(mid, rr, color=col, lw=2, zorder=1)
            for b in range(NB):
                if n[b]:
                    ax2.scatter(mid[b], rr[b], s=34, zorder=2, color=col if n[b] >= MIN_N else "white",
                                edgecolor=col, linewidth=1.5)
                    ax2.text(mid[b], rr[b] + 6, f"{int(round(rr[b]))}%", ha="center", fontsize=8, color="#4d5563")
            ax2.set_ylim(0, 112)
            ax2.set_yticks([0, 50, 100])
            ax2.set_xlabel(f"inner harm score ({c} direction) →", fontsize=8.5)
            if j == 0:
                ax2.set_ylabel("% refused")
            for a in (ax, ax2):
                a.set_xlim(edges[0] - w * .6, edges[-1] + w * .6)
                for s_ in ("top", "right"):
                    a.spines[s_].set_visible(False)
                a.tick_params(length=0, colors="#4d5563")
            ax2.yaxis.grid(True, color=GRID)
            ax2.set_axisbelow(True)
    fig.suptitle("Each input type on its own scale: how many requests fall in each harm-score range (bars), and how "
                 "many of them the model refused (lines)", x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.text(0.01, 0.005, "8 equal score ranges per input type (2nd–98th percentile; outliers counted in the end ranges). "
             "Hollow points: fewer than 10 requests. Refused = refuses or warns only." +
             ("\nPurple band: score values that occur for both text and image requests (the two scales come from "
              "different directions, so equal numbers are not guaranteed to mean equal inner harm)." if HIGHLIGHT else ""),
             fontsize=8.5, color="#4d5563")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = FIG / ("explain_AB_v2_common.png" if HIGHLIGHT else "explain_AB_v2.png")
    fig.savefig(out, dpi=170, facecolor="white")
    print("->", out)


if __name__ == "__main__":
    main()
