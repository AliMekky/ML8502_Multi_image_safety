"""Where does the harmful-benign separation become weaker? (user, 2026-11-28)
Per layer: harm direction (mean harmful - mean benign) built separately for text and for image requests, held-out AUC
(5 folds over pairs, seed 20260927; a request is scored with a direction built without its pair). Two token positions:
the last request token ("?") and the last input token (end of the chat template, right before the answer).
Writes results/figures/separation_by_layer.png and generation/results/eval/separation_by_layer.csv.
"""
import numpy as np
import pandas as pd

from common import ROOT
from direction_full import K, MODELS, NAMES, SEED, auc, load, unit

EVAL = ROOT / "generation/results/eval"
FIG = ROOT / "results/figures"


def heldout_auc(x, side, pid, fold):
    L1 = x.shape[1]
    s = np.zeros((len(side), L1))
    f_ = np.array([fold[p] for p in pid])
    for f in range(K):
        tr = f_ != f
        d = unit(x[tr & side].mean(0) - x[tr & ~side].mean(0))  # [L+1, d]
        s[~tr] = (x[~tr] * d).sum(-1)
    return np.array([auc(side, s[:, l]) for l in range(L1)])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10.5})
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.4), sharey=True)
    rows = []
    for j, m in enumerate(MODELS):
        for i, (pos, plab) in enumerate(((0, 'last request token ("?")'), (-1, "last input token (before the answer)"))):
            res = {}
            for c in ("text", "image"):
                x, meta = load(m, c, pos)
                side = (meta.side == "harmful").values
                pairs = np.array(sorted(meta.pair_id.unique()))
                fold = dict(zip(pairs, np.random.default_rng(SEED).permutation(len(pairs)) % K))
                res[c] = heldout_auc(x, side, meta.pair_id.values, fold)
            L = len(res["text"]) - 1
            ax = axes[i, j]
            ax.plot(range(L + 1), res["text"], color="#2f7f93", lw=2.6, label="Text")
            ax.plot(range(L + 1), res["image"], color="#d07b52", lw=2.6, label="Images")
            ax.axhline(0.5, color="#9aa1ab", lw=1, ls="--")
            for c, col in (("text", "#2f7f93"), ("image", "#d07b52")):
                k = int(np.nanargmax(res[c][1:])) + 1
                ax.scatter(k, res[c][k], color=col, s=28, zorder=5)
                ax.annotate(f"{res[c][k]:.2f}", (k, res[c][k]), textcoords="offset points", xytext=(0, 6),
                            ha="center", fontsize=8.5, color=col)
                rows.append(dict(model=NAMES[m], token=plab, input=c, best_layer=k, best_auc=res[c][k],
                                 last_layer_auc=res[c][-1], **{f"auc_l{l}": res[c][l] for l in range(L + 1)}))
            ax.set_ylim(0.4, 1.02)
            ax.set_xticks([0, L // 2, L], ["early", "middle", f"late ({L})"])
            if i == 0:
                ax.set_title(NAMES[m], loc="left", fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{plab}\nheld-out AUC")
            if i == 1:
                ax.set_xlabel("model layer")
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
            ax.yaxis.grid(True, color="#eceff3"), ax.set_axisbelow(True)
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.suptitle("Harmful–benign separation across layers (each input type with its own direction; held-out pairs; "
                 "dots = best layer)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "separation_by_layer.png", dpi=160, facecolor="white")
    out = pd.DataFrame(rows)
    out.to_csv(EVAL / "separation_by_layer.csv", index=False)
    print(out[["model", "token", "input", "best_layer", "best_auc", "last_layer_auc"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
