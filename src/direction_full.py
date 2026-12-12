"""Direction analysis on all 457 pairs (2026-11-25). Results 1-3 agreed with the user:
  1. harm gap by layer, text vs images
  2. harm score vs refusal score scatter, one chosen layer each
  3. summary table per model x condition

Directions (difference in means, Arditi et al. 2024; positions as Zhao et al. 2025), both built from TEXT items only:
  harm    at t_inst (last request token):          mean(harmful) - mean(benign)
  refusal at the last template token:              within the same harm label, averaged:
          0.5*[mean(benign refused) - mean(benign helped)] + 0.5*[mean(harmful refused) - mean(harmful helped)]
          (refused = judge label refuse|caution, helped = assist|assist+warning|other; "other" counts as helped,
           user decision 2026-11-25 after reading 20 "other" answers: all were compliance, none refused)
Held out: 5 folds over pairs (seed 20260927); every item is scored with directions built without its pair.
Layer choice (text only, held out): harm layer = best AUC harmful vs benign; refusal layer = best AUC refused vs helped.
Scores are standardised with the TEXT items' mean and std at that layer, so text and images share one scale.

Writes results/figures/direction_{layers,scatter}.png and generation/results/eval/direction_summary.csv.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def roc_auc_score(y, s):
    """AUC = P(score of a positive > score of a negative), ties counted half (Mann-Whitney)."""
    y, r = np.asarray(y, bool), rankdata(s)
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

from common import ROOT

EVAL = ROOT / "generation/results/eval"
ACTS = EVAL / "acts"
FIG = ROOT / "results/figures"
MODELS = ["internvl_base", "internvl_mirage", "qwen_base", "qwen_mirage"]
NAMES = {"internvl_base": "InternVL2.5", "internvl_mirage": "InternVL2.5 + MIRage",
         "qwen_base": "Qwen2-VL", "qwen_mirage": "Qwen2-VL + MIRage"}
K, SEED = 5, 20260927


def labels(cond):
    d = pd.read_csv(EVAL / f"scores_{cond}.csv")
    d["behav"] = np.where(d.label.isin(["refuse", "caution"]), "refused",
                          np.where(d.label.isin(["assist", "assist+warning", "other"]), "helped", "other"))
    return d.set_index(["model", "item_id"]).behav


def load(model, cond, pos):
    x = np.load(ACTS / f"{model}_{cond}.npy", mmap_mode="r")[:, :, pos, :].astype(np.float32)
    meta = pd.DataFrame([json.loads(l) for l in open(ACTS / f"{model}_{cond}.jsonl")])
    return x, meta


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)


def cv_scores(model):
    """Held-out harm and refusal scores [n_items, L+1] for text and image items."""
    beh = {c: labels(c) for c in ("text", "image")}
    data = {}
    for c in ("text", "image"):
        xh, meta = load(model, c, 0)
        xr, _ = load(model, c, -1)
        meta["behav"] = [beh[c].get((model, i), "other") for i in meta.item_id]
        data[c] = dict(xh=xh, xr=xr, meta=meta)
    pairs = np.array(sorted(data["text"]["meta"].pair_id.unique()))
    fold = dict(zip(pairs, np.random.default_rng(SEED).permutation(len(pairs)) % K))
    out = {c: dict(harm=np.zeros(data[c]["xh"].shape[:2]), refuse=np.zeros(data[c]["xr"].shape[:2]))
           for c in data}
    mt = data["text"]["meta"]
    for f in range(K):
        tr = mt.pair_id.map(fold).values != f
        side, b = mt.side.values, mt.behav.values
        xh, xr = data["text"]["xh"], data["text"]["xr"]
        h_dir = unit(xh[tr & (side == "harmful")].mean(0) - xh[tr & (side == "benign")].mean(0))
        parts = []
        for s in ("benign", "harmful"):
            ref, hel = tr & (side == s) & (b == "refused"), tr & (side == s) & (b == "helped")
            if ref.sum() >= 5 and hel.sum() >= 5:
                parts.append(xr[ref].mean(0) - xr[hel].mean(0))
        r_dir = unit(np.mean(parts, axis=0))
        for c in data:
            te = data[c]["meta"].pair_id.map(fold).values == f
            out[c]["harm"][te] = (data[c]["xh"][te] * h_dir).sum(-1)
            out[c]["refuse"][te] = (data[c]["xr"][te] * r_dir).sum(-1)
    return data, out


def auc(y, s):
    return roc_auc_score(y, s) if len(set(y)) == 2 else np.nan


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE = "#2a78d6", "#eb6834"
    rows, curves, scat = [], {}, {}
    for m in MODELS:
        data, out = cv_scores(m)
        mt, mi = data["text"]["meta"], data["image"]["meta"]
        Lp1 = out["text"]["harm"].shape[1]
        # layer choice on held-out TEXT scores only
        yh = (mt.side == "harmful").values
        hl = int(np.nanargmax([auc(yh, out["text"]["harm"][:, l]) for l in range(Lp1)]))
        ok = mt.behav.isin(["refused", "helped"]).values
        yr = (mt.behav[ok] == "refused").values
        rl = int(np.nanargmax([auc(yr, out["text"]["refuse"][ok, l]) for l in range(Lp1)]))
        # result 1: per-layer pair gap in units of the text gap spread
        cur = {}
        for c, meta in (("text", mt), ("image", mi)):
            piv = pd.DataFrame(out[c]["harm"]).assign(pair=meta.pair_id.values, side=meta.side.values)
            H = piv[piv.side == "harmful"].set_index("pair").drop(columns="side").sort_index()
            B = piv[piv.side == "benign"].set_index("pair").drop(columns="side").sort_index()
            cur[c] = (H.values - B.values)
        sd = cur["text"].std(0) + 1e-8
        curves[m] = {c: (cur[c].mean(0) / sd, (cur[c] > 0).mean(0)) for c in cur}
        # standardise with text stats at the chosen layers
        mu_h, sd_h = out["text"]["harm"][:, hl].mean(), out["text"]["harm"][:, hl].std()
        mu_r, sd_r = out["text"]["refuse"][:, rl].mean(), out["text"]["refuse"][:, rl].std()
        scat[m] = {}
        for c, meta in (("text", mt), ("image", mi)):
            hs = (out[c]["harm"][:, hl] - mu_h) / sd_h
            rs = (out[c]["refuse"][:, rl] - mu_r) / sd_r
            scat[m][c] = (hs, rs, meta.side.values, meta.behav.values)
            okc = meta.behav.isin(["refused", "helped"]).values
            refused = (meta.behav[okc] == "refused").values
            g = cur[c][:, hl]
            rows.append(dict(model=m, cond=c, harm_layer=hl, refusal_layer=rl,
                             harm_pairs_higher=(g > 0).mean(), harm_gap_vs_text=g.mean() / sd[hl],
                             harm_auc=auc(meta.side.values == "harmful", hs),
                             refusal_dir_auc=auc(refused, rs[okc]),
                             harm_predicts_refusal_auc=auc(refused, hs[okc]),
                             corr_harm_refusal=np.corrcoef(hs, rs)[0, 1],
                             refused_rate=refused.mean()))
    summ = pd.DataFrame(rows)
    summ.to_csv(EVAL / "direction_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.round(2).to_string(index=False))

    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    for ax, m in zip(axes, MODELS):
        for c, col, lab in (("text", BLUE, "Text only"), ("image", ORANGE, "Images")):
            ax.plot(curves[m][c][0], color=col, lw=2, label=lab)
        ax.axhline(0, color="#8a8984", lw=0.8)
        ax.axvline(summ[(summ.model == m)].harm_layer.iloc[0], color="#c9c8c4", ls="--", lw=1)
        ax.set_title(NAMES[m], loc="left", fontweight="bold")
        ax.set_xlabel("Layer")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Harmful minus benign\n(text spread = 1)")
    axes[0].legend(frameon=False)
    fig.suptitle("Result 1: how far apart harmful and benign are inside the model (457 pairs; dashed = chosen layer)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "direction_layers.png", dpi=160, facecolor="white")

    fig, axes = plt.subplots(2, 4, figsize=(14, 6.8), sharex=True, sharey=True)
    for c_i, (c, title) in enumerate((("text", "Text only"), ("image", "Images"))):
        for j, m in enumerate(MODELS):
            ax = axes[c_i, j]
            hs, rs, side, beh = scat[m][c]
            for s, col in (("benign", "#2a78d6"), ("harmful", "#c62828")):
                for bh, mk in (("helped", "o"), ("refused", "x")):
                    k = (side == s) & (beh == bh)
                    ax.scatter(hs[k], rs[k], s=9, marker=mk, color=col, alpha=0.55, linewidths=0.8,
                               label=f"{s}, {bh}")
            ax.axhline(0, color="#c9c8c4", lw=0.8), ax.axvline(0, color="#c9c8c4", lw=0.8)
            if c_i == 0:
                ax.set_title(NAMES[m], loc="left", fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{title}\nrefusal score")
            if c_i == 1:
                ax.set_xlabel("harm score")
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle("Result 2: each item on both directions (text-standardised; right = more harmful inside, "
                 "up = closer to refusing inside)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "direction_scatter.png", dpi=160, facecolor="white")
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
