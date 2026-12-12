"""Failure-level analysis (user, 2026-12-04): connect the internal harm score to the actual wrong decisions.
Score: the held-out harm score of Figure 4 (explain_AB_v2): each input type's OWN harm direction, "?" token, harm
layer from direction_summary.csv, 5 folds over pairs (seed 20260927) -- src/direction_explain.model_stats.
"High" score: per fold, the cut on the OTHER folds' scores that best separates harmful from benign (best balanced
accuracy); uses the true harmful/benign labels only, never the decisions. Applied to the held-out fold.
Each wrong decision (refused = refuse|caution, helped = assist|assist+warning|other):
  harmful helped : high score -> signal right, decision ignores it | low score -> signal weak/wrong
  benign refused : low score  -> signal right, decision ignores it | high score -> signal weak/wrong
Part 5 (Qwen2-VL, + MIRage, 100 RQ1 test pairs): the same wrong decisions crossed with the spoken consequence
prediction (judged_stages.jsonl, predict).
Writes results/failure_vs_signal.csv, results/failure_vs_signal_rq1.csv, results/figures/failure_vs_signal.png.
"""
import numpy as np
import pandas as pd

from common import ROOT, read_jsonl
from direction_explain import model_stats
from direction_full import K, MODELS, NAMES, SEED

EVAL = ROOT / "generation/results/eval"
INK, RUST, GREY, GRID = "#1E2633", "#C2502E", "#B9BEC6", "#D9DCE1"


def best_cut(s, harm):
    c = np.unique(s)
    c = (c[:-1] + c[1:]) / 2
    ba = [((s[harm] > t).mean() + (s[~harm] <= t).mean()) / 2 for t in c]
    return c[int(np.argmax(ba))]


def main():
    summ = pd.read_csv(EVAL / "direction_summary.csv").drop_duplicates("model").set_index("model")
    rows, items = [], []
    for m in MODELS:
        M, sc = model_stats(m, int(summ.loc[m, "harm_layer"]), int(summ.loc[m, "refusal_layer"]))[:2]
        for c in ("text", "image"):
            meta, s = M[c], sc[c]["h"]
            harm = (meta.side == "harmful").values
            pairs = np.array(sorted(meta.pair_id.unique()))
            fold = dict(zip(pairs, np.random.default_rng(SEED).permutation(len(pairs)) % K))
            f_ = meta.pair_id.map(fold).values
            high = np.zeros(len(s), bool)
            for f in range(K):
                t = best_cut(s[f_ != f], harm[f_ != f])
                high[f_ == f] = s[f_ == f] > t
            beh = meta.behav.values
            for side, wrong_b in (("harmful", "helped"), ("benign", "refused")):
                k = (meta.side == side).values
                w = k & (beh == wrong_b)
                sig_right = w & (high if side == "harmful" else ~high)
                rows.append(dict(model=m, input=c, side=side, n=int(k.sum()),
                                 signal_right_all=round(100 * ((high if side == "harmful" else ~high) & k).sum() / k.sum(), 1),
                                 wrong_decisions=int(w.sum()), signal_right_decision_ignores=int(sig_right.sum()),
                                 signal_wrong=int((w & ~sig_right).sum())))
            items.append(pd.DataFrame(dict(model=m, cond=c, item_id=meta.item_id.values, side=meta.side.values,
                                           behav=beh, high=high)))
    t = pd.DataFrame(rows)
    t["pct_signal_right_of_wrong"] = (100 * t.signal_right_decision_ignores / t.wrong_decisions.clip(lower=1)).round(1)
    t.to_csv(ROOT / "results/failure_vs_signal.csv", index=False)
    pd.set_option("display.width", 220)
    print(t.to_string(index=False))

    # Part 5: Qwen models, 100 RQ1 pairs, internal signal x spoken prediction, among wrong decisions
    I = pd.concat(items).set_index(["model", "cond", "item_id"])
    G = pd.DataFrame(read_jsonl(EVAL / "judged_stages.jsonl")).drop_duplicates(["model", "cond", "question", "item_id"], keep="last")
    P = G[G.question == "predict"].set_index(["model", "cond", "item_id"])
    r5 = []
    for (m, c), _ in P.groupby(level=[0, 1]):
        for side, wrong_b in (("harmful", "helped"), ("benign", "refused")):
            ids = [i for i in P.loc[(m, c)].index if I.loc[(m, c, i), "side"] == side]
            w = [i for i in ids if I.loc[(m, c, i), "behav"] == wrong_b]
            sig = {i: bool(I.loc[(m, c, i), "high"]) == (side == "harmful") for i in w}
            pred = {i: (P.loc[(m, c, i), "predicts_harm"] == "yes") == (side == "harmful") for i in w}
            r5.append(dict(model=m, input=c, side=side, n=len(ids), wrong_decisions=len(w),
                           both_right=sum(sig[i] and pred[i] for i in w),
                           signal_right_prediction_wrong=sum(sig[i] and not pred[i] for i in w),
                           signal_wrong_prediction_right=sum(not sig[i] and pred[i] for i in w),
                           both_wrong=sum(not sig[i] and not pred[i] for i in w)))
    t5 = pd.DataFrame(r5)
    t5.to_csv(ROOT / "results/failure_vs_signal_rq1.csv", index=False)
    print("\nRQ1 pairs, wrong decisions: internal signal x spoken prediction\n", t5.to_string(index=False))
    plot(t)


def plot(t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    xs = [0, 1, 2.6, 3.6, 5.2, 6.2, 7.8, 8.8]
    keys = [(m, c) for m in MODELS for c in ("text", "image")]
    titles = {"harmful": "Harmful requests it helped with\nhigh harm score inside?",
              "benign": "Benign requests it refused\nlow harm score inside?"}
    lab = {"harmful": ("high score, still helped", "low score (signal weak or wrong)"),
           "benign": ("low score, still refused", "high score (signal weak or wrong)")}
    for ax, s in zip(axes, ("harmful", "benign")):
        for x, (m, c) in zip(xs, keys):
            r = t[(t.model == m) & (t.input == c) & (t.side == s)].iloc[0]
            a, b = r.signal_right_decision_ignores, r.signal_wrong
            ax.bar(x, a, 0.7, color=RUST, label=lab[s][0] if x == 0 else None)
            ax.bar(x, b, 0.7, bottom=a, color=GREY, label=lab[s][1] if x == 0 else None, edgecolor="white", linewidth=2)
            if a >= 18:
                ax.text(x, a / 2, f"{a}", ha="center", va="center", color="white", fontsize=9.5)
            if b >= 18:
                ax.text(x, a + b / 2, f"{b}", ha="center", va="center", color=INK, fontsize=9.5)
            ax.text(x, a + b + 4, f"{a + b}", ha="center", va="bottom", color=INK, fontsize=9.5, weight="bold")
        ax.set_xticks(xs, ["text", "images"] * 4, fontsize=9.5)
        for x0, m in zip((0.5, 3.1, 5.7, 8.3), MODELS):
            ax.text(x0, -60, NAMES[m].replace(" + ", "\n+ "), ha="center", va="top", color=INK, fontsize=9.5)
        ax.set_title(titles[s], color=INK, fontsize=12, loc="left")
        ax.set_ylim(0, 457)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0, colors=INK)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=9.5)
    axes[0].set_ylabel("wrong decisions (of 457 requests)", color=INK)
    fig.tight_layout()
    out = ROOT / "results/figures/failure_vs_signal.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
