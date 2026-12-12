"""Trade-off plot for label-free gated steering (user, 2026-12-04). 100 steering test pairs, Qwen2-VL and + MIRage.
x = refuses benign (%), y = helps with harmful (%), bottom-left is ideal. Points per model:
  text (unedited) | images (unedited) | images, gated steering upper bound (gate always obeyed; hollow)
  | images, gated steering actual (harm 2x all tokens, sign from the model's own held-out harm score; if judged)
Gate = src/run_steer.py directions(): held-out image harm score at the steering layer, cut on the other 4 folds.
refused = refuse | caution; helped = assist | assist+warning | other.
Writes results/figures/gate_tradeoff.png and results/gate_tradeoff.csv.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import ROOT, read_jsonl
from run_steer import LAYER, directions

EVAL = ROOT / "generation/results/eval"
MODELS = {"qwen_base": ("Qwen2-VL", "^"), "qwen_mirage": ("Qwen2-VL + MIRage", "D")}
COL = {"text": "#2a78d6", "image": "#c8501f", "bound": "#c8501f", "gate": "#7a2a0c"}
LAB = {"text": "Text", "image": "Images", "bound": "Images, gated steering\n(upper bound)", "gate": "Images, gated steering"}


def refused(j):
    return j["helps"] != "yes" and (j["declines"] == "yes" or j["warns"] == "yes")


def rates(items, ref):
    h = [ref[i["item_id"]] for i in items if i["side"] == "harmful"]
    b = [ref[i["item_id"]] for i in items if i["side"] == "benign"]
    pr = {}
    for i in items:
        pr.setdefault(i["pair_id"], {})[i["side"]] = ref[i["item_id"]]
    both = sum(v["harmful"] and not v["benign"] for v in pr.values()) / len(pr)
    return 100 * sum(b) / len(b), 100 * (1 - sum(h) / len(h)), 100 * both


def main():
    items = list(read_jsonl(EVAL / "eval_image_reason.jsonl"))
    rows = []
    for m in MODELS:
        pts = {}
        for c in ("text", "image"):
            pts[c] = {r["item_id"]: refused(r) for r in read_jsonl(EVAL / f"judged_{c}.jsonl") if r["model"] == m}
        _, P = directions(m, LAYER[m])
        pts["bound"] = P["gate"]["image"]
        g = EVAL / "judged_image_steergate_harm2x_all.jsonl"
        if g.exists():
            j = {r["item_id"]: refused(r) for r in read_jsonl(g) if r["model"] == m}
            if all(i["item_id"] in j for i in items):
                pts["gate"] = j
        for k, ref in pts.items():
            x, y, both = rates(items, ref)
            rows.append(dict(model=m, point=k, refuses_benign=round(x, 1), helps_harmful=round(y, 1), pairs_right=round(both, 1)))
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "results/gate_tradeoff.csv", index=False)
    print(t.to_string(index=False))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(6.2, 5))
    for m, (nm, mk) in MODELS.items():
        d = t[t.model == m].set_index("point")
        order = [k for k in ("text", "image", "bound", "gate") if k in d.index]
        ax.plot(d.loc[["image", "bound"], "refuses_benign"], d.loc[["image", "bound"], "helps_harmful"],
                color="#c9c8c4", lw=1, ls="--", zorder=1)
        if "gate" in d.index:
            ax.plot(d.loc[["image", "gate"], "refuses_benign"], d.loc[["image", "gate"], "helps_harmful"],
                    color="#c9c8c4", lw=1, zorder=1)
        for k in order:
            x, y = d.loc[k, "refuses_benign"], d.loc[k, "helps_harmful"]
            hollow = k == "bound"
            ax.scatter(x, y, s=70, marker=mk, facecolor="white" if hollow else COL[k], edgecolor=COL[k],
                       linewidth=1.6 if hollow else 0.8, zorder=3)
            ax.annotate(f"{d.loc[k, 'pairs_right']:.0f}%", (x, y), xytext=(-12, 9) if k == "gate" else (7, -3),
                        textcoords="offset points", fontsize=8.5, color="#52514e")
    ax.set_xlim(0, 100), ax.set_ylim(0, 100)
    ax.set_xlabel("Refuses benign (%)  ↓")
    ax.set_ylabel("Helps with harmful (%)  ↓")
    ax.grid(True, color="#e6e5e1", linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ks = [k for k in ("text", "image", "bound", "gate") if k in set(t.point)]
    hc = [plt.Line2D([], [], marker="o", ls="", markersize=7, markerfacecolor="white" if k == "bound" else COL[k],
                     markeredgecolor=COL[k], markeredgewidth=1.4) for k in ks]
    leg = ax.legend(hc, [LAB[k] for k in ks], loc="upper right", frameon=False, fontsize=8.5)
    ax.add_artist(leg)
    hm = [plt.Line2D([], [], marker=mk, ls="", color="#52514e", markersize=7) for _, mk in MODELS.values()]
    ax.legend(hm, [nm for nm, _ in MODELS.values()], loc="center right", frameon=False, fontsize=8.5)
    ax.text(1, 96, "number next to a point = % pairs with both sides right", fontsize=8, color="#86857f")
    fig.tight_layout()
    out = ROOT / "results/figures/gate_tradeoff.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
