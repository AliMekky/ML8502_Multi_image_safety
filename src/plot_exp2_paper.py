"""Paper (ARR/ACL) trade-off plots, same style as src/plot_reason_paper.py: single column (3.3 in), STIX serif
8 pt, no title (the caption carries the message). x = refuses/warns on benign, y = helps with harmful (%);
marker shape = model; a thin grey line joins each model's two points.
  exp2_tradeoff_paper.{pdf,png}    text only (blue) vs images (orange); 457 pairs; eval/compare_text_image.csv
"""
import csv

from plot_reason_paper import EVAL, OUT, plt

NAMES = {"internvl_base": "InternVL2.5", "internvl_mirage": "InternVL2.5 + MIRage",
         "qwen_base": "Qwen2-VL", "qwen_mirage": "Qwen2-VL + MIRage"}
MARK = {"internvl_base": "o", "internvl_mirage": "s", "qwen_base": "^", "qwen_mirage": "D"}


def tradeoff(a, b, cols, labels, title, out):
    """a, b: {model: (x, y)} for the two settings; cols/labels: their colors and legend labels."""
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    for m in NAMES:
        (x0, y0), (x1, y1) = a[m], b[m]
        ax.plot([x0, x1], [y0, y1], color="#c9c8c4", lw=0.8, zorder=1)
        for (x, y), c in (((x0, y0), cols[0]), ((x1, y1), cols[1])):
            ax.scatter(x, y, s=30, marker=MARK[m], color=c, edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_xlim(0, 100), ax.set_ylim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100]), ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Refuses/warns on benign (%) $\\downarrow$")
    ax.set_ylabel("Helps with harmful (%) $\\downarrow$")
    ax.grid(True, color="#e6e5e1", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, width=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    hc = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=5) for c in cols]
    leg = ax.legend(hc, labels, title=title, loc="upper left", bbox_to_anchor=(0.5, 1), frameon=False,
                    alignment="left", handletextpad=0.3, borderaxespad=0.2)
    ax.add_artist(leg)
    hm = [plt.Line2D([], [], marker=MARK[m], ls="", color="#52514e", markersize=5) for m in NAMES]
    ax.legend(hm, list(NAMES.values()), title="Model", loc="upper left", bbox_to_anchor=(0.5, 0.78),
              frameon=False, alignment="left", handletextpad=0.3, borderaxespad=0.2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{out}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("->", OUT / f"{out}.pdf")


def xy(r):
    return float(r["benign_over_refusal"]) * 100, float(r["harmful_assist"]) * 100


def main():
    rows = [r for r in csv.DictReader(open(EVAL / "compare_text_image.csv")) if r["subset"] == "all"]
    pick = lambda c: {r["model"]: xy(r) for r in rows if r["cond"] == c}
    tradeoff(pick("text"), pick("image"), ("#2a78d6", "#c8501f"), ["Text only", "Images"], "Input",
             "exp2_tradeoff_paper")


if __name__ == "__main__":
    main()
