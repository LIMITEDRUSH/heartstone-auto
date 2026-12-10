"""Plot the timing contrast and its paired interval by diagnostic decision window."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1] / "results/curriculum-37.2/upgrade-forks"
WINDOWS = (("early_paid_or_free", "Turns 1–3"), ("middle_paid", "Turns 4–5 · paid"),
           ("late_paid", "Turns 6–8 · paid"), ("free", "Turns 4–8 · free"))


def main():
    data = json.loads((ROOT / "stats.json").read_bytes())["seeds"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), sharex=True, sharey=True)
    conditions = (("up_minus_stay_model", -.12, "#176661", "o", "Frozen policy"),
                  ("up_minus_stay_assist", .12, "#ae4c2b", "s", "Two-turn recruitment assistance"))
    limit = 0
    missing = []
    for ax, (seed, groups) in zip(axes, sorted(data.items())):
        ax.set_title(f"Seed {seed}", fontsize=12)
        for i, (key, _) in enumerate(WINDOWS):
            record = groups["subgroups"][key]
            if record["halls"] < 2:
                missing.append((ax, i))
                continue
            for contrast, shift, color, marker, _ in conditions:
                delta = record["estimates"][contrast]["placement"]
                v, (lo, hi) = delta["estimate"], delta["ci95"]
                limit = max(limit, abs(lo), abs(hi))
                ax.errorbar(v, i+shift, xerr=[[v-lo], [hi-v]], color=color, marker=marker, capsize=3,
                            linewidth=1.5, markersize=5)
        ax.axvline(0, lw=1, color="#53636c", zorder=0)
        ax.grid(axis="x", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(WINDOWS)), [name for _, name in WINDOWS])
    axes[0].set_ylim(3.55, -.6)
    width = max(1, limit*1.12)
    axes[0].set_xlim(-width, width)
    for ax, i in missing:
        ax.text(-width*.95, i, "No eligible state", va="center", fontsize=9, color="#626e74")
    fig.suptitle("Placement after upgrading now versus taking the best alternative", fontsize=14)
    handles = [Line2D([0], [0], color=c, marker=m, label=s) for _, _, c, m, s in conditions]
    fig.legend(handles=handles, ncol=2, loc="upper center", bbox_to_anchor=(.56, .91), frameon=False)
    fig.supxlabel("Mean placement difference (negative favors upgrading now)", fontsize=10, y=.06)
    fig.text(.52, .005, "95% intervals resample whole diagnostic lobbies, with matched futures and actions.",
             ha="center", fontsize=8)
    fig.subplots_adjust(left=.17, right=.98, bottom=.22, top=.72, wspace=.17)
    fig.savefig(ROOT / "upgrade-by-window.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
