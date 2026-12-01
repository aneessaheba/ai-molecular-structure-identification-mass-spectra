"""Figures 12 and 13 of the final report, drawn from the numbers in Tables II and V.

Run from the repository root:  python docs/report/final/make_figures.py
Update the two lists below together with the tables when a score changes.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "figures"
BLUE, ORANGE = "#257de0", "#f47230"      # categorical slots 1 and 2
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight"})

# (label, public score) in submission order, scored submissions only (Table V).
TEAM_A = [("E002\nbaseline", 0.135), ("E711", 0.130), ("E702", 0.153), ("E006", 0.135), ("pipeline\nunchanged", 0.512),
          ("E501", 0.134), ("E502", 0.133), ("E007", 0.512), ("E202", 0.073), ("E201", 0.063),
          ("E008", 0.506), ("E009", 0.500)]
TEAM_B = [("E103", 0.137), ("E102", 0.098), ("E101", 0.089), ("E002\nbaseline", 0.135), ("E106", 0.291), ("E601", 0.144),
          ("E602", 0.235), ("E107", 0.178), ("E112", 0.282), ("E301", 0.130), ("E302", 0.125), ("baseline\ncopy", 0.135),
          ("E115", 0.511), ("E401", 0.000), ("E402", 0.085), ("E403", 0.101)]

# (id, local Class 1 MRR@25, public score) for models built by the team with both numbers (Table II).
MODELS = [("E201", 0.301, 0.063), ("E202", 0.315, 0.073), ("E402", 0.498, 0.085), ("E403", 0.885, 0.101), ("E101", 0.419, 0.089), ("E102", 0.471, 0.098),
          ("E302", 0.611, 0.125), ("E301", 0.648, 0.130), ("E711", 0.861, 0.130), ("E502", 0.911, 0.133),
          ("E501", 0.929, 0.134), ("E002", 0.879, 0.135), ("E006", 0.929, 0.135), ("E103", 0.896, 0.137),
          ("E601", 0.934, 0.144), ("E107", 0.880, 0.178), ("E602", 0.911, 0.235), ("E112", 0.930, 0.282),
          ("E106", 0.745, 0.291)]


def score_over_time():
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharey=True)
    for ax, (name, rows, color) in zip(axes, (("Team _a", TEAM_A, BLUE), ("Team _b", TEAM_B, ORANGE))):
        x = range(1, len(rows) + 1)
        y = [s for _, s in rows]
        best = [max(y[:i + 1]) for i in range(len(y))]
        ax.step(x, best, where="post", color=color, lw=2, label="team best so far")
        ax.scatter(x, y, s=34, color=color, edgecolor="white", linewidth=1.2, zorder=3, label="submission")
        ax.axhline(0.135, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.text(len(rows) + 0.45, 0.135, "baseline 0.135", va="center", ha="left", fontsize=7.5, color=MUTED)
        ax.set_xticks(list(x))
        ax.set_xticklabels([l for l, _ in rows], fontsize=7)
        ax.set_xlim(0.5, len(rows) + 0.5)
        ax.set_ylim(0, 0.56)
        ax.set_ylabel("public MRR@25")
        ax.set_title(name, loc="left", fontsize=10, color=INK, fontweight="bold")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        i = max(range(len(y)), key=lambda k: y[k])
        ax.annotate(f"{y[i]:.3f}", (i + 1, y[i]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=INK)
        ax.legend(loc="upper left", frameon=False, fontsize=8)
    axes[1].set_xlabel("submissions in order")
    fig.tight_layout()
    fig.savefig(OUT / "fig12_score_over_time.png")
    plt.close(fig)


def local_vs_public():
    rows = sorted(MODELS, key=lambda r: r[2])
    fig, ax = plt.subplots(figsize=(7.0, 5.4))
    for i, (name, local, public) in enumerate(rows):
        ax.plot([public, local], [i, i], color=GRID, lw=2, zorder=1)
    ax.scatter([r[1] for r in rows], range(len(rows)), s=42, color=BLUE, edgecolor="white", linewidth=1.2, zorder=3,
               label="local validation (Class 1)")
    ax.scatter([r[2] for r in rows], range(len(rows)), s=42, color=ORANGE, edgecolor="white", linewidth=1.2, zorder=3,
               label="public leaderboard")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("MRR@25")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    for i, (name, local, public) in enumerate(rows):
        if name in ("E106", "E602", "E112"):
            ax.text(public + 0.012, i + 0.28, f"{public:.3f}", fontsize=7.5, color=INK, va="bottom")
    fig.tight_layout()
    fig.savefig(OUT / "fig13_local_vs_public.png")
    plt.close(fig)


if __name__ == "__main__":
    score_over_time()
    local_vs_public()
    print("wrote", sorted(p.name for p in OUT.glob("fig1[23]_*.png")))
