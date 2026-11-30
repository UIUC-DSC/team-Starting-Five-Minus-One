"""Charts for the four-point line simulation.

1. four_point_breakeven.png - each player's 4P% vs their adjusted 3P%.
   The dashed line is the break-even point (4P% = 0.75 x Adj 3P%):
   players above it score more per shot from 30+ ft, players below it score less.
2. four_point_edge.png - points per shot gained or lost on a 4-point attempt
   compared with that player's 3-point attempt, ranked.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nba_four_point_datasets import MIN_4PA, career

HELPS = "#2a78d6"   # blue
HURTS = "#eb6834"   # orange
FEW = "#b9b8b3"     # gray: too few attempts to judge
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e6e5e0"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2,
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
})


def pct(ax_axis):
    ax_axis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))


# ---------- 1. Break-even scatter ----------
d = career[career["4PA"] > 0]
fig, ax = plt.subplots(figsize=(9, 6.5))
ax.grid(color=GRID, linewidth=0.8)
ax.set_axisbelow(True)

x = np.linspace(d["Adj 3P%"].min() - 0.01, d["Adj 3P%"].max() + 0.01, 50)
ax.plot(x, 0.75 * x, ls="--", lw=1.5, color=INK_2)
ax.text(x[-1], 0.75 * x[-1], "  break-even\n  4P% = 0.75 × 3P%", color=INK_2, va="center", fontsize=9)

for verdict, color in [("Too few 4PA", FEW), ("Hurts", HURTS), ("Helps", HELPS)]:
    g = d[d["4PT Verdict"] == verdict]
    label = f"Too few attempts (<{MIN_4PA} 4PA)" if verdict == "Too few 4PA" else verdict
    ax.scatter(g["Adj 3P%"], g["4P%"], s=12 + g["4PA"] * 0.6, color=color,
               edgecolor=SURFACE, linewidth=1.5, alpha=0.9, label=label, zorder=3)

# Label the qualifying players furthest from the line, plus the highest-volume ones
q = d[d["4PA"] >= MIN_4PA]
to_label = set(q.nlargest(5, "4P% vs Break-even")["Player"]) \
    | set(q.nsmallest(5, "4P% vs Break-even")["Player"]) \
    | set(q.nlargest(4, "4PA")["Player"])
left = {"Austin Reaves"}  # label on the left to avoid overlapping neighbours
for _, r in q[q["Player"].isin(to_label)].iterrows():
    on_left = r["Player"] in left
    ax.annotate(r["Player"], (r["Adj 3P%"], r["4P%"]), xytext=(-6, -10) if on_left else (5, 4),
                ha="right" if on_left else "left",
                textcoords="offset points", fontsize=8, color=INK)

pct(ax.xaxis)
pct(ax.yaxis)
ax.set_xlabel("Adjusted 3P% (3-pointers inside 30 ft)")
ax.set_ylabel("4P% (shots from 30+ ft, heaves excluded)")
ax.set_title("Would a 4-point line help these shooters?\n"
             "Above the line, a 30+ ft shot is worth more than their 3-pointer. Dot size = 4PA (2021-22 to 2025-26).",
             loc="left", fontsize=11, color=INK)
leg = ax.legend(loc="upper left", frameon=False, markerscale=0.7)
for h in leg.legend_handles:
    h.set_sizes([40])
fig.tight_layout()
fig.savefig("four_point_breakeven.png", dpi=150)

# ---------- 2. Ranked edge bars ----------
q = career[career["4PA"] >= MIN_4PA].sort_values("4PT Edge (pts/shot)")
fig, ax = plt.subplots(figsize=(8, 0.26 * len(q) + 1.4))
colors = [HELPS if v > 0 else HURTS for v in q["4PT Edge (pts/shot)"]]
ax.barh(q["Player"], q["4PT Edge (pts/shot)"], color=colors, height=0.7)
ax.axvline(0, color=INK_2, lw=1)
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0, labelsize=8, labelcolor=INK)
ax.set_ylim(-0.6, len(q) - 0.4)
ax.set_xlabel("Points per shot: 4-point attempt minus 3-point attempt")
ax.set_title(f"4-point edge by player (min {MIN_4PA} attempts from 30+ ft)\n"
             "Blue = helps, orange = hurts", loc="left", fontsize=11, color=INK)
fig.tight_layout()
fig.savefig("four_point_edge.png", dpi=150)

# ---------- 3. Threat map: projected 4P% vs propensity ----------
from nba_four_point_threat import (ELITE_4P, PROPENSITY_CUTOFF, THREAT_4P, TIER_ORDER,
                                   threat)

TIER_COLORS = {"Elite threat": HELPS, "Threat": "#1baf7a",
               "Capable, rarely shoots": HURTS, "Not a threat": FEW}
def threat_chart(ycol, scale, line_labels, yfmt, ylabel, subtitle, out):
    """Threat map with propensity on x and an accuracy measure on y.

    `scale` converts a 4P% into the y unit (1 for 4P%, 4 for points per 4PA),
    so both versions share the same thresholds, limits and label positions.
    """
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for y, lbl in zip([THREAT_4P, ELITE_4P], line_labels):
        ax.axhline(y * scale, ls="--", lw=1.2, color=INK_2)
        ax.text(1, (y + 0.002) * scale, lbl, color=INK_2, fontsize=8.5, va="bottom")
    ax.axvline(PROPENSITY_CUTOFF, ls=":", lw=1.2, color=INK_2)
    ax.text(PROPENSITY_CUTOFF + 1, 0.384 * scale, "more likely to shoot deep →", color=INK_2, fontsize=8.5)

    for t_name in reversed(TIER_ORDER):  # draw gray first so tiers sit on top
        g = threat[threat["Threat Tier"] == t_name]
        ax.scatter(g["Propensity Score"], g[ycol], s=12 + g["4PA"] * 0.6,
                   color=TIER_COLORS[t_name], edgecolor=SURFACE, linewidth=1.5, zorder=3,
                   label=f"{t_name} ({len(g)})")

    to_label = threat[threat["Threat Tier"] != "Not a threat"]
    to_label = pd.concat([to_label, threat[threat["Threat Tier"] == "Not a threat"]
                          .nlargest(5, "Propensity Score")]).drop_duplicates("Player")
    label_pos = {"Coby White": (6, -11), "Trey Murphy III": (6, -11)}  # avoid overlaps
    label_left = {"Kelly Oubre Jr.", "Zach LaVine", "Isaiah Joe"}
    for _, r in to_label.iterrows():
        on_left = r["Player"] in label_left
        ax.annotate(r["Player"], (r["Propensity Score"], r[ycol]),
                    xytext=(-5, 4) if on_left else label_pos.get(r["Player"], (5, 4)),
                    textcoords="offset points", ha="right" if on_left else "left",
                    fontsize=8, color=INK)

    ax.set_ylim(0.20 * scale, 0.39 * scale)
    ax.set_yticks([v * scale for v in (0.20, 0.25, 0.30, 0.35)])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: yfmt(v)))
    ax.set_xlim(0, 102)
    ax.set_xlabel("Propensity score (0-100): how likely they are to take more shots from 30+ ft")
    ax.set_ylabel(ylabel)
    ax.set_title("Who would be a 4-point threat?\n" + subtitle, loc="left", fontsize=11, color=INK)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(next(l for l in labels if l.startswith(t))) for t in TIER_ORDER]
    leg = ax.legend([handles[i] for i in order], [labels[i] for i in order],
                    loc="upper left", bbox_to_anchor=(0.12, 1.0), frameon=False)
    for h in leg.legend_handles:
        h.set_sizes([40])
    fig.tight_layout()
    fig.savefig(out, dpi=150)


threat_chart(
    "Projected 4P%", 1,
    ["threat: 30%  (= 40% from three)", "elite: 35%"],
    lambda v: f"{v:.0%}",
    "Projected 4P% (adjusted for sample size)",
    "Threat = projected 4P% of 30%+, above-median propensity and 25+ career 4PA. Dot size = career 4PA.",
    "four_point_threat.png",
)

# 3b. Same map in points per 4-point attempt (= 4 x projected 4P%)
threat_chart(
    "Projected Pts per 4PA", 4,
    ["threat: 1.20 pts per shot  (= 40% from three)", "elite: 1.40 pts per shot  (= 46.7% from three)"],
    lambda v: f"{v:.2f}",
    "Projected points per 4-point attempt",
    "Threat = 1.20+ pts per 4PA, above-median propensity and 25+ career 4PA. Dot size = career 4PA.",
    "four_point_threat_pts.png",
)

print("Saved four_point_breakeven.png, four_point_edge.png, four_point_threat.png and four_point_threat_pts.png")
