import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Arc, Circle, Rectangle, Wedge

# ===== SETTINGS: change these =====
import os
CSV_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset2_top50_3pm_by_distance.csv")     # your data file (same folder as this script)
PLAYER = None              # e.g. "Stephen Curry", or None for everyone
SEASON = None              # e.g. "2024-25", or None for all seasons
FOUR_PT = 30               # 4-point line distance in feet
MIN_ATTEMPTS = 20          # hide distances with fewer attempts
# ==================================

HOOP_Y = 5.25  # hoop center, feet from baseline

# ---- Load and summarize data ----
df = pd.read_csv(CSV_FILE)
df["dist"] = df["Shot Distance (ft)"].astype(str).str.replace("+", "", regex=False).astype(int)
if PLAYER:
    df = df[df["Player"].str.lower() == PLAYER.lower()]
if SEASON:
    df = df[df["Season"] == SEASON]
if df.empty:
    raise SystemExit("No rows match that player/season.")

by_dist = df.groupby("dist")[["3PM", "3PA"]].sum()
by_dist["pct"] = by_dist["3PM"] / by_dist["3PA"]

# ---- Set up figure ----
fig, ax = plt.subplots(figsize=(9, 8.5))
cmap = plt.get_cmap("RdYlGn")
vmin, vmax = 0.20, 0.45

def court_clip():
    return Rectangle((-25, 0), 50, 47, transform=ax.transData)

# ---- Heatmap rings (one ring per distance) ----
for dist, row in by_dist.iterrows():
    if row["3PA"] < MIN_ATTEMPTS:
        continue
    color = cmap((row["pct"] - vmin) / (vmax - vmin))
    outer = dist + 1 if dist < 40 else 41.5
    ring = Wedge((0, HOOP_Y), outer, -15, 195, width=outer - dist,
                 fc=color, ec="white", lw=0.5, alpha=0.9)
    ax.add_patch(ring)
    ring.set_clip_path(court_clip())
    ax.text(0, HOOP_Y + dist + 0.5, f"{row['pct']:.0%}", ha="center", va="center", fontsize=7)

# ---- Draw the court ----
lw, c = 2, "black"
ax.add_patch(Circle((0, HOOP_Y), 0.75, lw=lw, ec=c, fc="none"))          # hoop
ax.plot([-3, 3], [4, 4], lw=lw, color=c)                                  # backboard
ax.add_patch(Rectangle((-8, 0), 16, 19, lw=lw, ec=c, fc="none"))          # paint
ax.add_patch(Arc((0, 19), 12, 12, theta1=0, theta2=180, lw=lw, color=c))  # FT circle

corner_y = HOOP_Y + np.sqrt(23.75**2 - 22**2)                             # 3-pt line
ax.plot([-22, -22], [0, corner_y], lw=lw, color=c)
ax.plot([22, 22], [0, corner_y], lw=lw, color=c)
angle = np.degrees(np.arcsin((corner_y - HOOP_Y) / 23.75))
ax.add_patch(Arc((0, HOOP_Y), 47.5, 47.5, theta1=angle, theta2=180 - angle, lw=lw, color=c))

four_arc = Arc((0, HOOP_Y), 2 * FOUR_PT, 2 * FOUR_PT, theta1=0, theta2=180,
               lw=3, color="crimson", ls="--")                            # 4-pt line
ax.add_patch(four_arc)
four_arc.set_clip_path(court_clip())
ax.text(24, 2, f"Red dashed line = proposed\n4-pt line ({FOUR_PT} ft)", ha="right",
        color="crimson", fontsize=10, fontweight="bold", bbox=dict(fc="white", ec="crimson"))

ax.add_patch(Rectangle((-25, 0), 50, 47, lw=lw, ec=c, fc="none"))         # court outline

# ---- Color bar ----
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax))
cbar = fig.colorbar(sm, ax=ax, shrink=0.7, pad=0.02)
cbar.set_label("3P% at that distance")
cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))

# ---- Points per shot: 3s vs 4s ----
inside = by_dist[by_dist.index < FOUR_PT]
beyond = by_dist[by_dist.index >= FOUR_PT]
ep3 = 3 * inside["3PM"].sum() / inside["3PA"].sum()
ep4 = 4 * beyond["3PM"].sum() / beyond["3PA"].sum() if beyond["3PA"].sum() else float("nan")
ax.text(-24, 45, f"Points per shot, 22-{FOUR_PT - 1} ft (worth 3): {ep3:.2f}\n"
                 f"Points per shot, {FOUR_PT}+ ft (worth 4): {ep4:.2f}",
        fontsize=10, va="top", bbox=dict(fc="white", ec="gray"))

# ---- Finish ----
who = PLAYER or "Top 50 3-point shooters"
when = SEASON or "2021-22 to 2025-26"
ax.set_title(f"3P% by Distance: {who} ({when})", fontsize=14, fontweight="bold")
ax.set_xlim(-25.5, 25.5)
ax.set_ylim(-0.5, 47.5)
ax.set_aspect("equal")
ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "shot_heatmap.png"), dpi=150)
plt.show()   # opens the heatmap in a window