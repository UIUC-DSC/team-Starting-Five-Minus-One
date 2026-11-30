"""4-point threat rating.

A player is a 4-point *threat* when they would both make shots from 30+ ft AND be
likely to take them. So each player gets two numbers:

1. Projected 4P% - their 30+ ft make rate, shrunk toward the all-player average
   so small samples don't dominate (10-for-26 is not a 38% shooter).
   Cautious 4P% (90%) is the matching floor: we're 90% sure the true 4P% is at least this.
2. Propensity score (0-100) - how likely they are to take more and more shots
   from 30+ ft, built from how often they shoot from deep now, how close to the
   line their threes already are, and whether their deep volume is rising.

Tiers (projected 4P% equivalent to a 40% three-point shooter = 30%):
    Elite threat           projected 4P% >= 35%       and propensity >= 50
    Threat                 projected 4P% 30-35%       and propensity >= 50
    Capable, rarely shoots projected 4P% >= 30%       and (propensity < 50 or < 25 career 4PA)
    Not a threat           projected 4P% <  30%
"""
import numpy as np
import pandas as pd
from scipy.stats import beta

THREAT_4P = 0.30
ELITE_4P = 0.35
PROPENSITY_CUTOFF = 50  # median player in the dataset
MIN_4PA = 25            # same minimum as the helps/hurts verdict

summary = pd.read_csv("dataset2_top50_3pm_summary.csv")
by_dist = pd.read_csv("dataset2_top50_3pm_by_distance.csv")

# ---------- Career totals per player ----------
count_cols = ["GP", "3PM", "3PA", "28-29 ft 3PA", "30+ ft 3PM", "30+ ft 3PA", "35-39 ft 3PA", "40+ ft 3PA"]
t = summary.groupby(["Player ID", "Player"], as_index=False).agg(
    Seasons=("Season", "nunique"), **{c: (c, "sum") for c in count_cols}
)
t = t.rename(columns={"30+ ft 3PM": "4PM", "30+ ft 3PA": "4PA"})
t["4P%"] = (t["4PM"] / t["4PA"]).where(t["4PA"] > 0)

# ---------- 1. Projected 4P% (empirical-Bayes shrinkage) ----------
# Prior = all-player 4P%. Strength k is estimated from the data: how much of the
# spread in players' 4P% is real skill vs. binomial luck (beta-binomial moments).
LEAGUE_4P = t["4PM"].sum() / t["4PA"].sum()


def estimate_k(d: pd.DataFrame, min_att: int = 10) -> float:
    d = d[d["4PA"] >= min_att]
    rate, att = d["4PM"] / d["4PA"], d["4PA"]
    p = d["4PM"].sum() / att.sum()
    observed_var = np.average((rate - p) ** 2, weights=att)
    luck_var = np.average(p * (1 - p) / att, weights=att)
    skill_var = observed_var - luck_var
    return p * (1 - p) / skill_var - 1 if skill_var > 0 else 100.0


K = estimate_k(t)
t["Projected 4P%"] = (t["4PM"] + K * LEAGUE_4P) / (t["4PA"] + K)
t["Projected Pts per 4PA"] = 4 * t["Projected 4P%"]

# Cautious 4P%: the value we're CAUTIOUS_LEVEL sure the player's true 4P% is at or above.
# Imaginary + real makes/misses define a beta distribution of plausible true 4P%;
# this is its lower (1 - CAUTIOUS_LEVEL) point. Fewer real shots -> wider curve -> lower floor.
CAUTIOUS_LEVEL = 0.90
_makes = t["4PM"] + K * LEAGUE_4P
_misses = (t["4PA"] - t["4PM"]) + K * (1 - LEAGUE_4P)
t["Cautious 4P% (90%)"] = beta.ppf(1 - CAUTIOUS_LEVEL, _makes, _misses)

# ---------- 2. Propensity to take more (and deeper) shots ----------
t["4PA per Game"] = t["4PA"] / t["GP"]
t["4PA Share"] = t["4PA"] / t["3PA"]                       # threes already from 30+ ft
t["28-29 ft Share"] = t["28-29 ft 3PA"] / t["3PA"]           # threes one step inside the line
t["35+ ft Share"] = (t["35-39 ft 3PA"] + t["40+ ft 3PA"]) / t["3PA"]

# Average distance of their threes (per-foot data; "40+" treated as 40 ft)
bd = by_dist.assign(ft=by_dist["Shot Distance (ft)"].str.replace("+", "", regex=False).astype(float))
avg_dist = (bd.assign(w=bd["ft"] * bd["3PA"]).groupby("Player ID")[["w", "3PA"]].sum())
t = t.merge((avg_dist["w"] / avg_dist["3PA"]).rename("Avg 3PA Distance (ft)"),
            left_on="Player ID", right_index=True, how="left")

# Trend: change in 4PA share per season (players with 2+ seasons). Rising = taking more and more.
def share_trend(g: pd.DataFrame) -> float:
    if len(g) < 2:
        return np.nan
    x = g["Season"].str[:4].astype(int)
    y = g["30+ ft 3PA"] / g["3PA"]
    return np.polyfit(x, y, 1)[0]


trend = summary.groupby("Player ID").apply(share_trend, include_groups=False).rename("4PA Share Trend (per season)")
t = t.merge(trend, left_on="Player ID", right_index=True, how="left")

PROPENSITY_PARTS = {
    "4PA per Game": 0.35,                  # how often they already shoot from 30+
    "4PA Share": 0.30,                     # how much of their 3-point diet is already deep
    "28-29 ft Share": 0.10,                # shots that would naturally drift behind the line
    "Avg 3PA Distance (ft)": 0.10,         # overall range of their threes
    "4PA Share Trend (per season)": 0.15,  # are they moving further out over time?
}
score = 0
for col, w in PROPENSITY_PARTS.items():
    pct = t[col].rank(pct=True) * 100
    score = score + w * pct.fillna(50)  # single-season players: neutral trend
t["Propensity Score"] = score.round(1)

# ---------- 3. Threat tier ----------
def tier(r) -> str:
    if r["Projected 4P%"] < THREAT_4P:
        return "Not a threat"
    if r["Propensity Score"] < PROPENSITY_CUTOFF or r["4PA"] < MIN_4PA:
        return "Capable, rarely shoots"
    return "Elite threat" if r["Projected 4P%"] >= ELITE_4P else "Threat"


t["Threat Tier"] = t.apply(tier, axis=1)
TIER_ORDER = ["Elite threat", "Threat", "Capable, rarely shoots", "Not a threat"]

threat = t[[
    "Player", "Seasons", "GP", "3PA", "4PM", "4PA", "4P%", "Projected 4P%", "Cautious 4P% (90%)",
    "Projected Pts per 4PA",
    "4PA per Game", "4PA Share", "28-29 ft Share", "35+ ft Share", "Avg 3PA Distance (ft)",
    "4PA Share Trend (per season)", "Propensity Score", "Threat Tier",
]].sort_values(["Threat Tier", "Projected 4P%"], key=lambda s: s.map(TIER_ORDER.index)
               if s.name == "Threat Tier" else -s).reset_index(drop=True)


if __name__ == "__main__":
    threat.to_csv("four_point_threat.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"All-player 4P% = {LEAGUE_4P:.3f}; shrinkage strength k = {K:.0f} attempts\n")
    show = ["Player", "4PM", "4PA", "4P%", "Projected 4P%", "4PA per Game", "4PA Share",
            "Propensity Score", "Threat Tier"]
    fmt = {c: "{:.3f}".format for c in ["4P%", "Projected 4P%", "4PA Share"]}
    fmt["4PA per Game"] = "{:.2f}".format
    top = threat[threat["Threat Tier"] != "Not a threat"]
    print(top[show].to_string(index=False, formatters=fmt))
    print("\nHighest propensity among non-threats:")
    nt = threat[threat["Threat Tier"] == "Not a threat"].nlargest(8, "Propensity Score")
    print(nt[show].to_string(index=False, formatters=fmt))
    print()
    print(threat["Threat Tier"].value_counts().reindex(TIER_ORDER).to_string())
