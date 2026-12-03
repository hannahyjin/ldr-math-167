"""
Extra analyses for Section 4 (on top of the main 5 strategies x 4 regimes).

1. Cutoff sweep (Alex, corollary Sections 3 and 6): run the secretary rule
   with explore fractions from 0 to 0.7 in every regime. Does 1/e stay
   (near-)optimal once relationships take time and payoffs matter?

2. Variant 3b (Alex, corollary Sections 2 and 10): secretary rule whose
   explore fraction is q^(1/(1-q)), with q = share of partners who would stay
   in Anthony's stage game. Compared with Alex's 1/e rule (strategy 3).

Run:  python3 extras.py
Writes: sweep.csv, variant_3b.csv, fig_cutoff_sweep.png, p_serious_sweep.csv

3. Share of serious relationships (Lloyd leaves it open; main results use
   50/50): strategy 5 with 0%, 25%, 50%, 75%, 100% serious.
"""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ldr_sim as L

N = 5000
FRACS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 1 / math.e, 0.45, 0.50, 0.60, 0.70]

# ---------------------------------------------------------------- 1. sweep
factories = [(lambda f=f: L.SecretaryRule(cutoff_frac=f)) for f in FRACS]
sweep = L.run(n_students=N, strategies=factories)
sweep.to_csv("sweep.csv", index=False)

best = (sweep.loc[sweep.groupby("regime").avg_payoff.idxmax(),
                  ["regime", "cutoff_frac", "avg_payoff"]]
        .rename(columns={"cutoff_frac": "best_frac_payoff", "avg_payoff": "best_payoff"}))
best_top = (sweep.loc[sweep.groupby("regime").p_top10_partner.idxmax(),
                      ["regime", "cutoff_frac", "p_top10_partner"]]
            .rename(columns={"cutoff_frac": "best_frac_top10", "p_top10_partner": "best_top10"}))
at_e = (sweep[np.isclose(sweep.cutoff_frac, 1 / math.e)]
        [["regime", "avg_payoff", "p_top10_partner"]]
        .rename(columns={"avg_payoff": "payoff_at_1/e", "p_top10_partner": "top10_at_1/e"}))
summary = best.merge(best_top, on="regime").merge(at_e, on="regime")

# ---------------------------------------------------------------- 2. variant 3b
var = L.run(n_students=N, strategies=[L.SecretaryRule, L.SecretaryAdjusted])
var["market_q"] = var.regime.map({R.name: L.market_q(R) for R in L.REGIMES})
var.to_csv("variant_3b.csv", index=False)

# ---------------------------------------------------------------- figure
COLORS = {  # dataviz reference palette, slots 1-4 (validated)
    "thick": "#257de0", "thin": "#f47230",
    "high_turnover": "#00b894", "correlated_careers": "#f2a600",
}
LABELS = {"thick": "Thick", "thin": "Thin",
          "high_turnover": "High turnover", "correlated_careers": "Correlated careers"}
MARKERS = {"thick": "o", "thin": "s", "high_turnover": "^", "correlated_careers": "D"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
panels = [("avg_payoff", "Average payoff per period"),
          ("p_top10_partner", "P(end with a top-10% partner)")]

for ax, (col, title) in zip(axes, panels):
    ends = []
    for reg, d in sweep.groupby("regime", sort=False):
        d = d.sort_values("cutoff_frac")
        ax.plot(d.cutoff_frac, d[col], color=COLORS[reg], lw=2, marker=MARKERS[reg],
                ms=6, mec="white", mew=1.2, label=LABELS[reg], zorder=3)
        ends.append([d[col].iloc[-1], d.cutoff_frac.iloc[-1], LABELS[reg]])
        # 3b's cutoff for this regime
        q = L.market_q(next(R for R in L.REGIMES if R.name == reg))
        f = L.smith_cutoff(q)
        y = np.interp(f, d.cutoff_frac, d[col])
        ax.plot([f], [y], marker="*", ms=12, color=COLORS[reg], mec=INK, mew=0.8, zorder=4)
    # direct labels at line ends (palette contrast WARN -> labels required),
    # nudged apart so none overlap
    lo, hi = ax.get_ylim()
    gap = 0.06 * (hi - lo)
    ends.sort()
    ys = [e[0] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (y0, x0, lab), y in zip(ends, ys):
        ax.annotate(lab, (x0, y0), xytext=(x0 + 0.02, y), textcoords="data",
                    va="center", fontsize=8.5, color=INK)
    ax.axvline(1 / math.e, color=INK2, lw=1, ls="--", zorder=1)
    ax.text(1 / math.e, 0.98, " 1/e", transform=ax.get_xaxis_transform(),
            va="top", ha="left", fontsize=8.5, color=INK2)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("Explore fraction (share of window rejecting everyone)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(-0.02, 0.86)

axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
handles, labels = axes[0].get_legend_handles_labels()
star = plt.Line2D([], [], marker="*", ls="", ms=11, color=INK2, mec=INK, mew=0.8)
fig.legend(handles + [star], labels + ["Variant 3b cutoff  q^(1/(1−q))"],
           loc="lower center", ncol=5, frameon=False, fontsize=9)
fig.suptitle("Secretary rule: how long to explore before committing", x=0.01,
             ha="left", fontsize=12, color=INK)
fig.tight_layout(rect=(0, 0.08, 1, 0.95))
fig.savefig("fig_cutoff_sweep.png", dpi=200)

pd.set_option("display.width", 160)
print("CUTOFF SWEEP SUMMARY\n", summary.round(3).to_string(index=False))
print("\nVARIANT 3b vs STRATEGY 3\n",
      var[["regime", "strategy", "market_q", "cutoff_frac", "avg_payoff", "payoff_se",
           "p_top10_partner", "p_with_partner_at_end"]].round(3).to_string(index=False))

# ---------------------------------------------------------------- 3. share of serious relationships
# Lloyd's doc doesn't set P_SERIOUS (main results use 0.5). Sweep it for
# strategy 5; strategy 4 (= lambda 1/2) is shown as the reference.
SHARES = [0.0, 0.25, 0.5, 0.75, 1.0]
default_share = L.P_SERIOUS
rows = []
for share in SHARES:
    L.P_SERIOUS = share
    d = L.run(n_students=N, strategies=[L.FutureSelfWeighted])
    d["share_serious"] = share
    rows.append(d)
L.P_SERIOUS = default_share
ps = pd.concat(rows, ignore_index=True)
ref = L.run(n_students=N, strategies=[L.Threshold])[["regime", "avg_payoff", "p_top10_partner"]]
ref.columns = ["regime", "threshold_payoff", "threshold_top10"]
ps = ps.merge(ref, on="regime")
ps.to_csv("p_serious_sweep.csv", index=False)

print("\nSTRATEGY 5 vs SHARE OF SERIOUS RELATIONSHIPS (strategy 4 as reference)")
print(ps.pivot(index="regime", columns="share_serious", values="avg_payoff")
        .assign(threshold=ref.set_index("regime").threshold_payoff).round(3).to_string())
print("\nP(top-10% partner)")
print(ps.pivot(index="regime", columns="share_serious", values="p_top10_partner")
        .assign(threshold=ref.set_index("regime").threshold_top10).round(3).to_string())
print("\nAvg relationship length")
print(ps.pivot(index="regime", columns="share_serious", values="avg_rel_length").round(2).to_string())
