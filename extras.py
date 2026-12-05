"""
Extra analysis for the simulation section (paper Section 4.3).

Share of serious relationships: the current vs. future selves section does not
set it (main results use 50/50). Run strategy 4 (future-self weighted) with
0%, 25%, 50%, 75% and 100% serious relationships, with strategy 3 (threshold,
lambda = 1/2) as the reference.

Run:  python3 extras.py
Writes: p_serious_sweep.csv
"""

import pandas as pd

import ldr_sim as L

N = 5000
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

pd.set_option("display.width", 160)
print("STRATEGY 4 vs SHARE OF SERIOUS RELATIONSHIPS (strategy 3 as reference)")
print(ps.pivot(index="regime", columns="share_serious", values="avg_payoff")
        .assign(threshold=ref.set_index("regime").threshold_payoff).round(3).to_string())
print("\nP(top-10% partner)")
print(ps.pivot(index="regime", columns="share_serious", values="p_top10_partner")
        .assign(threshold=ref.set_index("regime").threshold_top10).round(3).to_string())
print("\nAvg relationship length")
print(ps.pivot(index="regime", columns="share_serious", values="avg_rel_length").round(2).to_string())
