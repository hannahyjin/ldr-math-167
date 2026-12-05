"""Sanity checks for ldr_sim.py. Run: python3 check_sim.py"""
import math
import numpy as np
import ldr_sim as L

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


# 1. Anthony's worked examples
check("Scenario 1 delta = +3.1", math.isclose(L.delta(6, 8, L.future_bonus(0.9, 9), 3), 3.1))
check("Scenario 2 delta = -4.55", math.isclose(L.delta(6, 8, L.future_bonus(0.05, 9), 3), -4.55))
check("c = 5 still splits (-1.55)", math.isclose(L.delta(6, 5, 0.45, 3), -1.55))
check("stage payoff together", L.stage_payoff(True, 6, 8, 8.1, 3) == 6 - 8 + 8.1)
check("stage payoff apart = o", L.stage_payoff(False, 6, 8, 8.1, 3) == 3)
check("B stays iff delta_B >= 0", L.partner_b_stays(0.0) and not L.partner_b_stays(-1e-9))

# 2. Same seed -> identical life (reproducible)
R = L.REGIMES[0]
r1 = L.simulate_life(L.Threshold(), R, seed=(1, 2, 3))
r2 = L.simulate_life(L.Threshold(), R, seed=(1, 2, 3))
check("reproducible", r1.avg_payoff == r2.avg_payoff and r1.lengths == r2.lengths)

# 3. Common random numbers: the k-th partner is the same under every strategy
seen = {}
for S in L.STRATEGIES:
    log = []
    s = S()
    orig = s.on_meet
    s.on_meet = lambda p, t, log=log, orig=orig: (log.append(round(p.quality, 9)), orig(p, t))
    L.simulate_life(s, R, seed=(7, 0, 0))
    seen[s.name] = log
first = list(seen.values())[0]
same_prefix = all(v[:2] == first[:2] for v in seen.values() if len(v) >= 2 and len(first) >= 2)
check("same partner sequence across strategies", same_prefix)

# 4. Always leave earns exactly o every period
for R in L.REGIMES:
    res = [L.simulate_life(L.AlwaysLeave(), R, seed=(0, 0, i)) for i in range(2000)]
    m = np.mean([r.avg_payoff for r in res])
    check(f"always_leave ~ o in {R.name}", abs(m - R.o_mean) < 0.05, f"{m:.3f} vs {R.o_mean}")
    check(f"always_leave never ends with partner ({R.name})",
          all(r.end_partner_quality is None for r in res) and all(not r.lengths for r in res))

# 5. Threshold weakly beats always-stay on a single relationship's first period
#    (it only stays when staying beats o), checked on the run
df = L.run(n_students=2000)
for reg in df.regime.unique():
    d = df[df.regime == reg].set_index("strategy")
    check(f"threshold >= always_leave payoff ({reg})",
          d.loc["3_threshold", "avg_payoff"] >= d.loc["2_always_leave", "avg_payoff"])
check("probabilities in [0,1]",
      df[["p_top10_partner", "p_with_partner_at_end"]].stack().between(0, 1).all())
check("top10 <= with partner", (df.p_top10_partner <= df.p_with_partner_at_end + 1e-12).all())
check("no NaNs", not df.isna().any().any())
check("4 strategies x 4 markets", len(df) == 16 and set(df.strategy) ==
      {"1_always_stay", "2_always_leave", "3_threshold", "4_future_self"})

# 6. Top-10% cutoff really is the 90th percentile of the drawn pool
R = L.REGIMES[0]
q90 = L.top10_cutoff(R)
rng = np.random.default_rng(99)
qs = [L.draw_partner(rng, R).quality for _ in range(50_000)]
frac = np.mean(np.array(qs) >= q90)
check("top10 cutoff ~ 10% of pool", abs(frac - 0.10) < 0.01, f"{frac:.3f}")

# 7. Strategy 4 = current vs. future selves rule, checked on the paper's worked examples
print("\n-- Lloyd's Current vs. Future Self --")
F = L.FutureSelfWeighted
v, c, o, p = 6, 8, 3, 0.9 * 9           # Lloyd's Scenario 1 couple, o_N = o_L = 1.5
d_n, d_l = v - c - o / 2, p - o / 2
check("L: Delta_N = -3.5, Delta_L = 6.6", math.isclose(d_n, -3.5) and math.isclose(d_l, 6.6))
check("L: Delta_N + Delta_L = core Delta", math.isclose(d_n + d_l, L.delta(v, c, p, o)))
for lam, gain, decision in [(0.2, -1.48, False), (0.5, 1.55, True), (0.8, 4.58, True)]:
    g = F.weighted_gain(v, c, p, o, lam)
    check(f"L: lambda={lam}: gain {gain:+.2f} -> {'stay' if decision else 'break up'}",
          math.isclose(g, gain, abs_tol=1e-9) and (g >= 0) == decision, f"{g:+.4f}")
lam_star = -d_n / (d_l - d_n)
check("L: switch point lambda* = 3.5/10.1 ~ 0.35", abs(lam_star - 0.3465) < 1e-3
      and abs(F.weighted_gain(v, c, p, o, lam_star)) < 1e-9, f"{lam_star:.4f}")
# lambda = 1/2 is exactly the core model's rule (strategy 3), on random draws
rng = np.random.default_rng(3)
agree = all((F.weighted_gain(*x, 0.5) >= 0) == (L.delta(*x) >= 0)
            for x in rng.normal([6, 5, 4, 3], 2, size=(20_000, 4)))
check("L: lambda = 1/2 makes the same decision as strategy 3", agree)
# Scenario 3 revisited: inconsistency condition and value of commitment
vA, cA, oA, gA, r = 8, 3, 2, 5, 6
check("L: promise inconsistent: 0 < r - g_A < v_A - c_A - o_A  (0 < 1 < 3)",
      0 < r - gA < vA - cA - oA)
check("L: commitment worth (v_A - c_A - o_A) - (r - g_A) = 2",
      (vA - cA - oA) - (r - gA) == 2 and (vA - cA + gA - r) - oA == 2)
# Strategy 4 uses the right lambda for each type
P = L.Partner(pi=0.9, a=L.Side(v=6, c=8, g=9, o=3), b=L.Side(v=6, c=8, g=9, o=3))
P.serious = False
check("L: strategy 4, fling (lambda 0.2) -> break up", F().stay(P, 0) is False)
P.serious = True
check("L: strategy 4, serious (lambda 0.8) -> stay", F().stay(P, 0) is True)

# ---------------------------------------------------------------------------
# 8. solutions.py (used by the Streamlit app) reproduces the paper
# ---------------------------------------------------------------------------
print("\n-- solutions.py (app) --")
import solutions as S

cpl = lambda pi: dict(v=6, c=8, o=3, pi=pi, g=9)
r1, r2 = S.stage_game(cpl(0.9), cpl(0.9)), S.stage_game(cpl(0.05), cpl(0.05))
check("app S1: Delta +3.1, (Stay, Stay)", math.isclose(r1["dA"], 3.1) and r1["together"])
check("app S2: Delta -4.55, break up, payoffs (o, o)",
      math.isclose(r2["dA"], -4.55) and not r2["together"] and r2["payoffs"] == (3, 3))
check("app: same-city cutoff 5/9", math.isclose(S.same_city_cutoff(6, 8, 3, 9), 5 / 9))
pg = S.promise_game(dict(v=8, c=3, o=2, g=5), dict(v=5, c=4, o=3, g=7), 6)
check("app S3: no commitment -> (2, 3)",
      not pg["a_moves"] and not pg["b_stays"] and pg["no_commit"] == (2, 3))
check("app S3: commitment -> (4, 8)", pg["with_commit"] == (4, 8) and pg["commit_helps"])
check("app S3: Lloyd condition 0 < 1 < 3, worth 2", pg["inconsistent"] and pg["commitment_value"] == 2)
for lam, g in [(0.2, -1.48), (0.5, 1.55), (0.8, 4.58)]:
    check(f"app two selves lambda={lam}: {g:+.2f}", math.isclose(S.two_selves(6, 8, 8.1, 3, lam)["gain"], g))

# ---------------------------------------------------------------------------
# 8b. Equilibria (paper Section 2.3 and Scenario 3)
# ---------------------------------------------------------------------------
print("\n-- equilibria --")
def eq(dA_pos, dB_pos):
    A = dict(v=6, c=0, o=3, pi=0, g=0) if dA_pos else dict(v=1, c=0, o=3, pi=0, g=0)
    B = dict(v=6, c=0, o=3, pi=0, g=0) if dB_pos else dict(v=1, c=0, o=3, pi=0, g=0)
    e = S.stage_game_equilibria(A, B)
    return ({(x["A"][0], x["B"][0]) for x in e if x["ne"]}, {(x["A"][0], x["B"][0]) for x in e if x["spne"]})
cases = {  # (NE set, SPNE set) as in the paper; S = Stay, B = Break up
    (True, True): ({("S", "S"), ("B", "B")}, {("S", "S")}),
    (True, False): ({("S", "B"), ("B", "B")}, {("S", "B"), ("B", "B")}),
    (False, True): ({("B", "S"), ("B", "B")}, {("B", "S")}),
    (False, False): ({("S", "B"), ("B", "S"), ("B", "B")}, {("S", "B"), ("B", "B")}),
}
for (pa, pb), (ne, sp) in cases.items():
    got = eq(pa, pb)
    check(f"equilibria, dA>0={pa}, dB>0={pb}", got == (ne, sp), str(got))
pe = S.promise_equilibria(dict(v=8, c=3, o=2, g=5), dict(v=5, c=4, o=3, g=7), 6)
check("Scenario 3: unique NE = SPNE (break up, don't move)",
      [(x["B"], x["A"]) for x in pe["rows"] if x["ne"]] == [("Break up", "Don't move")]
      and all(x["spne"] == x["ne"] for x in pe["rows"]))
check("Scenario 3 with commitment: SPNE commit, (4, 8), plus non-credible threat NE",
      pe["commit_spne"] == "Commit" and pe["commit_payoffs"] == (4, 8) and pe["threat_ne"])

# ---------------------------------------------------------------------------
# 9. Main results match the paper's Tables 1-3 (rounded as printed)
# ---------------------------------------------------------------------------
print("\n-- paper tables --")
full = L.run(n_students=5000).set_index(["regime", "strategy"])
paper = {  # (payoff, top-10%, partner at end) for thick, thin, high-turnover, correlated
    "3_threshold": [(7.20, .261, .823), (4.61, .145, .748), (4.77, .067, .318), (8.33, .147, .934)],
    "4_future_self": [(6.51, .212, .856), (4.30, .130, .762), (4.55, .061, .312), (7.84, .138, .940)],
    "1_always_stay": [(5.23, .149, .946), (3.91, .121, .865), (4.22, .059, .405), (7.22, .116, .971)],
}
for strat, vals in paper.items():
    for reg, (pay, top, end) in zip(["thick", "thin", "high_turnover", "correlated_careers"], vals):
        r = full.loc[(reg, strat)]
        check(f"paper: {strat} in {reg}",
              abs(r.avg_payoff - pay) <= 0.0051 and abs(r.p_top10_partner - top) <= 0.00051
              and abs(r.p_with_partner_at_end - end) <= 0.00051)

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
