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
          d.loc["4_threshold", "avg_payoff"] >= d.loc["2_always_leave", "avg_payoff"])
check("probabilities in [0,1]",
      df[["p_top10_partner", "p_with_partner_at_end"]].stack().between(0, 1).all())
check("top10 <= with partner", (df.p_top10_partner <= df.p_with_partner_at_end + 1e-12).all())
check("no NaNs (except cutoff_frac for non-secretary)",
      not df.drop(columns="cutoff_frac").isna().any().any())
check("cutoff_frac = 1/e for strategy 3",
      np.allclose(df[df.strategy == "3_secretary"].cutoff_frac, 1 / math.e))

# 6. Top-10% cutoff really is the 90th percentile of the drawn pool
R = L.REGIMES[0]
q90 = L.top10_cutoff(R)
rng = np.random.default_rng(99)
qs = [L.draw_partner(rng, R).quality for _ in range(50_000)]
frac = np.mean(np.array(qs) >= q90)
check("top10 cutoff ~ 10% of pool", abs(frac - 0.10) < 0.01, f"{frac:.3f}")

# 7. Secretary rule follows Alex's approved spec on many simulated lives
class Audited(L.SecretaryRule):
    def reset(self, R):
        super().reset(R)
        self.violations = 0
        self.met = []          # (t, quality, best_before)

    def on_meet(self, partner, t):
        self.met.append((t, partner.quality, self.best_seen))
        super().on_meet(partner, t)

    def stay(self, partner, t):
        d = super().stay(partner, t)
        t0, q, best_before = next(m for m in self.met if m[1] == partner.quality)
        should = t0 >= self.cutoff and q > best_before
        if d != should:
            self.violations += 1
        return d


bad = 0
for R in L.REGIMES:
    for i in range(1000):
        s = Audited()
        L.simulate_life(s, R, seed=(5, 5, i))
        bad += s.violations
check("secretary: stays only with post-cutoff records (Alex spec)", bad == 0, f"{bad} violations")

# 8. Strategy 5 = Lloyd's rule, checked on his worked examples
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
# lambda = 1/2 is exactly Anthony's rule (strategy 4), on random draws
rng = np.random.default_rng(3)
agree = all((F.weighted_gain(*x, 0.5) >= 0) == (L.delta(*x) >= 0)
            for x in rng.normal([6, 5, 4, 3], 2, size=(20_000, 4)))
check("L: lambda = 1/2 makes the same decision as strategy 4", agree)
# Scenario 3 revisited: inconsistency condition and value of commitment
vA, cA, oA, gA, r = 8, 3, 2, 5, 6
check("L: promise inconsistent: 0 < r - g_A < v_A - c_A - o_A  (0 < 1 < 3)",
      0 < r - gA < vA - cA - oA)
check("L: commitment worth (v_A - c_A - o_A) - (r - g_A) = 2",
      (vA - cA - oA) - (r - gA) == 2 and (vA - cA + gA - r) - oA == 2)
# Strategy 5 uses the right lambda for each type
P = L.Partner(pi=0.9, a=L.Side(v=6, c=8, g=9, o=3), b=L.Side(v=6, c=8, g=9, o=3))
P.serious = False
check("L: strategy 5, fling (lambda 0.2) -> break up", F().stay(P, 0) is False)
P.serious = True
check("L: strategy 5, serious (lambda 0.8) -> stay", F().stay(P, 0) is True)

# 9. Variant 3b: Smith cutoff formula and its use
check("smith_cutoff(1) = 1/e", math.isclose(L.smith_cutoff(1.0), 1 / math.e))
check("smith_cutoff(0.5) = 0.25 (Alex's table)", math.isclose(L.smith_cutoff(0.5), 0.25))
check("smith_cutoff(0.75) ~ 0.316", abs(L.smith_cutoff(0.75) - 0.316) < 1e-3)
R = L.REGIMES[0]
s = L.SecretaryAdjusted()
s.reset(R)
check("3b uses q^(1/(1-q)) of the window",
      math.isclose(s.cutoff, L.smith_cutoff(L.market_q(R)) * R.T), f"q={s.q:.3f}")
check("3b with q -> 1 matches strategy 3",
      math.isclose(L.smith_cutoff(1 - 1e-12), 1 / math.e, rel_tol=1e-6))

# ---------------------------------------------------------------------------
# 10. Alex's Secretary Problem Corollary: his worked numbers
# ---------------------------------------------------------------------------
print("\n-- Alex's corollary --")


def p_win_exact(n, skip):
    """Alex Section 1, Step 3: P(win) = (r-1)/n * sum_{i=r}^{n} 1/(i-1), r = skip+1."""
    r = skip + 1
    if r == 1:
        return 1 / n
    return (r - 1) / n * sum(1 / (i - 1) for i in range(r, n + 1))


def best_skip(n):
    return max(range(n), key=lambda s: p_win_exact(n, s))


# Section 1: small-n table (n, skip, P)
for n, skip, p in [(5, 2, 0.433), (10, 3, 0.399), (20, 7, 0.384), (100, 37, 0.371)]:
    check(f"S1 n={n}: optimal skip = {skip}", best_skip(n) == skip, f"got {best_skip(n)}")
    check(f"S1 n={n}: P(win) = {p:.1%}", abs(p_win_exact(n, skip) - p) < 0.0005,
          f"{p_win_exact(n, skip):.4f}")

# Section 1: large-n limit, P(x) = -x ln x maximized at 1/e with value 1/e
xs = np.linspace(0.01, 0.99, 9801)
P = -xs * np.log(xs)
check("S1 limit: argmax of -x ln x = 1/e", abs(xs[P.argmax()] - 1 / math.e) < 1e-3)
check("S1 limit: max value = 1/e", abs(P.max() - 1 / math.e) < 1e-6)

# Section 1: ages example, 18 + (40-18)/e ~ 26; sensitivities ~24 and ~27
check("S1 ages 18-40 -> ~26", round(18 + 22 / math.e) == 26)
check("S1 ages 18-35 -> ~24", round(18 + 17 / math.e) == 24)
check("S1 ages 20-40 -> ~27", round(20 + 20 / math.e) == 27)

# Section 1: Monte Carlo of the classic problem (n = 50, skip 18) ~ 37%
rng = np.random.default_rng(1)
n, skip, wins, trials = 50, 18, 0, 40_000
for _ in range(trials):
    perm = rng.permutation(n)            # perm[i] = rank, n-1 is the best
    bench = perm[:skip].max()
    later = perm[skip:]
    hit = later[later > bench]
    wins += (hit[0] if hit.size else perm[-1]) == n - 1
check("S1 Monte Carlo n=50 ~ 37%", abs(wins / trials - 0.374) < 0.01, f"{wins / trials:.3f}")

# Section 2 (Smith): cutoff q^(1/(1-q)) and P(x*) = x*
for q, cut in [(1.0, 0.368), (0.75, 0.316), (0.5, 0.250), (0.25, 0.157)]:
    check(f"S2 q={q}: cutoff {cut}", abs(L.smith_cutoff(q) - cut) < 0.0005,
          f"{L.smith_cutoff(q):.4f}")
for q in (0.75, 0.5, 0.25):
    x = L.smith_cutoff(q)
    Px = q * (x ** q - x) / (1 - q)
    grid = np.linspace(0.001, 0.999, 9981)
    Pg = q * (grid ** q - grid) / (1 - q)
    check(f"S2 q={q}: P(x*) = x* and is the max", abs(Px - x) < 1e-9 and abs(Pg.max() - Px) < 1e-5)

# Section 3: Poisson(2) arrivals, take the first one -> ~50% (Alex: "about 50%")
lam = 2
p_first_best = sum(math.exp(-lam) * lam ** k / math.factorial(k) / k for k in range(1, 60))
check("S3 lambda=2, cutoff 0 -> ~50%", abs(p_first_best - 0.50) < 0.01, f"{p_first_best:.3f}")

# Section 4 (Gilbert-Mosteller): V_{k+1} = (1 + V_k^2)/2 and the 10-candidate thresholds
V = [0.0]
for _ in range(9):
    V.append((1 + V[-1] ** 2) / 2)
check("S4 V1, V2, V3 = 0.5, 0.625, 0.695",
      np.allclose(V[1:4], [0.5, 0.625, 0.695], atol=5e-4))
# (0.625 is exactly halfway; Alex rounds it to 0.63, so compare with a tolerance)
check("S4 thresholds (first to last) 0.85 ... 0.50, 0",
      np.allclose(list(reversed(V)),
                  [0.85, 0.84, 0.82, 0.80, 0.78, 0.74, 0.70, 0.63, 0.50, 0.0], atol=0.0051),
      str([round(v, 3) for v in reversed(V)]))

# Section 6: the cost-of-cutoff table, P(x) = -x ln x
for x, p in [(0.10, 0.230), (0.20, 0.322), (0.25, 0.347), (0.30, 0.361), (0.37, 0.368),
             (0.45, 0.359), (0.50, 0.347), (0.60, 0.306), (0.70, 0.250)]:
    check(f"S6 x={x}: {p:.1%}", abs(-x * math.log(x) - p) < 0.0005, f"{-x * math.log(x):.4f}")

# ---------------------------------------------------------------------------
# 11. solutions.py (used by the Streamlit app) reproduces the docs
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
check("app secretary n=10: skip 3, 39.9%",
      S.secretary_best_skip(10) == 3 and abs(S.secretary_p_win(10, 3) - 0.399) < 5e-4)

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
