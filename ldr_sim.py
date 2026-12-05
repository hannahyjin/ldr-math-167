"""
Math 167 Final Project — Section 4: Simulation (Hannah)
=======================================================

One simulated student (player A) moves through a sequence of relationships
over a dating window of T periods. Each relationship is a repeated play of
Anthony's stage game (Section 1):

    Delta = v - c + p - o,   p = P(same city) * gain_after_grad

    Both stay  -> each partner gets v - c + p this period
    Anyone leaves -> both get o (single life)

Partner B uses the backward-induction rule from Anthony's solution:
    B stays  iff  Delta_B >= 0.

Each period, both partners' relationship value v drifts (random walk), so
relationships end at different times. That gives us a "relationship length."

STATUS OF EACH PIECE
    payoff function ............ Anthony's (final)
    partner B rule ............. Anthony's backward induction (final)
    strategy 1 always stay ..... final
    strategy 2 always leave .... final
    strategy 3 threshold ....... final (core model: stay if Delta >= 0)
    strategy 4 future-self ..... current vs. future selves (P_SERIOUS open)
    "top-10% partner" .......... top 10% of the pool by v + p
    distributions/regimes ...... PLACEHOLDER: invented numbers, group to decide

Run:  python3 ldr_sim.py            (writes results.csv, prints a table)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Parameters and regimes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Regime:
    name: str
    T: int = 20                 # periods in the dating window
    meet_rate: float = 0.5      # P(meet a new partner) in a single period
    o_mean: float = 3.0         # outside option (single life), mean
    o_sd: float = 0.5
    pi_beta: tuple = (2.0, 3.0)  # Beta(a, b) for P(same city); mean a/(a+b)
    exit_hazard: float = 0.0    # P(partner becomes unavailable) each period
    # Partner draws (both sides)
    v_mean: float = 6.0
    v_sd: float = 2.0
    c_mean: float = 5.0
    c_sd: float = 2.0
    g_mean: float = 9.0         # gain from being together after graduation
    g_sd: float = 2.0
    v_drift_sd: float = 1.0     # per-period random walk in v


REGIMES = [
    Regime("thick", meet_rate=0.8, o_mean=4.0),
    Regime("thin", meet_rate=0.2, o_mean=1.5),
    Regime("high_turnover", exit_hazard=0.3),
    Regime("correlated_careers", pi_beta=(5.0, 2.0)),
]

# ---------------------------------------------------------------------------
# 2. Anthony's stage game
# ---------------------------------------------------------------------------


def future_bonus(pi: float, g: float) -> float:
    """p = P(same city) * gain from being together after graduation."""
    return pi * g


def delta(v: float, c: float, p: float, o: float) -> float:
    """Net gain from staying (Anthony, Section 1)."""
    return v - c + p - o


def stage_payoff(together: bool, v: float, c: float, p: float, o: float) -> float:
    """Both stay -> v - c + p.  Anyone leaves -> o."""
    return v - c + p if together else o


def partner_b_stays(d_b: float) -> bool:
    """Backward induction: B stays iff Delta_B >= 0."""
    return d_b >= 0.0


# ---------------------------------------------------------------------------
# 3. Partners
# ---------------------------------------------------------------------------


@dataclass
class Side:
    v: float
    c: float
    g: float
    o: float


@dataclass
class Partner:
    pi: float          # shared: careers in the same city or not
    a: Side            # A's payoff ingredients in this relationship
    b: Side            # B's payoff ingredients
    quality: float = 0.0  # long-run value to A (see partner_quality)
    serious: bool = False  # relationship type t (Lloyd): serious vs. fling


def draw_side(rng: np.random.Generator, R: Regime) -> Side:
    return Side(
        v=rng.normal(R.v_mean, R.v_sd),
        c=max(0.0, rng.normal(R.c_mean, R.c_sd)),
        g=rng.normal(R.g_mean, R.g_sd),
        o=rng.normal(R.o_mean, R.o_sd),
    )


def partner_quality(pi: float, a: Side) -> float:
    """A's long-run value of the partner, v + p, used to rank partners for
    the top-10% metric. (Distance cost is excluded because it ends at
    graduation.)"""
    return a.v + future_bonus(pi, a.g)


# STILL OPEN (Lloyd's doc doesn't set it): share of relationships that are
# "serious" (vs. fling). Type is drawn at meeting and known to A.
P_SERIOUS = 0.5


def draw_partner(rng: np.random.Generator, R: Regime) -> Partner:
    pi = rng.beta(*R.pi_beta)
    a, b = draw_side(rng, R), draw_side(rng, R)
    serious = bool(rng.random() < P_SERIOUS)
    return Partner(pi=pi, a=a, b=b, quality=partner_quality(pi, a), serious=serious)


def top10_cutoff(R: Regime, n: int = 200_000, seed: int = 0) -> float:
    """A "top-10%" partner is in the top 10% of this
    regime's partner pool by partner_quality (v + p)."""
    rng = np.random.default_rng(seed)
    pi = rng.beta(*R.pi_beta, size=n)
    v = rng.normal(R.v_mean, R.v_sd, size=n)
    g = rng.normal(R.g_mean, R.g_sd, size=n)
    return float(np.quantile(v + pi * g, 0.9))


# ---------------------------------------------------------------------------
# 4. Strategies for player A
#    Each strategy is an object with:
#      on_meet(partner, t)      -> called when a new relationship starts
#      stay(partner, t) -> bool -> A's stay/leave choice this period
# ---------------------------------------------------------------------------


class Strategy:
    name = "base"

    def reset(self, R: Regime) -> None:
        self.R = R

    def on_meet(self, partner: Partner, t: int) -> None:
        pass

    def stay(self, partner: Partner, t: int) -> bool:
        raise NotImplementedError


class AlwaysStay(Strategy):
    name = "1_always_stay"

    def stay(self, partner, t):
        return True


class AlwaysLeave(Strategy):
    name = "2_always_leave"

    def stay(self, partner, t):
        return False


class Threshold(Strategy):
    """Strategy 3: threshold (the core model's rule): stay iff Delta_A >= cutoff."""

    name = "3_threshold"

    def __init__(self, cutoff: float = 0.0):
        self.cutoff = cutoff

    def stay(self, partner, t):
        s = partner.a
        return delta(s.v, s.c, future_bonus(partner.pi, s.g), s.o) >= self.cutoff


class FutureSelfWeighted(Strategy):
    """Strategy 4: future-self weighted. Lloyd's spec (Current vs. Future Self).

      Split the outside option o = o_1 + o_2  (o_1 = single life for the
      current self A_1, o_2 = search time lost by the future self A_2), then
          Delta_1 = v - c - o_1        (current self, player 1)
          Delta_2 = p - o_2            (future self, player 2)
      Stay iff  (1 - lam) * Delta_1 + lam * Delta_2 >= 0,
      where lam is the weight on the future self, set by the relationship type:
          fling   lam = 0.2      serious   lam = 0.8   (Lloyd's example values)
      lam = 1/2 gives Delta/2, i.e. exactly strategy 3 (the core model's rule).
      o is split evenly (O_NOW_SHARE = 0.5), as in Lloyd's example.
      The commitment device is analyzed in Lloyd's section, not used here.
    Still open (Lloyd's doc doesn't say): P_SERIOUS, the share of serious
    relationships (currently 0.5, type known to A).
    """

    name = "4_future_self"
    LAMBDA = {"fling": 0.2, "serious": 0.8}  # weight on the future self
    O_NOW_SHARE = 0.5                        # o_1 = O_NOW_SHARE * o

    @classmethod
    def weighted_gain(cls, v, c, p, o, lam):
        o_n = cls.O_NOW_SHARE * o
        o_l = o - o_n
        d_n = v - c - o_n
        d_l = p - o_l
        return (1 - lam) * d_n + lam * d_l

    def stay(self, partner, t):
        s = partner.a
        p = future_bonus(partner.pi, s.g)
        lam = self.LAMBDA["serious" if partner.serious else "fling"]
        return self.weighted_gain(s.v, s.c, p, s.o, lam) >= 0.0


STRATEGIES = [AlwaysStay, AlwaysLeave, Threshold, FutureSelfWeighted]

# ---------------------------------------------------------------------------
# 5. One student's life
# ---------------------------------------------------------------------------


@dataclass
class LifeResult:
    avg_payoff: float
    end_partner_quality: float | None
    lengths: list = field(default_factory=list)


def simulate_life(strategy: Strategy, R: Regime, seed) -> LifeResult:
    """One student's dating window.

    Randomness comes from separate streams, all drawn up front, so every
    strategy given the same seed faces the SAME world: the same meeting
    chances each period, the same k-th partner, the same drift shocks.
    Only the strategy's choices differ (common random numbers).
    """
    strategy.reset(R)
    s_meet, s_partner, s_drift, s_misc = np.random.default_rng(seed).spawn(4)
    meets = s_meet.random(R.T) < R.meet_rate
    drift_a = s_drift.normal(0, R.v_drift_sd, R.T)
    drift_b = s_drift.normal(0, R.v_drift_sd, R.T)
    exits = s_misc.random(R.T) < R.exit_hazard
    o_single = s_misc.normal(R.o_mean, R.o_sd)

    partner: Partner | None = None
    length = 0
    lengths = []   # periods together, for relationships that actually formed
    total = 0.0

    for t in range(R.T):
        # Single: maybe meet someone new
        if partner is None and meets[t]:
            partner = draw_partner(s_partner, R)
            partner.a.o = o_single  # A's outside option is A's own, not per partner
            length = 0
            strategy.on_meet(partner, t)

        if partner is None:
            total += o_single
            continue

        # Stage game this period: A chooses, B best-responds
        a, b = partner.a, partner.b
        a_stays = strategy.stay(partner, t)
        d_b = delta(b.v, b.c, future_bonus(partner.pi, b.g), b.o)
        together = a_stays and partner_b_stays(d_b)
        total += stage_payoff(together, a.v, a.c, future_bonus(partner.pi, a.g), a.o)

        if together:
            length += 1
            # Relationship evolves; partner may become unavailable
            a.v += drift_a[t]
            b.v += drift_b[t]
            if exits[t]:
                lengths.append(length)
                partner = None
        else:
            if length > 0:
                lengths.append(length)
            partner = None

    if partner is not None:
        lengths.append(length)  # still together at the end (censored)
    end_q = partner.quality if partner is not None else None
    return LifeResult(total / R.T, end_q, lengths)


# ---------------------------------------------------------------------------
# 6. Strategies x regimes
# ---------------------------------------------------------------------------


def run(n_students: int = 5000, seed: int = 167, strategies=None,
        regimes=None) -> pd.DataFrame:
    """strategies: list of zero-argument callables returning a Strategy
    (classes work). Default: the 4 main strategies.
    regimes: list of Regime. Default: the 4 main regimes."""
    strategies = STRATEGIES if strategies is None else strategies
    regimes = REGIMES if regimes is None else regimes
    rows = []
    for ri, R in enumerate(regimes):
        q90 = top10_cutoff(R, seed=seed + ri)
        for S in strategies:
            strat = S()
            pay, top, lens, ended_with = [], 0, [], 0
            for i in range(n_students):
                # Student i gets the same world under every strategy
                res = simulate_life(strat, R, seed=(seed, ri, i))
                pay.append(res.avg_payoff)
                lens.extend(res.lengths)
                if res.end_partner_quality is not None:
                    ended_with += 1
                    top += res.end_partner_quality >= q90
            rows.append({
                "regime": R.name,
                "strategy": strat.name,
                "avg_payoff": np.mean(pay),
                "payoff_se": np.std(pay, ddof=1) / math.sqrt(n_students),
                "p_top10_partner": top / n_students,
                "p_with_partner_at_end": ended_with / n_students,
                "avg_rel_length": np.mean(lens) if lens else 0.0,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = run()
    df.to_csv("results.csv", index=False)
    pd.set_option("display.width", 140)
    print(df.round(3).to_string(index=False))
