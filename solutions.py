"""
Closed-form solutions for every section of the Math 167 LDR project.
Pure Python (no Streamlit), so it can be tested on its own.

  stage_game ........ Anthony, Sections 1-2: backward induction, Scenarios 1-2
  same_city_cutoff .. Anthony: chance of the same city needed to stay
  promise_game ...... Anthony, Scenario 3 (+ Lloyd's self-commitment view)
  two_selves ........ current vs. future self: Delta_1, Delta_2, weighted gain, switch point
"""

from __future__ import annotations

import math

import ldr_sim as L

# ---------------------------------------------------------------- Anthony


def stage_game(A: dict, B: dict) -> dict:
    """A moves first (stay/leave), B observes and responds.
    A, B: dicts with v, c, o, pi (P(same city)), g (gain after graduation).
    Solved by backward induction (subgame-perfect equilibrium)."""
    pA, pB = A["pi"] * A["g"], B["pi"] * B["g"]
    dA = L.delta(A["v"], A["c"], pA, A["o"])
    dB = L.delta(B["v"], B["c"], pB, B["o"])
    stay_A, stay_B = A["v"] - A["c"] + pA, B["v"] - B["c"] + pB

    b_stays = dB >= 0                      # step 1: B's best response if A stayed
    if b_stays:
        a_stays = dA >= 0                  # step 2: A compares stay vs leave
    else:
        a_stays = None                     # A indifferent: it ends either way
    together = b_stays and bool(a_stays)

    steps = [
        f"B moves last. If A stayed, B compares staying ({stay_B:.2f}) with single "
        f"life ({B['o']:.2f}): B's payoff from staying ($\\Delta_B$) = {dB:+.2f}, so B {'stays' if b_stays else 'leaves'}.",
        (f"A sees that coming. B would stay, so A compares staying ({stay_A:.2f}) with "
         f"single life ({A['o']:.2f}): A's payoff from staying ($\\Delta_A$) = {dA:+.2f}, so A {'stays' if a_stays else 'leaves'}."
         if b_stays else
         "A sees that coming. B would leave anyway, so A's choice doesn't matter: it's over."),
    ]
    return {
        "pA": pA, "pB": pB, "dA": dA, "dB": dB,
        "b_stays": b_stays, "a_stays": a_stays, "together": together,
        "payoffs": (stay_A, stay_B) if together else (A["o"], B["o"]),
        "path": "(Stay, Stay)" if together else
                ("(Stay, Break up)" if a_stays else "(Break up)"),
        "steps": steps,
    }


def same_city_cutoff(v: float, c: float, o: float, g: float) -> float | None:
    """Smallest P(same city) with Delta >= 0, i.e. pi >= (o - v + c) / g.
    Returns None if g <= 0. May be < 0 (always stay) or > 1 (never stay)."""
    if g <= 0:
        return None
    return (o - v + c) / g


def promise_game(A: dict, B: dict, r: float) -> dict:
    """Anthony's Scenario 3. Only A can move to B's city, at career cost r.
    A, B: dicts with v, c, o, g (gain from being together after graduation).

    Without commitment:  B decides now; A decides to move at graduation.
    With commitment:     A moves first (job, lease...), then B decides.
    Branch payoffs follow the core-model doc:
      B leaves                         -> (o_A, o_B)
      B stays, A moves                 -> (v_A - c_A + g_A - r, v_B - c_B + g_B)
      B stays, A doesn't move          -> (v_A - c_A, v_B - c_B)
    """
    vA, cA, oA, gA = A["v"], A["c"], A["o"], A["g"]
    vB, cB, oB, gB = B["v"], B["c"], B["o"], B["g"]
    moved = (vA - cA + gA - r, vB - cB + gB)
    not_moved = (vA - cA, vB - cB)
    single = (oA, oB)

    # --- no commitment (backward induction)
    a_moves = gA - r >= 0                               # A at graduation
    b_value_if_stay = moved[1] if a_moves else not_moved[1]
    b_stays = b_value_if_stay >= oB
    no_commit = (moved if a_moves else not_moved) if b_stays else single
    steps_nc = [
        f"At graduation, A compares moving (gain {gA:g} − cost {r:g} = {gA - r:+g}) "
        f"with not moving (0): A {'moves' if a_moves else 'does not move'}.",
        f"B sees that coming. Staying gives B {b_value_if_stay:g}, single life gives "
        f"{oB:g}: B {'stays' if b_stays else 'breaks up'}.",
        f"Result: payoffs ({no_commit[0]:g}, {no_commit[1]:g}).",
    ]

    # --- with commitment (A moves first)
    b_stays_c = moved[1] >= oB
    with_commit = moved if b_stays_c else single     # committing is free (paper §2.5)
    commit_helps = with_commit[0] > no_commit[0]

    # --- Lloyd: promise inconsistent iff 0 < r - g_A < v_A - c_A - o_A
    gap_later = r - gA
    gap_now = vA - cA - oA
    inconsistent = 0 < gap_later < gap_now
    commitment_value = gap_now - gap_later

    return {
        "a_moves": a_moves, "b_stays": b_stays, "no_commit": no_commit, "steps_nc": steps_nc,
        "b_stays_c": b_stays_c, "with_commit": with_commit, "commit_helps": commit_helps,
        "inconsistent": inconsistent, "gap_later": gap_later, "gap_now": gap_now,
        "commitment_value": commitment_value,
    }


# ---------------------------------------------------------------- Lloyd


def two_selves(v, c, p, o, lam, o_now_share=0.5) -> dict:
    o_n = o_now_share * o
    o_l = o - o_n
    d_n, d_l = v - c - o_n, p - o_l
    gain = (1 - lam) * d_n + lam * d_l
    lam_star = (-d_n / (d_l - d_n)) if d_l != d_n else None
    if d_n >= 0 and d_l >= 0:
        quadrant = "Agree: stay"
    elif d_n < 0 and d_l < 0:
        quadrant = "Agree: break up"
    elif d_n >= 0:
        quadrant = "Conflict: stay too long (the current self wants to stay, the future self to leave)"
    else:
        quadrant = "Conflict: leave too early (the current self wants to leave, the future self to stay)"
    return {"o_n": o_n, "o_l": o_l, "d_n": d_n, "d_l": d_l, "gain": gain,
            "stay": gain >= 0, "lam_star": lam_star, "quadrant": quadrant}


# ---------------------------------------------------------------- Equilibria (paper Section 2.3)

def _gain(a: dict) -> float:
    return a["v"] - a["c"] + a["pi"] * a["g"]


def stage_game_equilibria(A: dict, B: dict) -> list:
    """All four pure-strategy profiles of the stage game, with NE / SPNE status.

    A chooses Stay or Break up. B's strategy is a plan: what B does if A stays.
    NE: no player gains strictly by changing only their own strategy.
    SPNE: NE whose B-plan is B's best choice at B's node (even if unreached).
    """
    stay = (_gain(A), _gain(B))
    single = (A["o"], B["o"])

    def pay(a, b):
        return stay if (a == "Stay" and b == "Stay") else single

    b_best = "Stay" if stay[1] >= single[1] else "Break up"
    out = []
    for a in ("Stay", "Break up"):
        for b in ("Stay", "Break up"):
            other_a = "Break up" if a == "Stay" else "Stay"
            other_b = "Break up" if b == "Stay" else "Stay"
            a_dev = pay(other_a, b)[0] > pay(a, b)[0]
            b_dev = pay(a, other_b)[1] > pay(a, b)[1]
            ne = not (a_dev or b_dev)
            b_credible = (b == b_best) or (stay[1] == single[1])
            a_ok = pay(a, b)[0] >= pay(other_a, b)[0]
            spne = ne and b_credible and a_ok
            if a_dev:
                why = f"A gains by switching to {other_a}"
            elif b_dev:
                why = f"B gains by switching to {other_b}"
            elif not spne:
                why = (f"B's plan to {'stay' if b == 'Stay' else 'leave'} if A stays is not B's best "
                       f"choice, so it is a non-credible threat")
            else:
                why = "No one gains by switching, and every plan is a best choice"
            out.append({"A": a, "B": b, "payoffs": pay(a, b), "ne": ne, "spne": spne, "why": why})
    return out


def promise_equilibria(A: dict, B: dict, r: float) -> dict:
    """Scenario 3. Without commitment: B chooses Stay/Break up, A plans Move/Don't move.
    Returns the pure-strategy NE (and which are SPNE), plus the commitment game's
    SPNE and whether a non-credible break-up NE exists alongside it."""
    vA, cA, oA, gA = A["v"], A["c"], A["o"], A["g"]
    vB, cB, oB, gB = B["v"], B["c"], B["o"], B["g"]
    pay = {("Stay", "Move"): (vA - cA + gA - r, vB - cB + gB),
           ("Stay", "Don't move"): (vA - cA, vB - cB),
           ("Break up", "Move"): (oA, oB),
           ("Break up", "Don't move"): (oA, oB)}
    a_best = "Move" if gA - r >= 0 else "Don't move"
    rows = []
    for b in ("Stay", "Break up"):
        for a in ("Move", "Don't move"):
            ob = "Break up" if b == "Stay" else "Stay"
            oa = "Don't move" if a == "Move" else "Move"
            b_dev = pay[(ob, a)][1] > pay[(b, a)][1]
            a_dev = pay[(b, oa)][0] > pay[(b, a)][0]
            ne = not (a_dev or b_dev)
            spne = ne and a == a_best
            if a_dev:
                why = f"A gains by switching to {oa.lower()}"
            elif b_dev:
                why = f"B gains by switching to {ob.lower()}"
            elif not spne:
                why = "A's plan is not A's best choice at graduation"
            else:
                why = "No one gains by switching, and A's plan is credible"
            rows.append({"B": b, "A": a, "payoffs": pay[(b, a)], "ne": ne, "spne": spne, "why": why})

    # Commitment game: A commits (moves first) or not; B then responds.
    committed = pay[("Stay", "Move")]
    no_commit = next(r_["payoffs"] for r_ in rows if r_["spne"]) if any(r_["spne"] for r_ in rows) else (oA, oB)
    b_stays_if_commit = committed[1] >= oB
    commit_payoff_A = committed[0] if b_stays_if_commit else oA
    commit_spne = "Commit" if commit_payoff_A > no_commit[0] else "Don't commit"
    # Non-credible NE: B threatens to leave after a commitment, so A doesn't commit.
    threat_ne = (b_stays_if_commit and commit_spne == "Commit" and oA <= no_commit[0])
    return {"rows": rows, "commit_spne": commit_spne, "b_stays_if_commit": b_stays_if_commit,
            "commit_payoffs": (commit_payoff_A, committed[1] if b_stays_if_commit else oB),
            "no_commit": no_commit, "threat_ne": threat_ne}
