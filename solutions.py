"""
Closed-form solutions for every section of the Math 167 LDR project.
Pure Python (no Streamlit), so it can be tested on its own.

  stage_game ........ Anthony, Sections 1-2: backward induction, Scenarios 1-2
  same_city_cutoff .. Anthony: chance of the same city needed to stay
  promise_game ...... Anthony, Scenario 3 (+ Lloyd's self-commitment view)
  two_selves ........ Lloyd: Delta_N, Delta_L, weighted gain, switch point
  secretary_* ....... Alex: exact classic rule, large-n curve, Smith cutoff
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
        f"life ({B['o']:.2f}): B's net gain from staying ($\\Delta_B$) = {dB:+.2f}, so B {'stays' if b_stays else 'leaves'}.",
        (f"A sees that coming. B would stay, so A compares staying ({stay_A:.2f}) with "
         f"single life ({A['o']:.2f}): A's net gain from staying ($\\Delta_A$) = {dA:+.2f}, so A {'stays' if a_stays else 'leaves'}."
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
    with_commit = moved if b_stays_c else (oA - r, oB)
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
        quadrant = "Conflict: stay too long (Self-now wants to stay, Self-later to leave)"
    else:
        quadrant = "Conflict: leave too early (Self-now wants to leave, Self-later to stay)"
    return {"o_n": o_n, "o_l": o_l, "d_n": d_n, "d_l": d_l, "gain": gain,
            "stay": gain >= 0, "lam_star": lam_star, "quadrant": quadrant}


# ---------------------------------------------------------------- Alex


def secretary_p_win(n: int, skip: int) -> float:
    """Classic secretary problem: P(pick the best) when rejecting the first
    `skip` candidates and then taking the first record (Alex Section 1)."""
    r = skip + 1
    if r == 1:
        return 1 / n
    return (r - 1) / n * sum(1 / (i - 1) for i in range(r, n + 1))


def secretary_best_skip(n: int) -> int:
    return max(range(n), key=lambda s: secretary_p_win(n, s))


def secretary_curve(x: float) -> float:
    """Large-n win probability with explore fraction x: -x ln x."""
    return 0.0 if x <= 0 else -x * math.log(x)


def smith_win(x: float, q: float) -> float:
    """Alex Section 2: P(x) = q (x^q - x) / (1 - q); q = 1 gives -x ln x."""
    if x <= 0:
        return 0.0
    if q >= 1 - 1e-9:
        return secretary_curve(x)
    return q * (x ** q - x) / (1 - q)


smith_cutoff = L.smith_cutoff
