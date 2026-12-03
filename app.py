"""
Math 167 Final Project: interactive explorer.

Run:   pip install streamlit numpy pandas altair
       streamlit run app.py

Tabs: Core model (Scenarios 1-2) · Scenario 3 (promise) · Two selves
      · Secretary problem · Simulation (strategies x markets)
All math comes from ldr_sim.py and solutions.py, the same code as the paper.
"""

import math
from dataclasses import replace

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import ldr_sim as L
import solutions as S

st.set_page_config(page_title="LDR game theory explorer", layout="wide")

# Reference palette (validated): series colors; text stays in default inks.
C1, C2, C3, C4, C5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GOOD, BAD = "#008a17", "#d1242f"


def verdict(ok: bool, yes: str, no: str):
    (st.success if ok else st.error)(("✅ " if ok else "❌ ") + (yes if ok else no))


st.title("Long-distance relationships: a game-theory explorer")

tabs = st.tabs(["1 · Core model (Scenarios 1–2)", "2 · Core model (Scenario 3): The Promise",
                "3 · Current vs. Future Self", "4 · Secretary problem", "5 · Simulation"])

# =========================================================================
# 1. CORE MODEL
# =========================================================================
with tabs[0]:
    st.subheader("The stage game: A moves first, B responds")
    st.markdown(r"Each partner stays only if their net gain from staying ($\Delta = v - c + p - o$) is at least 0, where "
                r"$p$ = P(same city) × gain after graduation. Solved by backward induction.")

    with st.expander("What the variables mean", expanded=True):
        st.markdown(
            "| Symbol | Meaning |\n|---|---|\n"
            "| $v$ | Value of the relationship during college (support, companionship) |\n"
            "| $c$ | Cost of the distance (flights, missing campus life) |\n"
            "| $o$ | Outside option: how good being single or dating someone nearby would be |\n"
            "| $\\pi$ | Chance of ending up in the same city after graduation |\n"
            "| $g$ | How much better being together after graduation is than being single |\n"
            "| $p = \\pi \\times g$ | Future bonus: the expected value of being together later |\n"
            "| $\\Delta = v - c + p - o$ | Net gain from staying: positive means stay, negative means break up |")
    preset = st.radio("Start from", ["Scenario 1: converging careers (90%)",
                                     "Scenario 2: diverging careers (5%)", "Custom"],
                      horizontal=True, key="core_preset")
    pi0 = 0.9 if preset.startswith("Scenario 1") else 0.05
    same = st.checkbox("Same values for both partners (as in the core model's example)", value=True)

    def partner_inputs(who, col, key):
        with col:
            st.markdown(f"**Partner {who}**")
            v = st.slider("v: value of the relationship now", 0.0, 15.0, 6.0, 0.5, key=f"v{key}")
            c = st.slider("c: distance cost", 0.0, 15.0, 8.0, 0.5, key=f"c{key}")
            o = st.slider("o: outside option (single life)", 0.0, 15.0, 3.0, 0.5, key=f"o{key}")
            pi = st.slider("Chance of ending up in the same city", 0.0, 1.0,
                           pi0, 0.01, key=f"pi{key}{preset}")
            g = st.slider("Gain from being together after graduation", 0.0, 20.0, 9.0, 0.5, key=f"g{key}")
        return dict(v=v, c=c, o=o, pi=pi, g=g)

    colA, colB, colR = st.columns([1, 1, 1.4])
    A = partner_inputs("A", colA, "A")
    B = A if same else partner_inputs("B", colB, "B")
    if same:
        with colB:
            st.markdown("**Partner B**")
            st.info("Same values as A.")

    res = S.stage_game(A, B)
    with colR:
        st.markdown("**Solution**")
        m1, m2 = st.columns(2)
        m1.metric(r"A's net gain from staying ($\Delta_A$)", f"{res['dA']:+.2f}", help=f"Future bonus for A: p = {res['pA']:.2f}")
        m2.metric(r"B's net gain from staying ($\Delta_B$)", f"{res['dB']:+.2f}", help=f"Future bonus for B: p = {res['pB']:.2f}")
        for i, s_ in enumerate(res["steps"], 1):
            st.markdown(f"{i}. {s_}")
        verdict(res["together"],
                f"Equilibrium path {res['path']}: they stay together. "
                f"Payoffs (A, B) = ({res['payoffs'][0]:.2f}, {res['payoffs'][1]:.2f}).",
                f"Equilibrium path {res['path']}: it ends. "
                f"Payoffs (A, B) = ({res['payoffs'][0]:.2f}, {res['payoffs'][1]:.2f}).")
        cut = S.same_city_cutoff(A["v"], A["c"], A["o"], A["g"])
        if cut is not None:
            if cut <= 0:
                st.caption("A stays at any chance of the same city.")
            elif cut > 1:
                st.caption("A leaves even with a 100% chance of the same city.")
            else:
                st.caption(f"A stays whenever the chance of the same city is at least "
                           f"**{cut:.0%}** (5/9 ≈ 56% for the example couple).")
        holds = A["c"] > A["v"] - A["o"] + res["pA"]
        st.caption(f"Break-up condition (Scenario 2 form): c > v − o + p, i.e. "
                   f"{A['c']:g} > {A['v'] - A['o'] + res['pA']:.2f}: "
                   f"{'holds, so A breaks up' if holds else 'does not hold, so A would stay'}.")

    # ---- Chart: A's net gain from staying as the chance of the same city changes
    st.markdown("**How A's decision depends on the chance of ending up in the same city**")
    X, Y = "pi", "gain"   # simple field names (an apostrophe in a field name breaks the chart)
    XT, YT = "Chance of ending up in the same city", "A's net gain from staying (Δ)"
    xs = np.linspace(0, 1, 101)
    df = pd.DataFrame({X: xs, Y: [L.delta(A["v"], A["c"], x * A["g"], A["o"]) for x in xs]})
    line = alt.Chart(df).mark_line(color=C1, strokeWidth=2).encode(
        x=alt.X(f"{X}:Q", axis=alt.Axis(format="%"), title=XT),
        y=alt.Y(f"{Y}:Q", title=YT, scale=alt.Scale(zero=True)),
        tooltip=[alt.Tooltip(f"{X}:Q", format=".0%", title=XT), alt.Tooltip(f"{Y}:Q", format="+.2f", title=YT)])
    zero = alt.Chart(pd.DataFrame({Y: [0], "lab": ["0 = staying and being single are equal"]})).mark_rule(
        color="#888", strokeDash=[4, 3]).encode(y=f"{Y}:Q")
    zero_lab = alt.Chart(pd.DataFrame({X: [0.0], Y: [0], "lab": ["0: staying = being single"]})).mark_text(
        align="left", dy=-7, dx=4, color="#9c9c9c", fontSize=11).encode(x=f"{X}:Q", y=f"{Y}:Q", text="lab")
    now = alt.Chart(pd.DataFrame({X: [A["pi"]], Y: [res["dA"]], "lab": ["current settings"]})).mark_point(
        color=C1, size=120, filled=True, stroke="white", strokeWidth=2).encode(x=f"{X}:Q", y=f"{Y}:Q")
    now_lab = alt.Chart(pd.DataFrame({X: [A["pi"]], Y: [res["dA"]], "lab": ["current settings"]})).mark_text(
        align="right" if A["pi"] > 0.7 else "left", dx=-10 if A["pi"] > 0.7 else 10, dy=-10,
        color="#9c9c9c", fontSize=11).encode(x=f"{X}:Q", y=f"{Y}:Q", text="lab")
    layers = line + zero + zero_lab + now + now_lab
    if cut is not None and 0 < cut < 1:
        cross = pd.DataFrame({X: [cut], Y: [0], "lab": [f"break-even: {cut:.0%}"]})
        layers = layers + alt.Chart(cross).mark_rule(color="#9c9c9c", strokeDash=[2, 2]).encode(x=f"{X}:Q") \
            + alt.Chart(cross).mark_text(align="left", dx=4, dy=14, color="#9c9c9c", fontSize=11).encode(
                x=f"{X}:Q", y=f"{Y}:Q", text="lab")
    st.altair_chart(layers.properties(height=280))
    st.caption(
        "The line shows A's net gain from staying (Δ = v − c + p − o) for every possible chance of "
        "ending up in the same city, keeping A's other sliders fixed. Above the dashed line (Δ > 0), "
        "staying beats being single, so A stays; below it, A breaks up. The dot is the current "
        "slider setting. A higher chance of the same city raises the future bonus p, so the line "
        "slopes up; where it crosses 0 is the smallest chance A needs to stay.")

# =========================================================================
# 2. SCENARIO 3
# =========================================================================
with tabs[1]:
    st.subheader("Scenario 3: one partner would have to move")
    st.markdown("Only A can move to B's city after graduation, at career cost **r**. "
                "Without commitment B decides first, then A decides at graduation. "
                "With commitment A moves first (accepts a job, signs a lease).")
    with st.expander("What the variables mean", expanded=True):
        st.markdown(
            "| Symbol | Meaning |\n|---|---|\n"
            "| $v$, $c$, $o$ | Value now, distance cost and single life, as in the core model (one value per partner) |\n"
            "| $g$ | Gain from being together after graduation |\n"
            "| $r$ | A's career cost of moving to B's city |\n"
            "| $g_A - r$ | What moving is worth to A at graduation: A moves only if this is at least 0 |\n"
            "| Commitment | Moving first (job, lease) so B can believe the promise |")
    c1, c2, c3 = st.columns([1, 1, 1.5])
    with c1:
        st.markdown("**A (could move)**")
        A3 = dict(v=st.number_input(r"$v_A$: value now", value=8.0, step=0.5),
                  c=st.number_input(r"$c_A$: distance cost", value=3.0, step=0.5),
                  o=st.number_input(r"$o_A$: single life", value=2.0, step=0.5),
                  g=st.number_input(r"$g_A$: gain after graduation", value=5.0, step=0.5))
        r = st.number_input(r"$r$: A's cost of moving", value=6.0, step=0.5)
    with c2:
        st.markdown("**B (won't move)**")
        B3 = dict(v=st.number_input(r"$v_B$: value now", value=5.0, step=0.5),
                  c=st.number_input(r"$c_B$: distance cost", value=4.0, step=0.5),
                  o=st.number_input(r"$o_B$: single life", value=3.0, step=0.5),
                  g=st.number_input(r"$g_B$: gain after graduation", value=7.0, step=0.5))
    pg = S.promise_game(A3, B3, r)
    with c3:
        st.markdown("**Without commitment (backward induction)**")
        for i, s_ in enumerate(pg["steps_nc"], 1):
            st.markdown(f"{i}. {s_}")
        st.markdown("**With commitment (A moves first)**")
        st.markdown(f"B compares staying ({B3['v'] - B3['c'] + B3['g']:g}) with single life "
                    f"({B3['o']:g}): B {'stays' if pg['b_stays_c'] else 'leaves'}. "
                    f"Payoffs ({pg['with_commit'][0]:g}, {pg['with_commit'][1]:g}).")
        verdict(pg["commit_helps"],
                f"Committing first helps A: {pg['no_commit'][0]:g} → {pg['with_commit'][0]:g}. "
                "This is Schelling's 'burning bridges'.",
                f"Committing first doesn't help A ({pg['no_commit'][0]:g} → {pg['with_commit'][0]:g}).")
        st.markdown("**Two-selves view: is the promise time-inconsistent?**")
        st.markdown(r"Inconsistent when $0 < r - g_A < v_A - c_A - o_A$: "
                    f"0 < {pg['gap_later']:g} < {pg['gap_now']:g} → "
                    f"**{'yes' if pg['inconsistent'] else 'no'}**.")
        if pg["inconsistent"]:
            st.caption(f"A would pay up to {pg['commitment_value']:g} for a commitment device "
                       "that binds the later self.")

# =========================================================================
# 3. TWO SELVES
# =========================================================================
with tabs[2]:
    st.subheader("Current vs. Future Self")
    st.markdown(r"Split $o = o_N + o_L$. Self-now's net gain from staying ($\Delta_N = v - c - o_N$). "
                r"Self-later's net gain from staying ($\Delta_L = p - o_L$). "
                r"Stay if the weighted gain $(1 - \lambda)\Delta_N + \lambda\Delta_L \ge 0$.")
    with st.expander("What the variables mean", expanded=True):
        st.markdown(
            "| Symbol | Meaning |\n|---|---|\n"
            "| Self-now | The college self: feels $v$ and $c$ |\n"
            "| Self-later | The post-graduation self: collects the future bonus $p$ |\n"
            "| $o_N$ | Part of the outside option felt by Self-now (single life on campus) |\n"
            "| $o_L$ | Part felt by Self-later (search time lost by staying); $o = o_N + o_L$ |\n"
            "| $\\Delta_N = v - c - o_N$ | Self-now's net gain from staying |\n"
            "| $\\Delta_L = p - o_L$ | Self-later's net gain from staying |\n"
            "| $\\lambda$ | Weight on Self-later, from 0 to 1 (fling: small, serious: large) |\n"
            "| $\\lambda^*$ | Switch point: the weight where the decision flips |")
    c1, c2 = st.columns([1, 1.5])
    with c1:
        v = st.slider("v", 0.0, 15.0, 6.0, 0.5, key="ts_v")
        c = st.slider("c", 0.0, 15.0, 8.0, 0.5, key="ts_c")
        o = st.slider("o", 0.0, 15.0, 3.0, 0.5, key="ts_o")
        p = st.slider("p (future bonus)", 0.0, 20.0, 8.1, 0.1, key="ts_p")
        share = st.slider(r"Share of $o$ felt by Self-now ($o_N / o$)", 0.0, 1.0, 0.5, 0.05)
        lam = st.slider(r"$\lambda$: weight on Self-later", 0.0, 1.0, 0.5, 0.01)
    ts = S.two_selves(v, c, p, o, lam, share)
    with c2:
        m = st.columns(4)
        m[0].metric(r"Self-now's net gain ($\Delta_N$)", f"{ts['d_n']:+.2f}")
        m[1].metric(r"Self-later's net gain ($\Delta_L$)", f"{ts['d_l']:+.2f}")
        m[2].metric("Weighted gain", f"{ts['gain']:+.2f}")
        m[3].metric(r"Switch point $\lambda^*$", "—" if ts["lam_star"] is None else f"{ts['lam_star']:.2f}")
        verdict(ts["stay"], f"At λ = {lam:.2f}: stay.", f"At λ = {lam:.2f}: break up.")
        st.markdown(f"**{ts['quadrant']}**")
        table = pd.DataFrame([
            {"Type": name, "λ": l,
             "Weighted gain": round(S.two_selves(v, c, p, o, l, share)["gain"], 2),
             "Decision": "Stay" if S.two_selves(v, c, p, o, l, share)["stay"] else "Break up"}
            for name, l in [("Fling", 0.2), ("Equal weights (core model)", 0.5), ("Serious", 0.8)]])
        st.dataframe(table, hide_index=True)
        lams = np.linspace(0, 1, 101)
        d = pd.DataFrame({"λ": lams, "gain": [(1 - l) * ts["d_n"] + l * ts["d_l"] for l in lams]})
        ch = alt.Chart(d).mark_line(color=C1, strokeWidth=2).encode(
            x="λ:Q", y=alt.Y("gain:Q", title="Weighted gain"),
            tooltip=[alt.Tooltip("λ:Q", format=".2f"), alt.Tooltip("gain:Q", format="+.2f")])
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#888", strokeDash=[4, 3]).encode(y="y:Q")
        st.altair_chart((ch + zero).properties(height=220, title="Stay above the dashed line"))

# =========================================================================
# 4. SECRETARY PROBLEM
# =========================================================================
with tabs[3]:
    st.subheader("Secretary problem")
    with st.expander("What the variables mean", expanded=True):
        st.markdown(
            "| Symbol | Meaning |\n|---|---|\n"
            "| $n$ | Number of partners you will meet |\n"
            "| $k$ | How many you reject at the start, no matter what (exploring) |\n"
            "| Record | A partner better than everyone you have seen so far |\n"
            "| $q$ | Chance that a partner says yes when you try to commit |\n"
            "| Explore fraction | Share of your dating window spent exploring before you will commit |")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Classic rule: reject the first k, then take the next record**")
        n = st.slider("Number of partners n", 2, 100, 10)
        best = S.secretary_best_skip(n)
        k = st.slider("Reject the first k", 0, n - 1, best)
        gap = S.secretary_p_win(n, k) - S.secretary_p_win(n, best)
        st.metric("P(pick the very best)", f"{S.secretary_p_win(n, k):.1%}",
                  delta=None if k == best else f"{gap:+.1%} vs. optimal")
        st.success(f"Solution: skip **{best}** of {n} ({best / n:.0%}), "
                   f"win **{S.secretary_p_win(n, best):.1%}**. As n grows → 1/e ≈ 36.8%.")
        d = pd.DataFrame({"k": range(n), "P(win)": [S.secretary_p_win(n, j) for j in range(n)]})
        bars = alt.Chart(d).mark_bar(color=C1, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("k:O", title="Number rejected first"),
            y=alt.Y("P(win):Q", axis=alt.Axis(format="%")),
            tooltip=["k", alt.Tooltip("P(win):Q", format=".1%")])
        st.altair_chart(bars.properties(height=240))
    with c2:
        st.markdown("**Partner may say no (Smith): accepts with probability q**")
        q = st.slider("q: chance a partner says yes", 0.05, 1.0, 1.0, 0.05)
        xstar = S.smith_cutoff(q)
        st.success(f"Solution: explore **{xstar:.1%}** of the window, then take the next record. "
                   f"Win probability = cutoff = **{xstar:.1%}**.")
        xs = np.linspace(0.001, 0.999, 300)
        d = pd.DataFrame({"x": np.r_[xs, xs],
                          "P": [S.smith_win(x, q) for x in xs] + [S.secretary_curve(x) for x in xs],
                          "curve": [f"q = {q:.2f}"] * len(xs) + ["classic (q = 1)"] * len(xs)})
        ch = alt.Chart(d).mark_line(strokeWidth=2).encode(
            x=alt.X("x:Q", title="Explore fraction"),
            y=alt.Y("P:Q", title="P(pick the best)", axis=alt.Axis(format="%")),
            color=alt.Color("curve:N", scale=alt.Scale(domain=[f"q = {q:.2f}", "classic (q = 1)"], range=[C2, C1]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[alt.Tooltip("x:Q", format=".2f"), alt.Tooltip("P:Q", format=".1%"), "curve"])
        pt = alt.Chart(pd.DataFrame({"x": [xstar], "P": [xstar]})).mark_point(
            size=120, filled=True, color=C2, stroke="white", strokeWidth=2).encode(x="x:Q", y="P:Q")
        st.altair_chart((ch + pt).properties(height=260))
        st.caption("The more likely you are to be rejected, the earlier you should start committing.")

# =========================================================================
# 5. SIMULATION
# =========================================================================
with tabs[4]:
    st.subheader("Simulation: 5 strategies in one dating market")
    st.markdown("Each simulated student meets partners over the window. Every period of a "
                r"relationship is the core model's stage game; B stays iff B's net gain from staying ($\Delta_B$) is at least 0. Every strategy "
                "faces the same partners.")
    with st.expander("What the strategies and results mean", expanded=True):
        st.markdown(
            "| Term | Meaning |\n|---|---|\n"
            "| 1 Always stay | Never break up |\n"
            "| 2 Always leave | Always break up (stays single) |\n"
            "| 3 Secretary | Reject everyone for the first 37% of the window, then commit to the next partner better than all before |\n"
            "| 3b Secretary (q-adjusted) | Same, but explores less when partners are likely to say no |\n"
            "| 4 Threshold | Stay if your net gain from staying ($\\Delta$) is at least 0 |\n"
            "| 5 Future self | Stay if the weighted gain $(1-\\lambda)\\Delta_N + \\lambda\\Delta_L \\ge 0$ |\n"
            "| Average payoff | Average value per period: $v - c + p$ while together, $o$ while single |\n"
            "| P(top-10% partner) | Chance of ending with a partner in the top 10% of the pool (ranked by $v + p$) |\n"
            "| Relationship length | Average number of periods a relationship lasts |")
    base = {R.name: R for R in L.REGIMES}
    c1, c2 = st.columns([1, 2])
    with c1:
        name = st.selectbox("Market", list(base), format_func=lambda s: s.replace("_", " ").title())
        R0 = base[name]
        with st.expander("Market parameters", expanded=False):
            T = st.slider("Periods in the window (T)", 5, 40, R0.T)
            meet = st.slider("Chance of meeting someone per period", 0.05, 1.0, R0.meet_rate, 0.05)
            o_mean = st.slider("Outside option o (mean)", 0.0, 10.0, R0.o_mean, 0.5)
            v_mean = st.slider("v (mean)", 0.0, 15.0, R0.v_mean, 0.5)
            c_mean = st.slider("c (mean)", 0.0, 15.0, R0.c_mean, 0.5)
            g_mean = st.slider("Gain after graduation (mean)", 0.0, 20.0, R0.g_mean, 0.5)
            pi_mean = st.slider("Average chance of the same city", 0.05, 0.95,
                                round(R0.pi_beta[0] / sum(R0.pi_beta), 2), 0.01)
            exit_h = st.slider("Chance a partner disappears per period", 0.0, 0.8, R0.exit_hazard, 0.05)
            drift = st.slider("How much v changes per period (sd)", 0.0, 3.0, R0.v_drift_sd, 0.25)
        with st.expander("Strategy settings", expanded=False):
            p_serious = st.slider("Strategy 5: share of serious relationships", 0.0, 1.0, 0.5, 0.05)
            lam_f = st.slider("Strategy 5: λ for a fling", 0.0, 1.0, 0.2, 0.05)
            lam_s = st.slider("Strategy 5: λ for a serious relationship", 0.0, 1.0, 0.8, 0.05)
            cutoff = st.slider("Strategy 3: explore fraction", 0.0, 0.9, round(1 / math.e, 3), 0.01)
            add_3b = st.checkbox("Also run variant 3b (rejection-adjusted cutoff)", value=True)
        n_st = st.select_slider("Students simulated", [500, 1000, 2000, 5000], value=1000)

    R = replace(R0, T=T, meet_rate=meet, o_mean=o_mean, v_mean=v_mean, c_mean=c_mean,
                g_mean=g_mean, exit_hazard=exit_h, v_drift_sd=drift,
                pi_beta=R0.pi_beta if abs(pi_mean - R0.pi_beta[0] / sum(R0.pi_beta)) < 0.006
                else (pi_mean * 5, (1 - pi_mean) * 5))

    @st.cache_data(show_spinner="Simulating…")
    def simulate(R, n_st, p_serious, lam_f, lam_s, cutoff, add_3b):
        old = (L.P_SERIOUS, dict(L.FutureSelfWeighted.LAMBDA))
        L.P_SERIOUS = p_serious
        L.FutureSelfWeighted.LAMBDA = {"fling": lam_f, "serious": lam_s}
        try:
            strats = [L.AlwaysStay, L.AlwaysLeave, lambda: L.SecretaryRule(cutoff),
                      L.Threshold, L.FutureSelfWeighted]
            if add_3b:
                strats.append(L.SecretaryAdjusted)
            return L.run(n_students=n_st, strategies=strats, regimes=[R])
        finally:
            L.P_SERIOUS, L.FutureSelfWeighted.LAMBDA = old[0], old[1]

    df = simulate(R, n_st, p_serious, lam_f, lam_s, cutoff, add_3b)
    pretty = {"1_always_stay": "1 Always stay", "2_always_leave": "2 Always leave",
              "3_secretary": "3 Secretary", "4_threshold": "4 Threshold",
              "5_future_self": "5 Future self", "3b_secretary_q_adjusted": "3b Secretary (q-adjusted)"}
    df["Strategy"] = df.strategy.map(pretty)

    with c2:
        bp = df.loc[df.avg_payoff.idxmax()]
        bt = df.loc[df.p_top10_partner.idxmax()]
        st.markdown("**Solution for this market**")
        m = st.columns(2)
        m[0].metric("Best average payoff", bp.Strategy)
        m[0].caption(f"{bp.avg_payoff:.2f} per period")
        m[1].metric("Best chance of a top-10% partner", bt.Strategy)
        m[1].caption(f"{bt.p_top10_partner:.1%}")
        if add_3b:
            q = L.market_q(R)
            st.caption(f"Market q (share of partners who would stay) = {q:.2f} → "
                       f"3b explores {L.smith_cutoff(q):.0%} of the window.")

        colors = alt.Scale(domain=list(pretty.values()), range=[C1, "#9c9c9c", C2, C3, C4, C5])

        def bar(col, title, fmt):
            d = df[["Strategy", col]].copy()
            base_ = alt.Chart(d).encode(
                y=alt.Y("Strategy:N", sort=list(pretty.values()), title=None, axis=alt.Axis(labelLimit=260)),
                x=alt.X(f"{col}:Q", title=title, axis=alt.Axis(format=fmt)),
                tooltip=["Strategy", alt.Tooltip(f"{col}:Q", format=fmt)])
            b = base_.mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, height=18).encode(
                color=alt.Color("Strategy:N", scale=colors, legend=None))
            t = base_.mark_text(align="left", dx=4, color="#9c9c9c", fontSize=12).encode(
                text=alt.Text(f"{col}:Q", format=fmt))
            return (b + t).properties(height=40 * len(d), title=title)

        st.altair_chart(bar("avg_payoff", "Average payoff per period", ".2f"))
        st.altair_chart(bar("p_top10_partner", "P(end with a top-10% partner)", ".1%"))
        st.altair_chart(bar("avg_rel_length", "Average relationship length (periods)", ".1f"))

    st.markdown("**Full table**")
    show = df[["Strategy", "avg_payoff", "payoff_se", "p_top10_partner",
               "p_with_partner_at_end", "avg_rel_length"]].rename(columns={
        "avg_payoff": "Avg payoff", "payoff_se": "± SE", "p_top10_partner": "P(top-10%)",
        "p_with_partner_at_end": "P(with partner at end)", "avg_rel_length": "Avg length"})
    st.dataframe(show.style.format({"Avg payoff": "{:.3f}", "± SE": "{:.3f}", "P(top-10%)": "{:.1%}",
                                    "P(with partner at end)": "{:.1%}", "Avg length": "{:.2f}"}),
                 hide_index=True)
    st.caption("Parameter values are placeholders until the group finalizes them. "
               "Note: the code adds the full v − c + p every period a couple is together.")
