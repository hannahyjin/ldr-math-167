"""
Math 167 Final Project: interactive explorer.

Run:   pip install streamlit numpy pandas altair
       streamlit run app.py

Tabs: Core model (Scenarios 1-2) · Scenario 3 (promise) · Current vs. future self
      · Simulation (4 strategies x 4 markets)
All math comes from ldr_sim.py and solutions.py, the same code as the paper.
"""

from dataclasses import replace

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import hashlib
import importlib
import os

import ldr_sim as L
import llm_setup as LLM
import solutions as S

# Streamlit Cloud reruns app.py after a git push but keeps imported modules in
# memory, so reload ours each run to stay in sync with the code on GitHub.
L = importlib.reload(L)
S = importlib.reload(S)
LLM = importlib.reload(LLM)
# Cached simulation results are keyed on the simulation code, so a change to
# ldr_sim.py never serves results computed with an older version.
SIM_VERSION = hashlib.md5(open(L.__file__, "rb").read()).hexdigest()

st.set_page_config(page_title="LDR game theory explorer", layout="wide")

# Reference palette (validated): series colors; text stays in default inks.
C1, C2, C3, C4, C5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GOOD, BAD = "#008a17", "#d1242f"


def verdict(ok: bool, yes: str, no: str):
    (st.success if ok else st.error)(("✅ " if ok else "❌ ") + (yes if ok else no))


def slider(label, key, default, spec=None):
    """A slider whose range comes from LLM.SPEC and whose value lives only in session state,
    so the 'Describe your situation' box can set it (even before it first renders)."""
    lo, hi, step = LLM.SPEC[spec or key]
    st.session_state.setdefault(key, default)
    return st.slider(label, lo, hi, step=step, key=key)


st.title("Long-distance relationships: a game-theory explorer")

# =========================================================================
# DESCRIBE YOUR SITUATION: Claude sets the sliders on every tab
# =========================================================================
LLM_MAX_CALLS = 10   # per browser session, since calls are billed to the app's key


def llm_api_key():
    try:
        key = st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:   # no secrets file at all
        key = None
    return key or os.environ.get("ANTHROPIC_API_KEY")


@st.cache_data(show_spinner=False, max_entries=200)
def llm_suggest(text):
    # Cached on the text, so asking the same thing twice isn't billed twice.
    return LLM.suggest(text, llm_api_key()).model_dump()


def apply_llm():
    # Runs as a button callback, before the widgets render, so it may set their values.
    text = st.session_state.get("llm_text", "").strip()
    if not text:
        st.session_state.llm_result = {"error": "Describe your situation first."}
        return
    st.session_state.llm_calls = st.session_state.get("llm_calls", 0) + 1
    try:
        with st.spinner("Claude is reading your description…"):
            s = LLM.Suggestion.model_validate(llm_suggest(text))
    except LLM.LLMError as e:
        st.session_state.llm_result = {"error": str(e)}
        return
    st.session_state.update(LLM.to_session_updates(s))
    st.session_state.llm_result = s.model_dump()


with st.container(border=True):
    has_key = bool(llm_api_key())
    calls_left = LLM_MAX_CALLS - st.session_state.get("llm_calls", 0)
    st.markdown("**Describe your situation**, and Claude will set the sliders on every tab.")
    st.text_area("Your situation", key="llm_text", max_chars=2000, height=100, label_visibility="collapsed",
                 disabled=not has_key,
                 placeholder="We're both seniors and have been together two years. I have an offer in New York; "
                             "she's waiting to hear from Boston and San Francisco. FaceTime every night is "
                             "fine, but flights are expensive…")
    b, note = st.columns([1, 4], vertical_alignment="center")
    b.button("Set the sliders", type="primary", on_click=apply_llm,
             disabled=not has_key or calls_left <= 0)
    if not has_key:
        note.caption("Turned off: add `ANTHROPIC_API_KEY` to the app's secrets to use it.")
    elif calls_left <= 0:
        note.caption("You've used all the descriptions for this session. Reload the page to start over.")
    else:
        note.caption(f"Claude picks the values, and the app does the math. You can still drag any slider "
                     f"afterwards. {calls_left} left this session.")
    res = st.session_state.get("llm_result")
    if res and "error" in res:
        st.error(res["error"])
    elif res:
        with st.expander("Why these values", expanded=True):
            st.markdown(res["reasoning"])
            st.markdown(f"- **Tab 1:** {res['core']['notes']}\n"
                        f"- **Tab 2:** {res['promise']['notes']}\n"
                        f"- **Tab 3:** {res['selves']['notes']}\n"
                        + (f"- **Tab 4:** {res['sim']['notes']}" if res["sim"] else
                           "- **Tab 4:** left as it was, since the description doesn't say much about the wider dating market."))

tabs = st.tabs(["1 · Same City vs. Different Cities (Post-Grad)", "2 · The Promise to Move",
                "3 · Current vs. Future Self", "4 · Four Strategies, Four Markets"])

# =========================================================================
# 1. CORE MODEL
# =========================================================================
with tabs[0]:
    st.subheader("Scenarios 1–2: same city vs. different cities after graduation")
    st.markdown(r"Each partner stays only if their payoff from staying ($\Delta = v - c + p - o$) is at least 0, where "
                r"$p = \pi g$ and $\pi$ is the chance of ending up in the same city. Solved by backward induction (the "
                r"subgame-perfect Nash equilibrium), with all Nash equilibria listed below.")

    with st.expander("What the variables mean", expanded=True):
        st.markdown(
            "| Symbol | Meaning |\n|---|---|\n"
            "| $v$ | Value of the relationship now (support, companionship, someone to talk to every night) |\n"
            "| $c$ | Cost of the distance (flights, FaceTime instead of dinner, missing campus life) |\n"
            "| $o$ | Outside option: being single, or dating someone nearby |\n"
            "| $g$ | Gain from being together: how much better life together after graduation is than single |\n"
            "| $\\pi$ | Chance of the same city (job offers, grad school, where each partner's career leads) |\n"
            "| $p = \\pi g$ | Future bonus: what the relationship's future is worth today |\n"
            "| $\\Delta = v - c + p - o$ | Payoff from staying: positive means stay, negative means break up |")
    preset = st.radio("Start from", ["Scenario 1: converging careers (π = 90%)",
                                     "Scenario 2: diverging careers (π = 5%)", "Custom"],
                      horizontal=True, key="core_preset")
    pi0 = 0.9 if preset.startswith("Scenario 1") else 0.05
    st.session_state.setdefault("core_same", True)
    same = st.checkbox("Same values for both partners (as in the core model's example)", key="core_same")

    def partner_inputs(who, col, key):
        with col:
            st.markdown(f"**Partner {who}**")
            v = slider("v: value of the relationship now", f"v{key}", 6.0)
            c = slider("c: distance cost", f"c{key}", 8.0)
            o = slider("o: outside option (single life)", f"o{key}", 3.0)
            pi = slider("π: chance of ending up in the same city", f"pi{key}{preset}", pi0, spec=f"pi{key}")
            g = slider("g: gain from being together", f"g{key}", 9.0)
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
        m1.metric(r"A's payoff from staying ($\Delta_A$)", f"{res['dA']:+.2f}", help=f"Future bonus for A: p = {res['pA']:.2f}")
        m2.metric(r"B's payoff from staying ($\Delta_B$)", f"{res['dB']:+.2f}", help=f"Future bonus for B: p = {res['pB']:.2f}")
        for i, s_ in enumerate(res["steps"], 1):
            st.markdown(f"{i}. {s_}")
        verdict(res["together"],
                f"SPNE path {res['path']}: they stay together. "
                f"Payoffs (A, B) = ({res['payoffs'][0]:.2f}, {res['payoffs'][1]:.2f}).",
                f"SPNE path {res['path']}: it ends. "
                f"Payoffs (A, B) = ({res['payoffs'][0]:.2f}, {res['payoffs'][1]:.2f}).")
        cut = S.same_city_cutoff(A["v"], A["c"], A["o"], A["g"])
        if cut is not None:
            if cut <= 0:
                st.caption("A stays at any chance of the same city.")
            elif cut > 1:
                st.caption("A leaves even with a 100% chance of the same city.")
            else:
                st.caption(f"A stays whenever the chance of the same city is at least "
                           f"**{cut:.0%}** (π* = 5/9 ≈ 56% for the example couple).")
        holds = A["c"] > A["v"] - A["o"] + res["pA"]
        st.caption(f"Break-up condition (Scenario 2 form): c > v − o + p, i.e. "
                   f"{A['c']:g} > {A['v'] - A['o'] + res['pA']:.2f}: "
                   f"{'holds, so A breaks up' if holds else 'does not hold, so A would stay'}.")

    # ---- Chart: A's payoff from staying as the chance of the same city changes
    st.markdown("**How A's decision depends on the chance of ending up in the same city**")
    X, Y = "pi", "gain"   # simple field names (an apostrophe in a field name breaks the chart)
    XT, YT = "Chance of ending up in the same city, π", "A's payoff from staying (Δ)"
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
        "The line shows A's payoff from staying (Δ = v − c + p − o) for every possible chance of "
        "ending up in the same city, keeping A's other sliders fixed. Above the dashed line (Δ > 0), "
        "staying beats being single, so A stays; below it, A breaks up. The dot is the current "
        "slider setting. A higher chance of the same city raises the future bonus p, so the line "
        "slopes up; where it crosses 0 is the smallest chance A needs to stay.")

    # ---- Nash equilibria vs. subgame-perfect equilibrium (paper Section 2.3)
    st.markdown("**Nash equilibria vs. subgame-perfect equilibrium**")
    st.markdown(
        "A **Nash equilibrium (NE)** is a pair of strategies where neither partner can do better by changing "
        "only their own. A **subgame-perfect Nash equilibrium (SPNE)** is an NE where every plan is also a "
        "best choice at every decision point, so it rules out non-credible threats. A chooses Stay or Break up; "
        "B's strategy is a plan for what to do if A stays. For the current values:")
    eqs = S.stage_game_equilibria(A, B)
    lines = []
    for e in eqs:
        tag = "**NE and SPNE**" if e["spne"] else ("**NE, not SPNE**" if e["ne"] else "not an equilibrium")
        lines.append(f"- (A: {e['A']}, B plans: {e['B']}) gives ({e['payoffs'][0]:.2f}, "
                     f"{e['payoffs'][1]:.2f}): {tag}. {e['why']}.")
    st.markdown("\n".join(lines))
    n_ne = sum(e["ne"] for e in eqs)
    n_sp = sum(e["spne"] for e in eqs)
    st.caption(f"{n_ne} Nash equilibria, {n_sp} subgame perfect. (Break up, Break up) is always a Nash "
               "equilibrium, since either partner can end it alone; (Stay, Stay) is one only when both "
               "payoffs from staying are positive. The result does not need complete information: each "
               "partner only has to look at their own payoff from staying.")


# =========================================================================
# 2. SCENARIO 3
# =========================================================================
with tabs[1]:
    st.subheader("Scenario 3: one partner would have to move (the promise problem)")
    st.markdown("Their careers point to different cities. B won't move; A could move to B's city after "
                r"graduation at cost $r$. The chance of the same city is now A's choice: $\pi = 1$ if A moves "
                r"(only worth it if $r \le g_A$) and $\pi = 0$ if not. Without commitment B decides first, then A "
                "decides at graduation. With commitment A moves first (accepts a job, signs a lease); "
                "we assume committing costs nothing.")
    with st.expander("What the variables mean", expanded=True):
        st.markdown(
            "| Symbol | Meaning |\n|---|---|\n"
            "| $v$, $c$, $o$ | Value now, distance cost and single life, as in the core model (one value per partner) |\n"
            "| $g$ | Gain from being together after graduation |\n"
            "| $r$ | A's cost of moving: the career and personal cost of relocating (a worse job offer, leaving friends behind) |\n"
            "| $\\pi$ | Chance of the same city: 1 if A moves, 0 if not |\n"
            "| $g_A - r$ | What moving is worth to A at graduation: A moves only if this is at least 0 |\n"
            "| Commitment | A step B can see before deciding (job, lease) that makes moving A's best choice; assumed free |")
    c1, c2, c3 = st.columns([1, 1, 1.5])
    with c1:
        st.markdown("**A (could move)**")
        A3 = dict(v=slider(r"$v_A$: value now", "s3vA", 8.0),
                  c=slider(r"$c_A$: distance cost", "s3cA", 3.0),
                  o=slider(r"$o_A$: single life", "s3oA", 2.0),
                  g=slider(r"$g_A$: gain after graduation", "s3gA", 5.0))
        r = slider(r"$r$: A's cost of moving", "s3r", 6.0)
    with c2:
        st.markdown("**B (won't move)**")
        B3 = dict(v=slider(r"$v_B$: value now", "s3vB", 5.0),
                  c=slider(r"$c_B$: distance cost", "s3cB", 4.0),
                  o=slider(r"$o_B$: single life", "s3oB", 3.0),
                  g=slider(r"$g_B$: gain after graduation", "s3gB", 7.0))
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
        st.markdown(r"**Current vs. future self: is the promise time-inconsistent?**")
        st.markdown(r"Inconsistent when $0 < r - g_A < v_A - c_A - o_A$: "
                    f"0 < {pg['gap_later']:g} < {pg['gap_now']:g} → "
                    f"**{'yes' if pg['inconsistent'] else 'no'}**.")
        if pg["inconsistent"]:
            st.caption(f"A would pay up to {pg['commitment_value']:g} for a commitment device "
                       "that lets the current self ($A_1$) bind the future self ($A_2$).")

    # ---- Game trees (paper Figures 3 and 4), redrawn from the sliders
    def fmt(x):
        return f"{x:g}"

    def tree(root, root_moves, child, child_moves, best_root, best_child, child_side):
        """Fixed-layout game tree (neato), drawn like the paper's figures.
        root_moves: [(label, payoffs or None for the child node)]; child_moves: [(label, payoffs)].
        child_side: -1 if the child node sits left of the root, +1 if right."""
        hi = 'color="#1f5fb0", fontcolor="#1f5fb0", penwidth=2.6'
        lo = 'color="#888888", fontcolor="#888888"'
        out = ['digraph { layout=neato; splines=false; bgcolor="transparent"; pad=0.2;',
               'node [fontname="Helvetica", fontsize=12, color="#888888", fontcolor="#888888"];',
               'edge [arrowsize=0.7];']
        cx, cy = 1.5 * child_side, -1.1
        out.append(f'R [label="{root}", shape=circle, width=0.42, fixedsize=true, pos="0,0!"];')
        out.append(f'C [label="{child}", shape=circle, width=0.42, fixedsize=true, pos="{cx},{cy}!"];')
        n = 0

        def edge(src, sx, sy, dst, dx, dy, lab, best):
            nonlocal n
            n += 1
            style = hi if lab == best else lo
            mx, my = (sx + dx) / 2, (sy + dy) / 2
            off = 0.45 if dx > sx else -0.45
            out.append(f'{src} -> {dst} [{style}];')
            out.append(f'T{n} [label="{lab}", shape=plaintext, fontsize=11, '
                       f'fontcolor="{"#1f5fb0" if lab == best else "#888888"}", pos="{mx + off},{my + 0.08}!"];')

        for lab, pay in root_moves:
            if pay is None:
                edge("R", 0, 0, "C", cx, cy, lab, best_root)
            else:
                lx = -1.5 * child_side
                out.append(f'P{lab[:2]} [label="({fmt(pay[0])}, {fmt(pay[1])})", shape=plaintext, pos="{lx},-2.3!"];')
                edge("R", 0, 0, f"P{lab[:2]}", lx, -2.3, lab, best_root)
        for i, (lab, pay) in enumerate(child_moves):
            lx = cx + (-0.9 if i == 0 else 0.9)
            out.append(f'Q{i} [label="({fmt(pay[0])}, {fmt(pay[1])})", shape=plaintext, pos="{lx},-2.3!"];')
            edge("C", cx, cy, f"Q{i}", lx, -2.3, lab, best_child)
        return "\n".join(out) + "}"

    moved = (A3["v"] - A3["c"] + A3["g"] - r, B3["v"] - B3["c"] + B3["g"])
    stay_no_move = (A3["v"] - A3["c"], B3["v"] - B3["c"])
    single = (A3["o"], B3["o"])
    st.markdown("**Game trees** (payoffs listed as (A, B); thick blue arrows show the SPNE)")
    t1, t2 = st.columns(2)
    with t1:
        st.caption("Without commitment: B decides now, A decides at graduation")
        st.graphviz_chart(tree("B", [("Break up", single), ("Stay", None)], "A",
                               [("Don't move", stay_no_move), ("Move", moved)],
                               "Stay" if pg["b_stays"] else "Break up",
                               "Move" if pg["a_moves"] else "Don't move", 1))
    with t2:
        st.caption("With commitment: A commits (or not) before B decides")
        st.graphviz_chart(tree("A", [("Commit", None), ("Don't commit", pg["no_commit"])], "B",
                               [("Stay", moved), ("Break up", single)],
                               "Commit" if pg["commit_helps"] else "Don't commit",
                               "Stay" if pg["b_stays_c"] else "Break up", -1))

    # ---- A's payoff as the moving cost r changes
    st.markdown("**When does committing help? A's payoff as the moving cost r changes**")
    rs = np.round(np.arange(0, 15.01, 0.1), 2)
    rows3 = []
    for rr in rs:
        g_ = S.promise_game(A3, B3, float(rr))
        rows3.append({"r": rr, "No commitment": g_["no_commit"][0],
                      "If A commits first": g_["with_commit"][0], "helps": g_["commit_helps"]})
    d3 = pd.DataFrame(rows3)
    long3 = d3.melt(id_vars=["r"], value_vars=["No commitment", "If A commits first"],
                    var_name="Case", value_name="A's payoff")
    long3 = long3.rename(columns={"A's payoff": "payoff"})
    helped = d3[d3["helps"]]
    base3 = alt.Chart(long3).mark_line(strokeWidth=2.5).encode(
        x=alt.X("r:Q", title="A's cost of moving, r", scale=alt.Scale(domain=[0, 15], nice=False)),
        y=alt.Y("payoff:Q", title="A's payoff"),
        color=alt.Color("Case:N", scale=alt.Scale(domain=["No commitment", "If A commits first"],
                                                  range=[C2, C1]),
                        legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("Case:N", scale=alt.Scale(domain=["No commitment", "If A commits first"],
                                                            range=[[6, 3], [1, 0]]), legend=None),
        tooltip=[alt.Tooltip("r:Q", format=".1f"), "Case:N", alt.Tooltip("payoff:Q", format=".2f")])
    layers3 = base3
    if len(helped):
        lo_r, hi_r = round(float(helped["r"].min()) - 0.1, 1), round(float(helped["r"].max()) + 0.1, 1)
        band = alt.Chart(pd.DataFrame({"a": [lo_r], "b": [hi_r]})).mark_rect(
            color=C3, opacity=0.15).encode(x="a:Q", x2="b:Q")
        band_lab = alt.Chart(pd.DataFrame({"r": [(lo_r + hi_r) / 2], "lab": [
            f"committing helps: {lo_r:g} < r < {hi_r:g}"]})).mark_text(
            dy=-6, color="#9c9c9c", fontSize=11, baseline="bottom").encode(
            x="r:Q", y=alt.value(14), text="lab")
        layers3 = band + band_lab + base3
    dots = pd.DataFrame({"r": [r, r], "payoff": [pg["no_commit"][0], pg["with_commit"][0]],
                         "Case": ["No commitment", "If A commits first"]})
    layers3 = layers3 + alt.Chart(dots).mark_point(filled=True, size=110, stroke="white", strokeWidth=2).encode(
        x="r:Q", y="payoff:Q",
        color=alt.Color("Case:N", scale=alt.Scale(domain=["No commitment", "If A commits first"], range=[C2, C1]),
                        legend=None))
    st.altair_chart(layers3.properties(height=300))
    if len(helped):
        st.caption(
            "Shaded: the moving costs where committing first raises A's payoff. Below the band, A would "
            "move anyway, so the promise is already believable. Inside it, A's future self would not move "
            r"($r > g_A$), but A's current self values the whole plan, so committing pays off: this is the "
            r"time-inconsistency window $0 < r - g_A < v_A - c_A - o_A$. Above it, moving costs too much even "
            "for the current self. The dots mark the current value of r.")
    else:
        st.caption("For these values committing never raises A's payoff: either A would move anyway, "
                   "or B would leave even if A committed. The dots mark the current value of r.")

    st.markdown("**Nash equilibria**")
    pe = S.promise_equilibria(A3, B3, r)
    lines = []
    for e in pe["rows"]:
        tag = "**NE and SPNE**" if e["spne"] else ("**NE, not SPNE**" if e["ne"] else "not an equilibrium")
        lines.append(f"- (B: {e['B']}, A plans: {e['A']}) gives ({e['payoffs'][0]:g}, {e['payoffs'][1]:g}): "
                     f"{tag}. {e['why']}.")
    st.markdown("Without commitment (B chooses now; A plans for graduation):\n\n" + "\n".join(lines))
    n_ne = sum(e["ne"] for e in pe["rows"])
    msg = (f"With commitment, the SPNE is **{pe['commit_spne']}**, giving "
           f"({pe['commit_payoffs'][0]:g}, {pe['commit_payoffs'][1]:g})." if pe["commit_spne"] == "Commit"
           else "With commitment, A still does not commit, so nothing changes.")
    if pe["threat_ne"]:
        msg += (" There is also a Nash equilibrium that is not subgame perfect: B threatens to leave even if A "
                "commits, so A never commits. The threat is not credible, because once A commits, B is better "
                "off staying.")
    st.caption(("The Nash equilibrium is unique. " if n_ne == 1 else f"{n_ne} Nash equilibria. ") + msg)


# =========================================================================
# 3. TWO SELVES
# =========================================================================
with tabs[2]:
    st.subheader("Current vs. future self: fling or serious?")
    st.markdown(r"Following the Path-in-Life game (Lecture 16), each person is split into two players: the "
                r"current self (player 1) and the future self (player 2); for partner A these are $A_1$ and $A_2$. "
                r"Split $o = o_1 + o_2$. The current self's payoff from staying is $\Delta_1 = v - c - o_1$ and the "
                r"future self's is $\Delta_2 = p - o_2$. $\lambda$ is the weight on the future self: near 0, the person "
                r"cares only about how college feels right now; near 1, mostly about where the relationship is "
                r"headed. Stay if the weighted gain $W = (1 - \lambda)\Delta_1 + \lambda\Delta_2 \ge 0$.")
    with st.expander("What the variables mean", expanded=True):
        st.markdown(
            "| Symbol | Meaning |\n|---|---|\n"
            "| $A_1$, $A_2$ | A's current self (player 1, actively in college: feels $v$ and $c$) and future self (player 2, living post-graduation: collects the future bonus $p$) |\n"
            "| $o_1$ | Part of the outside option felt by the current self (single life on campus) |\n"
            "| $o_2$ | Part felt by the future self (search time lost by staying); $o = o_1 + o_2$ |\n"
            "| $\\Delta_1 = v - c - o_1$ | Current self's payoff from staying |\n"
            "| $\\Delta_2 = p - o_2$ | Future self's payoff from staying |\n"
            "| $\\lambda$ | Weight on the future self, from 0 to 1 (fling: small, serious: large); $\\lambda = w/(1+w)$ for Lecture 16's weight $w$ |\n"
            "| $\\lambda^*$ | Switch point: the weight where the decision flips |")
    c1, c2 = st.columns([1, 1.5])
    with c1:
        v = slider("v", "ts_v", 6.0)
        c = slider("c", "ts_c", 8.0)
        o = slider("o", "ts_o", 3.0)
        p = slider("p (future bonus)", "ts_p", 8.1)
        share = slider(r"Share of $o$ felt by the current self ($o_1 / o$)", "ts_share", 0.5)
        lam = slider(r"$\lambda$: weight on the future self", "ts_lam", 0.5)
    ts = S.two_selves(v, c, p, o, lam, share)
    with c2:
        m = st.columns(4)
        m[0].metric(r"Current self ($\Delta_1$)", f"{ts['d_n']:+.2f}")
        m[1].metric(r"Future self ($\Delta_2$)", f"{ts['d_l']:+.2f}")
        m[2].metric(r"Weighted gain ($W$)", f"{ts['gain']:+.2f}")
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
# 4. SIMULATION
# =========================================================================
with tabs[3]:
    st.subheader("Simulation: one player, four strategies, four markets")
    st.markdown("Each simulated student meets partners over the window. Every period of a "
                r"relationship is the core model's stage game; B stays iff B's payoff from staying ($\Delta_B$) is at least 0. Every strategy "
                "faces the same partners.")
    with st.expander("What the strategies and results mean", expanded=True):
        st.markdown(
            "| Term | Meaning |\n|---|---|\n"
            "| 1 Always stay | Never break up |\n"
            "| 2 Always leave | Always break up (stays single) |\n"
            "| 3 Threshold | Stay if your payoff from staying ($\\Delta$) is at least 0 (the core model's rule) |\n"
            "| 4 Future self | Stay if the weighted gain $(1-\\lambda)\\Delta_1 + \\lambda\\Delta_2 \\ge 0$ |\n"
            "| Goal 1: average payoff | Average value per period: $v - c + p$ while together, $o$ while single |\n"
            "| Goal 2: P(top-10% partner) | Chance of ending with a partner in the top 10% of the pool (ranked by $v + p$) |\n"
            "| Goal 3: P(partner at end) | Chance of being with anyone at the end of the window |\n"
            "| Relationship length | Average number of periods a relationship lasts |")
    base = {R.name: R for R in L.REGIMES}
    c1, c2 = st.columns([1, 2])
    with c1:
        name = st.selectbox("Market", list(base), key="sim_market",
                            format_func=lambda s: s.replace("_", " ").title())
        R0 = base[name]

        def msl(label, stem, default):
            # Market sliders: the key includes the market, so each market keeps its own defaults.
            return slider(label, f"{stem}_{name}", default, spec=stem)

        with st.expander("Market parameters", expanded=False):
            T = msl("Periods in the window (T)", "sim_T", R0.T)
            meet = msl("Chance of meeting someone per period", "sim_meet", R0.meet_rate)
            o_mean = msl("Outside option o (mean)", "sim_o_mean", R0.o_mean)
            v_mean = msl("v (mean)", "sim_v_mean", R0.v_mean)
            c_mean = msl("c (mean)", "sim_c_mean", R0.c_mean)
            g_mean = msl("Gain after graduation (mean)", "sim_g_mean", R0.g_mean)
            pi_mean = msl("Average chance of the same city (mean of π)", "sim_pi_mean",
                          round(R0.pi_beta[0] / sum(R0.pi_beta), 2))
            exit_h = msl("Chance a partner disappears per period", "sim_exit_h", R0.exit_hazard)
            drift = msl("How much v changes per period (sd)", "sim_drift", R0.v_drift_sd)
        with st.expander("Strategy settings", expanded=False):
            p_serious = slider("Strategy 4: share of serious relationships", "sim_p_serious", 0.5)
            lam_f = slider("Strategy 4: λ for a fling", "sim_lam_f", 0.2)
            lam_s = slider("Strategy 4: λ for a serious relationship", "sim_lam_s", 0.8)
        n_st = st.select_slider("Students simulated", [500, 1000, 2000, 5000], value=1000)

    R = replace(R0, T=T, meet_rate=meet, o_mean=o_mean, v_mean=v_mean, c_mean=c_mean,
                g_mean=g_mean, exit_hazard=exit_h, v_drift_sd=drift,
                pi_beta=R0.pi_beta if abs(pi_mean - R0.pi_beta[0] / sum(R0.pi_beta)) < 0.006
                else (pi_mean * 5, (1 - pi_mean) * 5))

    @st.cache_data(show_spinner="Simulating…")
    def simulate(R, n_st, p_serious, lam_f, lam_s, sim_version):
        old = (L.P_SERIOUS, dict(L.FutureSelfWeighted.LAMBDA))
        L.P_SERIOUS = p_serious
        L.FutureSelfWeighted.LAMBDA = {"fling": lam_f, "serious": lam_s}
        try:
            strats = [L.AlwaysStay, L.AlwaysLeave, L.Threshold, L.FutureSelfWeighted]
            return L.run(n_students=n_st, strategies=strats, regimes=[R])
        finally:
            L.P_SERIOUS, L.FutureSelfWeighted.LAMBDA = old[0], old[1]

    df = simulate(R, n_st, p_serious, lam_f, lam_s, SIM_VERSION)
    pretty = {"1_always_stay": "1 Always stay", "2_always_leave": "2 Always leave",
              "3_threshold": "3 Threshold", "4_future_self": "4 Future self"}
    df["Strategy"] = df.strategy.map(pretty)

    with c2:
        bp = df.loc[df.avg_payoff.idxmax()]
        bt = df.loc[df.p_top10_partner.idxmax()]
        be = df.loc[df.p_with_partner_at_end.idxmax()]
        st.markdown("**Best strategy for each goal in this market**")
        m = st.columns(3)
        m[0].metric("Goal 1: enjoy the whole window", bp.Strategy)
        m[0].caption(f"Average payoff {bp.avg_payoff:.2f} per period")
        m[1].metric("Goal 2: one of the best partners", bt.Strategy)
        m[1].caption(f"Top-10% partner {bt.p_top10_partner:.1%} of the time")
        m[2].metric("Goal 3: someone at all", be.Strategy)
        m[2].caption(f"With a partner at the end {be.p_with_partner_at_end:.1%} of the time")

        colors = alt.Scale(domain=list(pretty.values()), range=[C1, "#9c9c9c", C3, C4])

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
            return (b + t).properties(height=alt.Step(32), title=title)

        st.altair_chart(bar("avg_payoff", "Goal 1: average payoff per period", ".2f"))
        st.altair_chart(bar("p_top10_partner", "Goal 2: P(end with a top-10% partner)", ".1%"))
        st.altair_chart(bar("p_with_partner_at_end", "Goal 3: P(with a partner at the end)", ".1%"))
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
