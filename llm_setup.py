"""
"Describe your situation": Claude reads a plain-English description and picks
values for every tab's sliders.

The LLM only chooses inputs. All results shown in the app are still computed by
solutions.py and ldr_sim.py.

    suggest(text, api_key)  -> Suggestion   (one Claude call, structured output)
    to_session_updates(s)   -> {widget key: value}, clamped and snapped to each slider

SPEC is the single source of truth for slider ranges; app.py reads it too.
"""

from typing import Literal, Optional

import anthropic
from pydantic import BaseModel, Field

import ldr_sim as L

MODEL = "claude-opus-5-5"

# ---------------------------------------------------------------------------
# Slider ranges: (min, max, step). Keys are app.py widget keys, or stems for
# keys that carry a suffix (π keys carry the preset, simulation keys the market).
# ---------------------------------------------------------------------------
V = (0.0, 15.0, 0.5)
SPEC = {
    # Tab 1: core model
    **{f"{x}{w}": V for x in "vco" for w in "AB"},
    "gA": (0.0, 20.0, 0.5), "gB": (0.0, 20.0, 0.5),
    "piA": (0.0, 1.0, 0.01), "piB": (0.0, 1.0, 0.01),
    # Tab 2: the promise to move
    **{f"s3{x}{w}": V for x in "vcog" for w in "AB"},
    "s3r": V,
    # Tab 3: current vs. future self
    "ts_v": V, "ts_c": V, "ts_o": V,
    "ts_p": (0.0, 20.0, 0.1),
    "ts_share": (0.0, 1.0, 0.05),
    "ts_lam": (0.0, 1.0, 0.01),
    # Tab 4: simulation (market keys get "_<market>" appended in app.py)
    "sim_T": (5, 40, 1),
    "sim_meet": (0.05, 1.0, 0.05),
    "sim_o_mean": (0.0, 10.0, 0.5),
    "sim_v_mean": V,
    "sim_c_mean": V,
    "sim_g_mean": (0.0, 20.0, 0.5),
    "sim_pi_mean": (0.05, 0.95, 0.01),
    "sim_exit_h": (0.0, 0.8, 0.05),
    "sim_drift": (0.0, 3.0, 0.25),
    "sim_p_serious": (0.0, 1.0, 0.05),
    "sim_lam_f": (0.0, 1.0, 0.05),
    "sim_lam_s": (0.0, 1.0, 0.05),
}
SIM_MARKET_STEMS = ["sim_T", "sim_meet", "sim_o_mean", "sim_v_mean", "sim_c_mean",
                    "sim_g_mean", "sim_pi_mean", "sim_exit_h", "sim_drift"]
MARKETS = tuple(R.name for R in L.REGIMES)
Market = Literal[MARKETS]  # type: ignore[valid-type]


def snap(x, spec):
    """Clamp x to [lo, hi] and round it to the slider's step."""
    lo, hi, step = SPEC[spec]
    x = min(max(float(x), lo), hi)
    x = lo + round((x - lo) / step) * step
    x = min(max(x, lo), hi)
    return int(round(x)) if isinstance(step, int) else round(x, 6)


# ---------------------------------------------------------------------------
# Structured output: what Claude returns
# ---------------------------------------------------------------------------
class Partner(BaseModel):
    v: float = Field(description="Value of the relationship now, 0-15")
    c: float = Field(description="Cost of the distance, 0-15")
    o: float = Field(description="Outside option (single life / dating nearby), 0-15")
    g: float = Field(description="Gain from being together after graduation, 0-20")
    pi: float = Field(description="Chance of ending up in the same city, 0-1")


class Core(BaseModel):
    notes: str = Field(description="One or two sentences: why these values for tab 1")
    same_for_both: bool = Field(description="True if the description gives no reason to treat the partners differently")
    A: Partner
    B: Optional[Partner] = Field(description="Partner B's values; null when same_for_both is true")


class PromisePartner(BaseModel):
    v: float = Field(description="Value now, 0-15")
    c: float = Field(description="Distance cost, 0-15")
    o: float = Field(description="Single life, 0-15")
    g: float = Field(description="Gain after graduation, 0-15")


class Promise(BaseModel):
    notes: str = Field(description="One or two sentences: why these values for tab 2, and who plays A (the one who could move)")
    A: PromisePartner
    B: PromisePartner
    r: float = Field(description="A's cost of moving to B's city, 0-15")


class Selves(BaseModel):
    notes: str = Field(description="One or two sentences: why these values for tab 3")
    v: float = Field(description="Value now, 0-15")
    c: float = Field(description="Distance cost, 0-15")
    o: float = Field(description="Outside option, 0-15")
    p: float = Field(description="Future bonus p = pi * g, 0-20")
    share: float = Field(description="Share of o felt by the current self (o1 / o), 0-1")
    lam: float = Field(description="Lambda, weight on the future self, 0-1 (fling ~0.2, serious ~0.8)")


class Sim(BaseModel):
    notes: str = Field(description="One or two sentences: why this market and these values for tab 4")
    market: Market = Field(description="Closest preset market")
    T: int = Field(description="Periods in the dating window, 5-40")
    meet: float = Field(description="Chance of meeting someone per period, 0.05-1")
    o_mean: float = Field(description="Mean outside option, 0-10")
    v_mean: float = Field(description="Mean v, 0-15")
    c_mean: float = Field(description="Mean c, 0-15")
    g_mean: float = Field(description="Mean gain after graduation, 0-20")
    pi_mean: float = Field(description="Mean chance of the same city, 0.05-0.95")
    exit_h: float = Field(description="Chance a partner disappears per period, 0-0.8")
    drift: float = Field(description="How much v changes per period (sd), 0-3")
    p_serious: float = Field(description="Strategy 4: share of serious relationships, 0-1")
    lam_f: float = Field(description="Strategy 4: lambda for a fling, 0-1")
    lam_s: float = Field(description="Strategy 4: lambda for a serious relationship, 0-1")


class Suggestion(BaseModel):
    reasoning: str = Field(description="A short paragraph for the user: how you read their situation and what drives the numbers")
    core: Core
    promise: Promise
    selves: Selves
    sim: Optional[Sim] = Field(description="Null unless the description says something about the wider dating market (school size, how often they meet people, etc.)")


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
def _market_lines():
    out = []
    for R in L.REGIMES:
        pi = R.pi_beta[0] / sum(R.pi_beta)
        out.append(f"- {R.name}: T={R.T}, meet={R.meet_rate}, o_mean={R.o_mean}, v_mean={R.v_mean}, "
                   f"c_mean={R.c_mean}, g_mean={R.g_mean}, pi_mean={pi:.2f}, exit_h={R.exit_hazard}, "
                   f"drift={R.v_drift_sd}")
    return "\n".join(out)


SYSTEM = f"""You set the parameters of a game-theory model of college long-distance relationships \
(a Math 167 project app) from a user's plain-English description of their situation. \
Your output fills the sliders on four tabs; the app then solves the model itself.

The model. Each partner stays if their payoff from staying, Delta = v - c + p - o, is at least 0, where p = pi * g.
- v: value of the relationship now (support, companionship, someone to talk to every night)
- c: cost of the distance (flights, FaceTime instead of dinner, missing campus life)
- o: outside option (being single, or dating someone nearby)
- g: gain from being together after graduation (how much better life together is than single)
- pi: chance of ending up in the same city after graduation (job offers, grad school, career paths)
v, c, o, g are on a 0-15 scale (g up to 20 on tab 1) where about 5 is "moderate", 10 is "large" \
and 15 is "about as big as it gets". The app's default couple is v=6, c=8, o=3, g=9.

Tab 1 (core): one set of values per partner. Partner A is the person writing ("I") and B their partner, \
unless the text makes another reading more natural. Set same_for_both=true (and B=null) only when the text \
gives no reason to treat them differently.

Tab 2 (the promise to move): careers point to different cities; B won't move, A could move to B's city \
after graduation at cost r (career and personal cost of relocating). Here g is 0-15. Pick as A whichever \
partner the text suggests is more likely to move (say who in the notes). If nobody would move, still give \
the values this couple would have if one of them considered it.

Tab 3 (current vs. future self): one person (A from tab 1) split into a current self and a future self. \
Use the same v, c, o as A on tab 1 and p = pi * g from A's tab-1 values (capped at 20). \
share = o1/o, the part of the outside option felt now (single life on campus) versus later (search time lost); \
0.5 if unknown. lam = weight on the future self: about 0.2 for a fling, 0.5 neutral, 0.8 for a serious relationship.

Tab 4 (simulation of a whole dating market): fill sim only if the text says something about the wider market \
(school size, how often they meet people, how long until graduation, how settled careers are); otherwise null. \
Preset markets and their values:
{_market_lines()}
Pick the closest preset, then adjust only what the text speaks to. T counts periods (roughly months) in the \
dating window. Strategy settings default to p_serious=0.5, lam_f=0.2, lam_s=0.8.

Rules: stay inside each range. Where the text says nothing about a value, use the default and say so briefly \
in the notes. Keep notes to one or two plain sentences, and the reasoning to a short paragraph addressed \
to the user (second person). Don't solve the model or predict the outcome; the app does that."""


# ---------------------------------------------------------------------------
# The call
# ---------------------------------------------------------------------------
class LLMError(Exception):
    """A failure with a message fit to show the user."""


def suggest(text: str, api_key: str) -> Suggestion:
    client = anthropic.Anthropic(api_key=api_key, timeout=120.0)
    try:
        resp = client.beta.messages.parse(
            model=MODEL,
            max_tokens=16000,
            output_config={"effort": "medium"},
            # On a refusal, retry on a fallback model inside the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=SYSTEM,
            messages=[{"role": "user", "content": text}],
            output_format=Suggestion,
        )
    except anthropic.AuthenticationError:
        raise LLMError("The Anthropic API key was rejected. Check ANTHROPIC_API_KEY in the app's secrets.")
    except anthropic.RateLimitError:
        raise LLMError("Too many requests right now. Wait a minute and try again.")
    except anthropic.APIStatusError as e:
        raise LLMError(f"The Claude API returned an error ({e.status_code}). Try again in a moment.")
    except anthropic.APIConnectionError:
        raise LLMError("Couldn't reach the Claude API. Check the connection and try again.")
    if resp.stop_reason == "refusal":
        raise LLMError("Claude declined this description. Try rephrasing it.")
    if resp.stop_reason == "max_tokens" or resp.parsed_output is None:
        raise LLMError("Claude's answer was cut off or couldn't be read. Try again, or shorten the description.")
    return resp.parsed_output


# ---------------------------------------------------------------------------
# Suggestion -> widget keys
# ---------------------------------------------------------------------------
CUSTOM_PRESET = "Custom"


def to_session_updates(s: Suggestion) -> dict:
    u = {"core_preset": CUSTOM_PRESET, "core_same": s.core.same_for_both}
    partners = [("A", s.core.A)]
    if not s.core.same_for_both and s.core.B is not None:
        partners.append(("B", s.core.B))
    else:
        u["core_same"] = True
    for w, P in partners:
        for x in "vcog":
            u[f"{x}{w}"] = snap(getattr(P, x), f"{x}{w}")
        u[f"pi{w}{CUSTOM_PRESET}"] = snap(P.pi, f"pi{w}")

    for w, P in (("A", s.promise.A), ("B", s.promise.B)):
        for x in "vcog":
            u[f"s3{x}{w}"] = snap(getattr(P, x), f"s3{x}{w}")
    u["s3r"] = snap(s.promise.r, "s3r")

    for x in ("v", "c", "o", "p", "share", "lam"):
        u[f"ts_{x}"] = snap(getattr(s.selves, x), f"ts_{x}")

    if s.sim is not None:
        m = s.sim.market
        u["sim_market"] = m
        for stem in SIM_MARKET_STEMS:
            u[f"{stem}_{m}"] = snap(getattr(s.sim, stem.removeprefix("sim_")), stem)
        for stem in ("sim_p_serious", "sim_lam_f", "sim_lam_s"):
            u[stem] = snap(getattr(s.sim, stem.removeprefix("sim_")), stem)
    return u
