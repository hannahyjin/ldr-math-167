# Long-distance relationships: a game-theory explorer

Math 167 final project. An interactive Streamlit app plus the simulation behind it.

## Run the app

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## "Describe your situation" (optional)

The box above the tabs sends a plain-English description to Claude (Opus 5.5), which picks values for every
tab's sliders and explains them. The app still does all the math. To turn it on, add your key:

- Locally: create `.streamlit/secrets.toml` with `ANTHROPIC_API_KEY = "sk-ant-..."` (it's git-ignored), or export `ANTHROPIC_API_KEY`.
- Streamlit Cloud: App settings → Secrets → `ANTHROPIC_API_KEY = "sk-ant-..."`.

Without a key the box is disabled and the rest of the app works as before. Each visitor gets 10 descriptions
per session, and repeated descriptions are cached.

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit app: core model (Scenarios 1–2), Scenario 3, current vs. future self, simulation |
| `solutions.py` | Closed-form solutions used by the app |
| `ldr_sim.py` | Simulation: 4 strategies × 4 dating markets (`python3 ldr_sim.py` → `results.csv`) |
| `llm_setup.py` | "Describe your situation": the Claude call, its output schema, and the slider ranges |
| `extras.py` | Extra analysis: share of serious relationships (`p_serious_sweep.csv`) |
| `check_sim.py` | Checks against the paper's worked examples and tables (`python3 check_sim.py`) |

Parameter values in the simulation are placeholders until finalized.
