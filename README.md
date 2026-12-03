# Long-distance relationships: a game-theory explorer

Math 167 final project. An interactive Streamlit app plus the simulation behind it.

## Run the app

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit app: core model (Scenarios 1–2), Scenario 3, two selves, secretary problem, simulation |
| `solutions.py` | Closed-form solutions used by the app |
| `ldr_sim.py` | Simulation: 5 strategies × 4 dating markets (`python3 ldr_sim.py` → `results.csv`) |
| `extras.py` | Extra analyses: secretary cutoff sweep, rejection-adjusted variant, serious-share sweep |
| `check_sim.py` | Checks against every worked example in the project docs (`python3 check_sim.py`) |

Parameter values in the simulation are placeholders until finalized.
