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
| `app.py` | Streamlit app: core model (Scenarios 1–2), Scenario 3, current vs. future self, simulation |
| `solutions.py` | Closed-form solutions used by the app |
| `ldr_sim.py` | Simulation: 4 strategies × 4 dating markets (`python3 ldr_sim.py` → `results.csv`) |
| `extras.py` | Extra analysis: share of serious relationships (`p_serious_sweep.csv`) |
| `check_sim.py` | Checks against the paper's worked examples and tables (`python3 check_sim.py`) |

Parameter values in the simulation are placeholders until finalized.
