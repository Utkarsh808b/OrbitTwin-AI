# OrbitTwin AI — Satellite Mission Digital Twin Prototype

A software-only, physics-informed digital twin prototype for a hypothetical 12 kg Earth-observation CubeSat (`OT-1`) in Low Earth Orbit (LEO). Built for college hackathon demonstration with **no hardware, sensors, or paid APIs required**.

## Features (Levels 1 → 3)

### Level 1 — Basic Digital Twin
- **Interactive 3D Orbit & 2D World Map Ground Track** with shaded Earth sphere, sunlight vs. eclipse arcs, live timeline scrubber, visibility footprint circle, antimeridian-safe tracks, and active ground-station markers.
- **Subsystem Telemetry Simulator**: bounded battery energy balance, solar generation (zero in eclipse), electrical load, lumped first-order thermal response, ground-station visibility (`CONTACT` / `NO CONTACT` / `BLACKOUT`), and **store-and-forward onboard data buffer**.
- **7 Repeatable What-If Fault Scenarios** with Normal-mission baseline overlay, severity multiplier, and custom fault-window override.
- **Live Validation Checklist** (all Build Guide §8 checks) and **CSV + JSON Mission Report Export**.

### Level 2 — AI-Integrated Digital Twin
- **Hybrid Anomaly Detection**: Isolation Forest on digital-twin residuals (`actual − normal baseline`) paired with a `3.5σ` single-channel guard (plus selectable early-window unsupervised IForest), channel `σ` attribution, measured TP/FP/Precision/Recall, and prioritized advisory operator cards.
- **AI Forward Forecasting & Failure Risk** (`ai/forecasting.py`): offline scikit-learn `Ridge` regression on lag/slope/eclipse features forecasting `2–12 h` ahead with measured holdout `MAE` / `RMSE`, time-to-threshold breach detection (`12 Wh`, `55 °C`, `90%` buffer), heuristic mission risk index, and a data-grounded offline **AI Mission Briefing**.

### Level 3 — Research-Oriented Digital Twin
- **Compound Multi-Subsystem Fault Analysis** (`ai/research_lab.py`): stack multiple simultaneous faults (`Battery + Thermal + Blackout + Solar + Payload`), inspect the cross-subsystem **Pearson correlation heatmap**, propagation impact table, and hybrid anomaly flags.
- **Uncertainty-Aware Monte Carlo Ensembles**: fast vectorized 30–150 run ensemble perturbing solar efficiency, electrical load, thermal cooling, and sensor noise — displaying **P10 / P50 / P90 prediction bands** and empirical safety-limit breach probabilities.
- **Automated AI What-If Mitigation Optimizer**: searches **60 feasible mitigation policies** (load shedding, thermal-safe throttle, onboard data compression, backup ground-station passes) balancing safety margins against payload uptime, plotting **Before vs. Optimized** trajectories.

## Quick Start

### Windows PowerShell
```powershell
cd "D:\Vishwa hackatthon\OrbitTwin_AI"
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
If PowerShell blocks script activation, run directly via:
```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Open the local URL printed in the terminal (normally `http://localhost:8501`).

## Run Automated Tests
```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Project Structure
- `app.py` — Streamlit mission-control dashboard and Plotly visualizations
- `.streamlit/config.toml` — Dark aerospace theme configuration
- `simulation/orbit.py` — Circular Keplerian orbit, ground track, and spherical ground-station visibility
- `simulation/subsystems.py` — Power, thermal, communication link, and store-and-forward data buffer models
- `simulation/validation.py` — Live physics/schema validation checks and contact pass schedule generator
- `events/event_simulator.py` — Controlled, repeatable fault injection with ground-truth labels
- `ai/anomaly_detection.py` — Isolation Forest scoring, `3.5σ` channel guard, attribution, measured evaluation, and advisory actions
- `ai/forecasting.py` — Level 2 Ridge forward forecasting, holdout backtest, time-to-threshold risk, and offline AI briefing
- `ai/research_lab.py` — Level 3 compound faults, cross-subsystem correlations, Monte Carlo uncertainty bands, and mitigation optimizer
- `tests/test_simulation.py` — Unit tests covering Levels 1, 2, and 3
- `tests/test_ui.py` — Automated Streamlit `AppTest` UI & edge-case suite

## Recommended Hackathon Demo Script (2–3 min)
1. **Normal mission**: Show 3D orbit + ground track scrubber, Keplerian orbital period (~94.5 min at 500 km), eclipse cycling, and contact passes.
2. **Communication blackout**: Show the red blackout arc, rising store-and-forward data buffer, and rapid downlink recovery after contact resumes.
3. **Battery degradation** & **Thermal anomaly**: Point out Normal baseline overlays, delta KPIs, anomaly score curve crossing the threshold, root-channel z-score explanation, and advisory operator cards.
4. **Validation & Export**: Open the last tab to prove all live §8 validation checks pass, then download CSV / JSON mission report.

## Model Boundaries & Responsible AI
- Two-body circular orbit (no J2 perturbation, atmospheric drag, attitude dynamics, or SGP4/TLE propagation).
- Eclipse uses a simplified orbital-phase threshold rather than full Sun–Earth–spacecraft shadow geometry.
- Lumped thermal model, link-strength curve, and onboard buffer rates are illustrative prototype assumptions.
- Isolation Forest is unsupervised and flags unusual patterns relative to an early reference window; false positives can occur during valid regime transitions. Operator suggestions are advisory heuristics, **not** autonomous spacecraft commands.
