# Crude Demurrage Decision Support System — v2.0.0 (release 2026-12-20)

## Quick start

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py          # opens http://localhost:8501
```

Deploy on Streamlit Community Cloud: push this folder to GitHub, then create an app with main file
`app/streamlit_app.py`. `.streamlit/config.toml` carries the theme. Python 3.10+.

Screens: Jawahar Dweep congestion · Overview · Next-ship risk · What-if · Fix values · Recommendation · Tank plan ·
Discharge rate · Laytime & bill check · History & accuracy · Forecast log · Voyage readiness · Alerts · Demurrage clock ·
Contract intelligence · Calibration. Deep link to a screen with
`?section=jd|overview|risk|whatif|avoid|recommend|tanks|rate|laytime|history|log|ready|alerts|clock|contract|calib`.

v2.4.0 operational modules: see `docs/OPERATIONS_v2.4.md` and `docs/SAP_INTEGRATION.md`. Scheduled alerts:
`python tools/run_alerts.py` (cron / Task Scheduler).

v2.3.0 live inputs (all optional, configured in Streamlit secrets - see `.streamlit/secrets.toml.example`):
the congestion index comes from the Jawahar Dweep forecast; the incoming ship's ETA can follow its live AIS
position (MMSI in the sidebar); tank levels and the crude plan can come from plant feeds
(`PLANT_GAUGING_SOURCE`, `PIMS_PLAN_SOURCE`); forecasts and actual outcomes are kept in the Forecast log
(`FORECAST_LOG_PATH`), which scores accuracy month by month.

Documentation: `docs/GAP_ASSESSMENT.md`, `docs/PERFORMANCE.md`, `CHANGELOG.md`, and the separate Word user guide
and PowerPoint delivered with this release.

Tests: `python tests/test_v2_calculations.py` and `python tests/test_app_screens.py` (plus the earlier tests below).
Benchmark: `python tools/benchmark.py`.

---

# Demurrage Prevention Decision-Support Framework — Code Package

**IIM Mumbai capstone · From Demurrage Accounting to Demurrage Prevention**

> ⚠️ **All data in this package is SYNTHETIC and illustrative. It is not HPCL or any refinery's data.**
> The framework, engine and prototype are real and are designed so that actual SOFs, contracts and claims can be loaded in their place (see *Plugging in real data*).

## Structure

| Path | What it does |
|---|---|
| `src/assumptions.py` | **Assumptions register** — every parameter, with its basis. Replace these values with fitted values from real data |
| `src/laytime_engine.py` | Two-layer laytime & demurrage engine (charter party for FOB; purchase contract for CFR), interval algebra, ambiguity flags |
| `src/worked_examples.py` | Worked examples A (normal), B (congestion), C (ullage + interruptions + exceptions) |
| `src/voyage_model.py` | Stochastic jetty-discharge model (SOF timeline generator) |
| `src/dataset.py` | Builds the 150-voyage labelled synthetic dataset |
| `src/diagnostics.py` | KPIs, cause / controllability attribution (proportional and chronological), statistical tests |
| `src/predictive.py` | Stage A / Stage B models with chronological validation and leakage control |
| `src/prescriptive.py` | Monte Carlo scenarios S1–S5, per-voyage decision rule, MILP (SciPy/HiGHS) |
| `src/financial.py` | Two savings streams, three cases, ROI / payback / NPV, tornado sensitivity |
| `src/ullage_optimizer.py` | **Tank ullage optimisation engine**: multi-period MILP for parcel → tank allocation and CDU draw-down (inventory, capacity, heel, segregation, diet plan, settling, cleaning); greedy FIFO baseline |
| `src/discharge_rate.py` | **Optimal discharge rate calculator**: required = cargo ÷ available time vs vessel pumps, Darcy–Weisbach pipeline capacity, tank fill limits; pre-arrival screen |
| `src/avoidance.py` | **Demurrage avoidance simulator**: ullage +h, shore +t/h, berth window, pre-arrival tank switching; per voyage, fleet, marginal-value curves |
| `src/ml_inputs.py` | **ML delay-odds models**: one small model per delay (berth busy, berth wait, tank space short, tank wait, weather, shore speed), chronological hold-out, used only if it beats its baseline; predictions replace the fixed odds fed to Monte Carlo. Contract rules and the decision rule stay rule-based |
| `src/history_resampling.py` | **Historical resampling, ML-matched (recommended design)**: each Monte Carlo replay is built from real past delays; waiting delays come as one package from a similar past visit, at-berth stoppages are mixed across similar visits; similarity by weighted nearest neighbours (never fewer than ~30 effective visits, recent years weigh more); back-test against fixed assumptions and a naive baseline |
| `src/tank_readiness.py` | **Automatic tank readiness**: replaces the manual readiness slider and 'ullage tight' flag; runs the tank planner (optimiser plan and rule of thumb) in the background on tank levels (gauging snapshot), the crude plan by day (PIMS / CDU schedule) and expected arrivals, on three draw-rate cases; the sidebar ship's wait for tank space feeds Monte Carlo |
| `src/history_analytics.py` | **Historical analytics (v2)**: re-runs every past voyage through the contract engine, attributes demurrage to causes, avoidable / partly avoidable / non-controllable split, trends, comparisons |
| `src/marine/` | **Jawahar Dweep module (first screen)** — see `docs/JAWAHAR_DWEEP.md`: config, geo, ais, tracking, compat, ingest, weather, db, models, queue_sim, engine, jci, demurrage, recommend, backtest, synthetic |
| `app/marine_page.py` | Jawahar Dweep screen: control tower, tracking, jetty-wise, forecast, waiting time, berth release, demurrage exposure, avoidance actions, what-if, model & data quality, data sources & setup |
| `config/marine/` | Terminal / berth master (`jawahar_dweep.json`), data-source registry, PostGIS schema |
| `app/ui.py`, `app/perf.py` | Design system (colours, KPI cards, charts) and performance monitor |
| `run_enhancements.py` | Reproduces the enhancement tables and charts (~1 minute) |
| `app/streamlit_app.py` | 4-module decision-support prototype + avoidance simulator, ullage optimiser, discharge rate check, SOF laytime calculator |
| `app/app_core.py` | Prototype logic (testable without Streamlit) |
| `tests/test_engine.py` | Hand-verified engine tests |
| `run_all.py` | Reproduces every table and chart (~3 minutes) |
| `build_excel.py` | Builds the data template and formula-driven financial model |

## Run

```bash
pip install pandas numpy scipy scikit-learn matplotlib openpyxl streamlit
python3 tests/test_engine.py          # engine checks
python3 tests/test_enhancements.py    # ullage MILP constraints, rate formula, neutral levers
python3 tests/test_ml_inputs.py       # ML delay-odds models: baseline gate, hand-off to the simulator
python3 tests/test_history_resampling.py  # resampling: pool size, levers, removed delays stay removed
python3 tests/test_tank_readiness.py  # automatic tank readiness: planners, simulator hand-off, levers
python3 run_all.py                    # data, analytics, charts -> outputs/
python3 run_enhancements.py           # ullage optimiser, rate calculator, avoidance simulator
python3 build_excel.py                # Excel deliverables
streamlit run app/streamlit_app.py    # prototype
```

PuLP is not required: the MILP uses `scipy.optimize.milp` (HiGHS). The same formulation can be ported to PuLP or OR-Tools line by line.

## Plugging in real data

1. Collect data with `outputs/Data_Architecture_and_Collection_Template.xlsx` (Voyage_Template, SOF_Intervals, Contract_Config).
2. Map each executed CP / GT&C to a `ContractTerms` configuration and have chartering or legal sign it off.
3. Run the engine on each voyage and reconcile against **settled** claims. Target: ≥ 90% of voyages within ±2% or USD 1,000. Investigate every variance and every ambiguity flag.
4. Fit `OpsParams` distributions from the coded SOF intervals: waiting-time distributions by month, P(ullage short), shore rate, and changeover counts.
5. Re-run `run_all.py`. Compare ML against the baselines. Keep ML only if it beats them on a chronological hold-out.
6. Replace the cost assumptions with figures from operations and finance. Re-run the business case.
