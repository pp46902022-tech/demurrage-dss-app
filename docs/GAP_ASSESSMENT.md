# Gap assessment — Crude Demurrage DSS (before v2.0.0)

Reviewed: `app/streamlit_app.py`, `app/app_core.py`, every module in `src/`, the bundled synthetic
datasets in `data/`, precomputed outputs in `outputs/`, tests, `requirements.txt`, the
"Demurrage DSS App Explained: Tab-by-Tab Guide" and the improvements agreed in later discussion.

## Existing functionality (kept)

| Area | Module | Status |
|---|---|---|
| Contract (laytime) engine: NOR validity, commencement, interval clipping, overlap precedence, full / half / excluded time, once-on-demurrage, pumping warranty, time bar, ambiguity flags | `src/laytime_engine.py` | Working, hand-verified tests |
| Stochastic ship-visit simulator | `src/voyage_model.py` | Working |
| Monte Carlo risk, per-voyage decision rule, 90-day MILP programme | `src/prescriptive.py` | Working (MILP not exposed in UI) |
| Diagnostics: KPIs, attribution (proportional + chronological), controllability | `src/diagnostics.py` | Working, not exposed in UI |
| Business case, tornado sensitivity | `src/financial.py` | Precomputed only |
| Tank ullage MILP + greedy baseline | `src/ullage_optimizer.py` | Working |
| Discharge rate (Darcy–Weisbach) | `src/discharge_rate.py` | Working |
| Demurrage avoidance levers | `src/avoidance.py` | Working |
| ML delay odds, historical resampling, automatic tank readiness (updates v1–v3) | `src/ml_inputs.py`, `src/history_resampling.py`, `src/tank_readiness.py` | Working |

## Improvements already implemented (updates v1–v3)

ML-predicted delay odds; historical resampling with ML matching; back-test and forecast log;
accuracy roadmap points 1–6 in the app; automatic tank readiness (removes double-counting);
Recommended strategy now uses sidebar values; congestion driver test fixed in ML mode.

## Bugs and inconsistencies found

1. Every tab is computed on every input change (Streamlit tabs run in full) → 18.9 s per change.
2. Contract engine builds a pandas table on every Monte Carlo replay although only totals are used (≈75% of run time).
3. Laytime calculator: no fields for billed amount or bill date (claim comparison and time-bar check exist in the engine but are unreachable); its 48,000 USD/day default differs from the sidebar's 45,000.
4. Discharge rate check: shore capacity 4,000 t/h (sidebar) vs 4,552 t/h (pipeline physics) shown without reconciliation; expected wait typed by hand instead of taken from the simulation; prep / hoses-off / slow-fill assumptions hidden.
5. What-if: berth coordination priced at zero although the business case carries ₹60 lakh a year.
6. Recommended strategy: only two levers; no indication when options are within simulation error; no bad-case view.
7. Engine options (notice period, commencement rule, half-rate causes, free-pratique rule, despatch, time bar, reversible laytime) exist but cannot be set from the screen.
8. Historical attribution, trends and claim validation are computed offline only.

## Missing functionality (from the guide and later discussion)

Executive overview of historical exposure; controllable vs non-controllable split; recurring
bottlenecks; spread (bad case) of the forecast; per-ship sensitivity; tank-plan timeline (Gantt);
auditable export of the laytime statement; configurable delay classification; downloadable reports;
performance monitoring; consistent, management-grade visual design.

## Performance bottlenecks

| Bottleneck | Fix in v2.0.0 |
|---|---|
| All tabs computed every rerun | Section navigation: only the open screen is computed |
| Segment table built in each replay | `calculate(..., want_segments=False)` in Monte Carlo |
| Same simulation repeated across tabs (baseline run 4×) | Result cache keyed on every input |
| History, ML models, tank planner re-run | `st.cache_data` / `st.cache_resource` keyed on file contents |

## Data gaps

No actual refinery data is integrated. All history is synthetic and labelled so. Live AIS, tank
gauging and PIMS feeds are represented by CSV uploads. Intervention costs, delay odds and FX are
assumptions (`src/assumptions.py`).

## UI/UX shortcomings

Default Streamlit look; raw tables without interpretation; inconsistent units (USD vs ₹);
no guidance per tab; long sidebar without grouping; no colour meaning; no KPI cards.
