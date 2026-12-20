# Performance report — Crude Demurrage DSS v2.0.0

## Benchmarking method

* Tool: `tools/benchmark.py` (Streamlit AppTest: runs the same script as the server, without a browser).
* Machine: 2-CPU cloud workspace, Python 3.13, Streamlit 1.68.
* Workload: the bundled synthetic history (150 voyages, 1,089 delay events) and the default incoming ship.
* For each screen: open it, then change the congestion index to a new value (forcing fresh simulations, cold cache)
  and time the full refresh. Repeated in Standard (600 replays) and Detailed (2,000 replays) mode, and in the slowest
  delay mode (historical resampling) at Detailed depth.

## Before and after

| Measure | v1 (original app) | v2.0.0 Standard | v2.0.0 Detailed |
|---|---|---|---|
| First load | 23.6 s | 5.0 s | — |
| Any input change | **18.9 s** (all tabs recomputed) | **0.1 – 1.1 s** | **0.1 – 3.3 s** |
| Slowest screen after an input change | 18.9 s | 1.05 s (Next-ship risk) | 3.31 s (Recommendation) |
| History-based delays, Detailed depth (slowest case) | not available | — | 3.6 – 5.5 s |

Per-screen time after an input change, v2.0.0:

| Screen | Standard (s) | Detailed (s) |
|---|---|---|
| Overview | 0.39 | 1.41 |
| Next-ship risk | 1.05 | 2.02 |
| What-if | 0.56 | 0.92 |
| Fix values | 0.95 | 2.36 |
| Recommendation | 0.91 | 3.31 |
| Tank plan | 0.12 | 0.13 |
| Discharge rate | 0.24 | 0.72 |
| Laytime & bill check | 0.14 | 0.15 |
| History & accuracy | 0.37 | 1.04 |

The automated screen test (`tests/test_app_screens.py`) runs every screen in all 9 combinations of delay source and
tank readiness (81 refreshes); slowest 1.9 s on the development machine, 1.2 s in a fresh environment.

## Improvements made

1. **Only the open screen is computed.** v1 used Streamlit tabs, which execute every tab on every change. v2 uses a
   screen selector, so a change recomputes one screen.
2. **Faster contract engine inside the simulation.** Monte Carlo needs only totals; `calculate(..., want_segments=False)`
   skips building the hour-by-hour table (75% of run time). Identical results (tested on 50 voyages).
3. **Result cache for simulations.** `mc_risk` results are cached by every input that affects them (voyage, contract,
   all parameters, tank-plan and history fingerprints, replays, seed). The baseline run shared by Risk, What-if,
   Fix values and Recommendation is computed once. A changed input always produces a new key, so cached results
   cannot go stale (`tests/test_v2_calculations.py::test_cache_is_never_stale`).
4. **Cached data and solvers.** History files, the 150-voyage engine re-check, ML models and the tank planner (MILP)
   are cached by file contents and inputs (`st.cache_data` / `st.cache_resource`).
5. **Array access in history replays.** Replacing per-replay pandas cell reads with NumPy arrays cut the slowest
   history-mode refresh from 8.5 s to 5.5 s.
6. **Fast preview and detailed modes.** Sidebar → Analysis settings → Simulation depth: Fast preview (300), Standard
   (600, default), Detailed (2,000; the label warns it is slower).
7. **Performance monitor.** The sidebar shows the last refresh time and its split: inputs, simulation & contract
   engine, optimisation solver, charts & tables, and how many simulations were reused from the cache.

## Accuracy is not traded for speed

Caching reuses exact results; the engine fast path returns the same numbers; replay counts are unchanged unless the
user chooses Fast preview, whose error margin is shown on the Risk screen.

## Remaining bottlenecks

* **Back-test** (History & accuracy): about a minute; it re-forecasts 50 voyages × 3 methods. It runs only on request
  (button) and is cached afterwards.
* **History-based delays at Detailed depth**: 3.6–5.5 s per change; within target, but the slowest normal path.
* **Tank planner (MILP)**: about 1 s per solve at the demo size (8 tanks, 4–5 ships, 21 days); grows with tanks ×
  days × ships. SciPy's HiGHS interface does not support warm starts; results are cached until inputs change.
* Streamlit Community Cloud machines may be slower than the benchmark machine.
