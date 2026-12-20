# Changelog

## 2.0.0 — 2026-12-20

### Added
* **Executive overview**: historical exposure recomputed through the contract engine, split into avoidable,
  partly avoidable and non-controllable; cause, quarter and month charts; simulated savings waterfall and business
  case (marked hypothetical); live snapshot and alerts for the incoming ship.
* **History & accuracy**: recurring bottlenecks, most expensive calls, comparisons by vessel class, load port and
  purchase basis, pre-computed sensitivity, prediction method, back-test, forecast log, accuracy roadmap.
* Historical resampling (ML-matched) and ML-predicted delay odds as alternatives to fixed assumptions.
* Automatic tank readiness from tank levels, crude plan (PIMS upload) and arrivals; replaces the manual
  "ullage tight" flag and probability (double-counting removed).
* Laytime & bill check: owner's bill and bill date (over-billing and time bar), all contract rules editable
  (reversible laytime, notice period, commencement rule, NOR window, free pratique, half-rate causes, shifting,
  pumping warranty, despatch, time bar), timesheet validation, timeline chart, downloadable statement, table and
  audit record, configurable delay classification.
* Risk: penalty distribution, bad case (90th percentile), per-ship sensitivity, documented delay distributions.
* Recommendation: tank-switching option and combinations, cautious decision rule, error-margin warning,
  90-day optimisation programme (pre-computed).
* Tank plan: Gantt chart, stock chart, solver time, optimiser definition.
* Discharge rate: waiting hours taken from the simulation, operations' shore figure as a link, editable hidden
  assumptions, ±4 h range, bottleneck chart.
* Performance monitor; fast / standard / detailed simulation depth; result cache.
* New design system (`app/ui.py`), theme (`.streamlit/config.toml`), data-status labels on every screen.
* Tests: `test_v2_calculations.py`, `test_app_screens.py`; `tools/benchmark.py`; docs in `docs/`.

### Changed
* Navigation: screen selector instead of tabs (only the open screen is computed).
* What-if: berth coordination now carries its per-ship cost (₹1.2 lakh = ₹60 lakh/yr ÷ 50 ships).
* Recommendation uses the sidebar's tank-readiness and shore values (previously defaults).

### Fixed
* Port-congestion driver had no effect in ML mode.
* Discharge-rate wait input failed when the simulated wait exceeded 96 h.
