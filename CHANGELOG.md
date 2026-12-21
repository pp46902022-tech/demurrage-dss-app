# Changelog

## 2.2.0 — 2026-12-21

### Added — tide prediction and its demurrage effect (Jawahar Dweep)
* `src/marine/tide.py`: tide from (1) an uploaded official tide table (hourly or high / low water, cosine
  interpolation), (2) Open-Meteo model sea level converted to Chart Datum with a configured offset, (3) harmonic
  extension (least-squares fit of M2, S2, N2, K2, K1, O1, P1, M4, MS4 with the Rayleigh criterion), (4) synthetic
  demonstration tide; per-replay uncertainty growing with lead time; tidal windows; high / low water.
* Berth scheduler: per vessel and berth, berthing only when tide >= draft + UKC - approach depth; new wait component
  'Awaiting tide' (wait split still adds up exactly). Synthetic history now includes tide delays.
* Contract engine cause AWAITING_TIDE (counts as laytime by default; can be excluded as a charter-party rider).
* Demurrage: tide share of each vessel's demurrage (range, like congestion), included in the overall demurrage;
  counterfactual 'no tidal restriction' cost including knock-on queueing.
* New sub-screen 🌊 Tide & draft; tide alert on the control tower; tide KPI on Demurrage exposure; 'Remove tidal
  restriction' in What-if; tide table upload in Setup. Approach depths and UKC rule in configuration (ASSUMPTIONS).


## 2.1.0 — 2026-12-21

### Added — Jawahar Dweep congestion, berth prediction and demurrage avoidance (first screen)
* `src/marine/`: terminal and berth master (configurable JSON, source and verification status per value), geofencing
  engine (polygon / circle / corridor, GeoJSON, hysteresis, entry / exit / dwell), AIS adapters (AISStream.io,
  MarineTraffic / Kpler, VesselFinder, file upload) with normalisation and stale-data labelling, vessel status
  classifier, vessel-to-berth compatibility (unknown = UNCERTAIN, never assumed), public-document ingestion (CSV,
  Excel, HTML, text PDF incl. the IPA daily vessel-position report), Open-Meteo marine weather adapter with
  operating-limit flags and favourable windows, SQLite store with the 22+1 tables (PostGIS DDL in
  `config/marine/schema_postgis.sql`), append-only forecast log.
* Prediction: service duration and ETA-correction models (benchmark vs ML on a chronological hold-out; ML used only
  if 5% better), berth release as time-to-event (conditioned on time alongside, or on reported discharge progress),
  Monte Carlo discrete-event berth scheduler with compatibility, priority classes, outages, weather closures,
  pilot / tug delay and unannounced arrivals; waiting time split into seven causes that add up exactly.
* Jetty Congestion Index (0–100) per berth and terminal: factor families (no double counting of correlated
  indicators), expert vs data-driven weights chosen on hold-out Brier score, contributions in points, calibration
  table, forecast at 6 / 12 / 24 / 48 / 72 h and 7 days with P10–P90 bands.
* Congestion-attributable demurrage priced by the existing contract engine (attribution range), avoidance options
  tested on common random numbers (arrival window, berth allocation, advance documents, berth release), bunching
  and weather-window detection, what-if scenarios A–E, five-method back-test.
* Synthetic demonstration terminal (labelled; names `SYN-`, MMSI 999…, no IMO numbers; schematic not a chart).
* `tests/test_marine.py`: the 15 acceptance cases of the specification and engine checks.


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
