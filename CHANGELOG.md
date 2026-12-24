# Changelog

## 2.5.1 — 2026-12-24
* Example tank IDs renamed T1–T8 → Tk110, Tk111, Tk112, Tk113, Tk115, Tk117, Tk118, Tk119 (Tk114 and Tk116 not used).

## 2.5.0 — 2026-12-24

### Changed (on request)
* **Sidebar:** "Ship name" is now the first field under Vessel and cargo, and shows in the ship summary on every screen.
* **Tank plan:**
  * Maintenance: `maint_from` / `maint_to` replaced by **under_maint (Yes / No)**. Yes = out of service for the
    whole planning horizon. Older tables with day numbers are still read.
  * The **tank gauging snapshot upload is removed**. Live gauging still comes from the plant feed
    (`PLANT_GAUGING_SOURCE`) when configured.
  * Expected arrivals:
    * **arrival_date** replaces arrival_day, plus **vessel (ship name)** and **mmsi_imo** columns.
    * Arrival dates follow the ship's AIS ETA when an MMSI / IMO is given and its position is fresh, with an
      `eta_source` column. Typed dates are kept otherwise.
    * New button to fetch the listed ships from AISStream.
  * "Plant draw rate" by crude family is replaced by a single **plant throughput (t/day)**, read automatically from
    the uploaded / connected **PIMS crude plan** (`throughput_tpd`, optionally per family).
    * When only a total is given, it is split by crude family in proportion to the crude of each family available
      (needed to keep incompatible crudes apart).
    * The typed throughput is used only until a plan is uploaded.
  * Removed: "Penalty value of the plan", the "cannot receive within the planning horizon" note, and the "Tank
    readiness for the incoming ship" section (moved).
* **🎯 Voyage readiness:**
  * Now holds "Which listed arrival is the incoming ship?".
  * Shows **Tank readiness for the incoming ship**: expected wait and wait by throughput case.
* **🧾 Laytime & bill check:** "Contract terms from" offers three sources:
  * **Enter manually**.
  * **Auto-fetch from a contract document**: upload a PDF / text charter party or recap. Its clauses are read
    inside the app and filled into the editable fields, with the clause text, page and confidence shown and an
    "unverified" warning. The document can be sent to Contract intelligence for formal approval.
  * **Use an approved contract**: fields locked to the approved terms.
  * New fields: excepted days (SHEX) and weather working days.

## 2.4.0 — 2026-12-23

### Added — operational decision support (see docs/OPERATIONS_v2.4.md)
* **🎯 Voyage readiness & tank allocation** (`src/readiness.py`):
  * The tank MILP is run with the incoming ship. Results: tonnes per tank, minimum evacuation before arrival,
    readiness time, alternatives, discharge sequence and switches, feasibility, bottlenecks and competing arrivals.
  * Readiness score 0–100 from five factors.
  * Recommendations with reason, deadline, waiting and demurrage avoided, and priority.
  * Missing-inputs register.
  * Eleven standard what-if scenarios plus a custom scenario builder.
* **🔔 Alerts & notifications** (`src/alerts.py`, `tools/run_alerts.py`):
  * 72 / 48 / 24 h stage alerts.
  * Immediate HIGH / CRITICAL alerts on triggers (ETA slip, congestion, tank readiness, discharge rate, NOR
    window, demurrage threshold).
  * Recipients and routing by role.
  * Delivery by SMTP from secrets, or test mode to an `.eml` outbox.
  * Acknowledgement codes and escalation of unacknowledged CRITICAL alerts.
  * Scheduled runner.
* **⏱️ Live demurrage clock** (`src/demurrage_clock.py`):
  * Contract position now and projected final position: laytime used and left, expiry time, progress, measured
    rate, completion, current and projected demurrage, cost per extra hour, bottleneck indicator.
  * Seven projection scenarios.
  * MEASURED / MANUAL / FORECAST labels; optional terminal feed; 60 s live refresh.
* **📄 Contract intelligence** (`src/cp_extract.py`, `src/contract_store.py`):
  * PDF / text upload.
  * Local clause extractor; pluggable HPCL-hosted model (OpenAI-compatible); external API only with recorded
    authorisation.
  * Review & approval of every clause (value, original sentence, page, confidence).
  * Versions and audit trail; Fernet encryption or no storage; retention purge; role-based approval with sign-in.
  * Activated terms feed the sidebar, risk, clock, readiness, alerts and bill check.
* **🎚️ Calibration & prediction ranges** (`src/calibration.py`):
  * Isotonic and Platt calibration chosen on held-out folds and used only if better than the raw model.
  * Brier score, ECE, reliability diagram, per-class calibrators.
  * P10 / P50 / P90 for demurrage, waiting, berthing delay, discharge duration and total delay.
  * Split-conformal band adjustment; quantile-regression cross-check.
* **SAP readiness** (`src/sap_export.py`, `docs/SAP_INTEGRATION.md`):
  * Provision, liability and claim-variance records in a fixed layout.
  * No live SAP connection.

### Changed
* **Contract engine:**
  * SHEX / excepted days as a calendar overlay, so the underlying activity still counts for the pumping
    warranty.
  * Excluded causes (weather working days).
  * `exceptions_apply_on_demurrage`.
  * Defaults reproduce earlier results.
* **Monte Carlo:** each replay also returns waiting, berthing delay vs ETA, discharge duration and total delay.
  P10 and the ranges are added to results.
* **Forecast log:** stores P10, the ranges, the calibrated chance and actual waiting / discharge / delay. Older
  logs are migrated in place.
* **Sidebar:**
  * "Contract terms from" an approved contract (locked values shown).
  * Vessel name field.
* **Next-ship risk:** ranges and a calibration note.
* **Bill check:**
  * Can verify against an approved contract.
  * SAP-ready export.
  * Fixed an error when no demurrage is due.
* **Updates on Streamlit Cloud:** stale calculation modules are reloaded automatically after an update.
* **Dependencies:** `cryptography` added (document encryption).

## 2.3.0 — 2026-12-22

### Added — live voyage inputs and proof of accuracy
* **Congestion index from the Jawahar Dweep forecast.** Sidebar "Congestion index from: Jawahar Dweep forecast
  (auto)" (default) replaces the hand-set slider. The sidebar ship's expected berth-availability wait in the
  Jawahar Dweep queue simulation (berth occupied + no compatible berth + outage + hold) is converted into the
  next-ship index so both screens expect the same berth wait (`src/live_feeds.py`). Weather, tide, pilot and
  document waits are left out to avoid double counting. Uses the settings last used on the Jawahar Dweep screen and
  shares its caches. Manual remains available.
* **Live AIS position and ETA of the incoming ship.** Sidebar "MMSI / IMO for live tracking": looked up in the AIS
  positions loaded on Jawahar Dweep > Data sources, or fetched for that MMSI alone from AISStream
  (`AISStreamAdapter.fetch_vessel`, needs `AISSTREAM_API_KEY`). Shows position, age and FRESH / STALE. ETA from
  distance to a VERIFIED anchorage geofence at the reported speed, otherwise the ETA reported in the AIS message;
  converted from UTC to port time. Only a FRESH position can drive the ETA automatically.
* **Tank levels and crude plan from plant systems.** `PLANT_GAUGING_SOURCE` and `PIMS_PLAN_SOURCE` (URL or file path,
  CSV or JSON, optional `PLANT_API_TOKEN`) feed the tank planner behind Auto tank readiness, refreshed every 15
  minutes, with a STALE flag (`PLANT_STALE_AFTER_MIN`). Not configured = nothing is read or claimed.
* **📒 Forecast log screen.** Save forecasts (stage, inputs, chance, expected, P50, P90) from Next-ship risk or the log
  screen; enter validated actuals; accuracy by month of arrival: Brier score vs a naive rule without look-ahead,
  skill, rupee error, P90 coverage and a risk-band calibration table. SQLite (`FORECAST_LOG_PATH`), CSV
  download / import, optional labelled SYNTHETIC demo rows from the back-test.

### Removed / renamed (on request)
* Sidebar: the rule-of-thumb option under Tank readiness.
* Next-ship risk: "Bad case (1 in 10 worse)" and "Counted while waiting" cards, "Spread of the penalty" chart.
  "Penalty removed if each cause is fixed alone" renamed "Individual contribution to penalty".
* Tank plan: rule-of-thumb wait card and comparison, "Used in simulations" card, "Results by draw-rate case",
  "Whole programme: rule of thumb vs optimiser" (replaced by the optimiser plan summary), rule-of-thumb
  allocation table, tank crude families list, the How-to expander and the SYNTHETIC EXAMPLE label (the banner still
  marks bundled synthetic data).
* Discharge rate: "Other assumptions" expander (values kept at their defaults: 3 h hose connection, 2 h to hoses off,
  0.5 h slow fill per tank at 30% speed).
* History & accuracy: forecast-log tab moved to the new Forecast log screen.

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
