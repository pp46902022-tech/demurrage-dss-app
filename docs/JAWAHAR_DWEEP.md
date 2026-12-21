# Jawahar Dweep — congestion prediction, berth scheduling and demurrage avoidance (v2.2.0)

First screen of the Crude Demurrage DSS. It answers, for an HPCL vessel heading for Jawahar Dweep: **most likely
waiting time, which berth, probability of delay, demurrage due to congestion, and what can be done now.**

## 1. Architecture and data-source assessment

```
 AIS providers ─┐   Port documents ─┐   Weather ─┐   Terminal state / history (upload) ─┐
 (adapters)     │   (ingestion)     │  (Open-Meteo)│                                     │
                ▼                   ▼             ▼                                     ▼
          normalise + freshness ─► geofence + status classifier ─► terminal state ─► compatibility
                                                                                        │
     service / ETA / release models (benchmark vs ML, chronological hold-out) ──────────┤
                                                                                        ▼
                         Monte Carlo berth scheduler (common random numbers, 7-way wait split)
                              │                 │                    │                  │
                     congestion index    waiting-time table   contract engine     avoidance options /
                     + forecast bands    + explanations       (demurrage share)   what-if / back-test
                                                │
                                     SQLite log (PostGIS schema for production)
```

| Source | Stage | Status in this release | Access requirement |
|---|---|---|---|
| AISStream.io (WebSocket) | A | Adapter implemented; needs `AISSTREAM_API_KEY` and a verified bounding box | Free key, beta service, no SLA |
| MarineTraffic / Kpler | B | Adapter implemented (area positions, v8 jsono; endpoint configurable) | Paid subscription |
| VesselFinder LiveData | B | Adapter implemented | Paid (area subscription or credits) |
| AIS export file | A | Implemented (CSV / Excel, column names recognised) | — |
| Mumbai Port Authority "Today at Port" / vessel position | A | Document ingestion by URL or upload; tables extracted where present | Public website |
| IPA daily vessels position (PDF) | A | Mumbai row (at berth / at anchorage) extracted from text PDFs | Public |
| INCOIS ocean state, IMD warnings | A | **Not integrated** — no documented machine API identified; bulletins can be uploaded | Request data access |
| Open-Meteo marine + wind | A | Implemented, keyless; ~25 km grid — check relevance for jetties / SPM | Free non-commercial; commercial plan otherwise |
| PCS 1x | C | **Not connected** — table design prepared; no public API assumed, no authentication bypassed | Authorised access agreement |
| HPCL schedules, berth allocation, discharge progress | C | CSV upload (terminal state, progress entry) | Internal |
| Tank / pipeline availability | D | Already in the DSS Tank plan screen | Internal |

**Berth master.** JD1–JD4 limits come from a secondary source (ShipNext port page): LOA 225.55 / 225.55 / 225.55 /
290 m, beam 39.62 m, draft 11.2 m, DWT 70k / 48k / 70k / 125k. JD5: 17 m design draft and 150,000 t cargo (academic
source); LOA, beam and DWT **not found** and left blank, so vessels show as UNCERTAIN there. Every value is marked
UNVERIFIED and editable in *Data sources & setup → Berth master*. Confirm with MbPA before any scheduling use.

**Geofences.** No coordinates are shipped. Upload verified GeoJSON. The demonstration uses a schematic plane (km)
that is labelled as not a chart. The weather point default is the Mumbai Port reference coordinate (not the jetty).

## 1b. Tide
Sources in order of preference: uploaded official tide table (Survey of India / MbPA / INCOIS predictions, m above
Chart Datum) → Open-Meteo `sea_level_height_msl` (model including tides and surge, referenced to global mean sea level,
limited coastal accuracy, not for navigation) converted to CD with a configured offset → harmonic extension → synthetic
(demonstration). Requirement: depth (CD) + tide ≥ draft + UKC. Approach depths (JD1–JD4 10.0 m, JD5 14.5 m), UKC
(max of 10% of draft, 1.0 m) and MSL-above-CD (2.5 m) are ASSUMPTIONS to replace with MbPA charted depths and the
harbour master's rules.

## 2. Methods (one line each)
* **Status**: zone (highest-priority polygon) + SOG + dwell + hysteresis + evidence of demand; stale reports labelled.
* **Compatibility**: cargo category, LOA, beam, draft (minus UKC), DWT, cargo; missing value → UNCERTAIN.
* **Service duration**: group median, log-linear and gradient boosting compared; residual ratios give the spread.
* **Berth release**: survival-conditioned draws (service > time alongside) or progress report; release = cargo end +
  disconnection + unberthing.
* **ETA**: AIS ETA, bias correction by lead time and gradient boosting compared; residuals by lead time give windows.
* **Queue**: non-pre-emptive earliest-feasible-start allocation, priority class then ready time (configurable,
  replace with MbPA policy), weather closures from forecast with lead-time noise, climatology beyond.
* **Wait split**: documents → congestion → no compatible berth free → outage → hold → weather → awaiting tide → pilot/tug; sums exactly.
* **JCI**: six factor families, saturating normalisation, weights chosen by hold-out Brier score; points shown.
* **Demurrage**: each replay → statement of facts → existing laytime engine; congestion share = range of
  "remove first" and "remove last".

## 3. Model performance report (SYNTHETIC history — validates the pipeline, not real-world accuracy)

Training 1,188 calls up to 1 Jun 2026, test 397 later calls; predictions made 24 h before arrival.

| Method | MAE h | RMSE h | Brier P(wait>12 h) | P10–P90 coverage |
|---|---|---|---|---|
| 1 Historical average | 10.9 | 17.1 | 0.195 | 0.83 |
| 2 Rule-based queue | 11.4 | 18.5 | 0.230 | 0.79 |
| 3 Statistical (regression) | 8.9 | 14.3 | 0.176 | 0.82 |
| 4 ML (gradient boosting) | 7.0 | 13.4 | 0.145 | 0.78 |
| 5 Hybrid simulation (80 calls) | 5.3 | 9.2 | 0.131 | 0.80 |

Same 80 calls, MAE: historical average 11.9 h, rule-based 12.6 h, statistical 9.8 h, ML 7.6 h, hybrid 5.3 h.
Service model: ML did not beat log-linear by 5% → log-linear used. ETA: bias-corrected by lead time used.
JCI: Brier 0.107 (no index) → 0.090 (expert weights) → 0.083 (data-driven, used). Calibration: Low band mean wait
4.0 h (2% severe), Moderate 14.0 h (21%), High 50.9 h (77%).

**Caveat.** The synthetic history was generated by the same scheduler structure, so the hybrid method's lead is an
upper bound. Do not call any model production-ready until this back-test is repeated on real Jawahar Dweep port calls.

## 4. Running
`streamlit run app/streamlit_app.py` → screen *⚓ Jawahar Dweep congestion* (default). Secrets: see
`.streamlit/secrets.toml.example`. Tests: `pytest tests/test_marine.py`.
