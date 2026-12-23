# v2.4.0: operational decision support

Five new screens turn the app from a forecasting dashboard into an operational tool. All are built on the
existing engines: the contract engine, the Monte Carlo simulation, the tank MILP, the discharge-rate physics and
the Jawahar Dweep queue model.

## 🎯 Voyage readiness & tank allocation

**What it does**
- Runs the tank MILP with the incoming ship in the arrivals list and reports, for that ship:
  - receiving tanks and tonnes per tank;
  - the minimum that must be pumped out of each tank before arrival (evacuation needed), and the planned draw-down;
  - when each tank first has room for its share;
  - alternative compatible tanks;
  - the discharge sequence, tank switches and the stoppage they cost;
  - whether the whole cargo is receivable on arrival;
  - bottlenecks: tank space, discharge rate, jetty, competing arrivals.

**Readiness score (0–100)**, made of five weighted factors:

| Factor | Points |
|---|---|
| Tank readiness | 30 |
| Berth / jetty | 20 |
| Discharge capability | 20 |
| Demurrage risk | 20 |
| Data completeness | 10 |

Bands: READY ≥ 80, READY WITH ACTIONS ≥ 60, AT RISK ≥ 40, otherwise NOT READY.

**Recommendations** each carry the action, reason, deadline, waiting avoided, demurrage avoided and priority.

**Missing inputs** are listed with their effect on the result. Nothing is assumed silently.

**What-if scenarios:**
- arrival 12 h early or 24 h late;
- discharge rate −10%, −20% or −30%;
- tank evacuation delayed 24 h;
- one receiving tank unavailable;
- another vessel given berth priority;
- jetty congestion +50%;
- cargo ±10%.

You can also build your own scenario.

## 🔔 Alerts & notifications

**Scheduled alerts:** at 72, 48 and 24 h before ETA, once per stage.

**Immediate alerts:** for a watched voyage that becomes HIGH or CRITICAL, triggered by any of:
- an ETA slip;
- a rise in congestion;
- a tank-readiness slip;
- a drop in discharge rate;
- NOR-window risk;
- a demurrage threshold being crossed.

**Message contents:**
- ETA, expected jetty wait, berthing time (P50) and discharge completion (P50);
- demurrage exposure (model or calibrated chance);
- tank and jetty status;
- risk category and the top actions.

**Recipients and handling**
- Recipients are kept by role, with routing by severity.
- Alerts are acknowledged in the app, by alert id or by the code in the email.
- Unacknowledged CRITICAL alerts are escalated.

**Sending**
- SMTP settings are read from secrets.
- Without SMTP the app runs in test mode: messages are written to an outbox folder as `.eml` files.
- `tools/run_alerts.py` is the scheduled runner (cron or Task Scheduler).

## ⏱️ Live demurrage clock

The contract engine is run on the facts so far (position now) and on the facts plus the forecast remainder
(projection).

**It shows:**
- laytime allowed, used and remaining;
- when laytime runs out;
- discharge progress and the measured rate;
- expected completion;
- current and projected final demurrage;
- the cost of each extra hour;
- a bottleneck indicator.

**Projection scenarios:**
- improved or reduced rate;
- planned stoppage;
- unexpected stoppage;
- extra tank switch;
- jetty or pipeline cap.

**Data and refresh**
- Every figure is labelled MEASURED, MANUAL or FORECAST.
- Optional terminal feed: `TERMINAL_DISCHARGE_SOURCE`.
- Live refresh every 60 s.

## 📄 Contract intelligence

**Extraction**
- Upload a charter party, recap, amendment or NOR (PDF or text).
- The local extractor runs inside the app, so no document leaves the server.
- An HPCL-hosted, OpenAI-compatible model can be plugged in with `CP_LLM_ENDPOINT`.
- External APIs need explicit authorisation, which is recorded in the audit trail.

**Clauses extracted**
- laytime and demurrage / despatch rates;
- NOR rules and laytime commencement;
- notice period / turn time;
- SHINC / SHEX and weather working days;
- half-rate causes and exclusions;
- the pumping warranty, "once on demurrage" and the time bar.

**Review & approval**
- Each clause is shown with its value, the original sentence, page and confidence, and an editable field.
- Reviewers approve, modify or reject each clause.
- Activated terms feed the sidebar (and so every forecast), the bill check, the clock, readiness and alerts.

**Security**
- Encrypted storage when `DOC_ENCRYPTION_KEY` is set; otherwise PDFs are not stored at all.
- Retention purge (`DOC_RETENTION_DAYS`).
- Role-based approval with Streamlit sign-in and `APP_ROLES`; demo mode without sign-in.
- Version history and an audit trail.

**Contract engine additions:** SHEX / excepted days, excluded causes (weather working days) and
`exceptions_apply_on_demurrage`. The defaults leave earlier results unchanged.

## 🎚️ Calibration & prediction ranges

**Probability calibration**
- Model probabilities are compared with settled voyages from the Forecast log, using:
  - the Brier score;
  - the expected calibration error (ECE);
  - a reliability diagram.
- With at least 30 settled voyages, isotonic regression and Platt scaling are tested on held-out folds.
- A calibrator is used only if it beats the raw probability, and per vessel class where that class has 30 voyages.

**Ranges**
- P10, P50 and P90 for demurrage, waiting, berthing delay, discharge duration and total delay.
- Split-conformal adjustment with at least 20 settled voyages.
- Gradient-boosting quantile regression on the history as a cross-check.
- The Forecast log now stores these ranges and the actuals needed to score them.

## SAP readiness

See `docs/SAP_INTEGRATION.md`. There is no live connection; the app produces SAP-ready provision and liability
records.

## Not specified (master prompt ended at 6.3)

The supplied master prompt stopped at section 6.3 ("Actual…"). Items 8 and 9 of its objectives (bill
verification, SAP readiness) were built at the level the objectives describe. Further sections can be added
when the rest of the prompt is available.
