"""
Scheduled alert runner (v2.4.0) - run every 15-30 minutes from cron, Windows Task Scheduler or a CI job:

    python tools/run_alerts.py            # send through SMTP if configured, otherwise write to the outbox
    python tools/run_alerts.py --test     # always write to the outbox

For each WATCHED voyage (watch it on the Alerts screen) the runner takes the latest risk snapshot the app recorded
(Jawahar Dweep forecast, tank MILP, Monte Carlo, contract engine) and issues the 72 / 48 / 24 h alerts that have
fallen due and escalations of unacknowledged CRITICAL alerts. Immediate HIGH / CRITICAL alerts are raised by the app
whenever it recalculates a watched voyage. --recompute refreshes the money figures headlessly with default delay odds. Secrets come from environment variables (same names as in .streamlit/secrets.toml.example).
"""
import argparse
import json
import os
import sys
from datetime import datetime, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "app")]

from app_core import make_plan  # noqa: E402
from src import alerts as AL  # noqa: E402
from src import assumptions as A  # noqa: E402
from src.prescriptive import mc_risk  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="write to the outbox instead of sending")
    ap.add_argument("--runs", type=int, default=600)
    ap.add_argument("--recompute", action="store_true",
                    help="refresh the risk headlessly (default delay odds); by default the app's latest snapshot is used")
    a = ap.parse_args()
    path = AL.default_path(ROOT)
    w = AL.watched(path)
    now = datetime.now()
    print(f"{now:%Y-%m-%d %H:%M} - {len(w)} watched voyage(s); SMTP {'configured' if AL.smtp_configured() else 'not configured (outbox)'}")
    for row in w.itertuples():
        inp = json.loads(row.inputs)
        last = AL.last_snapshot(path, row.vessel_key) or {}
        eta = datetime.fromisoformat(last.get("eta") or inp["eta"])
        if eta < now - timedelta(days=3):
            print(f"  {row.vessel_key}: ETA passed - skipped (unwatch it on the Alerts screen)")
            continue
        if not last:
            print(f"  {row.vessel_key}: no snapshot yet - open the voyage in the app once")
            continue
        snap = dict(last)
        if a.recompute:      # optional headless refresh of the contract + Monte Carlo figures (default delay odds)
            to = {k: (tuple(v) if isinstance(v, list) else v) for k, v in (inp.get("terms_override") or {}).items()}
            plan = make_plan(inp["vclass"], inp["cargo"], eta, inp["basis"], inp["laytime"], inp["rate"], inp["window"],
                             float(last.get("congestion_index", inp["queue"])), False, inp["vpump"], terms_override=to or None)
            r = mc_risk(plan, A.BASELINE, a.runs)
            snap.update(e_dem_lakh=round(r["e_dem_usd"] * A.INR_PER_USD / 1e5, 2),
                        p90_dem_lakh=round(r["p90_dem_usd"] * A.INR_PER_USD / 1e5, 2), p_dem=round(r["p_demurrage"], 3),
                        data_basis=(last.get("data_basis", "") + "; headless refresh with default delay odds").strip("; "))
        sent = AL.run_checks(path, ROOT, row.vessel_key, snap, now, test_mode=a.test, record=False)
        print(f"  {row.vessel_key}: {AL.category(snap, AL.load_rules(path))}, {len(sent)} alert(s) issued")
        for s in sent:
            print(f"    - {s['kind']} {s['severity']}: {s['delivery']} ({s['delivery_note']})")


if __name__ == "__main__":
    main()
