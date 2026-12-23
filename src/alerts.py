"""
AUTOMATED VOYAGE ALERTS AND EMAIL NOTIFICATIONS  (v2.4.0)
========================================================
Scheduled alerts at 72, 48 and 24 h before ETA, plus immediate alerts whenever a WATCHED voyage's risk
becomes HIGH or CRITICAL or a trigger fires (ETA slips, congestion rises, tank readiness slips, discharge
rate falls, NOR-window risk appears, forecast demurrage crosses the threshold).

Delivery
  * SMTP when configured: SMTP_HOST, SMTP_PORT (587), SMTP_USER, SMTP_PASSWORD, SMTP_FROM,
    SMTP_SECURITY = starttls | ssl | none. Credentials only from secrets / environment - never typed in
    the app or stored in the database. Works with HPCL-approved SMTP relays or Exchange / Outlook SMTP.
  * Test mode (default when SMTP is not configured): each message is written as a standard .eml file
    to the outbox folder (ALERT_OUTBOX_DIR, default outputs/outbox) and shown in the app - a working
    demonstration with no credentials. A local test server (e.g. smtp4dev, MailHog) can be used by
    pointing SMTP_HOST at it.

Recipients: configurable list with roles (Marine officer, Refinery planner, Crude operations,
Chartering, Management). Which roles receive which severity is configurable. CRITICAL alerts not
acknowledged within ESCALATE_MIN minutes are escalated to the escalation roles.
Acknowledgement: in the app (Alerts screen), by alert or by the code in the email.

Storage: SQLite (ALERTS_DB_PATH, default outputs/alerts.sqlite): recipients, rules, watched voyages,
risk snapshots, alert log with delivery status, acknowledgement and escalation.
"""
from __future__ import annotations

import json
import os
import secrets as _secrets
import smtplib
import sqlite3
import ssl
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from email.message import EmailMessage
from typing import Dict, List, Optional

import pandas as pd

from .marine.config import secret

ROLES = ["Marine officer", "Refinery planner", "Crude operations", "Chartering", "Management"]
SEVERITIES = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
STAGES = [72, 48, 24]
DEFAULT_RULES = dict(eta_slip_h=12.0, congestion_rise=0.30, tank_wait_rise_h=6.0, rate_drop_pct=10.0,
                     demurrage_threshold_lakh=10.0, p_high=0.40, p_critical=0.70, readiness_high=60.0,
                     readiness_critical=40.0, escalate_min=60, cooldown_h=6.0,
                     routing={"LOW": ["Marine officer"],
                              "MEDIUM": ["Marine officer", "Refinery planner", "Crude operations"],
                              "HIGH": ["Marine officer", "Refinery planner", "Crude operations", "Chartering"],
                              "CRITICAL": ["Marine officer", "Refinery planner", "Crude operations", "Chartering"]},
                     escalation_roles=["Management"])


def default_path(root: str) -> str:
    return secret("ALERTS_DB_PATH") or os.path.join(root, "outputs", "alerts.sqlite")


def outbox_dir(root: str) -> str:
    return secret("ALERT_OUTBOX_DIR") or os.path.join(root, "outputs", "outbox")


def _con(path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS recipients (email TEXT PRIMARY KEY, name TEXT, role TEXT, active INTEGER);
    CREATE TABLE IF NOT EXISTS rules (k TEXT PRIMARY KEY, v TEXT);
    CREATE TABLE IF NOT EXISTS watched (vessel_key TEXT PRIMARY KEY, inputs TEXT, added TEXT);
    CREATE TABLE IF NOT EXISTS snapshots (vessel_key TEXT, ts TEXT, snap TEXT);
    CREATE TABLE IF NOT EXISTS alerts (alert_id TEXT PRIMARY KEY, created TEXT, vessel_key TEXT, vessel TEXT,
        eta TEXT, kind TEXT, severity TEXT, triggers TEXT, subject TEXT, body TEXT, recipients TEXT,
        delivery TEXT, delivery_note TEXT, ack_code TEXT, ack_by TEXT, ack_at TEXT, escalated_at TEXT);
    """)
    return con


# ------------------------------------------------------------------------------ config
def load_rules(path: str) -> dict:
    with _con(path) as con:
        rows = dict(con.execute("SELECT k, v FROM rules").fetchall())
    r = json.loads(json.dumps(DEFAULT_RULES))
    for k, v in rows.items():
        r[k] = json.loads(v)
    return r


def save_rules(path: str, rules: dict):
    with _con(path) as con:
        for k, v in rules.items():
            con.execute("INSERT OR REPLACE INTO rules VALUES (?, ?)", (k, json.dumps(v)))


def recipients(path: str) -> pd.DataFrame:
    with _con(path) as con:
        return pd.read_sql("SELECT email, name, role, active FROM recipients ORDER BY role, name", con)


def save_recipients(path: str, df: pd.DataFrame):
    with _con(path) as con:
        con.execute("DELETE FROM recipients")
        for r in df.dropna(subset=["email"]).itertuples():
            if "@" in str(r.email):
                con.execute("INSERT OR REPLACE INTO recipients VALUES (?, ?, ?, ?)",
                            (str(r.email).strip(), str(r.name or ""), str(r.role or ROLES[0]), int(bool(r.active))))


def watch(path: str, key: str, inputs: dict):
    with _con(path) as con:
        con.execute("INSERT OR REPLACE INTO watched VALUES (?, ?, ?)", (key, json.dumps(inputs, default=str),
                                                                         datetime.now().isoformat(timespec="minutes")))


def unwatch(path: str, key: str):
    with _con(path) as con:
        con.execute("DELETE FROM watched WHERE vessel_key = ?", (key,))


def watched(path: str) -> pd.DataFrame:
    with _con(path) as con:
        return pd.read_sql("SELECT * FROM watched", con)


def last_snapshot(path: str, key: str) -> Optional[dict]:
    with _con(path) as con:
        r = con.execute("SELECT snap FROM snapshots WHERE vessel_key = ? ORDER BY ts DESC LIMIT 1", (key,)).fetchone()
    return json.loads(r[0]) if r else None


def save_snapshot(path: str, key: str, snap: dict):
    with _con(path) as con:
        con.execute("INSERT INTO snapshots VALUES (?, ?, ?)", (key, datetime.now().isoformat(timespec="seconds"),
                                                               json.dumps(snap, default=str)))


def log(path: str) -> pd.DataFrame:
    with _con(path) as con:
        return pd.read_sql("SELECT * FROM alerts ORDER BY created DESC", con)


# ------------------------------------------------------------------------------ risk category
def category(snap: dict, rules: dict) -> str:
    p, e = snap.get("p_dem", 0.0), snap.get("e_dem_lakh", 0.0)
    rd = snap.get("readiness", 100.0)
    thr = rules["demurrage_threshold_lakh"]
    if p >= rules["p_critical"] or e >= 2 * thr or rd < rules["readiness_critical"]:
        return "CRITICAL"
    if p >= rules["p_high"] or e >= thr or rd < rules["readiness_high"]:
        return "HIGH"
    if p >= 0.2 or e >= 0.3 * thr:
        return "MEDIUM"
    return "LOW"


def triggers(snap: dict, prev: Optional[dict], rules: dict) -> List[str]:
    if not prev:
        return []
    out = []

    def num(d, k):
        try:
            return float(d.get(k))
        except (TypeError, ValueError):
            return None
    try:
        slip = (pd.Timestamp(snap["eta"]) - pd.Timestamp(prev["eta"])).total_seconds() / 3600
        if abs(slip) >= rules["eta_slip_h"]:
            out.append(f"ETA moved {slip:+.0f} h (now {pd.Timestamp(snap['eta']):%d %b %H:%M})")
    except Exception:
        pass
    a, b = num(snap, "congestion_index"), num(prev, "congestion_index")
    if a is not None and b is not None and a - b >= rules["congestion_rise"]:
        out.append(f"Jetty congestion index rose {b:.2f} → {a:.2f}")
    a, b = num(snap, "tank_wait_h"), num(prev, "tank_wait_h")
    if a is not None and b is not None and a - b >= rules["tank_wait_rise_h"]:
        out.append(f"Tank readiness slipped: expected wait for tank space {b:.0f} → {a:.0f} h")
    a, b = num(snap, "rate_tph"), num(prev, "rate_tph")
    if a is not None and b and (b - a) / b * 100 >= rules["rate_drop_pct"]:
        out.append(f"Expected discharge rate fell {b:,.0f} → {a:,.0f} t/h")
    if snap.get("nor_risk") and not prev.get("nor_risk"):
        out.append("NOR acceptance risk: arrival now falls outside the NOR tender window")
    a, b = num(snap, "e_dem_lakh"), num(prev, "e_dem_lakh")
    thr = rules["demurrage_threshold_lakh"]
    if a is not None and b is not None and a >= thr > b:
        out.append(f"Forecast demurrage crossed ₹{thr:.0f} lakh (now ₹{a:.1f} lakh)")
    if SEVERITIES.index(category(snap, rules)) > SEVERITIES.index(category(prev, rules)) and category(snap, rules) in ("HIGH", "CRITICAL"):
        out.append(f"Risk category rose {category(prev, rules)} → {category(snap, rules)}")
    return out


@dataclass
class Alert:
    kind: str                     # "72 h" | "48 h" | "24 h" | "Risk change" | "Escalation" | "Test"
    severity: str
    subject: str
    body: str
    triggers: List[str] = field(default_factory=list)


def compose(snap: dict, kind: str, sev: str, trig: List[str]) -> Alert:
    eta = pd.Timestamp(snap["eta"])
    subj = f"[{sev}] {kind} voyage alert - {snap.get('vessel', 'Vessel')} - ETA {eta:%d %b %H:%M}"
    acts = snap.get("actions") or []
    lines = [
        f"Vessel: {snap.get('vessel', '-')} (IMO/MMSI {snap.get('imo') or '-'})",
        f"ETA: {eta:%d %b %Y %H:%M} (port time) - {snap.get('eta_basis', '')}",
        f"Overall risk category: {sev}",
        "",
        f"Expected jetty waiting time: {snap.get('berth_wait_h', float('nan')):.0f} h (P90 {snap.get('berth_wait_p90_h', float('nan')):.0f} h)",
        f"Predicted berthing (P50): {snap.get('berthing_p50', '-')}",
        f"Expected discharge completion (P50): {snap.get('completion_p50', '-')}",
        f"Predicted demurrage exposure: expected ₹{snap.get('e_dem_lakh', 0):.1f} lakh, P90 ₹{snap.get('p90_dem_lakh', 0):.1f} lakh, "
        f"chance {snap.get('p_dem', 0):.0%}" + (f" (calibrated {snap['p_dem_cal']:.0%})" if snap.get("p_dem_cal") is not None else " (model probability, not calibrated)"),
        f"Tank readiness: {snap.get('tank_status', '-')}",
        f"Jetty congestion: {snap.get('congestion_status', '-')}",
        f"Voyage readiness score: {snap.get('readiness', float('nan')):.0f}/100",
    ]
    if trig:
        lines += ["", "What changed:"] + [f"  - {t}" for t in trig]
    if acts:
        lines += ["", "Recommended actions:"] + [f"  {i + 1}. [{a.get('priority', '')}] {a.get('action', '')} - by {a.get('deadline', '')}"
                                                 for i, a in enumerate(acts[:5])]
    lines += ["", f"Data basis: {snap.get('data_basis', '')}",
              "This is decision support: figures are forecasts, not measured values."]
    return Alert(kind, sev, subj, "\n".join(lines), trig)


def due(snap: dict, prev_alerts: pd.DataFrame, rules: dict, now: datetime, key: str) -> List[Alert]:
    """Alerts due now for one watched voyage."""
    out = []
    eta = pd.Timestamp(snap["eta"]).to_pydatetime()
    h = (eta - now).total_seconds() / 3600
    mine = prev_alerts[prev_alerts.vessel_key == key] if len(prev_alerts) else prev_alerts
    sev = category(snap, rules)
    # scheduled: the tightest stage reached and not yet sent for this ETA (approximately: same vessel)
    for stg in sorted(STAGES):
        if 0 < h <= stg:
            sent = len(mine) and ((mine.kind == f"{stg} h").any())
            if not sent:
                out.append(compose(snap, f"{stg} h", sev, []))
            break
    return out


def dynamic(snap: dict, prev: Optional[dict], prev_alerts: pd.DataFrame, rules: dict, now: datetime, key: str) -> List[Alert]:
    sev = category(snap, rules)
    trig = triggers(snap, prev, rules)
    if sev not in ("HIGH", "CRITICAL") or not trig:
        return []
    mine = prev_alerts[(prev_alerts.vessel_key == key) & (prev_alerts.kind == "Risk change")] if len(prev_alerts) else prev_alerts
    if len(mine):
        last = mine.iloc[0]
        age_h = (now - pd.Timestamp(last.created).to_pydatetime()).total_seconds() / 3600
        if last.severity == sev and age_h < rules["cooldown_h"] and last.triggers == json.dumps(trig):
            return []
    return [compose(snap, "Risk change", sev, trig)]


# ------------------------------------------------------------------------------ delivery
def smtp_configured() -> bool:
    return bool(secret("SMTP_HOST"))


def deliver(path: str, root: str, key: str, snap: dict, al: Alert, rules: dict, test_mode: bool = False) -> dict:
    rc = recipients(path)
    roles = rules["routing"].get(al.severity, ROLES[:1]) if al.kind != "Escalation" else rules["escalation_roles"]
    to = rc[(rc.active == 1) & rc.role.isin(roles)].email.tolist() if len(rc) else []
    code = _secrets.token_hex(3).upper()
    aid = datetime.now().strftime("%Y%m%d%H%M%S") + "-" + code
    msg = EmailMessage()
    msg["Subject"] = al.subject
    msg["From"] = secret("SMTP_FROM") or "demurrage-dss@localhost"
    msg["To"] = ", ".join(to) or "(no recipients configured)"
    msg.set_content(al.body + f"\n\nAcknowledge on the Alerts screen with code {code} (alert {aid}).")
    status, note = "outbox", ""
    if not to:
        status, note = "not sent", "no active recipients for roles " + ", ".join(roles)
    elif smtp_configured() and not test_mode:
        try:
            host, port = secret("SMTP_HOST"), int(secret("SMTP_PORT") or 587)
            sec = (secret("SMTP_SECURITY") or "starttls").lower()
            if sec == "ssl":
                srv = smtplib.SMTP_SSL(host, port, context=ssl.create_default_context(), timeout=20)
            else:
                srv = smtplib.SMTP(host, port, timeout=20)
                if sec == "starttls":
                    srv.starttls(context=ssl.create_default_context())
            if secret("SMTP_USER"):
                srv.login(secret("SMTP_USER"), secret("SMTP_PASSWORD") or "")
            srv.send_message(msg)
            srv.quit()
            status, note = "sent", f"SMTP {host}"
        except Exception as e:
            status, note = "failed", f"SMTP error: {e}"
    if status in ("outbox", "failed", "not sent"):
        d = outbox_dir(root)
        os.makedirs(d, exist_ok=True)
        fn = os.path.join(d, f"{aid}.eml")
        with open(fn, "wb") as fh:
            fh.write(bytes(msg))
        note = (note + "; " if note else "") + f"written to outbox {os.path.basename(fn)}"
    row = dict(alert_id=aid, created=datetime.now().isoformat(timespec="seconds"), vessel_key=key,
               vessel=snap.get("vessel"), eta=str(snap.get("eta")), kind=al.kind, severity=al.severity,
               triggers=json.dumps(al.triggers), subject=al.subject, body=al.body, recipients=", ".join(to),
               delivery=status, delivery_note=note, ack_code=code, ack_by=None, ack_at=None, escalated_at=None)
    with _con(path) as con:
        con.execute(f"INSERT INTO alerts ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", list(row.values()))
    return row


def acknowledge(path: str, alert_id_or_code: str, who: str) -> bool:
    k = str(alert_id_or_code).strip()
    with _con(path) as con:
        cur = con.execute("UPDATE alerts SET ack_by = ?, ack_at = ? WHERE (alert_id = ? OR ack_code = ?) AND ack_at IS NULL",
                          (who or "unnamed", datetime.now().isoformat(timespec="seconds"), k, k.upper()))
        return cur.rowcount > 0


def escalate_due(path: str, root: str, rules: dict, now: datetime, test_mode: bool = False) -> List[dict]:
    lg = log(path)
    out = []
    if lg.empty:
        return out
    c = lg[(lg.severity == "CRITICAL") & lg.ack_at.isna() & lg.escalated_at.isna() & (lg.kind != "Escalation")]
    for r in c.itertuples():
        if (now - pd.Timestamp(r.created).to_pydatetime()).total_seconds() / 60 >= rules["escalate_min"]:
            snap = dict(vessel=r.vessel, eta=r.eta)
            al = Alert("Escalation", "CRITICAL", "[ESCALATION] Unacknowledged: " + r.subject,
                       f"The CRITICAL alert {r.alert_id} sent {r.created} to {r.recipients} has not been "
                       f"acknowledged within {rules['escalate_min']} minutes.\n\n" + r.body)
            out.append(deliver(path, root, r.vessel_key, snap, al, rules, test_mode))
            with _con(path) as con:
                con.execute("UPDATE alerts SET escalated_at = ? WHERE alert_id = ?", (now.isoformat(timespec="seconds"), r.alert_id))
    return out


def run_checks(path: str, root: str, key: str, snap: dict, now: datetime, test_mode: bool = False,
               record: bool = True) -> List[dict]:
    """Evaluate one watched voyage: scheduled + dynamic alerts, then escalations. Returns delivered rows."""
    rules = load_rules(path)
    prev = last_snapshot(path, key)
    lg = log(path)
    sent = []
    for al in due(snap, lg, rules, now, key) + dynamic(snap, prev, lg, rules, now, key):
        sent.append(deliver(path, root, key, snap, al, rules, test_mode))
    sent += escalate_due(path, root, rules, now, test_mode)
    if record and (prev is None or json.dumps(prev, sort_keys=True, default=str) != json.dumps(snap, sort_keys=True, default=str)):
        save_snapshot(path, key, snap)
    return sent
