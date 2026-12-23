"""
FORECAST LOG AND MONTHLY ACCURACY  (v2.3.0)
==========================================
Every forecast the app makes for a real ship can be saved here; after the ship sails the actual
(validated) demurrage is entered. Accuracy is then measured month by month against a naive
baseline, so management can see - on HPCL's own ships - whether the forecasts are worth using.

Storage: SQLite file. Path from FORECAST_LOG_PATH (secrets / environment), default
outputs/forecast_log.sqlite. On Streamlit Community Cloud the disk is wiped when the app restarts,
so download the log (CSV) regularly or point FORECAST_LOG_PATH at persistent storage.

Measures (per month of arrival, closed forecasts only - an actual has been entered):
  * Brier score of the chance of a penalty: mean (p - paid)^2, 0 = perfect, lower is better.
  * Naive Brier: the same score for the share of ships that paid in EARLIER months (no look-ahead;
    50% for the first month). Skill = 1 - Brier / naive Brier (> 0 = better than the naive rule).
  * Average rupee error |expected - actual| (lakh per ship) and the naive rupee error (average actual
    penalty of earlier months).
  * P90 coverage: share of ships whose actual penalty was at or below the forecast bad case
    (about 90% if the ranges are honest).
Nothing is ever filled in automatically: no actuals, no accuracy.
"""
from __future__ import annotations

import os
import sqlite3
import uuid
from typing import Optional

import numpy as np
import pandas as pd

from .marine.config import secret

RANGE_COLS = [f"{q}_{x}" for q in ("wait_h", "discharge_h", "delay_h") for x in ("p10", "p50", "p90")]
ACTUAL_COLS = ["actual_inr_lakh", "actual_wait_h", "actual_discharge_h", "actual_delay_h"]
COLUMNS = ["log_id", "forecast_made", "stage", "app_version", "vessel_id", "vessel_class", "eta", "lead_h", "cargo_t",
           "basis", "laytime_h", "rate_usd_day", "congestion_index", "congestion_source", "delay_source",
           "tank_readiness", "replays", "p_demurrage", "p_demurrage_calibrated", "expected_inr_lakh", "p10_inr_lakh",
           "p50_inr_lakh", "p90_inr_lakh"] + RANGE_COLS + ACTUAL_COLS + ["actual_paid", "notes", "synthetic"]
NUMERIC = ["lead_h", "cargo_t", "laytime_h", "rate_usd_day", "congestion_index", "replays", "p_demurrage",
           "p_demurrage_calibrated", "expected_inr_lakh", "p10_inr_lakh", "p50_inr_lakh", "p90_inr_lakh",
           "synthetic"] + RANGE_COLS + ACTUAL_COLS
STAGES = ["Planning (7+ days)", "48 h before arrival", "24 h before arrival", "At ready notice", "At berthing", "Other"]


def default_path(root: str) -> str:
    return secret("FORECAST_LOG_PATH") or os.path.join(root, "outputs", "forecast_log.sqlite")


def _con(path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    con = sqlite3.connect(path)
    con.execute(f"CREATE TABLE IF NOT EXISTS forecast_log ({', '.join(c + ' TEXT' for c in COLUMNS)}, "
                "PRIMARY KEY (log_id))")
    have = {r[1] for r in con.execute("PRAGMA table_info(forecast_log)")}
    for c in COLUMNS:                       # v2.4.0 added columns: migrate older logs in place
        if c not in have:
            con.execute(f"ALTER TABLE forecast_log ADD COLUMN {c} TEXT")
    return con


def _typed(df: pd.DataFrame) -> pd.DataFrame:
    for c in COLUMNS:
        if c not in df:
            df[c] = np.nan
    df = df[COLUMNS].copy()
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["synthetic"] = df["synthetic"].fillna(0).astype(int)
    df["actual_paid"] = np.where(df["actual_inr_lakh"].isna(), np.nan, (df["actual_inr_lakh"] > 0).astype(float))
    return df


def load(path: str) -> pd.DataFrame:
    with _con(path) as con:
        df = pd.read_sql("SELECT * FROM forecast_log", con)
    return _typed(df).sort_values(["eta", "forecast_made"]).reset_index(drop=True)


def save_all(path: str, df: pd.DataFrame):
    df = _typed(df.copy())
    with _con(path) as con:
        con.execute("DELETE FROM forecast_log")
        df.astype(object).where(df.notna(), None).to_sql("forecast_log", con, if_exists="append", index=False)


def append(path: str, row: dict) -> str:
    row = dict(row)
    row.setdefault("log_id", uuid.uuid4().hex[:12])
    df = load(path)
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    save_all(path, df)
    return row["log_id"]


def merge(path: str, incoming: pd.DataFrame) -> int:
    """Import a CSV log: rows with a known log_id are updated, new ones added."""
    inc = _typed(incoming.copy())
    inc["log_id"] = [x if isinstance(x, str) and x else uuid.uuid4().hex[:12] for x in inc["log_id"]]
    cur = load(path)
    out = pd.concat([cur[~cur.log_id.isin(inc.log_id)], inc], ignore_index=True)
    save_all(path, out)
    return len(inc)


def closed(df: pd.DataFrame, which: str = "latest") -> pd.DataFrame:
    """Forecasts with an actual. which = 'latest' (last forecast per ship before arrival) or a stage name."""
    d = df[df["actual_inr_lakh"].notna() & df["p_demurrage"].notna()].copy()
    if d.empty:
        return d
    d["ship"] = d["vessel_id"].fillna("") + "|" + d["eta"].astype(str)
    if which == "latest":
        d = d.sort_values("forecast_made").groupby("ship").tail(1)
    elif which != "all":
        d = d[d["stage"] == which]
    d["month"] = pd.to_datetime(d["eta"], errors="coerce").dt.to_period("M").astype(str)
    return d.sort_values("eta")


def monthly(d: pd.DataFrame) -> pd.DataFrame:
    if d.empty:
        return pd.DataFrame()
    rows, prev = [], d.iloc[0:0]
    for m, g in d.groupby("month", sort=True):
        y = g["actual_paid"].astype(float)
        naive_p = float(prev["actual_paid"].mean()) if len(prev) else 0.5
        naive_rs = float(prev["actual_inr_lakh"].mean()) if len(prev) else float("nan")
        b = float(((g["p_demurrage"] - y) ** 2).mean())
        bn = float(((naive_p - y) ** 2).mean())
        p90 = g["p90_inr_lakh"]
        rows.append({"Month": m, "Ships": len(g), "Paid a penalty": f"{int(y.sum())} of {len(g)}",
                     "Forecast chance (avg)": float(g["p_demurrage"].mean()), "Actual share paid": float(y.mean()),
                     "Brier (app)": b, "Brier (naive)": bn,
                     "Skill vs naive": (1 - b / bn) if bn > 0 else np.nan,
                     "Rupee error, app (₹ lakh/ship)": float((g["expected_inr_lakh"] - g["actual_inr_lakh"]).abs().mean()),
                     "Rupee error, naive (₹ lakh/ship)": (float((naive_rs - g["actual_inr_lakh"]).abs().mean())
                                                         if np.isfinite(naive_rs) else np.nan),
                     "Within bad case (P90)": (float((g["actual_inr_lakh"] <= p90 + 1e-9)[p90.notna()].mean())
                                               if p90.notna().any() else np.nan)})
        prev = pd.concat([prev, g])
    return pd.DataFrame(rows)


def calibration(d: pd.DataFrame) -> pd.DataFrame:
    if d.empty:
        return pd.DataFrame()
    bins = pd.cut(d["p_demurrage"], [-0.001, 0.3, 0.6, 1.0], labels=["Low (< 30%)", "Medium (30–60%)", "High (> 60%)"])
    g = d.groupby(bins, observed=True)
    return pd.DataFrame({"Ships": g.size(), "Forecast chance (avg)": g["p_demurrage"].mean(),
                         "Actual share paid": g["actual_paid"].mean()}).reset_index(names="Risk band")


def overall(d: pd.DataFrame) -> Optional[dict]:
    if d.empty:
        return None
    m = monthly(d)
    w = m["Ships"]
    return dict(ships=int(w.sum()), months=len(m),
                brier=float((m["Brier (app)"] * w).sum() / w.sum()),
                brier_naive=float((m["Brier (naive)"] * w).sum() / w.sum()),
                mae=float((m["Rupee error, app (₹ lakh/ship)"] * w).sum() / w.sum()),
                coverage=float(np.nanmean(m["Within bad case (P90)"])) if m["Within bad case (P90)"].notna().any() else np.nan)
