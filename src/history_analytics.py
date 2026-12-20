"""
HISTORICAL ANALYTICS (v2.0.0)
=============================
Re-runs every past voyage through the CONTRACT ENGINE from its timesheet events, so every
historical rupee is traceable to (event -> interval -> contract treatment -> demurrage).
Then attributes demurrage to causes (diagnostics.attribute, proportional method) and builds
the executive KPIs, trends, heatmap and comparisons.

Controllability (configurable in the app) is kept separate from contractual treatment:
  Controlled  - refinery side (tank space, shore receipt, tank changeovers, shore breakdowns)
  Influenced  - port / clearance: outside the refinery but can be influenced (coordination)
  External    - weather, strikes
  Vessel      - ship's own faults (contractually excluded, so normally no demurrage)
  Contractual - shifting anchorage -> berth
  Structural  - laytime too short for normal operations
Avoidable = Controlled; partly avoidable = Influenced; non-controllable = External + Vessel +
Contractual + Structural.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import assumptions as A
from .diagnostics import CAUSE_GROUP, attribute
from .laytime_engine import CAUSES, ContractTerms, Interval, VoyageSOF, calculate

AVOIDABILITY = {"Controlled": "Avoidable (refinery-controlled)",
                "Influenced": "Partly avoidable (port / clearance)",
                "External": "Non-controllable", "Vessel": "Non-controllable",
                "Contractual": "Non-controllable", "Structural": "Non-controllable",
                "Baseline": "Normal operations"}

SOF_COLUMNS = ["voyage_id", "cargo_t", "actual_arrival", "nor_tendered", "all_fast", "discharge_commenced",
               "discharge_completed", "hoses_disconnected", "contract_layer", "laytime_allowed_h",
               "demurrage_rate_usd_day"]


def _ts(x):
    return None if pd.isna(x) else pd.to_datetime(x).to_pydatetime()


def _window(s) -> Optional[tuple]:
    s = str(s)
    if s in ("None", "nan", ""):
        return None
    a, b = s.strip("() ").split(",")
    return int(a), int(b)


def recompute(voyages: pd.DataFrame, events: pd.DataFrame, ctrl_override: Optional[Dict[str, str]] = None):
    """Return (voyage table with engine results, segment table, list of data problems)."""
    miss = [c for c in SOF_COLUMNS if c not in voyages.columns]
    if miss:
        raise ValueError("Past voyages file is missing: " + ", ".join(miss))
    ev = events.copy()
    ev["start"], ev["end"] = pd.to_datetime(ev["start"]), pd.to_datetime(ev["end"])
    by_v = {k: g for k, g in ev.groupby("voyage_id")}
    rows, segs, problems = [], [], []
    for r in voyages.itertuples(index=False):
        r = r._asdict()
        try:
            ivs = [Interval(e.cause, e.start.to_pydatetime(), e.end.to_pydatetime())
                   for e in by_v.get(r["voyage_id"], pd.DataFrame(columns=["cause", "start", "end"])).itertuples()]
            sof = VoyageSOF(str(r["voyage_id"]), float(r["cargo_t"]), _ts(r["actual_arrival"]), _ts(r["nor_tendered"]),
                            _ts(r.get("free_pratique")), _ts(r["all_fast"]), _ts(r["discharge_commenced"]),
                            _ts(r["discharge_completed"]), _ts(r["hoses_disconnected"]), ivs,
                            shore_pressure_restricted=str(r.get("shore_pressure_restricted", False)).lower() in ("true", "1"),
                            vessel_pressure_records_ok=(None if pd.isna(r.get("vessel_pressure_records_ok", np.nan))
                                                        else str(r.get("vessel_pressure_records_ok")).lower() in ("true", "1")),
                            claim_submitted=_ts(r.get("claim_submitted")),
                            claimed_usd=None if pd.isna(r.get("demurrage_claimed_usd", np.nan)) else float(r["demurrage_claimed_usd"]))
            c = ContractTerms(layer=str(r["contract_layer"]), laytime_allowed_h=float(r["laytime_allowed_h"]),
                              demurrage_rate_usd_day=float(r["demurrage_rate_usd_day"]),
                              nor_tender_window=_window(r.get("nor_tender_window", "None")),
                              time_bar_days=A.TIME_BAR_DAYS)
            res = calculate(sof, c)
        except Exception as e:                               # one bad voyage must not stop the analysis
            problems.append(f"{r.get('voyage_id')}: {e}")
            continue
        s = res.segments.copy()
        s.insert(0, "voyage_id", r["voyage_id"])
        s["demurrage_rate_usd_day"] = c.demurrage_rate_usd_day
        s["laytime_allowed_h"] = c.laytime_allowed_h
        segs.append(s)
        out = dict(r)
        out.update(engine_demurrage_h=res.demurrage_h, engine_demurrage_usd=res.demurrage_usd,
                   engine_laytime_used_h=res.laytime_used_h, engine_time_barred=res.time_barred,
                   engine_claim_variance_usd=res.claim_variance_usd, engine_flags=" | ".join(res.flags))
        rows.append(out)
    v = pd.DataFrame(rows)
    seg = pd.concat(segs, ignore_index=True) if segs else pd.DataFrame()
    v["demurrage_h"] = v["engine_demurrage_h"]               # attribute() reads this column
    v["actual_arrival"] = pd.to_datetime(v["actual_arrival"])
    return v, seg, problems


def attribution(v: pd.DataFrame, seg: pd.DataFrame, ctrl_override: Optional[Dict[str, str]] = None,
                fx: float = A.INR_PER_USD) -> pd.DataFrame:
    a = attribute(v, seg)
    if ctrl_override:
        a["controllability"] = [ctrl_override.get(c, x) for c, x in zip(a.cause, a.controllability)]
    a["avoidability"] = a.controllability.map(AVOIDABILITY).fillna("Non-controllable")
    a["dem_inr"] = a.dem_usd_prop * fx
    a = a.merge(v[["voyage_id", "actual_arrival", "vessel_type", "load_port", "purchase_basis"]]
                .rename(columns={"actual_arrival": "arrival"}), on="voyage_id", how="left") \
        if {"vessel_type", "load_port", "purchase_basis"} <= set(v.columns) else a
    return a


def kpis(v: pd.DataFrame, a: pd.DataFrame, fx: float = A.INR_PER_USD) -> Dict[str, float]:
    years = max(1e-9, (v.actual_arrival.max() - v.actual_arrival.min()).days / 365.25)
    tot = v.engine_demurrage_usd.sum() * fx
    by = a.groupby("avoidability").dem_inr.sum()
    claimed = v["demurrage_claimed_usd"].fillna(0) if "demurrage_claimed_usd" in v else pd.Series(0, index=v.index)
    over = (claimed - v.engine_demurrage_usd).clip(lower=0).sum() * fx if "demurrage_claimed_usd" in v else 0.0
    return dict(
        calls=len(v), years=years, total_inr=tot, annual_inr=tot / years,
        avoidable_inr=by.get("Avoidable (refinery-controlled)", 0.0),
        partly_inr=by.get("Partly avoidable (port / clearance)", 0.0),
        noncontrol_inr=by.get("Non-controllable", 0.0),
        pct_over_laytime=100 * (v.engine_demurrage_h > 0).mean(),
        avg_wait_h=float(v.anchorage_wait_h.mean()) if "anchorage_wait_h" in v else np.nan,
        avg_turnaround_h=float(v.turnaround_h.mean()) if "turnaround_h" in v else np.nan,
        avg_dem_h=float(v.engine_demurrage_h.mean()),
        overbilled_inr=over, time_barred=int(v.engine_time_barred.sum()))


def by_group(a: pd.DataFrame) -> pd.DataFrame:
    """One row per cause group; coloured by the avoidability class that carries most of its cost."""
    x = a[a.dem_inr > 0]
    g = x.groupby("group").dem_inr.sum()
    dom = x.groupby(["group", "avoidability"]).dem_inr.sum().reset_index().sort_values("dem_inr").groupby("group").last().avoidability
    return pd.DataFrame({"group": g.index, "dem_inr": g.values, "avoidability": dom.reindex(g.index).values}) \
        .sort_values("dem_inr", ascending=False).reset_index(drop=True)


def monthly(v: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    x = a.copy()
    x["month"] = pd.to_datetime(x["arrival"]).dt.to_period("Q").astype(str)
    return x[x.dem_inr > 0].groupby(["month", "avoidability"]).dem_inr.sum().reset_index()


def heatmap(a: pd.DataFrame) -> pd.DataFrame:
    x = a.copy()
    x["cal_month"] = pd.to_datetime(x["arrival"]).dt.month
    return x[x.dem_inr > 0].groupby(["cal_month", "group"]).dem_inr.sum().reset_index()


def comparisons(v: pd.DataFrame, fx: float = A.INR_PER_USD) -> Dict[str, pd.DataFrame]:
    out = {}
    for col, label in [("vessel_type", "Vessel class"), ("load_port", "Load port"), ("purchase_basis", "Purchase basis")]:
        if col in v:
            g = v.groupby(col).agg(calls=("voyage_id", "count"),
                                   avg_demurrage_lakh=("engine_demurrage_usd", lambda s: s.mean() * fx / 1e5),
                                   pct_over=("engine_demurrage_h", lambda s: 100 * (s > 0).mean()),
                                   avg_wait_h=("anchorage_wait_h", "mean") if "anchorage_wait_h" in v else ("voyage_id", "count"))
            out[label] = g.reset_index().rename(columns={col: label}).sort_values("avg_demurrage_lakh", ascending=False)
    return out


def worst_calls(v: pd.DataFrame, a: pd.DataFrame, top: int = 10, fx: float = A.INR_PER_USD) -> pd.DataFrame:
    main = (a[a.dem_inr > 0].sort_values("dem_inr", ascending=False).groupby("voyage_id").first()[["group"]]
            .rename(columns={"group": "largest cause"}))
    cols = [c for c in ["voyage_id", "actual_arrival", "vessel_type", "load_port", "purchase_basis",
                        "engine_demurrage_h", "engine_demurrage_usd"] if c in v]
    w = v[cols].copy()
    w["demurrage (₹ lakh)"] = w.engine_demurrage_usd * fx / 1e5
    w = w.join(main, on="voyage_id").sort_values("engine_demurrage_usd", ascending=False).head(top)
    w["actual_arrival"] = pd.to_datetime(w.actual_arrival).dt.date
    return w.drop(columns=["engine_demurrage_usd"]).rename(columns={"engine_demurrage_h": "hours on demurrage"}).round(1)
