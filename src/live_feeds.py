"""
LIVE FEEDS FOR THE VOYAGE INPUTS  (v2.3.0)
=========================================
Three feeds that replace hand-typed sidebar values when they are available:

1. Congestion index from the Jawahar Dweep forecast
   The Jawahar Dweep module replays the berth queue with the sidebar ship in it. Its expected
   berth-availability wait for that ship (berth occupied + no compatible berth + outage + hold) is
   converted into the next-ship model's congestion index so that both screens expect the SAME berth
   wait:  next-ship expected berth wait = P(berth busy) x mean wait = 0.55 q x 18 q = 9.9 q^2
          ->  q = sqrt(W / 9.9); above a 95% busy chance q = W / 17.1          (clipped to 0.3 .. 2.5)
   Weather, tide, pilot and document waits stay out of the index: the next-ship model has its own
   weather and customs delays, and counting them twice would inflate the penalty.

2. Live AIS position and ETA of the incoming ship
   Looked up by MMSI in the AIS positions already loaded (provider fetch or file), or fetched for that
   MMSI alone from AISStream when a key is configured. A position older than the stale limit is
   reported as STALE with its age and is never applied automatically. ETA basis, in order:
     * distance to the nearest VERIFIED anchorage geofence / speed over ground (straight line, so a
       lower bound on sailing time) - only with verified lon/lat geofences and speed >= 3 kn;
     * otherwise the ETA the master reports in the AIS static message.

3. Tank gauging and crude plan from plant systems
   Read from a URL or file path set in Streamlit secrets / environment variables (never typed in the
   app). Nothing is read and nothing is claimed when they are not configured.
     PLANT_GAUGING_SOURCE  CSV / JSON with columns id, inv0_t [, ts]
     PIMS_PLAN_SOURCE      CSV / JSON with columns day (or date), LS_tpd, MS_tpd, HS_tpd
     PLANT_API_TOKEN       optional bearer token for the URLs
     PLANT_STALE_AFTER_MIN optional, default 360 (gauging older than this is flagged STALE)
"""
from __future__ import annotations

import io
import json
import math
import os
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional

import numpy as np
import pandas as pd

from . import assumptions as A
from .marine.config import secret

Q_MIN, Q_MAX = 0.3, 2.5
BERTH_COMPONENTS = ("congestion_h", "incompatibility_h", "outage_h", "hold_h")


# ----------------------------------------------------------------------------- 1. congestion
def wait_from_index(q: float) -> float:
    """Expected berth wait in the next-ship model for congestion index q (P(busy) is capped at 95%)."""
    p = A.BASELINE
    return min(0.95, p.p_berth_occupied * q) * p.mean_congestion_wait_h * q


def index_from_wait(wait_h: float) -> float:
    p = A.BASELINE
    w = max(0.0, wait_h)
    q = math.sqrt(w / (p.p_berth_occupied * p.mean_congestion_wait_h))
    if p.p_berth_occupied * q > 0.95:                       # beyond the 95% cap the wait grows linearly
        q = w / (0.95 * p.mean_congestion_wait_h)
    return float(np.clip(q, Q_MIN, Q_MAX))


@dataclass
class CongestionFeed:
    ok: bool
    index: float = 1.0
    berth_wait_h: float = float("nan")      # expected berth-availability wait for the sidebar ship
    wait_p50: float = float("nan")
    wait_p90: float = float("nan")
    likely_berth: str = ""
    as_of: Optional[datetime] = None
    source: str = ""
    message: str = ""


def congestion_from_run(run, vid: str = "YOUR-VESSEL") -> CongestionFeed:
    """Read the sidebar ship's berth wait out of a Jawahar Dweep queue simulation."""
    from .marine import queue_sim as QS
    try:
        s = QS.summary(run.res, vid)
    except Exception as e:                 # vessel not in the simulation
        return CongestionFeed(False, message=f"The ship is not in the Jawahar Dweep simulation ({e})")
    w = float(sum(s["components"].get(c, 0.0) for c in BERTH_COMPONENTS))
    berth = max(s["berth_shares"], key=s["berth_shares"].get) if s["berth_shares"] else ""
    return CongestionFeed(True, index_from_wait(w), w, s["p50"], s["p90"], berth, run.snapshot.as_of,
                          getattr(run.snapshot, "source", ""), "")


# ----------------------------------------------------------------------------- 2. live AIS
@dataclass
class ShipPosition:
    found: bool
    message: str
    mmsi: str = ""
    name: str = ""
    lat: float = float("nan")
    lon: float = float("nan")
    ts: Optional[datetime] = None
    age_min: float = float("nan")
    freshness: str = ""                     # FRESH | STALE | NO TIMESTAMP
    sog_kn: float = float("nan")
    destination: str = ""
    nav_status: str = ""
    reported_eta: Optional[datetime] = None
    distance_km: float = float("nan")
    computed_eta: Optional[datetime] = None
    eta: Optional[datetime] = None          # ETA to apply (None = nothing usable)
    eta_basis: str = ""
    source: str = ""


def incoming_ship(ais: Optional[pd.DataFrame], mmsi: str, now: datetime, gs=None,
                  stale_after_min: float = 60.0) -> ShipPosition:
    key = str(mmsi or "").strip()
    if not key:
        return ShipPosition(False, "No MMSI entered")
    if ais is None or len(ais) == 0:
        return ShipPosition(False, "No AIS positions loaded (fetch or upload them under Jawahar Dweep > Data sources)", key)
    a = ais.copy()
    ids = a["mmsi"].astype(str).str.replace(r"\.0$", "", regex=True)
    imo = a["imo"].astype(str).str.replace(r"\.0$", "", regex=True) if "imo" in a else ids * 0
    a = a[(ids == key) | (imo == key)]
    if a.empty:
        return ShipPosition(False, f"MMSI / IMO {key} is not in the loaded AIS positions", key)
    a = a.sort_values("ts")
    pos = a.dropna(subset=["lat", "lon"]) if a[["lat", "lon"]].notna().any().any() else a
    last = pos.iloc[-1]
    stat = a.dropna(subset=["ais_eta"]).iloc[-1] if a["ais_eta"].notna().any() else None
    ts = pd.Timestamp(last["ts"]).to_pydatetime() if pd.notna(last["ts"]) else None
    age = (now - ts).total_seconds() / 60 if ts else float("nan")
    fresh = "NO TIMESTAMP" if ts is None else ("FRESH" if age <= stale_after_min else "STALE")
    out = ShipPosition(True, "", key, str(last.get("name") or ""), float(last.get("lat", np.nan)),
                       float(last.get("lon", np.nan)), ts, age, fresh, float(last.get("sog_kn", np.nan)),
                       str((stat if stat is not None else last).get("destination") or ""),
                       str(last.get("nav_status") or ""),
                       pd.Timestamp(stat["ais_eta"]).to_pydatetime() if stat is not None else None,
                       source=str(last.get("source") or ""))
    if out.reported_eta is not None and ts is not None and out.reported_eta < ts - pd.Timedelta(days=180):
        out.reported_eta = out.reported_eta.replace(year=out.reported_eta.year + 1)   # AIS ETA carries no year
    can_route = (gs is not None and getattr(gs, "crs", "") == "lonlat" and getattr(gs, "verified", False)
                 and any(z.zone_type == "ANCHORAGE" for z in gs.zones) and np.isfinite(out.lat))
    if can_route:
        d = float(gs.distance_to("ANCHORAGE", np.array([out.lat]), np.array([out.lon]))[0])
        out.distance_km = d
        if d == 0:
            out.computed_eta, out.eta_basis = ts, "already inside the verified anchorage geofence"
        elif np.isfinite(out.sog_kn) and out.sog_kn >= 3 and ts is not None:
            out.computed_eta = ts + pd.Timedelta(hours=d / (out.sog_kn * 1.852))
            out.eta_basis = (f"{d:,.0f} km straight-line to the verified anchorage at {out.sog_kn:.1f} kn "
                             "(a lower bound: the sea route is longer)")
    if out.computed_eta is not None and fresh == "FRESH":
        out.eta = out.computed_eta
    elif out.reported_eta is not None:
        out.eta, out.eta_basis = out.reported_eta, "ETA reported by the ship in its AIS message"
    if fresh != "FRESH":
        out.message = (f"Last position is {age / 60:,.1f} h old - shown as STALE, not as a live position."
                       if ts else "Position has no timestamp - it cannot be treated as live.")
    return out


# ----------------------------------------------------------------------------- 3. plant data
@dataclass
class PlantFeed:
    configured: bool
    ok: bool
    data: Optional[pd.DataFrame] = None
    message: str = ""
    source: str = ""
    as_of: Optional[datetime] = None
    freshness: str = ""
    warnings: list = field(default_factory=list)


def _read(src: str) -> pd.DataFrame:
    if src.lower().startswith(("http://", "https://")):
        req = urllib.request.Request(src, headers={"User-Agent": "demurrage-dss/2.3"})
        tok = secret("PLANT_API_TOKEN")
        if tok:
            req.add_header("Authorization", f"Bearer {tok}")
        with urllib.request.urlopen(req, timeout=20) as r:
            raw, ctype = r.read(), r.headers.get("Content-Type", "")
    else:
        with open(src, "rb") as fh:
            raw, ctype = fh.read(), ""
    txt = raw.decode("utf-8-sig")
    if "json" in ctype or txt.lstrip().startswith(("[", "{")):
        obj = json.loads(txt)
        if isinstance(obj, dict):
            obj = obj.get("data") or obj.get("rows") or obj.get("items") or [obj]
        return pd.DataFrame(obj)
    return pd.read_csv(io.StringIO(txt))


def _short(src: str) -> str:
    return src.split("?")[0][-60:]


def gauging(now: datetime) -> PlantFeed:
    src = secret("PLANT_GAUGING_SOURCE")
    if not src:
        return PlantFeed(False, False, message="Not configured (set PLANT_GAUGING_SOURCE in secrets)")
    try:
        df = _read(src)
    except Exception as e:
        return PlantFeed(True, False, message=f"Gauging feed unreachable: {e}", source=_short(src))
    df.columns = [c.strip().lower() for c in df.columns]
    if not {"id", "inv0_t"} <= set(df.columns):
        return PlantFeed(True, False, message="Gauging feed needs columns id, inv0_t", source=_short(src))
    df["id"] = df["id"].astype(str)
    df["inv0_t"] = pd.to_numeric(df["inv0_t"], errors="coerce")
    as_of, fresh = None, "NO TIMESTAMP"
    if "ts" in df:
        t = pd.to_datetime(df["ts"], errors="coerce", utc=True).dt.tz_convert(None)
        if t.notna().any():
            as_of = t.max().to_pydatetime()
            lim = float(secret("PLANT_STALE_AFTER_MIN") or 360)
            fresh = "FRESH" if (now - as_of).total_seconds() / 60 <= lim else "STALE"
    return PlantFeed(True, True, df[["id", "inv0_t"]].dropna(), f"{len(df)} tank levels", _short(src), as_of, fresh)


def crude_plan(day0: date) -> PlantFeed:
    src = secret("PIMS_PLAN_SOURCE")
    if not src:
        return PlantFeed(False, False, message="Not configured (set PIMS_PLAN_SOURCE in secrets)")
    try:
        df = _read(src)
    except Exception as e:
        return PlantFeed(True, False, message=f"Crude plan feed unreachable: {e}", source=_short(src))
    cols = {c: c.strip() for c in df.columns}
    df = df.rename(columns=cols)
    low = {c.lower(): c for c in df.columns}
    if "day" not in low and "date" in low:
        d = pd.to_datetime(df[low["date"]], errors="coerce")
        df["day"] = (d - pd.Timestamp(day0)).dt.days
    elif "day" in low:
        df["day"] = pd.to_numeric(df[low["day"]], errors="coerce")
    else:
        return PlantFeed(True, False, message="Crude plan feed needs a day or date column", source=_short(src))
    for g in ("LS", "MS", "HS"):
        c = low.get(f"{g.lower()}_tpd")
        df[f"{g}_tpd"] = pd.to_numeric(df[c], errors="coerce") if c else np.nan
    df = df.dropna(subset=["day"])
    return PlantFeed(True, True, df[["day", "LS_tpd", "MS_tpd", "HS_tpd"]], f"{len(df)} plan days", _short(src),
                     freshness="PLAN")
