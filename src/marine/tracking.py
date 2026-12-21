"""Vessel movement classification from AIS tracks: zone entry / exit with hysteresis, dwell time and status.

A vessel is NOT called 'waiting for berth' just because it is stationary. That label needs: inside an anchorage zone,
stationary for the minimum dwell, arrived from outside (not already berthed on this visit), and evidence of demand for
the terminal (destination text or a port-call record). Every status says whether it is AIS-inferred or confirmed by
operational records.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional, Set

import numpy as np
import pandas as pd

from .geo import GeofenceSet

DEST_PATTERN = re.compile(r"MUMBAI|BOMBAY|INBOM|JAWAHAR|BUTCHER|\bJD\s?\d|\bJNPT?\b", re.I)
STATUS_ORDER = ["APPROACHING", "ENTERING PORT", "IN CHANNEL", "MANOEUVRING", "AT ANCHORAGE", "WAITING FOR BERTH",
                "AT BERTH", "CARGO OPERATIONS (confirmed)", "OPERATIONS COMPLETED (confirmed)", "DEPARTING",
                "STATIONARY OUTSIDE ZONES", "IN TRANSIT (not for this terminal)", "OUTSIDE PORT", "LEFT PORT LIMITS", "UNKNOWN"]
SYMBOL = {"APPROACHING": "approaching", "ENTERING PORT": "approaching", "IN CHANNEL": "approaching",
          "MANOEUVRING": "approaching", "AT ANCHORAGE": "waiting", "WAITING FOR BERTH": "waiting",
          "AT BERTH": "berthed", "CARGO OPERATIONS (confirmed)": "berthed",
          "OPERATIONS COMPLETED (confirmed)": "berthed", "DEPARTING": "departing", "LEFT PORT LIMITS": "departing",
          "STATIONARY OUTSIDE ZONES": "uncertain", "OUTSIDE PORT": "uncertain",
          "IN TRANSIT (not for this terminal)": "uncertain", "UNKNOWN": "uncertain"}


def _coords(df: pd.DataFrame, gs: GeofenceSet):
    return (df["x_km"].to_numpy(), df["y_km"].to_numpy()) if gs.crs == "local_km" else \
        (df["lat"].to_numpy(), df["lon"].to_numpy())


def smooth_zones(track: pd.DataFrame, min_dwell_min: float = 10.0, min_points: int = 2) -> pd.Series:
    """Hysteresis: a new zone replaces the current one only after it has been seen for `min_points` consecutive
    reports spanning at least `min_dwell_min` minutes. Single GPS jumps across a boundary are ignored."""
    zones = track["zone_type"].tolist()
    ts = track["ts"].tolist()
    cur = zones[0] if zones else None
    out, cand, cand_start, cand_n = [], None, None, 0
    for z, t in zip(zones, ts):
        if z == cur:
            cand, cand_n = None, 0
        elif z == cand:
            cand_n += 1
            if cand_n >= min_points and (t - cand_start).total_seconds() / 60 >= min_dwell_min:
                cur, cand, cand_n = z, None, 0
        else:
            cand, cand_start, cand_n = z, t, 1
        out.append(cur)
    return pd.Series(out, index=track.index)


def zone_events(track: pd.DataFrame) -> pd.DataFrame:
    """Entry / exit events and dwell from the smoothed zone sequence of one vessel."""
    ev = []
    z = track["zone_smooth"].tolist()
    ts = track["ts"].tolist()
    start = 0
    for i in range(1, len(z) + 1):
        if i == len(z) or z[i] != z[start]:
            ev.append(dict(mmsi=track["mmsi"].iloc[0], zone_type=z[start], berth_id=track["berth_id"].iloc[start],
                           entry=ts[start], exit=ts[i] if i < len(z) else pd.NaT,
                           dwell_h=((ts[i] if i < len(z) else ts[-1]) - ts[start]).total_seconds() / 3600,
                           open=i == len(z), basis="AIS-inferred"))
            start = i
    return pd.DataFrame(ev)


def classify_tracks(ais: pd.DataFrame, gs: GeofenceSet, *, min_dwell_min: float = 10.0,
                    anchored_kn: float = 1.0, anchor_dwell_h: float = 0.5, moving_kn: float = 3.0,
                    confirmed_cargo: Optional[Set] = None, confirmed_done: Optional[Set] = None,
                    known_demand: Optional[Set] = None, now=None, stale_after_min: float = 30.0):
    """Return (latest status per vessel, zone events). confirmed_* / known_demand are sets of MMSI from operational
    records (berth allocation, discharge progress, port-call list)."""
    confirmed_cargo, confirmed_done = confirmed_cargo or set(), confirmed_done or set()
    known_demand = known_demand or set()
    if ais.empty or not gs.zones:
        return pd.DataFrame(), pd.DataFrame()
    df = ais.sort_values(["mmsi", "ts"]).reset_index(drop=True)
    a, b = _coords(df, gs)
    z = gs.classify(a, b)
    df["zone_type"], df["berth_id"] = z["zone_type"].values, z["berth_id"].values
    port_dist = np.minimum.reduce([gs.distance_to(t, a, b) for t in ("PORT_AREA", "ANCHORAGE", "BERTH")])
    df["dist_port_km"] = port_dist
    statuses, events = [], []
    for mmsi, tr in df.groupby("mmsi", sort=False):
        tr = tr.copy()
        tr["zone_smooth"] = smooth_zones(tr, min_dwell_min)
        tr.loc[tr["zone_smooth"] != "BERTH", "berth_id"] = None
        ev = zone_events(tr)
        events.append(ev)
        last = tr.iloc[-1]
        zs = last["zone_smooth"]
        sog = last["sog_kn"] if pd.notna(last["sog_kn"]) else np.nan
        dwell = ev.iloc[-1]["dwell_h"] if len(ev) else 0.0
        was_berthed = (ev["zone_type"] == "BERTH").any() and zs != "BERTH"
        demand = bool(DEST_PATTERN.search(str(last.get("destination") or ""))) or mmsi in known_demand
        closing = len(tr) >= 2 and tr["dist_port_km"].iloc[-1] < tr["dist_port_km"].iloc[max(0, len(tr) - 4)] - 0.2
        stationary = pd.notna(sog) and sog < anchored_kn
        reasons = [f"zone {zs}", f"SOG {sog:.1f} kn" if pd.notna(sog) else "SOG missing", f"dwell {dwell:.1f} h"]
        if zs == "BERTH":
            s = "AT BERTH"
            if mmsi in confirmed_done:
                s = "OPERATIONS COMPLETED (confirmed)"
            elif mmsi in confirmed_cargo:
                s = "CARGO OPERATIONS (confirmed)"
        elif zs == "ANCHORAGE":
            if not stationary and pd.notna(sog) and sog >= moving_kn:
                s = "DEPARTING" if was_berthed else "APPROACHING"
                reasons.append("moving through the anchorage, not waiting")
            elif stationary and dwell >= anchor_dwell_h and not was_berthed and demand:
                s = "WAITING FOR BERTH"
                reasons.append("destination / port call shows demand for this terminal")
            else:
                s = "AT ANCHORAGE"
                if not demand:
                    reasons.append("no evidence of berth demand (destination / port call) - not counted in the queue")
                if was_berthed:
                    reasons.append("already berthed on this visit")
        elif zs in ("CHANNEL", "MANOEUVRING"):
            s = "DEPARTING" if was_berthed else ("IN CHANNEL" if zs == "CHANNEL" else "MANOEUVRING")
        elif zs in ("PORT_AREA", "WAITING", "SPM"):
            if stationary and dwell >= anchor_dwell_h:
                s = "STATIONARY OUTSIDE ZONES"
                reasons.append("stationary inside port limits but outside any anchorage - check position / zones")
            elif was_berthed:
                s = "DEPARTING"
            elif not demand and pd.notna(sog) and sog >= moving_kn:
                s = "IN TRANSIT (not for this terminal)"
                reasons.append("moving through port limits; destination does not name this port")
            else:
                s = "ENTERING PORT"
        else:   # outside all zones
            if (ev["zone_type"].isin(["BERTH", "ANCHORAGE", "PORT_AREA"])).any():
                s = "LEFT PORT LIMITS"
            elif closing and demand and (pd.isna(sog) or sog >= moving_kn):
                s = "APPROACHING"
            elif stationary:
                s = "STATIONARY OUTSIDE ZONES"
            else:
                s = "OUTSIDE PORT"
                if closing and not demand:
                    reasons.append("closing on the port but destination does not name it")
        stale = now is not None and (now - last["ts"]).total_seconds() / 60 > stale_after_min
        sym = SYMBOL.get(s, "uncertain")
        if stale:
            reasons.append(f"last report {(now - last['ts']).total_seconds() / 3600:.1f} h old - position not live")
            s, sym = s + " (STALE)", "uncertain"
        statuses.append(dict(mmsi=mmsi, name=last.get("name"), imo=last.get("imo"), status=s, symbol=sym,
                             zone=zs, berth_id=last["berth_id"], sog_kn=sog, dwell_h=round(dwell, 2),
                             dist_port_km=round(float(last["dist_port_km"]), 2), last_ts=last["ts"],
                             destination=last.get("destination"), basis="confirmed" if "confirmed" in s else "AIS-inferred",
                             reasoning="; ".join(reasons)))
    return pd.DataFrame(statuses), (pd.concat(events, ignore_index=True) if events else pd.DataFrame())
