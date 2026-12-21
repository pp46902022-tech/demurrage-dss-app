"""SYNTHETIC demonstration data for the Jawahar Dweep module - clearly labelled, never presented as real.

Generates (1) two years of port calls by running the berth scheduler over a synthetic arrival stream, (2) the state
of the terminal at an 'as-of' time (berthed, waiting and expected vessels), (3) AIS-like tracks on the SYNTHETIC
SCHEMATIC frame (km, not latitude / longitude) including the awkward cases the classifier must handle, and (4) a
synthetic 7-day marine forecast. Vessel names start with 'SYN-', MMSIs start with 999 (no real country code) and no
IMO numbers are generated.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict

import numpy as np
import pandas as pd

from . import compat
from .config import Terminal
from .queue_sim import COMPONENTS, SimBerth, SimVessel, simulate
from . import tide as TIDE

LABEL = "SYNTHETIC - demonstration data, not Mumbai Port or HPCL records"

# class: (category, loa, beam, draft range, dwt, cargo range t, pump rate range t/h or service range h, monthly rate)
CLASSES = {
    "Crude Aframax":      ("CRUDE", 245.0, 42.0, (10.5, 12.5), 110_000, (75_000, 95_000), (3_500, 5_000), 4.0),
    "Crude Suezmax":      ("CRUDE", 274.0, 48.0, (13.5, 16.5), 158_000, (125_000, 145_000), (4_000, 5_500), 3.5),
    "Crude Panamax":      ("CRUDE", 228.0, 32.2, (10.2, 11.0), 74_000, (55_000, 68_000), (3_000, 4_200), 3.0),
    "Crude VLCC (part)":  ("CRUDE", 333.0, 60.0, (14.0, 16.8), 300_000, (130_000, 150_000), (5_000, 7_000), 0.6),
    "Product MR":         ("POL_PRODUCT", 183.0, 32.2, (9.5, 11.0), 50_000, (30_000, 42_000), (18, 34), 24.0),
    "Product LR1":        ("POL_PRODUCT", 228.0, 32.2, (10.0, 11.0), 75_000, (50_000, 62_000), (26, 42), 6.0),
    "Product GP":         ("POL_PRODUCT", 150.0, 25.0, (7.5, 9.0), 25_000, (12_000, 20_000), (14, 26), 14.0),
    "Chemical/other":     ("OTHER_LIQUID", 145.0, 23.0, (7.8, 9.2), 20_000, (8_000, 15_000), (12, 24), 8.0),
}
MONSOON = (6, 7, 8, 9)


@dataclass
class SyntheticWorld:
    as_of: datetime
    history: pd.DataFrame        # completed calls before as_of
    state: pd.DataFrame          # every call overlapping [as_of - 2d, as_of + 10d] with its true outcome
    weather: pd.DataFrame        # hourly synthetic forecast from as_of (7 days)
    ais: pd.DataFrame            # synthetic AIS tracks (schematic km frame)
    label: str = LABEL
    tide_hist: pd.DataFrame = None   # synthetic hourly tide over the history (for the tide back-check)


def _weather_closures(rng, start: datetime, hours: int) -> np.ndarray:
    allowed = np.ones(hours, bool)
    h = 0
    while h < hours:
        t = start + timedelta(hours=h)
        p = 0.012 if t.month in MONSOON else 0.0008            # per-hour chance an episode starts
        if rng.random() < p:
            dur = int(rng.integers(6, 30) if t.month in MONSOON else rng.integers(3, 10))
            allowed[h:h + dur] = False
            h += dur
        h += 1
    return allowed


def _vessel_rows(rng, start: datetime, days: int, terminal: Terminal) -> pd.DataFrame:
    rows = []
    k = 0
    for cls, (cat, loa, beam, dr, dwt, cg, rate, per_month) in CLASSES.items():
        t = 0.0
        while True:
            month = (start + timedelta(hours=t)).month
            lam = per_month / 30.4 / 24 * (0.85 if (month in MONSOON and cat != "CRUDE") else 1.0)
            t += rng.exponential(1 / lam)
            if t > days * 24:
                break
            for burst in range(1 + (rng.random() < 0.12)):          # occasional bunched pair
                k += 1
                cargo = float(rng.uniform(*cg))
                if cat == "CRUDE":
                    pump = cargo / rng.uniform(*rate)
                    service = 3.0 + pump + 2.0 + rng.lognormal(0.3, 0.9)   # prep + pumping + disconnect + stoppages
                else:
                    service = float(rng.uniform(*rate)) * rng.lognormal(0, 0.15)
                docs = rng.lognormal(np.log(1.5), 0.5) + (rng.uniform(6, 20) if rng.random() < 0.07 else 0)
                pilot = rng.uniform(1, 4) if rng.random() < 0.10 else 0.0
                draft = float(rng.uniform(*dr))
                owner = rng.choice(["HPCL", "BPCL"]) if cat == "CRUDE" else rng.choice(["HPCL", "BPCL", "Other"], p=[.3, .3, .4])
                arr = t + burst * rng.uniform(0.5, 4)
                rows.append(dict(vessel_id=f"SYN-{k:05d}", name=f"SYN-{cls.split()[-1].strip('()').upper()[:6]}-{k:04d}",
                                 vessel_class=cls, cargo_category=cat, loa_m=loa, beam_m=beam, draft_m=round(draft, 1),
                                 dwt_t=dwt, cargo_t=round(cargo, -2), owner=owner, arrival_h=arr, docs_h=docs,
                                 service_h=service, pilot_h=pilot,
                                 priority=terminal.rules["priority_classes"].get(cat, 9),
                                 mmsi=int(999_000_000 + k)))
    df = pd.DataFrame(rows).sort_values("arrival_h").reset_index(drop=True)
    return df


def generate(terminal: Terminal, as_of: datetime, years: float = 2.0, seed: int = 7) -> SyntheticWorld:
    rng = np.random.default_rng(seed)
    start = as_of - timedelta(days=int(365 * years))
    days = int(365 * years) + 12
    vs = _vessel_rows(rng, start, days, terminal)
    vs["eligible"] = [compat.eligible_berths(r, terminal) for r in vs.to_dict("records")]
    vs = vs[vs["eligible"].map(len) > 0].reset_index(drop=True)
    H = days * 24
    allowed = _weather_closures(rng, start, H)[None, :]
    berths = []
    for k, b in enumerate(terminal.berth_ids):
        outages = []
        for y in range(int(np.ceil(years)) + 1):
            s = rng.uniform(0, 365 * 24) + y * 365 * 24
            outages.append((s, s + rng.uniform(36, 96)))
        size = terminal.berths.set_index("berth_id").loc[b, "max_dwt_t"]
        berths.append(SimBerth(b, np.zeros(1), maintenance=outages, rank=float(size) if pd.notna(size) else 1e9))
    from .engine import tide_needs
    sv = [SimVessel(r.vessel_id, r.name, r.cargo_category, int(r.priority), r.eligible, np.array([r.arrival_h]),
                    np.array([r.docs_h]), np.array([r.service_h]), np.array([r.pilot_h]),
                    min_tide=tide_needs(r._asdict(), r.eligible, terminal)) for r in vs.itertuples()]
    m = terminal.marine
    tmodel = TIDE.synthetic_model(as_of - timedelta(days=400))
    times = pd.date_range(start, periods=H, freq="h")
    tide_h = tmodel.predict(times) + np.interp(np.arange(H), np.arange(0, H + 24, 24), rng.normal(0, 0.1, len(range(0, H + 24, 24))))
    res = simulate(sv, berths, allowed, shift_h=m["shift_anchorage_to_berth_h"], unberth_h=m["unberthing_after_hoses_off_h"],
                   use_priority=terminal.rules.get("use_priority", True), tide=tide_h[None, :])
    A = {k: v[0] for k, v in res.arrays.items()}
    for k in ("start", "all_fast", "hoses_off", "release"):
        vs[k + "_hr"] = A[k]
    for k in COMPONENTS:
        vs[k] = A[k]
    vs["berth_id"] = [terminal.berth_ids[int(j)] if np.isfinite(j) else None for j in A["berth"]]
    to_dt = lambda h: start + timedelta(hours=float(h))                                  # noqa: E731
    for k in ("arrival", "start", "all_fast", "hoses_off", "release"):
        col = "arrival_h" if k == "arrival" else k + "_hr"
        vs[k] = [to_dt(h) if np.isfinite(h) else pd.NaT for h in vs[col]]
    vs["ready"] = vs["arrival"] + pd.to_timedelta(vs["docs_h"], unit="h")
    vs["cargo_start"] = vs["all_fast"] + pd.to_timedelta(rng.uniform(2, 4, len(vs)), unit="h")
    vs["cargo_end"] = vs["hoses_off"] - pd.to_timedelta(rng.uniform(1.5, 3, len(vs)), unit="h")
    vs["cargo_end"] = vs[["cargo_end", "cargo_start"]].max(axis=1)
    vs["wait_h"] = (vs["start"] - vs["arrival"]).dt.total_seconds() / 3600
    vs["berth_stay_h"] = (vs["release"] - vs["start"]).dt.total_seconds() / 3600
    vs["service_h"] = (vs["hoses_off"] - vs["all_fast"]).dt.total_seconds() / 3600
    # AIS-reported ETA at a lead of 24-96 h: ships tend to arrive a little late, error grows with lead.
    lead = rng.uniform(24, 96, len(vs))
    err = rng.normal(2.5 + 0.03 * lead, 3 + 0.06 * lead)
    vs["eta_lead_h"] = lead
    vs["ais_eta"] = vs["arrival"] - pd.to_timedelta(err, unit="h")
    vs["synthetic"] = True
    vs = vs.drop(columns=[c for c in vs.columns if c.endswith("_hr")] + ["arrival_h"])
    vs["hs_at_arrival_m"] = np.where(vs["arrival"].dt.month.isin(MONSOON), rng.gamma(4, 0.45, len(vs)), rng.gamma(3, 0.25, len(vs)))
    hist = vs[vs["release"] <= as_of].copy()
    state = vs[(vs["release"] > as_of - timedelta(days=2)) & (vs["arrival"] <= as_of + timedelta(days=10))].copy()
    weather = synthetic_forecast(rng, as_of, allowed[0, int((as_of - start).total_seconds() // 3600):][:24 * 8], terminal)
    ais = synthetic_ais(rng, state, as_of)
    return SyntheticWorld(as_of, hist.reset_index(drop=True), state.reset_index(drop=True), weather, ais,
                          tide_hist=pd.DataFrame(dict(time=times, tide_cd_m=tide_h)))


def synthetic_forecast(rng, as_of: datetime, allowed: np.ndarray, terminal: Terminal) -> pd.DataFrame:
    """Hourly synthetic sea state consistent with the synthetic closure episodes."""
    H = 24 * 7
    m = terminal.marine
    t = [as_of + timedelta(hours=h) for h in range(H)]
    base_hs = 0.7 + 0.25 * np.sin(np.arange(H) / 24 * 2 * np.pi)
    closed = ~allowed[:H] if len(allowed) >= H else np.zeros(H, bool)
    hs = np.where(closed, m["berthing_max_hs_m"] + rng.uniform(0.2, 1.0, H), base_hs + rng.normal(0, 0.1, H))
    wind = np.where(closed, m["berthing_max_wind_kn"] + rng.uniform(1, 10, H), 10 + 5 * rng.random(H))
    return pd.DataFrame(dict(time=t, wave_height_m=hs.clip(0.1), swell_height_m=(hs * 0.6).clip(0.05),
                             wave_period_s=7 + rng.normal(0, 0.5, H), wind_speed_kn=wind,
                             wind_dir_deg=rng.uniform(200, 280, H), current_kn=rng.uniform(0.3, 1.6, H),
                             precip_mm=np.where(closed, rng.gamma(2, 3, H), 0.0), source="SYNTHETIC"))


def synthetic_ais(rng, state: pd.DataFrame, as_of: datetime) -> pd.DataFrame:
    """AIS-like reports for the last 6 hours on the schematic frame, plus deliberate edge cases."""
    rows = []
    times = [as_of - timedelta(minutes=10 * k) for k in range(36, -1, -1)]
    berth_x = {b: 3.6 + i * 0.7 + 0.22 for i, b in enumerate(["JD1", "JD2", "JD3", "JD4", "JD5"])}

    def add(v, xs, ys, sog, nav, dest, stale_h=0.0):
        for t, x, y, s in zip(times, xs, ys, sog):
            if t > as_of - timedelta(hours=stale_h):
                continue
            rows.append(dict(mmsi=v["mmsi"], name=v["name"], vessel_type=v.get("vessel_class", "Tanker"),
                             x_km=x, y_km=y, sog_kn=s, cog_deg=90.0, heading_deg=90.0, nav_status=nav,
                             draught_m=v.get("draft_m"), destination=dest, ts=t, ais_eta=v.get("ais_eta")))
    n = len(times)
    for v in state.to_dict("records"):
        if v["arrival"] <= as_of < v["start"]:                                   # waiting at anchorage
            cx, cy = rng.uniform(-10.5, -5.5), rng.uniform(-5.5, 1.5)
            add(v, cx + rng.normal(0, .03, n), cy + rng.normal(0, .03, n), rng.uniform(0, .4, n), 1, "INBOM JAWAHAR DWEEP")
        elif v["start"] <= as_of < v["release"]:                                  # alongside
            x = berth_x.get(v["berth_id"], 4.0)
            add(v, x + rng.normal(0, .01, n), 0.6 + rng.normal(0, .01, n), rng.uniform(0, .1, n), 5, "MUMBAI")
        elif as_of < v["arrival"] <= as_of + timedelta(hours=10):                 # approaching from the west
            h_to_go = (v["arrival"] - as_of).total_seconds() / 3600
            sog = 10.0
            d_end = -12 - h_to_go * sog * 1.852
            xs = np.linspace(d_end - 6 * sog * 1.852, d_end, n)
            add(v, xs, np.full(n, -1.5) + rng.normal(0, .05, n), np.full(n, sog) + rng.normal(0, .3, n), 0,
                "IN BOM" if rng.random() < .5 else "MUMBAI")
    # Edge cases the classifier must get right (labelled in the name).
    edge = [dict(mmsi=999_900_001, name="SYN-EDGE-TRANSIT", vessel_class="Product tanker"),
            dict(mmsi=999_900_002, name="SYN-EDGE-STATIONARY", vessel_class="Tanker"),
            dict(mmsi=999_900_003, name="SYN-EDGE-WRONGDEST", vessel_class="Tanker"),
            dict(mmsi=999_900_004, name="SYN-EDGE-STALE", vessel_class="Tanker")]
    add(edge[0], np.linspace(-11.5, -4.5, n), np.full(n, -2.0), np.full(n, 9.0), 0, "KANDLA")        # passes through anchorage
    add(edge[1], np.full(n, -2.0) + rng.normal(0, .02, n), np.full(n, 6.0), np.full(n, 0.2), 1, "MUMBAI")  # stopped, not in anchorage
    add(edge[2], np.linspace(-30, -20, n), np.full(n, 1.0), np.full(n, 11.0), 0, "SINGAPORE")            # closing, wrong destination
    add(edge[3], np.full(n, -8.0), np.full(n, 5.0), np.full(n, 0.1), 1, "MUMBAI", stale_h=3.0)            # last report 3 h old
    df = pd.DataFrame(rows)
    df["source"], df["data_class"], df["retrieved_at"] = "SYNTHETIC", "SYNTHETIC", as_of
    df["lat"], df["lon"], df["imo"], df["flag"] = np.nan, np.nan, np.nan, None
    return df
