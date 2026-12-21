"""Orchestration: terminal state at an 'as-of' time + models + weather -> Monte Carlo berth schedule.

Input state table (one row per vessel; upload or synthetic):
  vessel_id, name, cargo_category, vessel_class, loa_m, beam_m, draft_m, dwt_t, cargo_t, owner,
  status (berthed | waiting | expected), berth_id + all_fast (berthed), arrival (waiting),
  ais_eta (expected), optional: progress (0-1), rate_tph, laycan_end, ready (documents complete)
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import compat
from .config import Terminal
from .models import ETAModel, ServiceModel, remaining_occupancy
from .queue_sim import SimBerth, SimResult, SimVessel, simulate, summary
from .synthetic import CLASSES
from .weather import allowed_matrix
from . import tide as TIDE

STATE_COLUMNS = ["vessel_id", "name", "cargo_category", "vessel_class", "loa_m", "beam_m", "draft_m", "dwt_t", "cargo_t",
                 "owner", "status", "berth_id", "all_fast", "arrival", "ais_eta", "progress", "rate_tph", "laycan_end", "mmsi"]
ANNOUNCE_H = {"CRUDE": 120, "POL_PRODUCT": 72, "OTHER_LIQUID": 72}


@dataclass
class Snapshot:
    as_of: datetime
    vessels: pd.DataFrame
    source: str
    truth: Optional[pd.DataFrame] = None       # synthetic only: what actually happened (for validation)


@dataclass
class Models:
    service: ServiceModel
    eta: ETAModel
    history: pd.DataFrame
    rates_per_h: Dict[str, float]
    docs: Dict[str, np.ndarray]
    pilot: np.ndarray
    hist_wait_by_month: Dict[tuple, float] = field(default_factory=dict)


def fit_models(history: pd.DataFrame) -> Models:
    h = history.copy()
    span_h = max((h["arrival"].max() - h["arrival"].min()).total_seconds() / 3600, 1)
    last = h[h["arrival"] >= h["arrival"].max() - pd.Timedelta(days=365)]
    span_last = max((last["arrival"].max() - last["arrival"].min()).total_seconds() / 3600, 1)
    rates = (last.groupby("vessel_class").size() / span_last).to_dict()
    docs = {c: g["docs_h"].dropna().to_numpy() for c, g in h.groupby("cargo_category")} if "docs_h" in h else {}
    pilot = h["pilot_h"].dropna().to_numpy() if "pilot_h" in h else np.zeros(1)
    hw = h.assign(m=h["arrival"].dt.month).groupby(["cargo_category", "m"])["wait_h"].mean().to_dict()
    return Models(ServiceModel.fit(h), ETAModel.fit(h), h, rates, docs, pilot if len(pilot) else np.zeros(1), hw)


def snapshot_from_world(world) -> Snapshot:
    a = world.as_of
    s = world.state.copy()
    st = np.where(s["arrival"] > a, "expected", np.where(s["start"] > a, "waiting",
                                                        np.where(s["release"] > a, "berthed", "gone")))
    s["status"] = st
    s = s[s["status"] != "gone"].copy()
    lead = (s["arrival"] - a).dt.total_seconds() / 3600
    announced = lead <= s["cargo_category"].map(ANNOUNCE_H).fillna(72)
    s = s[(s["status"] != "expected") | announced].copy()
    s.loc[s["status"] != "berthed", "berth_id"] = None
    s.loc[s["status"] != "berthed", "all_fast"] = pd.NaT
    s.loc[s["status"] == "expected", "arrival"] = pd.NaT
    for c in ("progress", "rate_tph", "laycan_end"):
        s[c] = np.nan
    truth = world.state.copy()
    return Snapshot(a, s[STATE_COLUMNS].reset_index(drop=True), "SYNTHETIC demonstration state", truth)


def snapshot_from_table(df: pd.DataFrame, as_of: datetime, source: str) -> Snapshot:
    missing = [c for c in ("vessel_id", "cargo_category", "status") if c not in df.columns]
    if missing:
        raise ValueError(f"State table needs columns {missing}")
    d = df.copy()
    for c in STATE_COLUMNS:
        if c not in d.columns:
            d[c] = np.nan
    for c in ("all_fast", "arrival", "ais_eta", "laycan_end"):
        d[c] = pd.to_datetime(d[c], errors="coerce")
    d["status"] = d["status"].str.lower().str.strip()
    bad = d[~d["status"].isin(["berthed", "waiting", "expected"])]
    if len(bad):
        raise ValueError(f"status must be berthed / waiting / expected (rows {list(bad.index[:5])})")
    if d.loc[d.status == "berthed", "berth_id"].isna().any() or d.loc[d.status == "berthed", "all_fast"].isna().any():
        raise ValueError("Berthed vessels need berth_id and all_fast")
    if d.loc[d.status == "expected", "ais_eta"].isna().any():
        raise ValueError("Expected vessels need ais_eta")
    return Snapshot(as_of, d[STATE_COLUMNS], source)


def _rng(seed: int, key: str):
    h = int(hashlib.md5(f"{seed}:{key}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng(h)


def focus_vessel(vclass: str, cargo_t: float, eta: datetime, overrides: Optional[dict] = None) -> dict:
    """The sidebar ship. Arrival draft defaults to a typical laden draft (Aframax 14.0 m, Suezmax 16.0 m) - an
    assumption the user should replace with the ship's actual arrival draft (Tide & draft screen)."""
    cls = "Crude Suezmax" if vclass.lower().startswith("suez") else "Crude Aframax"
    cat, loa, beam, dr, dwt, *_ = CLASSES[cls]
    v = dict(vessel_id="YOUR-VESSEL", name="Your vessel (sidebar)", cargo_category=cat, vessel_class=cls, loa_m=loa,
             beam_m=beam, draft_m=14.0 if cls == "Crude Aframax" else 16.0, dwt_t=dwt, cargo_t=cargo_t, owner="HPCL",
             status="expected", berth_id=None, all_fast=pd.NaT, arrival=pd.NaT, ais_eta=pd.Timestamp(eta),
             progress=np.nan, rate_tph=np.nan, laycan_end=pd.NaT)
    v.update(overrides or {})
    return v


@dataclass
class Scenario:
    name: str = "As planned"
    eta_shift_h: Dict[str, float] = field(default_factory=dict)
    forced_berth: Dict[str, str] = field(default_factory=dict)
    outages: List[tuple] = field(default_factory=list)          # (berth, start_h, end_h) relative to as-of
    service_factor: Dict[str, float] = field(default_factory=dict)   # berth_id or vessel_id -> multiplier
    weather: str = "forecast"                                    # forecast | clear | closure
    closure: tuple = (0, 0)                                      # hours (start, end) for weather == closure
    extra_arrivals: int = 0                                      # extra unplanned vessels in the next 48 h
    hold_until_h: Dict[str, float] = field(default_factory=dict)
    docs_ready: List[str] = field(default_factory=list)          # vessels whose documents are prepared in advance
    use_unannounced: bool = True
    ignore_tide: bool = False                                    # counterfactual: no tidal restriction


@dataclass
class Run:
    res: SimResult
    meta: pd.DataFrame
    snapshot: Snapshot
    scenario: Scenario
    eta_offsets: Dict[str, np.ndarray]


def tide_needs(v: dict, elig: List[str], terminal: Terminal) -> Dict[str, float]:
    """Tide (m above CD) each eligible berth needs for this vessel's draft (only restricted berths listed)."""
    tc = terminal.tide or {}
    bt = terminal.berths.set_index("berth_id")
    out = {}
    for b in elig:
        dep = bt.loc[b].get("approach_depth_cd_m") if "approach_depth_cd_m" in bt.columns else None
        need = TIDE.required_tide(v.get("draft_m"), dep, tc.get("ukc_fraction_of_draft", 0.10), tc.get("ukc_min_m", 1.0))
        if np.isfinite(need):
            out[b] = need
    return out


def build_and_run(snap: Snapshot, terminal: Terminal, models: Models, wx: Optional[pd.DataFrame],
                  focus: Optional[dict] = None, n: int = 400, seed: int = 11, H: int = 288,
                  sc: Optional[Scenario] = None, tide_series=None) -> Run:
    sc = sc or Scenario()
    if tide_series is None and wx is not None:
        tide_series = wx.attrs.get("tide")          # tide travels with the weather table
    a = snap.as_of
    m = terminal.marine
    table = snap.vessels.copy()
    if focus is not None:
        table = pd.concat([table, pd.DataFrame([focus])], ignore_index=True)
    vessels, metas, offsets = [], [], {}
    berth_free = {b: np.zeros(n) for b in terminal.berth_ids}
    occupant = {b: None for b in terminal.berth_ids}
    occ_name = {b: None for b in terminal.berth_ids}
    for v in table.to_dict("records"):
        vid = str(v["vessel_id"])
        rng = _rng(seed, vid)
        elig = compat.eligible_berths(v, terminal)
        if vid in sc.forced_berth:
            elig = [sc.forced_berth[vid]] if sc.forced_berth[vid] in elig else []
        fac = sc.service_factor.get(vid, 1.0)
        if v["status"] == "berthed":
            el = (a - pd.Timestamp(v["all_fast"])).total_seconds() / 3600
            rem = remaining_occupancy(models.service, v, el, n, rng, progress=None if pd.isna(v.get("progress")) else float(v["progress"]),
                                      rate_tph=None if pd.isna(v.get("rate_tph")) else float(v["rate_tph"]),
                                      unberth_h=m["unberthing_after_hoses_off_h"])
            b = v["berth_id"]
            if b in berth_free:
                berth_free[b] = rem["release"] * sc.service_factor.get(b, 1.0) * fac
                occupant[b] = vid
                occ_name[b] = str(v.get("name") or vid)
            metas.append(dict(vessel_id=vid, name=v.get("name"), category=v["cargo_category"], status="berthed",
                              berth_id=b, owner=v.get("owner"), eligible=", ".join(elig), elapsed_h=el,
                              release_p10=np.percentile(berth_free.get(b, rem["release"]), 10),
                              release_p50=np.percentile(berth_free.get(b, rem["release"]), 50),
                              release_p90=np.percentile(berth_free.get(b, rem["release"]), 90),
                              cargo_end_p50=np.percentile(rem["cargo_end"], 50),
                              hoses_off_p50=np.percentile(rem["hoses_off"], 50), release_basis=rem["basis"]))
            continue
        if v["status"] == "waiting":
            arr = np.full(n, (pd.Timestamp(v["arrival"]) - a).total_seconds() / 3600)
            off = None
        else:
            lead = (pd.Timestamp(v["ais_eta"]) - a).total_seconds() / 3600
            off = models.eta.sample_arrival_offsets(max(lead, 0), v["cargo_category"], pd.Timestamp(v["ais_eta"]).month, n, rng)
            arr = lead + off + sc.eta_shift_h.get(vid, 0.0)
            offsets[vid] = off
        dpool = models.docs.get(v["cargo_category"], np.array([1.5]))
        docs = rng.choice(dpool, n) if len(dpool) else np.full(n, 1.5)
        if vid in sc.docs_ready:
            docs = np.minimum(docs, np.median(dpool) if len(dpool) else 1.0)
        if v["status"] == "waiting" and not pd.isna(v.get("ready", np.nan)):
            docs = np.full(n, max(0.0, (pd.Timestamp(v["ready"]) - pd.Timestamp(v["arrival"])).total_seconds() / 3600))
        service = models.service.sample(v, n, rng, when=a) * fac
        for b in elig:
            if b in sc.service_factor and len(elig) == 1:
                service = service * sc.service_factor[b]
        pilot = rng.choice(models.pilot, n)
        vessels.append(SimVessel(vid, str(v.get("name")), v["cargo_category"],
                                 terminal.rules["priority_classes"].get(v["cargo_category"], 9), elig, arr, docs, service,
                                 pilot, kind=v["status"], hpcl=str(v.get("owner")) == "HPCL",
                                 not_before=sc.hold_until_h.get(vid, -np.inf), cargo_t=float(v.get("cargo_t") or np.nan),
                                 meta=v, min_tide=tide_needs(v, elig, terminal)))
        metas.append(dict(vessel_id=vid, name=v.get("name"), category=v["cargo_category"], status=v["status"],
                          berth_id=None, owner=v.get("owner"), eligible=", ".join(elig) or "NONE",
                          ais_eta=v.get("ais_eta"), arrival=v.get("arrival"),
                          pred_arrival_h_p50=float(np.median(arr)), laycan_end=v.get("laycan_end")))
    # unannounced arrivals (placeholders drawn from recent arrival rates) - synthetic by construction, labelled
    if sc.use_unannounced:
        urng = _rng(seed, "unannounced")
        for cls, lam in models.rates_per_h.items():
            if cls not in CLASSES:
                continue
            cat, loa, beam, dr, dwt, cg, *_ = CLASSES[cls]
            lo = ANNOUNCE_H.get(cat, 72)
            counts = urng.poisson(lam * max(H - lo, 0), n)
            K = int(counts.max()) if len(counts) else 0
            proto = dict(cargo_category=cat, loa_m=loa, beam_m=beam, draft_m=float(np.mean(dr)), dwt_t=dwt,
                         cargo_t=float(np.mean(cg)))
            elig = compat.eligible_berths(proto, terminal)
            for k in range(K):
                arr = np.where(k < counts, urng.uniform(lo, H, n), np.inf)
                docs = urng.choice(models.docs.get(cat, np.array([1.5])), n)
                svc = models.service.sample(proto, n, urng, when=a)
                vessels.append(SimVessel(f"UNANN-{cls}-{k}", f"Unannounced {cls}", cat,
                                         terminal.rules["priority_classes"].get(cat, 9), elig, arr, docs, svc,
                                         urng.choice(models.pilot, n), kind="unannounced", cargo_t=proto["cargo_t"],
                                         min_tide=tide_needs(proto, elig, terminal)))
    # extra unplanned arrivals within 48 h (scenario: arrival bunching)
    xr = _rng(seed, "extra")
    for k in range(sc.extra_arrivals):
        proto = dict(cargo_category="POL_PRODUCT", loa_m=183.0, beam_m=32.2, draft_m=10.2, dwt_t=50_000, cargo_t=36_000)
        elig = compat.eligible_berths(proto, terminal)
        vessels.append(SimVessel(f"EXTRA-{k}", f"Extra arrival {k + 1}", "POL_PRODUCT", 2, elig, xr.uniform(0, 48, n),
                                 xr.choice(models.docs.get("POL_PRODUCT", np.array([1.5])), n),
                                 models.service.sample(proto, n, xr, when=a), xr.choice(models.pilot, n), kind="scenario"))
    berths = []
    bt = terminal.berths.set_index("berth_id")
    for b in terminal.berth_ids:
        mt = [(s, e) for (bb, s, e) in sc.outages if bb == b] + terminal.maintenance.get(b, [])
        size = bt.loc[b, "max_dwt_t"]
        berths.append(SimBerth(b, berth_free[b], occupant[b], mt, float(size) if pd.notna(size) else 1e9, occ_name[b]))
    wrng = _rng(seed, "weather")
    if sc.weather == "clear":
        allowed = np.ones((n, H), bool)
    else:
        allowed = allowed_matrix(wx, m, a, H, n, wrng, a.month in (6, 7, 8, 9))
        if sc.weather == "closure":
            s0, s1 = int(max(sc.closure[0], 0)), int(min(sc.closure[1], H))
            allowed[:, s0:s1] = False
    tmat = None if (sc.ignore_tide or tide_series is None) else TIDE.matrix(tide_series, n, H, _rng(seed, "tide"))
    res = simulate(vessels, berths, allowed, shift_h=m["shift_anchorage_to_berth_h"],
                   unberth_h=m["unberthing_after_hoses_off_h"], use_priority=terminal.rules.get("use_priority", True),
                   tide=tmat)
    return Run(res, pd.DataFrame(metas), snap, sc, offsets)


def vessel_table(run: Run) -> pd.DataFrame:
    """Waiting-time prediction for every announced / waiting vessel."""
    rows = []
    a = run.snapshot.as_of
    for v in run.res.vessels:
        if v.kind in ("unannounced",):
            continue
        s = summary(run.res, v.vid)
        comp = s["components"]
        reasons = sorted(((k, x) for k, x in comp.items() if x > 0.25), key=lambda kv: -kv[1])
        i = run.res.vessel_index(v.vid)
        rows.append(dict(vessel_id=v.vid, name=v.name, category=v.category, status=v.kind, owner=v.meta.get("owner"),
                         eligible=", ".join(v.eligible) or "NONE",
                         ais_eta=v.meta.get("ais_eta"), pred_arrival=a + timedelta(hours=float(np.nanmedian(v.arrival))),
                         likely_berth=max(s["berth_shares"], key=s["berth_shares"].get) if s["berth_shares"] else None,
                         berth_share=max(s["berth_shares"].values()) if s["berth_shares"] else np.nan,
                         queue_position=float(np.nanmedian(_queue_pos(run.res, i))),
                         pred_berthing=a + timedelta(hours=s["berthing_p50"]),
                         waited_so_far_h=float(max(0.0, -np.nanmedian(v.arrival))),
                         remaining_p50=float(np.nanmedian(run.res.arrays["start"][:, i] - np.maximum(run.res.arrays["arrival"][:, i], 0))),
                         wait_p10=s["p10"], wait_p50=s["p50"], wait_p90=s["p90"], p_gt12=s["p_gt12"],
                         p_gt24=s["p_gt24"], p_gt48=s["p_gt48"], reasons=reasons, se=s["se_mean"]))
    return pd.DataFrame(rows)


def _queue_pos(res: SimResult, i: int) -> np.ndarray:
    """1 + number of vessels sharing a berth with vessel i that start before it, per replay."""
    st = res.arrays["start"]
    share = np.array([bool(set(v.eligible) & set(res.vessels[i].eligible)) for v in res.vessels])
    arr_i = res.arrays["arrival"][:, i][:, None]
    ahead = (st < st[:, i][:, None]) & (st >= arr_i) & share[None, :]
    ahead[:, i] = False
    return 1 + ahead.sum(1)
