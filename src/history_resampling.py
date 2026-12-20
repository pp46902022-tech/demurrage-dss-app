"""
HISTORICAL RESAMPLING, ML-MATCHED  (Enhancement 5 - recommended design)
======================================================================
Instead of drawing delays from assumed odds, every Monte Carlo replay is built from delays
that actually happened at the jetty, taken from past voyages that RESEMBLE this one.

    past-delay database  ->  ML similarity weights (per delay group)  ->  600 replays built
    from real delays  ->  this ship's cargo, pumps and contract  ->  contract engine  ->  INR

The "middle path":
  * WAITING delays (berth busy, no tank space, customs, weather at berthing) come as ONE
    PACKAGE from a single past visit, because they tend to occur together.
  * AT-BERTH stoppages (tank-switch durations, shore breakdown, ship pump breakdown, storm,
    strike) are MIXED: each is drawn from its own similar visits, creating new combinations.

ML matching = kernel-weighted nearest neighbours. Every past visit keeps a weight (none is
dropped); visits closer to this ship on the delay group's own drivers get more weight:
  waiting package : congestion index, season (month), planner's ullage view, vessel class
  storm / strike  : season (month)
  shore items     : cargo size
  ship items      : same vessel ID gets extra weight (its own track record)
The kernel width grows until the effective number of visits is at least MIN_ESS, so the
pool never collapses to a handful. Recent years weigh more (half-life HALF_LIFE_YEARS).
Berth waits are scaled to today's congestion index (clipped 0.5x-2x).

Levers keep working: a lever that lowers a delay's probability in OpsParams thins that
delay in the same proportion (e.g. ullage prep 30% -> 8% keeps ~27% of tank-space waits);
levers in hours / t/h / changeover factors apply directly. All random numbers are drawn in
a fixed order, so options are compared on common random numbers.

ON THE BUNDLED SYNTHETIC HISTORY this reproduces the simulator's own assumptions; real
accuracy needs real, cause-coded timesheets (voyage CSV + SOF event CSV).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timedelta
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from . import assumptions as A

H = timedelta(hours=1)
MIN_ESS = 30
HALF_LIFE_YEARS = 2.0
MAX_CHANGEOVERS = 8
B = A.BASELINE  # reference probabilities for lever thinning

VOYAGE_COLUMNS = ["voyage_id", "actual_arrival", "month", "queue_index", "vessel_type", "cargo_t",
                  "ullage_tight_flag", "wait_congestion_h", "wait_ullage_h", "wait_customs_h",
                  "wait_weather_h", "shore_cap_tph"]
EVENT_COLUMNS = ["voyage_id", "cause", "hours"]


@dataclass
class HistoryDB:
    v: pd.DataFrame                  # one row per past voyage, per-cause hours attached
    chg: pd.DataFrame                # one row per tank changeover: voyage index, hours


def load(voyages: pd.DataFrame, events: pd.DataFrame) -> HistoryDB:
    mv = [c for c in VOYAGE_COLUMNS if c not in voyages.columns]
    me = [c for c in EVENT_COLUMNS if c not in events.columns]
    if mv or me:
        raise ValueError("History is missing columns: " + ", ".join(mv + me))
    v = voyages.copy()
    v["actual_arrival"] = pd.to_datetime(v["actual_arrival"])
    v = v.sort_values("actual_arrival").reset_index(drop=True)
    v["vessel_id"] = v["vessel_id"].astype(str) if "vessel_id" in v else ""
    v["tight"] = v["ullage_tight_flag"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    v["suez"] = (v["vessel_type"].astype(str) == "Suezmax").astype(int)
    v["msin"] = np.sin(2 * np.pi * v["month"].astype(float) / 12)
    v["mcos"] = np.cos(2 * np.pi * v["month"].astype(float) / 12)
    v["cargo_kt"] = v["cargo_t"].astype(float) / 1000
    ev = events[events.voyage_id.isin(v.voyage_id)]
    per = ev.pivot_table(index="voyage_id", columns="cause", values="hours", aggfunc="sum").fillna(0.0)
    for c in ["SHORE_BREAKDOWN", "VESSEL_PUMP", "VESSEL_OTHER", "WEATHER_STORM", "STRIKE"]:
        v[c] = v.voyage_id.map(per[c]) if c in per else 0.0
    v[["SHORE_BREAKDOWN", "VESSEL_PUMP", "VESSEL_OTHER", "WEATHER_STORM", "STRIKE"]] = \
        v[["SHORE_BREAKDOWN", "VESSEL_PUMP", "VESSEL_OTHER", "WEATHER_STORM", "STRIKE"]].fillna(0.0)
    idx = {vid: i for i, vid in enumerate(v.voyage_id)}
    chg = ev[ev.cause == "TANK_CHANGEOVER"][["voyage_id", "hours"]].copy()
    chg["vi"] = chg.voyage_id.map(idx)
    if chg.empty:
        chg = pd.DataFrame({"voyage_id": [""], "hours": [1.25], "vi": [0]})
    return HistoryDB(v, chg.reset_index(drop=True))


def _ess(w):
    s = w.sum()
    return 0.0 if s <= 0 else s * s / (w * w).sum()


def _kernel(X: np.ndarray, x0: np.ndarray, base_w: np.ndarray, min_ess: float):
    """Gaussian kernel on standardised features; widen until effective n >= min_ess."""
    if X.shape[1] == 0:
        return base_w / base_w.sum(), _ess(base_w)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    d2 = (((X - x0) / sd) ** 2).sum(axis=1)
    target = min(min_ess, 0.8 * _ess(base_w))
    h = 0.3
    for _ in range(40):
        w = base_w * np.exp(-d2 / (2 * h * h))
        if _ess(w) >= target:
            break
        h *= 1.25
    return w / w.sum(), _ess(w)


@dataclass
class Resampler:
    db: HistoryDB
    w: Dict[str, np.ndarray]
    cdf: Dict[str, np.ndarray]
    ess: Dict[str, float]
    queue_index: float
    busy_rate: float
    token: str = ""
    a: dict = None                     # plain numpy columns for fast per-replay access

    def pick(self, group: str, u: float) -> int:
        return int(min(np.searchsorted(self.cdf[group], u, side="right"), len(self.cdf[group]) - 1))


def prepare(db: HistoryDB, plan, vessel_id: str = "", min_ess: float = MIN_ESS,
            half_life_years: float = HALF_LIFE_YEARS) -> Resampler:
    v = db.v
    age_y = (v.actual_arrival.max() - v.actual_arrival).dt.days.values / 365.25
    rec = 0.5 ** (age_y / half_life_years)
    m = plan.eta.month
    msin, mcos = math.sin(2 * math.pi * m / 12), math.cos(2 * math.pi * m / 12)
    w, ess = {}, {}
    w["wait"], ess["wait"] = _kernel(v[["queue_index", "msin", "mcos", "tight", "suez"]].values.astype(float),
                                     np.array([plan.queue_index, msin, mcos, int(plan.ullage_tight_flag),
                                               int(plan.vessel_class == "Suezmax")]), rec, min_ess)
    w["season"], ess["season"] = _kernel(v[["msin", "mcos"]].values, np.array([msin, mcos]), rec, min_ess)
    w["shore"], ess["shore"] = _kernel(v[["cargo_kt"]].values, np.array([plan.cargo_t / 1000]), rec, min_ess)
    vw = rec * np.where((v.vessel_id == str(vessel_id)) & (str(vessel_id) != ""), 5.0, 1.0)
    w["vessel"], ess["vessel"] = vw / vw.sum(), _ess(vw)
    cw = w["shore"][db.chg.vi.values.astype(int)]
    w["chg"] = cw / cw.sum()
    cdf = {k: np.cumsum(x) for k, x in w.items()}
    busy = float((w["wait"] * (v.wait_congestion_h.values > 0.25)).sum())
    import hashlib
    h = hashlib.sha1()
    h.update(pd.util.hash_pandas_object(v[["voyage_id", "wait_congestion_h", "wait_ullage_h", "shore_cap_tph"]],
                                        index=False).values.tobytes())
    h.update(pd.util.hash_pandas_object(db.chg[["hours"]], index=False).values.tobytes())
    for k in sorted(w):
        h.update(np.round(w[k], 12).tobytes())
    cols = ["wait_congestion_h", "queue_index", "wait_ullage_h", "wait_customs_h", "wait_weather_h", "shore_cap_tph",
            "SHORE_BREAKDOWN", "VESSEL_PUMP", "VESSEL_OTHER", "WEATHER_STORM", "STRIKE"]
    arr = {c: v[c].to_numpy(dtype=float) for c in cols}
    arr["chg_hours"] = db.chg.hours.to_numpy(dtype=float)
    arr["voyage_id"] = v.voyage_id.astype(str).to_numpy()
    return Resampler(db, w, cdf, ess, plan.queue_index, max(busy, 1e-6), token="hist:" + h.hexdigest(), a=arr)


def _keep(prob: float, ref: float, u: float) -> bool:
    return True if ref <= 0 else u < min(1.0, prob / ref)


def simulate(plan, p, rng, R: Resampler):
    """Same output as voyage_model.simulate_voyage, but delays come from history."""
    from .laytime_engine import VoyageSOF, Interval
    v, iv = R.db.v, []
    arr = plan.eta.replace(minute=int(rng.integers(0, 4)) * 15)
    nor = arr + float(rng.uniform(0.25, 1.0)) * H
    fp = nor + float(rng.uniform(1, 8)) * H if rng.random() < p.p_fp_late else nor - 0.5 * H
    u = rng.random(24)                     # fixed-order draws -> common random numbers
    uc = rng.random(2 * MAX_CHANGEOVERS)

    # ---- waiting package from ONE similar past visit --------------------------------
    i = R.pick("wait", u[0])
    t = nor
    cong = float(R.a["wait_congestion_h"][i])
    if cong > 0:
        cong *= float(np.clip(plan.queue_index / max(float(R.a["queue_index"][i]), 1e-6), 0.5, 2.0))
        cong *= p.congestion_coordination_factor
        if p.berth_occupied_override >= 0:          # berth-window lever / driver test
            if u[1] >= min(1.0, p.berth_occupied_override / R.busy_rate):
                cong = 0.0
            elif p.berth_queue_override >= 0:
                cong *= p.berth_queue_override / max(plan.queue_index, 1e-6)
    if cong > 0.25:
        iv.append(Interval("PORT_CONGESTION", t, t + cong * H)); t += cong * H
    if getattr(p, "tank_projection", None) is not None:   # tank wait from the tank plan, not history
        ull = p.tank_projection.sample(u[17])
    else:
        ull = float(R.a["wait_ullage_h"][i])
    if ull > 0 and not _keep(p.p_ullage_not_ready, B.p_ullage_not_ready, u[2]):
        ull = 0.0
    ull = max(0.0, ull - p.ullage_ready_advance_h)
    ullage_short = ull > 0.25
    if ullage_short:
        iv.append(Interval("ULLAGE_NOT_READY", t, t + ull * H)); t += ull * H
    cus = float(R.a["wait_customs_h"][i])
    if cus > 0 and _keep(p.p_customs_delay, B.p_customs_delay, u[3]):
        iv.append(Interval("CUSTOMS_DOCS", t, t + cus * H)); t += cus * H
    wb = float(R.a["wait_weather_h"][i])
    ref_wb = B.p_weather_berthing_monsoon if plan.monsoon else B.p_weather_berthing_other
    pw = p.p_weather_berthing_monsoon if plan.monsoon else p.p_weather_berthing_other
    if wb > 0 and _keep(pw, ref_wb, u[4]):
        iv.append(Interval("WEATHER_BERTHING", t, t + wb * H)); t += wb * H
    t = max(t, nor + 0.5 * H)
    sh = float(p.shifting_h[0] + u[5] * (p.shifting_h[1] - p.shifting_h[0]))
    iv.append(Interval("SHIFTING_ANCH_TO_BERTH", t, t + sh * H)); t += sh * H
    all_fast = t
    prep = p.prep_h[0] + u[6] * (p.prep_h[1] - p.prep_h[0])
    t += max(0.5, prep - p.prep_reduction_h) * H
    dc = t

    # ---- discharge: this ship's cargo and pumps, shore speed from a similar visit ----
    j = R.pick("shore", u[7])
    shore_cap = max(2_000.0, float(R.a["shore_cap_tph"][j])) * p.shore_cap_multiplier + p.shore_cap_add_tph
    v_rate = plan.vessel_pump_rate_tph
    eff = min(v_rate, shore_cap)
    pump_h = plan.cargo_t / eff
    normal_h = plan.cargo_t / v_rate if shore_cap < v_rate else pump_h
    slow_h = pump_h - normal_h
    shore_restricted = shore_cap < v_rate * 0.98

    # ---- at-berth stoppages MIXED across similar visits (fixed slots) ----------------
    n_tanks = max(1, math.ceil(plan.cargo_t / p.tank_ullage_per_tank_t)) + (1 if ullage_short else 0)
    stops = []
    for k in range(MAX_CHANGEOVERS):
        c = R.pick("chg", uc[k])
        d = float(R.a["chg_hours"][c]) * p.changeover_reduction if k < n_tanks - 1 else 0.0
        stops.append(("TANK_CHANGEOVER", d))
    sb = float(R.a["SHORE_BREAKDOWN"][R.pick("shore", u[8])])
    stops.append(("SHORE_BREAKDOWN", sb if _keep(p.p_shore_breakdown, B.p_shore_breakdown, u[9]) else 0.0))
    vk = R.pick("vessel", u[10])
    vb = float(R.a["VESSEL_PUMP"][vk] + R.a["VESSEL_OTHER"][vk])
    stops.append(("VESSEL_PUMP", vb if _keep(p.p_vessel_pump_breakdown, B.p_vessel_pump_breakdown, u[11]) else 0.0))
    st_ = float(R.a["WEATHER_STORM"][R.pick("season", u[12])])
    ref_s = B.p_storm_monsoon if plan.monsoon else B.p_storm_other
    ps = p.p_storm_monsoon if plan.monsoon else p.p_storm_other
    stops.append(("WEATHER_STORM", st_ if _keep(ps, ref_s, u[13]) else 0.0))
    sk = float(R.a["STRIKE"][R.pick("season", u[14])])
    stops.append(("STRIKE", sk if _keep(p.p_strike, B.p_strike, u[15]) else 0.0))
    order = rng.permutation(len(stops))
    stops = [stops[o] for o in order]
    chunks = rng.dirichlet(np.ones(len(stops) + 1))
    for k, frac in enumerate(chunks):
        n_part, s_part = normal_h * frac, slow_h * frac
        t += n_part * H
        if s_part > 1e-6:
            iv.append(Interval("SLOW_RECEIPT_SHORE", t, t + s_part * H)); t += s_part * H
        if k < len(stops):
            cause, d = stops[k]
            if d > 1e-6:
                iv.append(Interval(cause, t, t + d * H)); t += d * H
    dcomp = t
    hoses_off = t + (p.post_h[0] + u[16] * (p.post_h[1] - p.post_h[0])) * H
    sof = VoyageSOF(voyage_id=plan.voyage_id, cargo_t=plan.cargo_t, arrival_anchorage=arr,
                    nor_tendered=nor, free_pratique=fp, all_fast=all_fast,
                    discharge_commenced=dc, discharge_completed=dcomp, hoses_disconnected=hoses_off,
                    intervals=iv, shore_pressure_restricted=shore_restricted, vessel_pressure_records_ok=None)
    info = dict(shore_cap_tph=round(shore_cap), effective_rate_tph=round(eff), ullage_short=ullage_short,
                n_receiving_tanks=n_tanks, pumping_h=round(pump_h, 2), history_visit=str(R.a["voyage_id"][i]))
    return sof, info


def similar_visits(R: Resampler, top: int = 10) -> pd.DataFrame:
    v = R.db.v.copy()
    v["weight_%"] = 100 * R.w["wait"]
    cols = ["voyage_id", "actual_arrival", "month", "vessel_type", "queue_index", "ullage_tight_flag",
            "wait_congestion_h", "wait_ullage_h", "wait_customs_h", "wait_weather_h", "weight_%"]
    out = v.sort_values("weight_%", ascending=False)[cols].head(top)
    out["actual_arrival"] = out.actual_arrival.dt.date
    return out.round(2)


def pool_table(R: Resampler) -> pd.DataFrame:
    names = {"wait": ("Waiting package (berth, tank space, customs, weather)",
                      "Congestion index, season, ullage view, vessel class"),
             "shore": ("Shore speed, shore breakdowns, tank-switch times", "Cargo size"),
             "season": ("Storms and strikes during pumping", "Season (month)"),
             "vessel": ("Ship pump breakdowns", "Same vessel ID weighs 5x (track record)")}
    return pd.DataFrame([{"Delay group": names[k][0], "Matched on": names[k][1],
                          "Effective number of similar visits": round(R.ess[k], 1)} for k in names])


# ---------------------------------------------------------------------------------
# Back-test: does the method predict LATER voyages better than fixed assumptions?
# ---------------------------------------------------------------------------------
def _plan_from_row(r):
    from .laytime_engine import ContractTerms
    from .voyage_model import VoyagePlan
    win = None
    s = str(r.get("nor_tender_window", "None"))
    if s not in ("None", "nan", ""):
        a, b = s.strip("() ").split(",")
        win = (int(a), int(b))
    c = ContractTerms(layer=str(r.get("contract_layer", "CHARTER_PARTY")),
                      laytime_allowed_h=float(r.laytime_allowed_h),
                      demurrage_rate_usd_day=float(r.demurrage_rate_usd_day), nor_tender_window=win)
    eta = pd.to_datetime(r.get("revised_eta", r.actual_arrival)).to_pydatetime().replace(minute=0, second=0, microsecond=0)
    return VoyagePlan(voyage_id=str(r.voyage_id), eta=eta, vessel_class=str(r.vessel_type),
                      cargo_t=float(r.cargo_t), dwt_t=float(r.cargo_t) / 0.95, contract=c, load_port="",
                      queue_index=float(r.queue_index),
                      ullage_tight_flag=str(r.ullage_tight_flag).lower() in ("true", "1"),
                      eta_deviation_h=float(r.get("eta_deviation_h", 0.0)),
                      vessel_pump_rate_tph=float(r.vessel_pump_rate_tph))


def backtest(voyages: pd.DataFrame, events: pd.DataFrame, n_runs: int = 300, test_share: float = 1 / 3,
             fx: float = A.INR_PER_USD) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """For each of the latest voyages, predict using ONLY earlier voyages, then compare
    with what actually happened. Methods: fixed assumptions vs historical resampling,
    against the naive baseline (historical penalty rate)."""
    from .prescriptive import mc_risk
    v = voyages.copy()
    v["actual_arrival"] = pd.to_datetime(v["actual_arrival"])
    v = v.sort_values("actual_arrival").reset_index(drop=True)
    n_test = max(5, int(round(len(v) * test_share)))
    rows = []
    for k in range(len(v) - n_test, len(v)):
        r = v.iloc[k]
        past = v.iloc[:k]
        plan = _plan_from_row(r)
        Rk = prepare(load(past, events), plan, str(r.get("vessel_id", "")))
        from dataclasses import replace
        fixed = mc_risk(plan, A.BASELINE, n_runs)
        hist = mc_risk(plan, replace(A.BASELINE, history=Rk), n_runs)
        rows.append(dict(voyage_id=r.voyage_id, actual_penalty=int(r.overrun_flag),
                         actual_inr_lakh=float(r.demurrage_validated_usd) * fx / 1e5,
                         naive_p=float(past.overrun_flag.mean()),
                         naive_inr_lakh=float(past.demurrage_validated_usd.mean()) * fx / 1e5,
                         fixed_p=fixed["p_demurrage"], fixed_inr_lakh=fixed["e_dem_usd"] * fx / 1e5,
                         hist_p=hist["p_demurrage"], hist_inr_lakh=hist["e_dem_usd"] * fx / 1e5))
    d = pd.DataFrame(rows)
    y = d.actual_penalty

    def brier(p):
        return float(((p - y) ** 2).mean())

    def mae(x):
        return float((x - d.actual_inr_lakh).abs().mean())
    summ = pd.DataFrame([
        {"Method": "Naive: past penalty rate and average", "Brier score (chance of penalty)": brier(d.naive_p),
         "Average error in rupees (lakh per ship)": mae(d.naive_inr_lakh)},
        {"Method": "Fixed assumptions (Monte Carlo)", "Brier score (chance of penalty)": brier(d.fixed_p),
         "Average error in rupees (lakh per ship)": mae(d.fixed_inr_lakh)},
        {"Method": "Historical resampling, ML-matched (Monte Carlo)", "Brier score (chance of penalty)": brier(d.hist_p),
         "Average error in rupees (lakh per ship)": mae(d.hist_inr_lakh)},
    ]).round(3)
    return summ, d.round(3)
