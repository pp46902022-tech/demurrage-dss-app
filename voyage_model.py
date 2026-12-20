"""
STOCHASTIC VOYAGE MODEL - generates SOF timelines for a jetty discharge.
Used for (a) the labelled synthetic historical dataset and (b) Monte Carlo what-if
simulation. All probabilities/durations come from assumptions.OpsParams.

A VoyagePlan holds what is KNOWN BEFORE ARRIVAL (Stage A information set);
simulate_voyage() samples everything that is uncertain.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple

import numpy as np

from . import assumptions as A
from .laytime_engine import ContractTerms, VoyageSOF, Interval, calculate

H = timedelta(hours=1)


@dataclass
class VoyagePlan:
    voyage_id: str
    eta: datetime
    vessel_class: str
    cargo_t: float
    dwt_t: float
    contract: ContractTerms
    load_port: str
    queue_index: float          # forecast congestion (1.0 = normal), known at ETA-7d
    ullage_tight_flag: bool     # planner's pre-arrival view that ullage will be tight
    eta_deviation_h: float      # latest ETA revision vs original ETA (+ = late)
    vessel_pump_rate_tph: float # vessel's demonstrated discharge capability (Q88/history)

    @property
    def month(self):
        return self.eta.month

    @property
    def monsoon(self):
        return self.eta.month in A.MONSOON_MONTHS


LOAD_PORTS = ["Ras Tanura (SA)", "Basrah (IQ)", "Fujairah (AE)", "Mina al Ahmadi (KW)",
              "Bonny (NG)", "Ceyhan (TR)", "Houston (US)", "Novorossiysk (RU)"]
LOAD_PORT_P = [0.22, 0.20, 0.12, 0.10, 0.10, 0.08, 0.08, 0.10]


def make_contract(rng: np.random.Generator, vclass: str, fob: bool) -> ContractTerms:
    lo, hi = A.VESSEL_CLASSES[vclass]["dem_rate"]
    rate = float(round(rng.uniform(lo, hi), -2))
    if fob:
        used_at_load = rng.uniform(*A.CP_LOAD_PORT_USED_H)
        return ContractTerms(layer="CHARTER_PARTY", form="ASBATANKVOY-based + riders",
                             laytime_allowed_h=round(A.CP_REVERSIBLE_LAYTIME_H - used_at_load, 1),
                             nor_tender_window=(6, 18), demurrage_rate_usd_day=rate,
                             time_bar_days=A.TIME_BAR_DAYS)
    return ContractTerms(layer="SALE_CONTRACT", form="Seller GT&C (CFR)",
                         laytime_allowed_h=A.SALE_DISCHARGE_LAYTIME_H,
                         nor_tender_window=None, demurrage_rate_usd_day=rate,
                         time_bar_days=A.TIME_BAR_DAYS)


def sample_plan(rng: np.random.Generator, vid: str, eta: datetime,
                p: A.OpsParams = A.BASELINE) -> VoyagePlan:
    vclass = "Aframax" if rng.random() < A.VESSEL_CLASSES["Aframax"]["share"] else "Suezmax"
    lo, hi = A.VESSEL_CLASSES[vclass]["cargo"]
    cargo = float(round(rng.uniform(lo, hi), -2))
    dwt = cargo / rng.uniform(0.92, 0.98)
    fob = rng.random() < A.FOB_SHARE
    q = A.MONTH_CONGESTION[eta.month] * float(np.exp(rng.normal(0, 0.25)))
    weak = rng.random() < p.p_weak_vessel_pumps
    pump = cargo / (rng.uniform(26, 34) if weak else rng.uniform(19, 23.5))
    return VoyagePlan(voyage_id=vid, eta=eta, vessel_class=vclass, cargo_t=cargo,
                      dwt_t=round(dwt, -2), contract=make_contract(rng, vclass, fob),
                      load_port=str(rng.choice(LOAD_PORTS, p=LOAD_PORT_P)),
                      queue_index=round(q, 3), ullage_tight_flag=bool(rng.random() < 0.35),
                      eta_deviation_h=round(float(rng.normal(6, 14)), 1),
                      vessel_pump_rate_tph=round(pump, 0))


def _u(rng, rng_pair):
    return float(rng.uniform(*rng_pair))


def simulate_voyage(plan: VoyagePlan, p: A.OpsParams, rng: np.random.Generator,
                    with_claim: bool = False) -> Tuple[VoyageSOF, Dict]:
    if getattr(p, "history", None) is not None:        # delays resampled from real history
        from .history_resampling import simulate as _hist_simulate
        sof, info = _hist_simulate(plan, p, rng, p.history)
        if with_claim:
            _attach_owner_claim(sof, plan, rng)
        return sof, info
    iv = []
    arr = plan.eta.replace(minute=int(rng.integers(0, 4)) * 15)
    nor = arr + float(rng.uniform(0.25, 1.0)) * H
    fp = nor + float(rng.uniform(1, 8)) * H if rng.random() < p.p_fp_late else nor - 0.5 * H

    # ---- waiting at anchorage: sequential causes after NOR -------------------------
    t = nor
    q = plan.queue_index if p.berth_queue_override < 0 else p.berth_queue_override
    p_occ = min(0.95, p.p_berth_occupied * q) if p.berth_occupied_override < 0 else p.berth_occupied_override
    if rng.random() < p_occ:
        w = float(rng.exponential(p.mean_congestion_wait_h * q * p.congestion_coordination_factor))
        if w > 0.25:
            iv.append(Interval("PORT_CONGESTION", t, t + w * H)); t += w * H
    if getattr(p, "tank_projection", None) is not None:   # wait worked out from the tank plan
        u_case, u_keep = rng.random(), rng.random()
        w = p.tank_projection.sample(u_case)
        if w > 0 and u_keep >= min(1.0, p.p_ullage_not_ready / A.BASELINE.p_ullage_not_ready):
            w = 0.0                                          # early draw-down lever removed it
        w = max(0.0, w - p.ullage_ready_advance_h)
        ullage_short = w > 0.25
    else:
        p_ull = (min(1.0, p.p_ullage_not_ready * 1.9) if plan.ullage_tight_flag
                 else p.p_ullage_not_ready * 0.5)
        ullage_short = rng.random() < p_ull
        if ullage_short:
            w = max(0.0, _u(rng, p.ullage_wait_h) - p.ullage_ready_advance_h)
            ullage_short = w > 0.25
    if ullage_short:
        iv.append(Interval("ULLAGE_NOT_READY", t, t + w * H)); t += w * H
    if rng.random() < p.p_customs_delay:
        w = _u(rng, p.customs_wait_h)
        iv.append(Interval("CUSTOMS_DOCS", t, t + w * H)); t += w * H
    pw = p.p_weather_berthing_monsoon if plan.monsoon else p.p_weather_berthing_other
    if rng.random() < pw:
        w = _u(rng, p.weather_berthing_h)
        iv.append(Interval("WEATHER_BERTHING", t, t + w * H)); t += w * H
    t = max(t, nor + 0.5 * H)
    sh = _u(rng, p.shifting_h)
    iv.append(Interval("SHIFTING_ANCH_TO_BERTH", t, t + sh * H)); t += sh * H
    all_fast = t
    t += max(0.5, _u(rng, p.prep_h) - p.prep_reduction_h) * H
    dc = t

    # ---- discharge ---------------------------------------------------------------
    shore_cap = max(2_000.0, rng.normal(p.shore_cap_mean_tph, p.shore_cap_sd_tph)) * p.shore_cap_multiplier + p.shore_cap_add_tph
    v_rate = plan.vessel_pump_rate_tph
    eff = min(v_rate, shore_cap)
    pump_h = plan.cargo_t / eff
    normal_h = plan.cargo_t / v_rate if shore_cap < v_rate else pump_h
    slow_h = pump_h - normal_h
    shore_restricted = shore_cap < v_rate * 0.98

    # stoppages
    stops = []
    n_tanks = max(1, math.ceil(plan.cargo_t / p.tank_ullage_per_tank_t))
    if ullage_short:
        n_tanks += 1   # ullage spread over more, smaller tanks
    for _ in range(n_tanks - 1):
        stops.append(("TANK_CHANGEOVER", _u(rng, p.changeover_h) * p.changeover_reduction))
    if rng.random() < p.p_shore_breakdown:
        stops.append(("SHORE_BREAKDOWN", _u(rng, p.shore_breakdown_h)))
    if rng.random() < p.p_vessel_pump_breakdown:
        stops.append(("VESSEL_PUMP", _u(rng, p.vessel_pump_breakdown_h)))
    ps = p.p_storm_monsoon if plan.monsoon else p.p_storm_other
    if rng.random() < ps:
        stops.append(("WEATHER_STORM", _u(rng, p.storm_h)))
    if rng.random() < p.p_strike:
        stops.append(("STRIKE", _u(rng, p.strike_h)))
    order = rng.permutation(len(stops)) if stops else []
    stops = [stops[i] for i in order]
    chunks = rng.dirichlet(np.ones(len(stops) + 1)) if stops else np.array([1.0])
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
    hoses_off = t + _u(rng, p.post_h) * H

    pressure_ok = None
    if not shore_restricted:
        pressure_ok = bool(v_rate >= plan.cargo_t / 24.0) if rng.random() < 0.6 else None

    sof = VoyageSOF(voyage_id=plan.voyage_id, cargo_t=plan.cargo_t, arrival_anchorage=arr,
                    nor_tendered=nor, free_pratique=fp, all_fast=all_fast,
                    discharge_commenced=dc, discharge_completed=dcomp,
                    hoses_disconnected=hoses_off, intervals=iv,
                    shore_pressure_restricted=shore_restricted,
                    vessel_pressure_records_ok=pressure_ok)
    info = dict(shore_cap_tph=round(shore_cap), effective_rate_tph=round(eff),
                ullage_short=ullage_short, n_receiving_tanks=n_tanks,
                pumping_h=round(pump_h, 2))
    if with_claim:
        _attach_owner_claim(sof, plan, rng)
    return sof, info


def _attach_owner_claim(sof: VoyageSOF, plan: VoyagePlan, rng: np.random.Generator):
    """Owner/seller presentation of the claim with typical (synthetic) errors."""
    c = plan.contract
    err = {}
    if rng.random() < 0.30:
        err["exclude_shifting"] = False
    if rng.random() < 0.25:
        err["half_rate_causes"] = ()
    owner = replace(c, pumping_warranty_h=None, **err)   # owners never self-deduct
    r = calculate(sof, owner)
    sof.claimed_usd = r.demurrage_usd
    sof.claim_submitted = sof.hoses_disconnected + timedelta(days=float(15 + rng.exponential(30)))
