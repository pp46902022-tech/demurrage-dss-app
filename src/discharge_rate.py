"""
OPTIMAL DISCHARGE RATE CALCULATOR  (Enhancement 2)
=================================================
Before the vessel arrives:

    Required discharge rate (t/h) = Cargo quantity / Available discharge time

    Available discharge time = Laytime allowed
                               - expected countable time before pumping starts
                                 (waiting after NOR + hose connection / sampling)
                               - expected countable stoppages during discharge
                                 (tank changeovers, initial slow-fill periods)
                               - completion to hoses-off

The required rate is compared with each link of the receiving chain, and the lowest
link sets the ACHIEVABLE rate:
    1. vessel cargo pumps (Q88 / previous calls; or warranty rate = cargo / 24 h)
    2. shore pipeline: Darcy-Weisbach hydraulics at the maximum allowable manifold pressure
    3. booster pumps, if lined up (added capacity, still capped by the pipeline at the pressure limit)
    4. receiving tanks: max fill rate per tank x tanks receiving in parallel
       (floating-roof / overfill-protection limits; reduced rate until the inlet is submerged)

Output: required vs achievable rate, the bottleneck, a FEASIBLE / AT RISK / NOT ACHIEVABLE flag,
expected pumping hours, hours over laytime and demurrage if not achievable, and the extra
receiving capacity needed to avoid it. Engineering defaults are ILLUSTRATIVE.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

G0 = 9.81


@dataclass
class Pipeline:
    inner_diameter_m: float = 0.762       # 30 in
    length_m: float = 4_500.0             # jetty manifold to tank farm
    roughness_m: float = 4.5e-5           # commercial steel
    minor_loss_k: float = 15.0            # bends, valves, strainers, meters
    static_head_m: float = 25.0           # elevation + liquid level in tank
    max_manifold_pressure_bar: float = 7.0  # agreed max at ship's manifold (terminal limit)


@dataclass
class Crude:
    density_kg_m3: float = 860.0
    viscosity_cst: float = 12.0


def _friction(re: float, rel_rough: float) -> float:
    if re < 2300:
        return 64.0 / max(re, 1e-9)
    return 0.25 / (math.log10(rel_rough / 3.7 + 5.74 / re ** 0.9)) ** 2   # Swamee-Jain


def pipeline_capacity_tph(pl: Pipeline, cr: Crude) -> dict:
    """Max flow such that friction + minor + static losses = allowable manifold pressure."""
    dp_avail = pl.max_manifold_pressure_bar * 1e5 - cr.density_kg_m3 * G0 * pl.static_head_m
    if dp_avail <= 0:
        return dict(tph=0.0, velocity_ms=0.0, reynolds=0.0, friction=0.0)
    area = math.pi * pl.inner_diameter_m ** 2 / 4
    nu = cr.viscosity_cst * 1e-6
    v = 2.0
    for _ in range(60):                       # fixed-point on friction factor
        re = v * pl.inner_diameter_m / nu
        f = _friction(re, pl.roughness_m / pl.inner_diameter_m)
        v_new = math.sqrt(2 * dp_avail / (cr.density_kg_m3 * (f * pl.length_m / pl.inner_diameter_m + pl.minor_loss_k)))
        if abs(v_new - v) < 1e-6:
            break
        v = v_new
    q = v * area * 3600 * cr.density_kg_m3 / 1000
    return dict(tph=q, velocity_ms=v, reynolds=v * pl.inner_diameter_m / nu, friction=f)


@dataclass
class RateInputs:
    cargo_t: float = 95_000
    laytime_allowed_h: float = 36.0
    expected_countable_wait_h: float = 8.0     # NOR+notice to all fast, countable part (Stage A forecast)
    prep_h: float = 3.0                          # all fast to commence (hoses, sampling, ullaging)
    post_h: float = 2.0                          # completion to hoses disconnected
    receiving_tanks: int = 2                     # tanks needed for this parcel
    changeover_h: float = 1.25                   # stoppage per tank changeover
    slow_fill_h_per_tank: float = 0.5            # reduced rate until inlet submerged (static)
    slow_fill_fraction: float = 0.3              # rate during slow fill as share of full rate
    other_stoppage_h: float = 1.0                # expected (breakdown, weather) countable allowance
    vessel_pump_tph: float = 0.0                 # 0 = use warranty (cargo / 24 h)
    tank_max_fill_tph: float = 3_000.0           # per tank (floating roof / overfill limits)
    tanks_in_parallel: int = 2                   # tanks receiving simultaneously
    booster_tph: float = 0.0                     # extra capacity from shore boosters
    demurrage_rate_usd_day: float = 45_000.0
    at_risk_margin: float = 0.10                 # flag AT RISK if capacity margin < 10%
    shore_receiving_tph: float = 0.0            # operations' shore receiving figure (0 = not used)


def calculate(ri: RateInputs, pl: Pipeline = Pipeline(), cr: Crude = Crude()) -> dict:
    stoppages = (max(0, ri.receiving_tanks - 1) * ri.changeover_h + ri.other_stoppage_h)
    slow_loss = ri.receiving_tanks * ri.slow_fill_h_per_tank * (1 - ri.slow_fill_fraction)  # equivalent full-rate hours lost
    avail_total = ri.laytime_allowed_h - ri.expected_countable_wait_h - ri.prep_h - ri.post_h - stoppages
    avail_pumping = avail_total - slow_loss
    required = ri.cargo_t / avail_pumping if avail_pumping > 0 else math.inf

    pipe = pipeline_capacity_tph(pl, cr)
    vessel = ri.vessel_pump_tph if ri.vessel_pump_tph > 0 else ri.cargo_t / 24.0
    chain = {
        "Vessel cargo pumps": vessel,
        "Shore pipeline at manifold pressure limit": pipe["tph"] + ri.booster_tph,
        "Receiving tanks (max fill x parallel)": ri.tank_max_fill_tph * ri.tanks_in_parallel,
    }
    if ri.shore_receiving_tph > 0:
        chain["Shore receiving (operations figure)"] = ri.shore_receiving_tph + ri.booster_tph
    bottleneck = min(chain, key=chain.get)
    achievable = chain[bottleneck]
    pump_h = ri.cargo_t / achievable + slow_loss
    total_countable = ri.expected_countable_wait_h + ri.prep_h + stoppages + pump_h + ri.post_h
    over_h = max(0.0, total_countable - ri.laytime_allowed_h)
    margin = achievable / required - 1 if required not in (0, math.inf) else -1
    status = ("NOT ACHIEVABLE" if achievable < required else
              "AT RISK" if margin < ri.at_risk_margin else "FEASIBLE")
    extra_needed = max(0.0, required - achievable)
    table = pd.DataFrame([{"Link": k, "Capacity (t/h)": round(v), "Headroom vs required (t/h)": round(v - required)
                           if required != math.inf else None, "Bottleneck": k == bottleneck}
                          for k, v in chain.items()])
    return dict(required_tph=required, achievable_tph=achievable, bottleneck=bottleneck,
                status=status, margin=margin, available_pumping_h=avail_pumping,
                expected_pumping_h=pump_h, expected_countable_h=total_countable,
                expected_overrun_h=over_h,
                expected_demurrage_usd=over_h / 24 * ri.demurrage_rate_usd_day,
                extra_capacity_needed_tph=extra_needed, pipeline=pipe, chain=table,
                stoppage_h=stoppages, slow_fill_loss_h=slow_loss)


def screen_dataset(v: pd.DataFrame, plan_wait_by_queue=None) -> pd.DataFrame:
    """Pre-arrival screen on the (synthetic) history: Stage A information only.
    Expected countable wait = historical mean countable pre-berth time for the voyage's
    congestion band (fitted on the first 100 voyages only - no look-ahead)."""
    X = v.sort_values("actual_arrival").copy()
    hrs = (pd.to_datetime(X.all_fast) - pd.to_datetime(X.laytime_commenced)).dt.total_seconds() / 3600
    X["countable_prebert_h"] = (hrs - X.shifting_h).clip(lower=0)
    X["qband"] = pd.cut(X.queue_index, [0, 0.9, 1.1, 1.3, 9], labels=["low", "normal", "high", "very high"])
    train = X.iloc[:100]
    band_mean = train.groupby("qband", observed=False).countable_prebert_h.mean()
    tight_adj = train.groupby("ullage_tight_flag").countable_prebert_h.mean()
    tight_adj = tight_adj - train.countable_prebert_h.mean()
    rows = []
    for _, r in X.iterrows():
        exp_wait = max(0.0, band_mean[r.qband] + tight_adj[r.ullage_tight_flag])
        ri = RateInputs(cargo_t=r.cargo_t, laytime_allowed_h=r.laytime_allowed_h,
                        expected_countable_wait_h=exp_wait,
                        receiving_tanks=int(math.ceil(r.cargo_t / 45_000)),
                        vessel_pump_tph=r.vessel_pump_rate_tph,
                        demurrage_rate_usd_day=r.demurrage_rate_usd_day)
        out = calculate(ri)
        rows.append(dict(voyage_id=r.voyage_id, test_set=_ > -1 and r.voyage_id in set(X.iloc[100:].voyage_id),
                         required_tph=out["required_tph"], achievable_tph=out["achievable_tph"],
                         bottleneck=out["bottleneck"], status=out["status"],
                         predicted_overrun_h=out["expected_overrun_h"],
                         actual_overrun=r.overrun_flag, actual_demurrage_h=r.demurrage_h))
    return pd.DataFrame(rows)
