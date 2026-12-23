"""
Pure-Python core of the decision-support prototype (no Streamlit dependency, so it is
unit-testable). streamlit_app.py is only the user interface on top of these functions.
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import assumptions as A
from src.laytime_engine import ContractTerms
from src.voyage_model import VoyagePlan
from src.prescriptive import mc_risk
from src.predictive import risk_band


def make_plan(vessel_class="Aframax", cargo_t=95_000, eta=datetime(2026, 12, 15, 8),
              basis="FOB", laytime_h=36.0, dem_rate=45_000, nor_window=True,
              queue_index=1.0, ullage_tight=False, vessel_pump_tph=4_300,
              eta_deviation_h=0.0, terms_override: dict = None) -> VoyagePlan:
    kw = dict(laytime_allowed_h=laytime_h, demurrage_rate_usd_day=dem_rate,
              nor_tender_window=(6, 18) if nor_window else None)
    if basis == "FOB":
        kw.update(layer="CHARTER_PARTY", form="ASBATANKVOY-based + riders")
    else:
        kw.update(layer="SALE_CONTRACT", form="Seller GT&C (CFR)")
    if terms_override:                      # approved contract (Contract intelligence screen) wins
        kw.update({k: v for k, v in terms_override.items() if k in ContractTerms.__dataclass_fields__})
        kw["form"] = kw.get("form", "") + " · approved contract"
    c = ContractTerms(**kw)
    return VoyagePlan(voyage_id="USER-VOYAGE", eta=eta, vessel_class=vessel_class,
                      cargo_t=float(cargo_t), dwt_t=float(cargo_t) / 0.95, contract=c,
                      load_port="(user)", queue_index=queue_index, ullage_tight_flag=ullage_tight,
                      eta_deviation_h=eta_deviation_h, vessel_pump_rate_tph=float(vessel_pump_tph))


def ops_from_inputs(base: A.OpsParams = A.BASELINE, ullage_ready_prob: float = None,
                    boosters: int = 0, shore_cap_tph: float = None, pipeline_ready: bool = False,
                    berth_priority: bool = False, prep_fast: bool = False,
                    extra_start_delay_h: float = 0.0) -> A.OpsParams:
    p = base
    if ullage_ready_prob is not None:
        p = replace(p, p_ullage_not_ready=1 - ullage_ready_prob)
    if shore_cap_tph is not None:
        p = replace(p, shore_cap_mean_tph=shore_cap_tph)
    p = replace(p, shore_cap_multiplier={0: 1.0, 1: 1.10, 2: 1.20}[boosters])
    if pipeline_ready:
        p = replace(p, changeover_reduction=0.5, p_shore_breakdown=0.08)
    if berth_priority:
        p = replace(p, congestion_coordination_factor=0.70, p_customs_delay=0.04)
    if prep_fast:
        p = replace(p, prep_h=(1.5, 2.5))
    if extra_start_delay_h:
        p = replace(p, prep_h=(p.prep_h[0] + extra_start_delay_h, p.prep_h[1] + extra_start_delay_h))
    return p


def risk(plan, p, n=800):
    r = mc_risk(plan, p, n)
    r["band"] = risk_band(r["p_demurrage"])
    return r


def driver_contributions(plan, p, n=500) -> pd.DataFrame:
    """Expected demurrage removed if each risk driver were neutralised (one at a time)."""
    base = mc_risk(plan, p, n)["e_dem_usd"]
    tests = {
        "Port congestion": replace(p, p_berth_occupied=0.0, berth_occupied_override=0.0),
        "Tank ullage shortfall": replace(p, p_ullage_not_ready=0.0),
        "Shore receiving limit": replace(p, shore_cap_multiplier=10.0),
        "Tank changeovers & shore breakdowns": replace(p, changeover_reduction=0.0, p_shore_breakdown=0.0),
        "Weather": replace(p, p_weather_berthing_monsoon=0, p_weather_berthing_other=0,
                           p_storm_monsoon=0, p_storm_other=0),
        "Customs & documents": replace(p, p_customs_delay=0.0),
    }
    rows = [dict(driver=k, e_dem_removed_usd=base - mc_risk(plan, q, n)["e_dem_usd"]) for k, q in tests.items()]
    return pd.DataFrame(rows).sort_values("e_dem_removed_usd", ascending=False)


INTERVENTION_COST = dict(ullage=350_000, booster_each=75_000, pipeline=50_000, berth=0, prep=20_000)


def whatif(plan, base_p, new_p, cost_inr, n=800, fx=A.INR_PER_USD) -> pd.DataFrame:
    b, w = mc_risk(plan, base_p, n), mc_risk(plan, new_p, n)
    def disch(r):
        return r["e_turnaround_h"]
    rows = [
        ("Expected turnaround (h)", b["e_turnaround_h"], w["e_turnaround_h"]),
        ("Expected countable laytime + demurrage (h)", b["e_countable_h"], w["e_countable_h"]),
        ("Expected laytime overrun / demurrage (h)", b["e_dem_h"], w["e_dem_h"]),
        ("Probability of demurrage", b["p_demurrage"], w["p_demurrage"]),
        ("Expected demurrage (INR lakh)", b["e_dem_usd"] * fx / 1e5, w["e_dem_usd"] * fx / 1e5),
        ("Additional operating cost (INR lakh)", 0.0, cost_inr / 1e5),
    ]
    df = pd.DataFrame(rows, columns=["Metric", "Current plan", "What-if"])
    df["Change"] = df["What-if"] - df["Current plan"]
    net = (b["e_dem_usd"] - w["e_dem_usd"]) * fx - cost_inr
    df.loc[len(df)] = ["NET FINANCIAL SAVING (INR lakh)", 0.0, net / 1e5, net / 1e5]
    return df


def confidence(samples: pd.Series) -> str:
    se = samples.std() / np.sqrt(len(samples))
    return f"Monte Carlo ±{1.96 * se:,.0f} USD (95%) - parameters are SYNTHETIC assumptions; calibrate to real SOFs before use."


# ---------------------------------------------------------------------------------
# v2.0.0 helpers
# ---------------------------------------------------------------------------------
def decide(plan, options: dict, costs: dict, feasible: dict, n: int, criterion: str = "expected",
           fx: float = A.INR_PER_USD) -> pd.DataFrame:
    """Expected net benefit of each option vs doing nothing (same random numbers).
    criterion 'expected': best expected net benefit > 0 and feasible.
    criterion 'cautious': as above, and the bad case (90th percentile) must not get worse."""
    base = mc_risk(plan, options["None"], n)
    rows = []
    for k, p in options.items():
        r = base if k == "None" else mc_risk(plan, p, n)
        d = (base["samples"].dem_usd - r["samples"].dem_usd) * fx
        se = float(d.std() / np.sqrt(len(d))) if len(d) > 1 else 0.0
        avoided = float(d.mean())
        rows.append(dict(option=k, feasible=feasible.get(k, (True, "Feasible"))[0],
                         note=feasible.get(k, (True, "Feasible"))[1], p_demurrage=r["p_demurrage"],
                         e_dem_inr=r["e_dem_usd"] * fx, p90_inr=r["p90_dem_usd"] * fx,
                         gross_h_saved=base["e_turnaround_h"] - r["e_turnaround_h"],
                         countable_h_saved=base["e_countable_h"] - r["e_countable_h"],
                         avoided_inr=avoided, avoided_se_inr=se, cost_inr=costs.get(k, 0.0),
                         net_inr=avoided - costs.get(k, 0.0)))
    df = pd.DataFrame(rows)
    ok = df[(df.feasible) & (df.net_inr > 0) & (df.option != "None")]
    if criterion == "cautious":
        ok = ok[ok.p90_inr <= df.loc[df.option == "None", "p90_inr"].iloc[0] + 1e-6]
    best = ok.sort_values("net_inr", ascending=False).option.iloc[0] if len(ok) else "None"
    df["recommended"] = df.option == best
    return df


def sensitivity(plan, p, n: int, fx: float = A.INR_PER_USD) -> pd.DataFrame:
    """One-at-a-time sensitivity of THIS ship's expected demurrage to its key inputs."""
    base = mc_risk(plan, p, n)["e_dem_usd"] * fx
    c = plan.contract
    tests = {
        "Demurrage rate ±20%": (replace(plan, contract=replace(c, demurrage_rate_usd_day=c.demurrage_rate_usd_day * 0.8)),
                               replace(plan, contract=replace(c, demurrage_rate_usd_day=c.demurrage_rate_usd_day * 1.2))),
        "Free hours (laytime) ±6 h": (replace(plan, contract=replace(c, laytime_allowed_h=c.laytime_allowed_h + 6)),
                                      replace(plan, contract=replace(c, laytime_allowed_h=max(6.0, c.laytime_allowed_h - 6)))),
        "Congestion index ±0.3": (replace(plan, queue_index=max(0.1, plan.queue_index - 0.3)),
                                  replace(plan, queue_index=plan.queue_index + 0.3)),
        "Cargo size ±10%": (replace(plan, cargo_t=plan.cargo_t * 0.9), replace(plan, cargo_t=plan.cargo_t * 1.1)),
        "Ship pump rate ±15%": (replace(plan, vessel_pump_rate_tph=plan.vessel_pump_rate_tph * 1.15),
                                replace(plan, vessel_pump_rate_tph=plan.vessel_pump_rate_tph * 0.85)),
    }
    rows = []
    for k, (lo, hi) in tests.items():
        a, b = mc_risk(lo, p, n)["e_dem_usd"] * fx, mc_risk(hi, p, n)["e_dem_usd"] * fx
        rows.append(dict(driver=k, favourable=min(a, b), adverse=max(a, b), base=base, swing=abs(b - a)))
    return pd.DataFrame(rows).sort_values("swing", ascending=False)


SOF_SEQUENCE = ["Arrived at anchorage", "Ready notice (NOR) tendered", "All fast (tied up)", "Discharge commenced",
                "Discharge completed", "Hoses disconnected"]


def validate_sof(events: dict) -> list:
    """Plain-language problems with a timesheet: missing timestamps or events out of order."""
    errs = []
    missing = [k for k in SOF_SEQUENCE if events.get(k) is None or pd.isna(events.get(k))]
    if missing:
        return ["Missing timestamp: " + ", ".join(missing) + "."]
    for a, b in zip(SOF_SEQUENCE, SOF_SEQUENCE[1:]):
        if pd.Timestamp(events[b]) < pd.Timestamp(events[a]):
            errs.append(f"'{b}' ({pd.Timestamp(events[b]):%d %b %H:%M}) is before '{a}' ({pd.Timestamp(events[a]):%d %b %H:%M}).")
    return errs
