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
              eta_deviation_h=0.0) -> VoyagePlan:
    if basis == "FOB":
        c = ContractTerms(layer="CHARTER_PARTY", form="ASBATANKVOY-based + riders",
                          laytime_allowed_h=laytime_h, demurrage_rate_usd_day=dem_rate,
                          nor_tender_window=(6, 18) if nor_window else None)
    else:
        c = ContractTerms(layer="SALE_CONTRACT", form="Seller GT&C (CFR)",
                          laytime_allowed_h=laytime_h, demurrage_rate_usd_day=dem_rate,
                          nor_tender_window=(6, 18) if nor_window else None)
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
