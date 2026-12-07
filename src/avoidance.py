"""
DEMURRAGE AVOIDANCE SIMULATOR  (Enhancement 3)
==============================================
Answers management "what if" questions in money, for one voyage or for the annual fleet:

  * What if ullage readiness improves by N hours?          -> ullage_ready_advance_h
  * What if shore receipt increases by X t/h?              -> shore_cap_add_tph
  * What if the vessel is given a different berth window?  -> berth_occupied_override / queue
  * What if tank switching is completed before arrival?    -> changeover_reduction, prep_reduction_h

Every simulated voyage is run through the contract engine, using common random numbers,
so each lever's effect is the change in PAYABLE demurrage, net of the lever's cost.
Interaction = combined effect - sum of single effects (levers overlap: two levers often
remove the same hours of demurrage).

Legal caveat built into the berth-window lever: if a vessel is slowed to meet a later
window under a Virtual Arrival clause (BIMCO-type), laytime runs from the *virtual* arrival
time, so the saving is fuel, not demurrage. A demurrage saving needs the window to be
changed before NOR is tendered (ETA / laycan re-nomination, berth re-sequencing), and any
waiting displaced onto another vessel must be netted off.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import assumptions as A
from .prescriptive import monte_carlo, mc_risk
from .voyage_model import VoyagePlan

BERTH_WINDOWS = {
    # label: (P(berth occupied on arrival), congestion index for wait length) - ILLUSTRATIVE
    "Current window": (None, None),
    "Later window (berth expected free)": (0.15, 0.7),
    "Earlier window (ahead of queue)": (0.35, 0.9),
}

LEVER_COST_INR = {  # per voyage, ILLUSTRATIVE (sensitivity-test before use)
    "ullage_per_hour": 15_000,       # drawing tanks down N hours earlier (carrying / re-plan)
    "shore_per_100tph": 25_000,      # booster power + manpower per 100 t/h per call
    "berth_window": 0,               # re-sequencing; displaced cost entered separately
    "tank_switch": 40_000,           # pre-arrival line-up crew and valve checks
}


def make_params(base: A.OpsParams = A.BASELINE, ullage_h: float = 0.0, shore_tph: float = 0.0,
                berth_window: str = "Current window", tank_switch: bool = False) -> A.OpsParams:
    p = replace(base, ullage_ready_advance_h=ullage_h, shore_cap_add_tph=shore_tph)
    occ, q = BERTH_WINDOWS[berth_window]
    if occ is not None:
        p = replace(p, berth_occupied_override=occ, berth_queue_override=q)
    if tank_switch:
        p = replace(p, changeover_reduction=p.changeover_reduction * 0.2, prep_reduction_h=1.0)
    return p


def lever_cost(ullage_h=0.0, shore_tph=0.0, berth_window="Current window", tank_switch=False,
               displaced_inr=0.0) -> float:
    c = ullage_h * LEVER_COST_INR["ullage_per_hour"] + shore_tph / 100 * LEVER_COST_INR["shore_per_100tph"]
    c += (LEVER_COST_INR["berth_window"] + displaced_inr) if berth_window != "Current window" else 0.0
    c += LEVER_COST_INR["tank_switch"] if tank_switch else 0.0
    return c


def _row(label, base_r, r, cost, fx):
    avoided_usd = base_r["e_dem_usd"] - r["e_dem_usd"]
    return dict(lever=label, p_demurrage=r["p_demurrage"], e_dem_usd=r["e_dem_usd"],
                dem_h_saved=base_r["e_dem_h"] - r["e_dem_h"],
                gross_h_saved=base_r["e_turnaround_h"] - r["e_turnaround_h"],
                avoided_inr=avoided_usd * fx, cost_inr=cost, net_inr=avoided_usd * fx - cost)


def voyage_simulator(plan: VoyagePlan, ullage_h=4.0, shore_tph=500.0,
                     berth_window="Later window (berth expected free)", tank_switch=True,
                     displaced_inr=0.0, base: A.OpsParams = A.BASELINE, n=1000,
                     fx=A.INR_PER_USD) -> pd.DataFrame:
    """Each lever alone, all combined, and the interaction, for ONE incoming voyage."""
    b = mc_risk(plan, base, n)
    singles = [
        (f"Ullage ready {ullage_h:g} h earlier", dict(ullage_h=ullage_h)),
        (f"Shore receipt +{shore_tph:g} t/h", dict(shore_tph=shore_tph)),
        (f"Berth window: {berth_window}", dict(berth_window=berth_window, displaced_inr=displaced_inr)),
        ("Tank switching done before arrival", dict(tank_switch=tank_switch)),
    ]
    rows = [dict(lever="Current plan", p_demurrage=b["p_demurrage"], e_dem_usd=b["e_dem_usd"],
                 dem_h_saved=0.0, gross_h_saved=0.0, avoided_inr=0.0, cost_inr=0.0, net_inr=0.0)]
    for label, kw in singles:
        if kw.get("berth_window") == "Current window" or (kw.get("tank_switch") is False) \
                or kw.get("ullage_h") == 0 or kw.get("shore_tph") == 0:
            continue
        kwp = {k: v for k, v in kw.items() if k != "displaced_inr"}
        rows.append(_row(label, b, mc_risk(plan, make_params(base, **kwp), n), lever_cost(**kw), fx))
    allkw = dict(ullage_h=ullage_h, shore_tph=shore_tph, berth_window=berth_window, tank_switch=tank_switch)
    rows.append(_row("All selected levers together", b, mc_risk(plan, make_params(base, **allkw), n),
                     lever_cost(**allkw, displaced_inr=displaced_inr), fx))
    d = pd.DataFrame(rows)
    singles_sum = d.iloc[1:-1].avoided_inr.sum()
    d.attrs["interaction_inr"] = d.iloc[-1].avoided_inr - singles_sum
    return d


def fleet_levers(n=3000, seed=7, voyages=A.VOYAGES_PER_YEAR_BASE, fx=A.INR_PER_USD) -> pd.DataFrame:
    """The four management questions, answered for the annual programme (synthetic)."""
    base = monte_carlo(A.BASELINE, n, seed)
    cases = {
        "Ullage ready 4 h earlier": (make_params(ullage_h=4), lever_cost(ullage_h=4)),
        "Shore receipt +500 t/h": (make_params(shore_tph=500), lever_cost(shore_tph=500)),
        "Later berth window (berth expected free)": (make_params(berth_window="Later window (berth expected free)"), 0.0),
        "Tank switching done before arrival": (make_params(tank_switch=True), lever_cost(tank_switch=True)),
        "All four together": (make_params(ullage_h=4, shore_tph=500, berth_window="Later window (berth expected free)",
                                          tank_switch=True),
                              lever_cost(ullage_h=4, shore_tph=500, tank_switch=True)),
    }
    rows = []
    for k, (p, cost) in cases.items():
        d = monte_carlo(p, n, seed)
        av = (base.dem_usd.mean() - d.dem_usd.mean()) * fx
        rows.append({"What if": k, "P(demurrage)": d.overrun.mean(),
                     "Demurrage h avoided / voyage": base.dem_h.mean() - d.dem_h.mean(),
                     "Avoided ₹ lakh / voyage": av / 1e5, "Lever cost ₹ lakh / voyage": cost / 1e5,
                     "Net ₹ lakh / voyage": (av - cost) / 1e5,
                     "Net ₹ crore / year": (av - cost) * voyages / 1e7})
    t = pd.DataFrame(rows)
    t.attrs["baseline_p"] = base.overrun.mean()
    t.attrs["baseline_e_dem_usd"] = base.dem_usd.mean()
    return t


def marginal_curves(n=2000, seed=7, fx=A.INR_PER_USD) -> Dict[str, pd.DataFrame]:
    """Value of each extra hour of ullage readiness and each extra 100 t/h of shore receipt."""
    base = monte_carlo(A.BASELINE, n, seed).dem_usd.mean()
    ull = []
    for h in [0, 2, 4, 8, 12, 16, 24]:
        m = monte_carlo(make_params(ullage_h=h), n, seed).dem_usd.mean() if h else base
        ull.append(dict(hours=h, avoided_lakh_per_voyage=(base - m) * fx / 1e5))
    sh = []
    for x in [0, 250, 500, 750, 1000, 1500]:
        m = monte_carlo(make_params(shore_tph=x), n, seed).dem_usd.mean() if x else base
        sh.append(dict(tph=x, avoided_lakh_per_voyage=(base - m) * fx / 1e5))
    return {"ullage": pd.DataFrame(ull), "shore": pd.DataFrame(sh)}
