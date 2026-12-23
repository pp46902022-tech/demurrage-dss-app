"""
PRESCRIPTIVE ANALYTICS (Workstream 6): Monte Carlo what-if simulation, per-voyage decision
rule and a MILP for allocating scarce ullage-preparation capacity across upcoming arrivals.

Every simulated voyage is passed through the CONTRACT ENGINE, so savings are measured as
change in PAYABLE demurrage - not hours x rate. Three quantities are always separated:
  gross time saved        (turnaround hours)
  countable time saved    (laytime + demurrage hours under the contract)
  avoidable demurrage     (USD/INR actually not payable)
"""
from __future__ import annotations

import time as _time
from collections import OrderedDict
from dataclasses import fields, replace
from datetime import datetime, timedelta
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from . import assumptions as A
from .laytime_engine import calculate
from .voyage_model import VoyagePlan, sample_plan, simulate_voyage

H = timedelta(hours=1)


def _run_one(plan: VoyagePlan, p: A.OpsParams, rng) -> dict:
    sof, info = simulate_voyage(plan, p, rng)
    r = calculate(sof, plan.contract, want_segments=False)     # totals only: same numbers, faster
    return dict(turnaround_h=(sof.hoses_disconnected - sof.arrival_anchorage) / H,
                countable_h=r.laytime_used_h + r.demurrage_h, dem_h=r.demurrage_h,
                dem_usd=r.demurrage_usd, overrun=int(r.demurrage_h > 0),
                prewait_countable_h=r.counted_before_allfast_h,
                wait_h=(sof.all_fast - sof.arrival_anchorage) / H,                       # waiting before berthing
                berth_delay_h=max(0.0, (sof.all_fast - plan.eta) / H),                  # berthing later than planned ETA
                discharge_h=(sof.discharge_completed - sof.discharge_commenced) / H,     # pumping start to end
                berth_h=(sof.hoses_disconnected - sof.all_fast) / H,
                delay_h=_delay_hours(sof))


def _delay_hours(sof) -> float:
    """Total voyage-related delay: union of all non-baseline delay intervals plus unexplained anchorage
    waiting (arrival to all fast, less shifting), without double counting overlaps."""
    from src.laytime_engine import BASELINE_CAUSES
    ivs = sorted((iv.start, iv.end) for iv in sof.intervals
                 if iv.cause not in BASELINE_CAUSES and iv.cause != "SHIFTING_ANCH_TO_BERTH" and iv.end > iv.start)
    ivs.append((sof.arrival_anchorage, sof.all_fast))
    ivs.sort()
    tot, cur_s, cur_e = 0.0, None, None
    for a, b in ivs:
        if cur_e is None or a > cur_e:
            if cur_e is not None:
                tot += (cur_e - cur_s) / H
            cur_s, cur_e = a, b
        else:
            cur_e = max(cur_e, b)
    if cur_e is not None:
        tot += (cur_e - cur_s) / H
    shift = sum((iv.end - iv.start) / H for iv in sof.intervals if iv.cause == "SHIFTING_ANCH_TO_BERTH")
    return max(0.0, tot - shift)


RANGE_FIELDS = {"dem_usd": "Demurrage (USD)", "wait_h": "Waiting before berthing (h)",
                "berth_delay_h": "Berthing delay vs planned ETA (h)",
                "discharge_h": "Discharge duration (h)", "delay_h": "Total voyage-related delay (h)",
                "turnaround_h": "Time in port (h)"}


def ranges(d: pd.DataFrame) -> pd.DataFrame:
    """P10 / P50 / P90 of each quantity across the replays (model ranges, before any calibration)."""
    rows = []
    for k, lbl in RANGE_FIELDS.items():
        if k in d:
            q = d[k].quantile([0.1, 0.5, 0.9]).to_numpy()
            rows.append(dict(key=k, quantity=lbl, p10=q[0], p50=q[1], p90=q[2], mean=float(d[k].mean())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------
# Result cache: the same voyage + parameters + run count + seed always gives the same
# answer (seeded random numbers), so results are reused across screens and reruns.
# The key covers every input that changes the result, so it cannot go stale.
# ---------------------------------------------------------------------------------
_MC_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_MC_MAX = 400
MC_STATS = {"hits": 0, "misses": 0, "seconds": 0.0}


def _params_key(p: A.OpsParams) -> tuple:
    out = []
    for f in fields(p):
        v = getattr(p, f.name)
        if f.name in ("history", "tank_projection"):
            out.append(None if v is None else getattr(v, "token", id(v)))
        else:
            out.append(v)
    return tuple(out)


def _plan_key(plan: VoyagePlan) -> tuple:
    return (plan.voyage_id, plan.eta, plan.vessel_class, plan.cargo_t, plan.dwt_t, repr(plan.contract),
            plan.queue_index, plan.ullage_tight_flag, plan.eta_deviation_h, plan.vessel_pump_rate_tph)


def clear_cache():
    _MC_CACHE.clear()


def monte_carlo(p: A.OpsParams, n: int = 4000, seed: int = 7, plan_mod=None) -> pd.DataFrame:
    """Simulate n voyages drawn from the plan distribution (common random numbers by index)."""
    rows = []
    base = datetime(2026, 4, 1)
    for i in range(n):
        rp = np.random.default_rng([seed, i, 0])
        eta = base + timedelta(days=float(rp.uniform(0, 365)), hours=int(rp.integers(0, 24)))
        plan = sample_plan(rp, f"MC-{i}", eta.replace(minute=0, second=0, microsecond=0), p)
        if plan_mod:
            plan = plan_mod(plan)
        rows.append(_run_one(plan, p, np.random.default_rng([seed, i, 1])))
    return pd.DataFrame(rows)


def scenario_table(n: int = 4000, seed: int = 7, voyages_per_year: int = A.VOYAGES_PER_YEAR_BASE,
                   scenarios: Dict[str, A.OpsParams] = None, plan_mod=None,
                   cost_mult: float = 1.0, fx: float = A.INR_PER_USD) -> pd.DataFrame:
    scenarios = scenarios or A.SCENARIOS
    res = {k: monte_carlo(p, n, seed, plan_mod) for k, p in scenarios.items()}
    b = res["S1 Baseline"]
    rows = []
    for k, d in res.items():
        cost = A.INTERVENTION_COSTS[k]
        annual_cost = cost_mult * (cost["per_voyage"] * voyages_per_year + cost["annual_fixed"])
        avoided_usd = b.dem_usd.mean() - d.dem_usd.mean()
        annual_avoided_inr = avoided_usd * fx * voyages_per_year
        rows.append({
            "scenario": k,
            "P(demurrage)": d.overrun.mean(),
            "turnaround_h": d.turnaround_h.mean(),
            "countable_h": d.countable_h.mean(),
            "demurrage_h": d.dem_h.mean(),
            "E[demurrage] USD/voyage": d.dem_usd.mean(),
            "P90 demurrage USD": d.dem_usd.quantile(0.9),
            "gross_time_saved_h": b.turnaround_h.mean() - d.turnaround_h.mean(),
            "countable_time_saved_h": b.countable_h.mean() - d.countable_h.mean(),
            "demurrage_h_saved": b.dem_h.mean() - d.dem_h.mean(),
            "avoided USD/voyage": avoided_usd,
            "annual avoided INR cr": annual_avoided_inr / 1e7,
            "annual opex INR cr": annual_cost / 1e7,
            "capex INR cr": cost_mult * cost["capex"] / 1e7,
            "annual net benefit INR cr": (annual_avoided_inr - annual_cost) / 1e7,
        })
    t = pd.DataFrame(rows)
    t["conversion: countable/gross"] = t.countable_time_saved_h / t.gross_time_saved_h.replace(0, np.nan)
    t["conversion: dem_h/gross"] = t.demurrage_h_saved / t.gross_time_saved_h.replace(0, np.nan)
    return t


# ---------------------------------------------------------------------------------
# Per-voyage risk and decision rule (used by the prototype and the MILP)
# ---------------------------------------------------------------------------------
OPTIONS = {
    "None": A.BASELINE,
    "Ullage prep": replace(A.BASELINE, p_ullage_not_ready=0.08),
    "Shore boost": replace(A.BASELINE, shore_cap_multiplier=1.20, changeover_reduction=0.5,
                           p_shore_breakdown=0.08),
    "Ullage prep + Shore boost": replace(A.BASELINE, p_ullage_not_ready=0.08, shore_cap_multiplier=1.20,
                                         changeover_reduction=0.5, p_shore_breakdown=0.08),
}
OPTION_COST_INR = {"None": 0, "Ullage prep": 350_000, "Shore boost": 150_000,
                   "Ullage prep + Shore boost": 500_000}


def mc_risk(plan: VoyagePlan, p: A.OpsParams = A.BASELINE, n: int = 1000, seed: int = 11) -> dict:
    key = repr((_plan_key(plan), _params_key(p), int(n), int(seed)))
    hit = _MC_CACHE.get(key)
    if hit is not None:
        _MC_CACHE.move_to_end(key)
        MC_STATS["hits"] += 1
        return hit
    t0 = _time.perf_counter()
    rows = [_run_one(plan, p, np.random.default_rng([seed, i])) for i in range(n)]
    d = pd.DataFrame(rows)
    out = dict(p_demurrage=d.overrun.mean(), e_dem_usd=d.dem_usd.mean(),
               p50_dem_usd=d.dem_usd.quantile(0.5), p90_dem_usd=d.dem_usd.quantile(0.9),
               e_turnaround_h=d.turnaround_h.mean(), e_countable_h=d.countable_h.mean(),
               e_dem_h=d.dem_h.mean(), e_prewait_countable_h=d.prewait_countable_h.mean(), samples=d,
               p10_dem_usd=d.dem_usd.quantile(0.1), ranges=ranges(d))
    MC_STATS["misses"] += 1
    MC_STATS["seconds"] += _time.perf_counter() - t0
    _MC_CACHE[key] = out
    if len(_MC_CACHE) > _MC_MAX:
        _MC_CACHE.popitem(last=False)
    return out


def voyage_decision(plan: VoyagePlan, n: int = 600, fx: float = A.INR_PER_USD,
                    ullage_feasible: bool = True, boost_feasible: bool = True,
                    options: Dict[str, A.OpsParams] = None, costs: Dict[str, float] = None) -> pd.DataFrame:
    """Expected net benefit of each option vs doing nothing. Recommend only if > 0 and feasible."""
    options = options or OPTIONS
    costs = costs or OPTION_COST_INR
    base = mc_risk(plan, options["None"], n)
    rows = []
    for k, p in options.items():
        r = base if k == "None" else mc_risk(plan, p, n)
        feasible, why = True, "Feasible"
        if "Ullage" in k and not ullage_feasible:
            feasible, why = False, "No compatible tank can be drawn down in time (segregation/ullage)"
        if "Shore" in k and not boost_feasible:
            feasible, why = False, "Booster/line not available or pressure limit reached"
        if "Shore" in k and plan.vessel_pump_rate_tph <= A.BASELINE.shore_cap_mean_tph * 0.95:
            why = "Vessel-limited discharge: extra shore capacity adds little" if feasible else why
        avoided_inr = (base["e_dem_usd"] - r["e_dem_usd"]) * fx
        rows.append(dict(option=k, feasible=feasible, note=why, p_demurrage=r["p_demurrage"],
                         e_dem_usd=r["e_dem_usd"], gross_h_saved=base["e_turnaround_h"] - r["e_turnaround_h"],
                         countable_h_saved=base["e_countable_h"] - r["e_countable_h"],
                         avoided_inr=avoided_inr, cost_inr=costs[k], net_inr=avoided_inr - costs[k]))
    d = pd.DataFrame(rows)
    ok = d[(d.feasible) & (d.net_inr > 0) & (d.option != "None")]
    best = ok.sort_values("net_inr", ascending=False).option.iloc[0] if len(ok) else "None"
    d["recommended"] = d.option == best
    return d


# ---------------------------------------------------------------------------------
# MILP: allocate options across a 90-day arrival programme under shared capacity
# ---------------------------------------------------------------------------------
def milp_programme(plans: List[VoyagePlan], n_mc: int = 400, fx: float = A.INR_PER_USD,
                   ullage_window_days: float = 10.0, max_ullage_in_window: int = 2,
                   boost_budget_inr: float = 900_000, incompatible: set = frozenset()):
    """
    Decision variables  x[v,o] in {0,1}: voyage v receives option o (o in OPTIONS).
    Objective           min sum_v sum_o x[v,o] * (E[demurrage_v,o] * fx + cost_o)
    Constraints
      (1) sum_o x[v,o] = 1                                  one option per voyage
      (2) for every window W of `ullage_window_days`:
          sum_{v in W} sum_{o uses ullage} x[v,o] <= max_ullage_in_window   (shared tankage)
      (3) sum_v sum_{o uses boost} x[v,o] * boost_cost <= boost_budget_inr  (shared booster/opex)
      (4) x[v,o] = 0 if o uses ullage and v's grade is incompatible with drawable tanks
    """
    opts = list(OPTIONS)
    V, O = len(plans), len(opts)
    cost = np.zeros((V, O))
    edem = np.zeros((V, O))
    for i, pl in enumerate(plans):
        for j, o in enumerate(opts):
            r = mc_risk(pl, OPTIONS[o], n_mc, seed=100 + i)
            edem[i, j] = r["e_dem_usd"] * fx
            cost[i, j] = edem[i, j] + OPTION_COST_INR[o]
    c = cost.ravel()
    A_rows, lb, ub = [], [], []
    for i in range(V):                                   # (1)
        row = np.zeros(V * O); row[i * O:(i + 1) * O] = 1
        A_rows.append(row); lb.append(1); ub.append(1)
    uses_u = np.array(["Ullage" in o for o in opts])
    uses_b = np.array(["Shore" in o for o in opts])
    for i, pi in enumerate(plans):                       # (2) windows anchored at each arrival
        row = np.zeros(V * O)
        for k, pk in enumerate(plans):
            if pi.eta <= pk.eta < pi.eta + timedelta(days=ullage_window_days):
                row[k * O:(k + 1) * O] = uses_u
        A_rows.append(row); lb.append(0); ub.append(max_ullage_in_window)
    row = np.zeros(V * O)                                # (3)
    for i in range(V):
        row[i * O:(i + 1) * O] = uses_b * OPTION_COST_INR["Shore boost"]
    A_rows.append(row); lb.append(0); ub.append(boost_budget_inr)
    ubx = np.ones(V * O)                                 # (4)
    for i, pl in enumerate(plans):
        if pl.voyage_id in incompatible:
            ubx[i * O:(i + 1) * O][uses_u] = 0
    res = milp(c, constraints=LinearConstraint(np.array(A_rows), lb, ub),
               integrality=np.ones(V * O), bounds=Bounds(np.zeros(V * O), ubx))
    x = np.round(res.x).reshape(V, O)
    out = []
    for i, pl in enumerate(plans):
        j = int(np.argmax(x[i]))
        out.append(dict(voyage_id=pl.voyage_id, eta=pl.eta, basis="FOB" if pl.contract.layer == "CHARTER_PARTY" else "CFR",
                        vessel=pl.vessel_class, cargo_t=pl.cargo_t, laytime_h=pl.contract.laytime_allowed_h,
                        ullage_tight=pl.ullage_tight_flag, grade_incompatible=pl.voyage_id in incompatible,
                        E_dem_none_inr=edem[i, 0], chosen=opts[j], E_dem_chosen_inr=edem[i, j],
                        option_cost_inr=OPTION_COST_INR[opts[j]],
                        net_saving_inr=edem[i, 0] - edem[i, j] - OPTION_COST_INR[opts[j]]))
    df = pd.DataFrame(out)
    summary = dict(status=res.message, objective_inr=res.fun,
                   do_nothing_inr=cost[:, 0].sum(),
                   do_everything_unconstrained_infeasible_inr=float(cost[:, opts.index("Ullage prep + Shore boost")].sum()),
                   net_saving_vs_nothing_inr=cost[:, 0].sum() - res.fun)
    return df, summary


def programme_plans(n: int = 12, seed: int = 404, start=datetime(2026, 12, 1)) -> List[VoyagePlan]:
    rng = np.random.default_rng(seed)
    days = np.sort(rng.uniform(0, 90, n))
    return [sample_plan(rng, f"PRG-{i + 1:02d}", (start + timedelta(days=float(d))).replace(
        hour=int(rng.integers(0, 24)), minute=0)) for i, d in enumerate(days)]
