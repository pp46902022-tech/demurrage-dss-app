"""
FINANCIAL & ECONOMIC MODEL (Workstream 7) - auditable; every input from assumptions.py.

Two savings streams, kept separate:
  1. PREVENTION      - avoidable demurrage from operational interventions (engine-validated
                       through simulation; NOT hours x rate)
  2. CLAIM VALIDATION- over-claim identified by the engine (shifting counted, half-rate at full,
                       missing warranty deduction) + claims outside the time bar
Net Benefit = Avoidable demurrage savings - Additional operating cost - Intervention cost
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from . import assumptions as A
from .prescriptive import scenario_table


def claim_validation_stream(v: pd.DataFrame, fx=A.INR_PER_USD) -> dict:
    years = v.fiscal_year.nunique()
    over = (v.demurrage_claimed_usd - v.demurrage_validated_usd).clip(lower=0)
    tb = v.loc[v.time_barred, "demurrage_validated_usd"]
    return dict(overclaim_inr_pa=over.sum() * fx / years,
                timebar_inr_pa=tb.sum() * fx / years,
                overclaim_pct_of_claims=100 * over.sum() / v.demurrage_claimed_usd.sum())


CASES = {
    #               prevention effectiveness, cost multiplier, claim capture, time-bar recovery, voyages
    "Conservative": dict(eff=0.5, cost=1.3, capture=0.5, timebar=0.0, voyages=40),
    "Base":         dict(eff=1.0, cost=1.0, capture=A.CLAIM_VALIDATION_CAPTURE, timebar=0.5, voyages=50),
    "Optimistic":   dict(eff=1.0, cost=0.8, capture=0.85, timebar=0.8, voyages=60),
}


def business_case(scen: pd.DataFrame, cv: dict, scenario="S5 Integrated") -> pd.DataFrame:
    row = scen.set_index("scenario").loc[scenario]
    per_voy_avoided_inr = row["avoided USD/voyage"] * A.INR_PER_USD
    costs = A.INTERVENTION_COSTS[scenario]
    out = []
    for name, k in CASES.items():
        prev = per_voy_avoided_inr * k["voyages"] * k["eff"]
        scale = k["voyages"] / A.VOYAGES_PER_YEAR_BASE
        claim = cv["overclaim_inr_pa"] * scale * k["capture"] + cv["timebar_inr_pa"] * scale * k["timebar"]
        opex = k["cost"] * (costs["per_voyage"] * k["voyages"] + costs["annual_fixed"] + A.DSS_ANNUAL_OPEX_INR)
        capex = k["cost"] * (costs["capex"] + A.DSS_CAPEX_INR)
        net = prev + claim - opex
        npv = -capex + sum(net / (1 + A.DISCOUNT_RATE) ** t for t in range(1, A.HORIZON_YEARS + 1))
        out.append({"Case": name, "Voyages/yr": k["voyages"],
                    "Prevention savings (INR cr/yr)": prev / 1e7,
                    "Claim-validation savings (INR cr/yr)": claim / 1e7,
                    "Gross savings (INR cr/yr)": (prev + claim) / 1e7,
                    "Additional opex (INR cr/yr)": opex / 1e7,
                    "Net annual benefit (INR cr)": net / 1e7,
                    "Capex (INR cr)": capex / 1e7,
                    "Simple ROI (net/capex, %)": 100 * net / capex if capex else np.nan,
                    "Payback (years)": capex / net if net > 0 else np.inf,
                    f"NPV {A.HORIZON_YEARS}y @{int(A.DISCOUNT_RATE*100)}% (INR cr)": npv / 1e7})
    return pd.DataFrame(out)


def tornado(n: int = 1500, seed: int = 21) -> pd.DataFrame:
    """One-at-a-time sensitivity of S5 annual net prevention benefit (INR cr)."""
    S = {"S1 Baseline": A.SCENARIOS["S1 Baseline"], "S5 Integrated": A.SCENARIOS["S5 Integrated"]}

    def net(scen=S, plan_mod=None, cost_mult=1.0, voy=A.VOYAGES_PER_YEAR_BASE):
        t = scenario_table(n, seed, voy, scen, plan_mod, cost_mult).set_index("scenario")
        return t.loc["S5 Integrated", "annual net benefit INR cr"]

    def both(**kw):
        return {k: replace(p, **{f: getattr(p, f) * m for f, m in kw.items()}) for k, p in S.items()}

    def pm_rate(m):
        return lambda pl: replace(pl, contract=replace(pl.contract, demurrage_rate_usd_day=pl.contract.demurrage_rate_usd_day * m))

    def pm_cargo(m):
        return lambda pl: replace(pl, cargo_t=pl.cargo_t * m)

    def pm_lay(d):
        return lambda pl: replace(pl, contract=replace(pl.contract, laytime_allowed_h=pl.contract.laytime_allowed_h + d))

    base = net()
    tests = {
        "Demurrage rate ±30%": (dict(plan_mod=pm_rate(0.7)), dict(plan_mod=pm_rate(1.3))),
        "Cargo size ±15%": (dict(plan_mod=pm_cargo(0.85)), dict(plan_mod=pm_cargo(1.15))),
        "Laytime allowed ±6 h": (dict(plan_mod=pm_lay(+6)), dict(plan_mod=pm_lay(-6))),
        "Port waiting time ±30%": (dict(scen=both(mean_congestion_wait_h=0.7)), dict(scen=both(mean_congestion_wait_h=1.3))),
        "Shore discharge rate ±15%": (dict(scen=both(shore_cap_mean_tph=1.15)), dict(scen=both(shore_cap_mean_tph=0.85))),
        "Baseline ullage shortfall ±50%": (
            dict(scen={"S1 Baseline": replace(S["S1 Baseline"], p_ullage_not_ready=0.15), "S5 Integrated": S["S5 Integrated"]}),
            dict(scen={"S1 Baseline": replace(S["S1 Baseline"], p_ullage_not_ready=0.45), "S5 Integrated": S["S5 Integrated"]})),
        "Intervention costs ±30%": (dict(cost_mult=1.3), dict(cost_mult=0.7)),
        "Annual voyages ±20%": (dict(voy=40), dict(voy=60)),
    }
    rows = []
    for k, (lo, hi) in tests.items():
        a, b = net(**lo), net(**hi)
        rows.append(dict(driver=k, low_case=min(a, b), high_case=max(a, b), base=base,
                         swing=abs(b - a)))
    return pd.DataFrame(rows).sort_values("swing", ascending=False)
