"""
AUTOMATIC TANK READINESS  (Enhancement 6)
=========================================
Replaces the two manual inputs ("probability ullage ready" and "ullage tight") with one
figure worked out from the tank farm:

    tank levels (gauging snapshot)  +  crude plan by day (PIMS / CDU schedule)
    +  expected arrivals (with the sidebar ship)  ->  tank planner run in the background
    ->  expected wait for tank space for THIS ship  ->  Monte Carlo  ->  contract engine

Two tank plans are run, so the app can show what will happen AND what could happen:
  * "Rule of thumb"   - greedy FIFO practice (what happens if nothing changes)
  * "Optimiser plan"  - the MILP tank plan from the Tank ullage optimiser
The gap between them is the value of following the optimiser.

The planners are deterministic, so each is run on three draw-rate cases (plant draws 15%
less / as planned / 10% more, weights 25/50/25). Each Monte Carlo replay picks a case, so
the dashboard keeps a CHANCE of a tank-space delay instead of one fixed number.

Resolution: the planners work in whole days. The wait in hours is
    0                                    if the ship is received on its arrival day
    delay_days x 24 - arrival hour       otherwise
An hourly view of the 48 h around arrival (including space freed while pumping) is the
planned next step.

Levers keep working: "ullage ready N h earlier" shortens the wait by N hours; options that
lower p_ullage_not_ready (early draw-down) keep the same share of the projected wait as of
the 30% reference (e.g. 8% -> about 27% of the wait remains).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .ullage_optimizer import Tank, Parcel, UllageCase, optimise, greedy_baseline, GRADES

CASES = [("Plant draws 15% less", 0.85, 0.25), ("As planned", 1.00, 0.50), ("Plant draws 10% more", 1.10, 0.25)]
PLANS = {"optimiser": "Optimiser plan", "rule": "Rule of thumb (nothing changes)"}
SHIP_ID = "SHIP"


def apply_edits(base: pd.DataFrame, state) -> pd.DataFrame:
    """Rebuild a st.data_editor result from its session-state edits (so the values can be
    read before the editor is drawn later in the script)."""
    df = base.copy().reset_index(drop=True)
    if not isinstance(state, dict):
        return df
    for r, ch in (state.get("edited_rows") or {}).items():
        r = int(r)
        if r < len(df):
            for col, val in ch.items():
                if col in df.columns:
                    df.at[r, col] = val
    dels = sorted({int(x) for x in (state.get("deleted_rows") or [])})
    if dels:
        df = df.drop(index=[d for d in dels if d < len(df)]).reset_index(drop=True)
    add = [a for a in (state.get("added_rows") or []) if a]
    if add:
        df = pd.concat([df, pd.DataFrame(add)], ignore_index=True)
    return df


def tanks_from_df(tdf: pd.DataFrame) -> List[Tank]:
    out = []
    for r in tdf.itertuples():
        if pd.isna(r.id) or pd.isna(r.cap_t):
            continue
        g = r.grade0 if isinstance(r.grade0, str) and r.grade0 in GRADES else None
        mf = int(r.maint_from) if pd.notna(r.maint_from) else -1
        mt = int(r.maint_to) if pd.notna(r.maint_to) else -1
        out.append(Tank(str(r.id), float(r.cap_t), float(r.heel_t or 0), float(r.inv0_t or 0), g,
                        set(range(mf, mt + 1)) if mf >= 0 else set()))
    return out


def parcels_from_df(pdf: pd.DataFrame) -> List[Parcel]:
    out = []
    for r in pdf.itertuples():
        if pd.isna(r.id) or pd.isna(r.qty_t) or pd.isna(r.arrival_day):
            continue
        out.append(Parcel(str(r.id), str(r.grade), float(r.qty_t), int(r.arrival_day),
                          float(r.dem_rate_usd_day), str(r.vessel)))
    return out


def plan_from_inputs(horizon: int, ls: float, ms: float, hs: float, pims: Optional[pd.DataFrame]) -> Dict[str, List[float]]:
    """Daily crude draw by grade family. A PIMS / schedule file (day, LS_tpd, MS_tpd, HS_tpd)
    overrides the constant rates for the days it covers."""
    plan = {"LS": [float(ls)] * horizon, "MS": [float(ms)] * horizon, "HS": [float(hs)] * horizon}
    if pims is not None and len(pims):
        for r in pims.itertuples():
            dday = int(r.day)
            if 0 <= dday < horizon:
                for g in GRADES:
                    col = f"{g}_tpd"
                    if hasattr(r, col) and pd.notna(getattr(r, col)):
                        plan[g][dday] = float(getattr(r, col))
    return plan


@dataclass
class TankProjection:
    basis: str                               # "optimiser" | "rule"
    arrival_day: int
    arrival_hour: float
    table: pd.DataFrame                      # plan x case results
    waits: Dict[str, List[float]]            # plan -> wait hours per case
    weights: List[float] = field(default_factory=lambda: [c[2] for c in CASES])
    fits: bool = True
    note: str = ""

    @property
    def token(self) -> str:
        return f"tank:{self.basis}:{tuple(self.waits[self.basis])}:{tuple(self.weights)}"

    def sample(self, u: float) -> float:
        cum = np.cumsum(self.weights)
        k = int(min(np.searchsorted(cum, u * cum[-1], side="right"), len(cum) - 1))
        return float(self.waits[self.basis][k])

    def expected_wait(self, plan: Optional[str] = None) -> float:
        w = self.waits[plan or self.basis]
        return float(np.dot(w, self.weights) / sum(self.weights))

    def chance_of_wait(self, plan: Optional[str] = None) -> float:
        w = np.array(self.waits[plan or self.basis])
        return float(np.dot(w > 0.25, self.weights) / sum(self.weights))


def project(tanks: List[Tank], parcels: List[Parcel], plan: Dict[str, List[float]], horizon: int,
            ship: Dict, replace_id: Optional[str], arrival_hour: float, basis: str = "optimiser") -> TankProjection:
    """Run both tank planners on three draw-rate cases with the sidebar ship included."""
    ps = [copy.deepcopy(p) for p in parcels if p.id != replace_id]
    ps.append(Parcel(SHIP_ID, ship["grade"], float(ship["qty_t"]), int(ship["arrival_day"]),
                     float(ship["dem_rate_usd_day"]), ship.get("vessel", "Sidebar ship")))
    rows, waits, fits = [], {"optimiser": [], "rule": []}, True
    for label, f, wgt in CASES:
        case = UllageCase(copy.deepcopy(tanks), copy.deepcopy(ps),
                          {g: [x * f for x in plan[g]] for g in GRADES}, int(horizon))
        for key, runner in (("optimiser", optimise), ("rule", greedy_baseline)):
            try:
                res = runner(case)
                a = res["alloc"]
                s = a[a.parcel == SHIP_ID]
                d = int(s.delay_days.max()) if len(s) else int(horizon - ship["arrival_day"])
                tanks_used = ", ".join(t for t in s.tank.astype(str) if not t.startswith("("))
                received = len(s) and not s.tank.astype(str).str.startswith("(").any()
            except Exception as e:                       # solver failure -> treat as not received
                d, tanks_used, received = int(horizon - ship["arrival_day"]), "", False
            if not received:
                fits = False
            w = 0.0 if d <= 0 else max(0.0, d * 24.0 - arrival_hour)
            waits[key].append(w)
            rows.append({"Tank plan": PLANS[key], "Case": label, "Weight": f"{wgt:.0%}",
                         "Receiving tanks": tanks_used or "none in horizon",
                         "Delay (days)": d, "Wait for tank space (h)": round(w, 1)})
    note = "" if fits else ("In at least one case the tank plan cannot receive this ship within the planning "
                            "horizon; the wait shown runs to the end of the horizon. Extend the horizon or "
                            "check the arrivals list.")
    return TankProjection(basis, int(ship["arrival_day"]), float(arrival_hour), pd.DataFrame(rows), waits, fits=fits, note=note)
