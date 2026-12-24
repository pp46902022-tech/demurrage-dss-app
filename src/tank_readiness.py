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

The planners are deterministic, so each is run on three plant-throughput cases (throughput 15%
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

CASES = [("Throughput 15% lower", 0.85, 0.25), ("As planned", 1.00, 0.50), ("Throughput 10% higher", 1.10, 0.25)]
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


MAINT_ALL_DAYS = 400          # "under maintenance" = out of service for the whole planning horizon


def is_yes(v) -> bool:
    return str(v).strip().lower() in ("yes", "y", "true", "1")


def tanks_from_df(tdf: pd.DataFrame) -> List[Tank]:
    """Tank table -> tanks. Maintenance: column under_maint (Yes / No) = out of service for the whole horizon;
    older tables with maint_from / maint_to (day numbers) are still read."""
    out = []
    for r in tdf.itertuples():
        if pd.isna(r.id) or pd.isna(r.cap_t):
            continue
        g = r.grade0 if isinstance(r.grade0, str) and r.grade0 in GRADES else None
        if hasattr(r, "under_maint"):
            maint = set(range(MAINT_ALL_DAYS)) if is_yes(r.under_maint) else set()
        else:
            mf = int(r.maint_from) if pd.notna(getattr(r, "maint_from", np.nan)) else -1
            mt = int(r.maint_to) if pd.notna(getattr(r, "maint_to", np.nan)) else -1
            maint = set(range(mf, mt + 1)) if mf >= 0 else set()
        out.append(Tank(str(r.id), float(r.cap_t), float(r.heel_t or 0), float(r.inv0_t or 0), g, maint))
    return out


def arrivals_to_parcels_df(adf: pd.DataFrame, day0) -> pd.DataFrame:
    """Arrivals table with an arrival_date column -> the optimiser's arrival_day (days from day 0)."""
    d = adf.copy()
    if "arrival_date" in d:
        ad = pd.to_datetime(d["arrival_date"], errors="coerce")
        d["arrival_day"] = (ad.dt.normalize() - pd.Timestamp(day0)).dt.days
    keep = [c for c in ["id", "grade", "qty_t", "arrival_day", "dem_rate_usd_day", "vessel"] if c in d]
    return d[keep]


def grade_shares(tdf: pd.DataFrame, adf: pd.DataFrame) -> Dict[str, float]:
    """Split of total plant throughput by crude family when the crude plan gives only a total: in proportion to the
    crude of each family available (pumpable stock in tanks + listed arrivals)."""
    avail = {g: 0.0 for g in GRADES}
    for r in tdf.itertuples():
        g = getattr(r, "grade0", None)
        if isinstance(g, str) and g in GRADES:
            avail[g] += max(0.0, float(r.inv0_t or 0) - float(r.heel_t or 0))
    for r in adf.itertuples():
        if getattr(r, "grade", None) in GRADES and pd.notna(r.qty_t):
            avail[r.grade] += float(r.qty_t)
    tot = sum(avail.values())
    return {g: (avail[g] / tot if tot > 0 else 1 / len(GRADES)) for g in GRADES}


def parse_crude_plan(df: pd.DataFrame, day0) -> pd.DataFrame:
    """PIMS / crude-plan file -> day, total_tpd and, if given, LS_tpd / MS_tpd / HS_tpd.
    Accepts a day (from day 0) or date column; a total column named throughput_tpd, total_tpd or crude_tpd;
    per-family columns optional."""
    low = {c.strip().lower(): c for c in df.columns}
    out = pd.DataFrame()
    if "day" in low:
        out["day"] = pd.to_numeric(df[low["day"]], errors="coerce")
    elif "date" in low:
        out["day"] = (pd.to_datetime(df[low["date"]], errors="coerce").dt.normalize() - pd.Timestamp(day0)).dt.days
    else:
        raise ValueError("the crude plan needs a day or date column")
    for g in GRADES:
        c = low.get(f"{g.lower()}_tpd")
        out[f"{g}_tpd"] = pd.to_numeric(df[c], errors="coerce") if c else np.nan
    tc = next((low[k] for k in ("throughput_tpd", "total_tpd", "crude_tpd", "throughput") if k in low), None)
    out["total_tpd"] = pd.to_numeric(df[tc], errors="coerce") if tc else out[[f"{g}_tpd" for g in GRADES]].sum(axis=1, min_count=1)
    if out["total_tpd"].isna().all():
        raise ValueError("the crude plan needs a throughput_tpd (total) column or LS_tpd / MS_tpd / HS_tpd columns")
    return out.dropna(subset=["day"])


def plan_from_throughput(horizon: int, total_tpd: float, shares: Dict[str, float],
                         crude: Optional[pd.DataFrame] = None) -> Dict[str, List[float]]:
    """Daily draw by crude family. Constant total throughput split by `shares`; a parsed crude plan overrides the
    days it covers (per-family columns where given, otherwise its total split by `shares`)."""
    plan = {g: [float(total_tpd) * shares[g]] * horizon for g in GRADES}
    if crude is not None and len(crude):
        for r in crude.itertuples():
            dday = int(r.day)
            if not 0 <= dday < horizon:
                continue
            per = {g: getattr(r, f"{g}_tpd") for g in GRADES}
            if all(pd.notna(v) for v in per.values()):
                for g in GRADES:
                    plan[g][dday] = float(per[g])
            elif pd.notna(r.total_tpd):
                for g in GRADES:
                    plan[g][dday] = float(r.total_tpd) * shares[g]
    return plan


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
    """Run both tank planners on three plant-throughput cases with the sidebar ship included."""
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
