"""
VOYAGE READINESS & TANK ALLOCATION OPTIMIZER  (v2.4.0)
=====================================================
Is the refinery ready to receive the incoming ship? Built on the existing tank MILP
(src/ullage_optimizer.py), the discharge-rate engine and the Monte Carlo risk engine.

assess() runs the tank MILP on the 'as planned' crude draw with the incoming ship in the arrivals list
and reads off, for THIS ship:
  * receiving tanks and tonnes per tank (the MILP's allocation), receipt day and delay;
  * per tank: free space now, free space just before arrival, planned draw-down before arrival
    (= required evacuation), the time the tank first has room for its share (readiness time);
  * alternatives: other compatible tanks not under maintenance, ranked by free space at arrival;
  * a discharge sequence (tank with most free room first), tank switches and the stoppage they cost;
  * interruption risk where a tank's share exceeds its free space at arrival (receipt depends on the
    plant drawing from the tank during discharge);
  * feasibility of receiving the whole cargo on arrival, and bottlenecks.

readiness_score() combines five factors into 0-100 (weights below), each shown with its basis.
recommend() turns the findings into actions with reason, deadline, waiting avoided, demurrage avoided
and priority. missing_inputs() lists what is defaulted or unknown - nothing is assumed silently.

Resolution: the tank MILP plans in whole days; times within the arrival day come from the ETA.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import assumptions as A
from .ullage_optimizer import COMPAT_DEFAULT, GRADES, Parcel, Tank, UllageCase, greedy_baseline, optimise

SHIP = "SHIP"
WEIGHTS = {"Tank readiness": 30, "Berth / jetty": 20, "Discharge capability": 20, "Demurrage risk": 20,
           "Data completeness": 10}
BANDS = [(80, "READY", "good"), (60, "READY WITH ACTIONS", "info"), (40, "AT RISK", "warn"), (0, "NOT READY", "bad")]


@dataclass
class TankLine:
    tank: str
    grade_now: str
    tonnes: float
    free_now_t: float
    free_before_arrival_t: float
    draw_before_arrival_t: float        # planned draw-down from this tank before arrival (crude plan)
    required_evac_t: float              # minimum that MUST leave the tank before arrival to fit its share
    ready_day: Optional[int]
    ready_time: Optional[datetime]
    short_at_arrival_t: float           # share not covered by free space at arrival (needs draw during discharge)


@dataclass
class Assessment:
    ok: bool
    message: str
    status: str = ""
    receive_day: Optional[int] = None
    delay_days: int = 0
    received_t: float = 0.0
    cargo_t: float = 0.0
    lines: List[TankLine] = field(default_factory=list)
    alternatives: pd.DataFrame = field(default_factory=pd.DataFrame)
    sequence: pd.DataFrame = field(default_factory=pd.DataFrame)
    switches: int = 0
    switch_stoppage_h: float = 0.0
    feasible: bool = False
    bottlenecks: List[str] = field(default_factory=list)
    rule_tanks: str = ""
    rule_delay_days: int = 0
    conflicts: List[str] = field(default_factory=list)
    inventory: pd.DataFrame = field(default_factory=pd.DataFrame)
    alloc_all: pd.DataFrame = field(default_factory=pd.DataFrame)
    solve_s: float = 0.0


def _compatible(tank_grade: Optional[str], grade: str, compat=COMPAT_DEFAULT) -> bool:
    return tank_grade is None or tank_grade in compat.get(grade, {grade})     # compat: parcel grade -> tank designations


def assess(tanks: List[Tank], parcels: List[Parcel], plan: Dict[str, List[float]], horizon: int, ship: dict,
           replace_id: Optional[str], day0: datetime, eta: datetime, discharge_tph: float,
           changeover_h: float = 1.25, unavailable: tuple = ()) -> Assessment:
    import time as _t
    tanks = [copy.deepcopy(t) for t in tanks]
    for t in tanks:
        if t.id in unavailable:
            t.maint_days = set(range(horizon))
    ps = [copy.deepcopy(p) for p in parcels if p.id != replace_id]
    a_day = int(ship["arrival_day"])
    if not 0 <= a_day < horizon:
        return Assessment(False, "The ETA is outside the tank planning horizon (Tank plan screen).")
    ps.append(Parcel(SHIP, ship["grade"], float(ship["qty_t"]), a_day, float(ship["dem_rate_usd_day"]),
                     ship.get("vessel", "Incoming ship")))
    case = UllageCase(tanks, ps, {g: list(plan[g]) for g in GRADES}, int(horizon))
    t0 = _t.perf_counter()
    try:
        res = optimise(case)
    except Exception as e:
        return Assessment(False, f"Tank optimiser failed: {e}")
    solve = _t.perf_counter() - t0
    al, inv = res["alloc"], res["inventory"]
    s = al[al.parcel == SHIP]
    out = Assessment(True, "", status=str(res["status"]), cargo_t=float(ship["qty_t"]), inventory=inv,
                     alloc_all=al, solve_s=solve)
    if s.empty or s.tank.astype(str).str.startswith("(").any():
        out.feasible, out.delay_days = False, int(horizon - a_day)
        out.bottlenecks.append("Tank space: the tank plan cannot receive this cargo within the planning horizon")
        out.message = "Not receivable within the horizon"
        return out
    out.receive_day = int(s.receive_day.max())
    out.delay_days = int(s.delay_days.max())
    out.received_t = float(s.tonnes.sum())

    tk = {t.id: t for t in tanks}
    rec = {(r.tank, int(r.receive_day)): 0.0 for r in al.itertuples() if pd.notna(r.receive_day)}
    for r in al.itertuples():
        if pd.notna(r.receive_day) and not str(r.tank).startswith("("):
            rec[(r.tank, int(r.receive_day))] = rec.get((r.tank, int(r.receive_day)), 0.0) + float(r.tonnes)
    rd = out.receive_day
    for r in s.sort_values("tonnes", ascending=False).itertuples():
        t = tk[r.tank]
        before = float(inv[r.tank].iloc[rd - 1]) if rd >= 1 else t.inv0_t
        other_rec = sum(v for (tid, dd), v in rec.items() if tid == r.tank and dd < rd)
        draw = max(0.0, t.inv0_t + other_rec - before)
        free_before = t.cap_t - before
        ready_day = None
        for dd in range(0, rd + 1):
            lvl = float(inv[r.tank].iloc[dd - 1]) if dd >= 1 else t.inv0_t
            if t.cap_t - lvl >= float(r.tonnes) - 1 and dd not in t.maint_days:
                ready_day = dd
                break
        req = max(0.0, float(r.tonnes) - (t.cap_t - t.inv0_t - other_rec))
        out.lines.append(TankLine(r.tank, t.grade0 or "empty", float(r.tonnes), t.cap_t - t.inv0_t, free_before, draw, req,
                                  ready_day, (day0 + timedelta(days=ready_day)) if ready_day is not None else None,
                                  max(0.0, float(r.tonnes) - free_before)))
    used = set(s.tank)
    alts = []
    for t in tanks:
        if t.id in used or a_day in t.maint_days:
            continue
        g = res["designation"].get(t.id, t.grade0)
        if not _compatible(g, ship["grade"]):
            continue
        lvl = float(inv[t.id].iloc[a_day - 1]) if a_day >= 1 else t.inv0_t
        alts.append(dict(tank=t.id, designated=g or "free", free_space_at_arrival_t=round(t.cap_t - lvl, -2),
                         share_of_cargo=(t.cap_t - lvl) / max(1.0, float(ship["qty_t"]))))
    out.alternatives = (pd.DataFrame(alts).sort_values("free_space_at_arrival_t", ascending=False).head(4)
                        if alts else pd.DataFrame(columns=["tank", "designated", "free_space_at_arrival_t", "share_of_cargo"]))
    # discharge sequence
    seq, clock = [], max(eta, day0 + timedelta(days=rd))
    order = sorted(out.lines, key=lambda x: -x.free_before_arrival_t)
    rate = max(500.0, float(discharge_tph))
    for k, ln in enumerate(order):
        if k:
            clock += timedelta(hours=changeover_h)
        start = clock
        clock += timedelta(hours=ln.tonnes / rate)
        seq.append(dict(step=k + 1, tank=ln.tank, tonnes=ln.tonnes, start=start, end=clock,
                        note=("needs plant draw from this tank while receiving" if ln.short_at_arrival_t > 500 else "")))
    out.sequence = pd.DataFrame(seq)
    out.switches = max(0, len(order) - 1)
    out.switch_stoppage_h = out.switches * changeover_h
    out.feasible = out.delay_days == 0 and abs(out.received_t - out.cargo_t) < 1000
    if out.delay_days > 0:
        out.bottlenecks.append(f"Tank space: cargo can only be received {out.delay_days} day(s) after arrival")
    if any(ln.short_at_arrival_t > 500 for ln in out.lines):
        out.bottlenecks.append("Tank space during discharge: at least one tank relies on draw-down while receiving")
    # rule-of-thumb comparison (internal: 'instead of' recommendations)
    try:
        g = greedy_baseline(copy.deepcopy(case))["alloc"]
        gs = g[g.parcel == SHIP]
        out.rule_tanks = ", ".join(sorted(set(gs.tank.astype(str)) - {"(not received)"}))
        out.rule_delay_days = int(gs.delay_days.max()) if len(gs) else int(horizon - a_day)
    except Exception:
        pass
    # conflicting arrivals: other parcels received into the same tanks within +/- 3 days
    for r in al[(al.parcel != SHIP) & al.tank.isin(used)].itertuples():
        if pd.notna(r.receive_day) and abs(int(r.receive_day) - rd) <= 3:
            out.conflicts.append(f"{r.vessel or r.parcel} ({r.parcel}) into {r.tank} on day {int(r.receive_day)}")
    out.message = "Receivable on arrival" if out.feasible else "Receipt delayed"
    return out


# ------------------------------------------------------------------------------------- inputs
def missing_inputs(ctx: dict) -> pd.DataFrame:
    """ctx flags from the app; each row: input, status, effect."""
    rows = []

    def add(name, ok, how, effect):
        rows.append(dict(input=name, status="Provided" if ok else "Missing / default", basis=how, effect=effect))
    add("Vessel name and IMO", bool(ctx.get("imo")), ctx.get("imo") or "not entered", "Needed for live AIS and the forecast log")
    add("Expected arrival time", ctx.get("eta_live", False), ctx.get("eta_basis", "typed in the sidebar"),
        "Typed ETAs are not checked against the ship's position")
    add("Crude grade and quantity", True, ctx.get("grade_basis", "sidebar"), "")
    add("Tank inventory / ullage", ctx.get("tank_live", False), ctx.get("tank_src", ""),
        "Example tank table: readiness is illustrative until gauging is connected")
    add("Expected tank depletion (crude plan)", ctx.get("plan_live", False), ctx.get("plan_src", ""),
        "Constant daily draw assumed")
    add("Tank cleaning / inspection status", ctx.get("maint_given", False),
        "maintenance days in the tank table" if ctx.get("maint_given") else "no tank marked under cleaning or inspection",
        "A tank out of service that is not marked will be planned as available")
    add("Other vessels' discharge commitments", ctx.get("arrivals_n", 0) > 0, f"{ctx.get('arrivals_n', 0)} listed arrivals",
        "Competing arrivals take tank space")
    add("Crude compatibility / segregation", False, "default LS / MS / HS families", "Confirm segregation rules with operations")
    add("Pipeline and transfer constraints", False, "engineering defaults (Discharge rate screen); line-ups not modelled",
        "Line-up conflicts and flushing are not checked")
    add("Expected discharge rate", ctx.get("rate_given", False), ctx.get("rate_basis", "default pump and shore figures"),
        "Rate drives the discharge sequence and laytime use")
    add("Jetty availability and congestion", ctx.get("jetty_live", False), ctx.get("jetty_basis", ""),
        "Synthetic terminal state until AIS / port data are connected")
    add("Planned maintenance / restrictions", ctx.get("maint_given", False), "tank table only; berth outages on Jawahar Dweep",
        "")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------- score
def readiness_score(a: Assessment, tank_wait_h: float, p_tank_wait: float, berth_wait_h: float,
                    rate_ratio: float, p_dem: float, completeness: float) -> pd.DataFrame:
    tank = 1.0 - p_tank_wait
    if a.ok and any(ln.short_at_arrival_t > 500 for ln in a.lines):
        tank *= 0.85
    f = {
        "Tank readiness": (tank, f"{p_tank_wait:.0%} chance of waiting for tank space (expected {tank_wait_h:.0f} h)"),
        "Berth / jetty": (max(0.0, 1 - berth_wait_h / 48.0), f"expected berth wait {berth_wait_h:.0f} h (48 h or more = 0)"),
        "Discharge capability": (min(1.0, max(0.0, rate_ratio)), f"achievable ÷ required discharge rate = {rate_ratio:.2f}"),
        "Demurrage risk": (1.0 - p_dem, f"{p_dem:.0%} chance of demurrage"),
        "Data completeness": (completeness, f"{completeness:.0%} of key inputs from live / provided data"),
    }
    return pd.DataFrame([dict(factor=k, weight=WEIGHTS[k], score=round(WEIGHTS[k] * v, 1), basis=b)
                         for k, (v, b) in f.items()])


def band(score: float):
    for lim, lbl, tone in BANDS:
        if score >= lim:
            return lbl, tone
    return BANDS[-1][1:]


# ------------------------------------------------------------------------------------- recommendations
def recommend(a: Assessment, eta: datetime, rate_usd_day: float, fx: float, tank_wait_opt_h: float,
              tank_wait_rule_h: float, rate_short_h: float, rate_lever: str, berth_wait_h: float,
              p_dem: float, prep_h: float = 3.0) -> pd.DataFrame:
    rows = []
    per_h = rate_usd_day / 24 * fx

    def add(action, reason, deadline, wait_h, prio=None):
        dem = max(0.0, wait_h) * per_h
        if prio is None:
            prio = "HIGH" if (wait_h >= 6 or dem >= 5e5) else "MEDIUM" if wait_h >= 1 else "LOW"
        rows.append(dict(priority=prio, action=action, reason=reason,
                         deadline=deadline.strftime("%d %b %H:%M") if isinstance(deadline, datetime) else deadline,
                         waiting_avoided_h=round(max(0.0, wait_h), 1), demurrage_avoided_inr=round(dem, -3)))
    if not a.ok:
        add("Extend the tank planning horizon or check the arrivals list", a.message, "now", 0, "HIGH")
        return pd.DataFrame(rows)
    gap = max(0.0, tank_wait_rule_h - tank_wait_opt_h)
    hose = eta - timedelta(hours=prep_h)
    for ln in a.lines:
        if ln.required_evac_t > 500:
            need_h = ln.required_evac_t / 24_000 * 24          # at the default tank pump-out rate
            add(f"Start tank evacuation of {ln.tank} now: at least {ln.required_evac_t:,.0f} t must be pumped out "
                f"before arrival (plan draws {ln.draw_before_arrival_t:,.0f} t)",
                f"{ln.tank} receives {ln.tonnes:,.0f} t but has only {ln.free_now_t:,.0f} t free today",
                hose, need_h)
    mine = ", ".join(ln.tank for ln in a.lines)
    if a.rule_tanks and set(a.rule_tanks.split(", ")) != {ln.tank for ln in a.lines}:
        add(f"Allocate {mine} instead of {a.rule_tanks}",
            "Optimised allocation across all listed arrivals and the crude plan"
            + (f"; the usual choice waits {a.rule_delay_days} day(s)" if a.rule_delay_days else ""),
            eta - timedelta(hours=48), gap)
    elif not a.rule_tanks and gap > 0:
        add(f"Allocate {mine} as planned by the optimiser",
            f"The usual practice (most free space on arrival day) cannot take this cargo for {a.rule_delay_days} day(s)",
            eta - timedelta(hours=48), gap)
    if len(a.alternatives):
        alt = a.alternatives.iloc[0]
        add(f"Keep {alt.tank} ready as the alternative receiving tank ({alt.free_space_at_arrival_t:,.0f} t free at arrival)",
            "Fallback if a planned tank is delayed or out of service", eta - timedelta(hours=24), 0.0, "MEDIUM")
    for ln in a.lines:
        if ln.short_at_arrival_t > 500:
            add(f"Complete the transfer out of {ln.tank} before {hose:%H:%M} on {hose:%d %b}",
                f"{ln.short_at_arrival_t:,.0f} t of its share only fits if the plant keeps drawing during discharge",
                hose, ln.short_at_arrival_t / 3000.0)
    if a.switches >= 1:
        seq = " → ".join(a.sequence.tank) if len(a.sequence) else ""
        add(f"Prepare the discharge sequence {seq} and a contingency order",
            f"{a.switches} tank switch(es) ≈ {a.switch_stoppage_h:.1f} h of stoppage", eta - timedelta(hours=12),
            0.0, "MEDIUM" if a.switches >= 2 else "LOW")
    if rate_short_h > 0.5:
        add(rate_lever, f"Discharge at the achievable rate runs {rate_short_h:.1f} h past free time", eta - timedelta(hours=24),
            rate_short_h)
    if a.conflicts:
        add(f"Reschedule or re-sequence the conflicting arrival: {a.conflicts[0]}",
            "Another ship is planned into the same tanks within 3 days", eta - timedelta(hours=72), min(12.0, berth_wait_h), "MEDIUM")
    if berth_wait_h >= 12:
        add("Request a berthing window / priority from the port and keep documents ready before arrival",
            f"Jawahar Dweep forecast: about {berth_wait_h:.0f} h berth wait", eta - timedelta(hours=48), berth_wait_h * 0.3)
    if not rows:
        add("No action needed: keep monitoring at 24 h", f"Chance of demurrage {p_dem:.0%}", eta - timedelta(hours=24), 0.0, "LOW")
    order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    return pd.DataFrame(rows).sort_values(["priority", "demurrage_avoided_inr"], key=lambda c: c.map(order) if c.name == "priority" else -c).reset_index(drop=True)


SCENARIOS = ["Base plan", "Arrives 12 h early", "Arrives 24 h late", "Discharge rate −10%", "Discharge rate −20%",
             "Discharge rate −30%", "Tank evacuation delayed 24 h", "One receiving tank unavailable",
             "Another vessel gets berth priority", "Jetty congestion +50%", "Cargo +10%"]
