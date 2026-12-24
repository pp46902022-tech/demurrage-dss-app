"""
TANK ULLAGE OPTIMISATION ENGINE  (Enhancement 1)
================================================
Recommends which receiving tank(s) each incoming crude parcel should go to, on which
day, and how the CDU should draw from tanks, so that ullage is ready when each vessel
arrives. Multi-period MILP, daily buckets, solved with SciPy/HiGHS.

Considers: existing tank inventory and grade, expected crude arrivals, tank capacities and
heels, crude compatibility (segregation matrix), the refinery's crude processing (diet)
schedule, settling/QC time after receipt, and tank cleaning / maintenance windows.

Decision variables
  u[i,g]   tank i designated to grade family g over the horizon          (binary)
  w[p,k]   parcel p received k days after arrival (k = 0..K)             (binary)
  x[p,i,k] tonnes of parcel p put into tank i with delay k               (continuous)
  z[p,i]   tank i used for parcel p (each extra tank = a changeover)      (binary)
  r[i,t]   tank i receiving on day t                                     (binary)
  d[i,g,t] tonnes drawn from tank i for grade g to the CDU on day t      (continuous)
  I[i,t]   inventory of tank i at end of day t                           (continuous)
  s[g,t]   CDU shortfall against the diet plan for grade g on day t      (continuous)
  sw[i]    tank i re-designated to another grade (flush cost)            (binary)

Objective (INR)  min  Σ k·DemRate_p·FX·w[p,k]            waiting for ullage = demurrage
                    + C_chg · Σ z[p,i]                      tank changeovers during discharge
                    + C_short · Σ s[g,t]                    diet-plan / throughput loss
                    + C_sw · Σ sw[i]                        grade re-designation

Key constraints
  Σ_g u[i,g] = 1;  a tank holding crude above heel keeps its grade
  Σ_k w[p,k] = 1;  Σ_{i,k} x[p,i,k] = Q_p;  x ≤ Q_p·w;  Σ_k x[p,i,k] ≤ Q_p·z[p,i];  Σ_i z[p,i] ≤ max tanks (3)
  z[p,i] ≤ Σ_{g compatible with p} u[i,g]                     (segregation)
  I[i,t-1] + receipts[i,t] ≤ Cap_i                              (ullage before receipt)
  I[i,t] = I[i,t-1] + receipts[i,t] - Σ_g d[i,g,t];  I[i,t] ≥ heel_i
  d[i,g,t] ≤ M·u[i,g];  Σ_g d[i,g,t] ≤ PumpOut_i·(1 - r[i,τ]) for τ ∈ [t-S, t]   (no feed while receiving/settling)
  Σ_i d[i,g,t] + s[g,t] = Plan[g,t]                             (CDU diet schedule)
  no receipt or draw on maintenance days

ALL DATA IN THE DEMO INSTANCE IS SYNTHETIC.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from . import assumptions as A

GRADES = ["LS", "MS", "HS"]          # light sweet, medium sour, heavy sour (grade families)
GRADE_NAME = {"LS": "Light sweet", "MS": "Medium sour", "HS": "Heavy sour"}
# parcel grade -> tank designations it may enter (configurable segregation matrix)
COMPAT_DEFAULT = {"LS": {"LS"}, "MS": {"MS", "HS"}, "HS": {"HS"}}


@dataclass
class Tank:
    id: str
    cap_t: float
    heel_t: float
    inv0_t: float
    grade0: Optional[str]                 # None = empty / free designation
    maint_days: Set[int] = field(default_factory=set)
    pumpout_tpd: float = 24_000.0


@dataclass
class Parcel:
    id: str
    grade: str
    qty_t: float
    arrival_day: int
    dem_rate_usd_day: float
    vessel: str = ""


@dataclass
class UllageCase:
    tanks: List[Tank]
    parcels: List[Parcel]
    plan: Dict[str, List[float]]          # grade -> daily CDU draw (t)
    days: int
    settle_days: int = 1
    max_delay_days: int = 4
    compat: Dict[str, Set[str]] = field(default_factory=lambda: COMPAT_DEFAULT)
    fx: float = A.INR_PER_USD
    changeover_cost_inr: float = 250_000.0      # ~1.25 h stoppage at ~USD 48k/day
    shortfall_cost_inr_per_t: float = 1_500.0   # margin lost per tonne of diet shortfall
    switch_cost_inr: float = 500_000.0          # flushing / QC to re-designate a tank
    min_split_t: float = 5_000.0
    max_tanks_per_parcel: int = 3


def demo_case() -> UllageCase:
    """21-day synthetic instance: 8 tanks, 4 parcels, one tank under cleaning."""
    tanks = [
        Tank("Tk110", 65_000, 3_000, 52_000, "MS"),
        Tank("Tk111", 65_000, 3_000, 30_000, "MS"),
        Tank("Tk112", 65_000, 3_000, 12_000, "MS"),
        Tank("Tk113", 65_000, 3_000, 41_000, "LS"),
        Tank("Tk115", 65_000, 3_000, 18_000, "LS"),
        Tank("Tk117", 65_000, 3_000, 47_000, "HS"),
        Tank("Tk118", 65_000, 3_000, 9_000, "HS"),
        Tank("Tk119", 65_000, 0, 0, None, maint_days=set(range(0, 7))),   # cleaning, back day 7
    ]
    parcels = [
        Parcel("P1", "MS", 135_000, 2, 52_000, "Suezmax A (Basrah Medium)"),
        Parcel("P2", "LS", 92_000, 7, 44_000, "Aframax B (Bonny Light)"),
        Parcel("P3", "HS", 96_000, 11, 46_000, "Aframax C (Basrah Heavy)"),
        Parcel("P4", "MS", 140_000, 16, 54_000, "Suezmax D (Arab Medium)"),
    ]
    T = 21
    plan = {"LS": [4_000.0] * T, "MS": [8_000.0] * T, "HS": [4_000.0] * T}
    return UllageCase(tanks, parcels, plan, T)


# ----------------------------------------------------------------------------------
class _Idx:
    def __init__(self):
        self.n = 0
        self.lb, self.ub, self.integ, self.c = [], [], [], []

    def add(self, lb=0.0, ub=np.inf, integ=0, c=0.0):
        self.lb.append(lb); self.ub.append(ub); self.integ.append(integ); self.c.append(c)
        self.n += 1
        return self.n - 1


def optimise(case: UllageCase, time_limit: float = 60.0):
    T, S, K = case.days, case.settle_days, case.max_delay_days
    tanks, parcels, G = case.tanks, case.parcels, GRADES
    V = _Idx()
    u = {(i, g): V.add(0, 1, 1) for i in range(len(tanks)) for g in G}
    sw = {i: V.add(0, 1, 1, case.switch_cost_inr) for i in range(len(tanks))}
    w, x, z = {}, {}, {}
    for p, pc in enumerate(parcels):
        for k in range(K + 1):
            day = pc.arrival_day + k
            ub = 1 if day < T else 0
            w[p, k] = V.add(0, ub, 1, k * pc.dem_rate_usd_day * case.fx)
        # fallback: not received inside the horizon (always feasible, heavily penalised)
        w[p, 'X'] = V.add(0, 1, 1, 3 * (K + 1) * pc.dem_rate_usd_day * case.fx)
        for i, tk in enumerate(tanks):
            z[p, i] = V.add(0, 1, 1, case.changeover_cost_inr)
            for k in range(K + 1):
                day = pc.arrival_day + k
                ok = day < T and day not in tk.maint_days
                x[p, i, k] = V.add(0, pc.qty_t if ok else 0)
    r = {(i, t): V.add(0, 1, 1) for i in range(len(tanks)) for t in range(T)}
    I = {}
    for i, tk in enumerate(tanks):
        floor = tk.heel_t if tk.inv0_t >= tk.heel_t else 0.0
        for t in range(T):
            I[i, t] = V.add(floor, tk.cap_t)
    d = {}
    for i, tk in enumerate(tanks):
        for g in G:
            for t in range(T):
                d[i, g, t] = V.add(0, 0 if t in tk.maint_days else tk.pumpout_tpd)
    s = {(g, t): V.add(0, np.inf, 0, case.shortfall_cost_inr_per_t) for g in G for t in range(T)}

    rows, lo, hi = [], [], []

    def row(coefs, l, h):
        rows.append(coefs); lo.append(l); hi.append(h)

    for i, tk in enumerate(tanks):
        row({u[i, g]: 1 for g in G}, 1, 1)
        if tk.grade0 and tk.inv0_t > tk.heel_t + 1:
            row({u[i, tk.grade0]: 1}, 1, 1)                     # keeps its grade
        if tk.grade0:
            for g in G:
                if g != tk.grade0:
                    row({sw[i]: 1, u[i, g]: -1}, 0, np.inf)
    for p, pc in enumerate(parcels):
        row({**{w[p, k]: 1 for k in range(K + 1)}, w[p, 'X']: 1}, 1, 1)
        row({**{x[p, i, k]: 1 for i in range(len(tanks)) for k in range(K + 1)}, w[p, 'X']: pc.qty_t}, pc.qty_t, pc.qty_t)
        row({z[p, i]: 1 for i in range(len(tanks))}, 0, case.max_tanks_per_parcel)
        for i in range(len(tanks)):
            for k in range(K + 1):
                row({x[p, i, k]: 1, w[p, k]: -pc.qty_t}, -np.inf, 0)
            row({**{x[p, i, k]: 1 for k in range(K + 1)}, z[p, i]: -pc.qty_t}, -np.inf, 0)
            row({**{x[p, i, k]: 1 for k in range(K + 1)}, z[p, i]: -case.min_split_t}, 0, np.inf)
            row({z[p, i]: 1, **{u[i, g]: -1 for g in case.compat[pc.grade]}}, -np.inf, 0)
            for k in range(K + 1):
                t = pc.arrival_day + k
                if t < T:
                    row({r[i, t]: 1, z[p, i]: -1, w[p, k]: -1}, -1, np.inf)

    def receipts(i, t):
        return {x[p, i, k]: 1 for p, pc in enumerate(parcels) for k in range(K + 1)
                if pc.arrival_day + k == t}

    for i, tk in enumerate(tanks):
        for t in range(T):
            rec = receipts(i, t)
            # inventory balance
            coefs = {I[i, t]: 1, **{v: -1 for v in rec}, **{d[i, g, t]: 1 for g in G}}
            if t > 0:
                coefs[I[i, t - 1]] = -1
                row(coefs, 0, 0)
                row({I[i, t - 1]: 1, **rec}, -np.inf, tk.cap_t)          # ullage
            else:
                row(coefs, tk.inv0_t, tk.inv0_t)
                row(dict(rec), -np.inf, tk.cap_t - tk.inv0_t)
            for g in G:
                row({d[i, g, t]: 1, u[i, g]: -tk.pumpout_tpd}, -np.inf, 0)
            for tau in range(max(0, t - S), t + 1):
                row({**{d[i, g, t]: 1 for g in G}, r[i, tau]: tk.pumpout_tpd}, -np.inf, tk.pumpout_tpd)
    for g in G:
        for t in range(T):
            row({**{d[i, g, t]: 1 for i in range(len(tanks))}, s[g, t]: 1}, case.plan[g][t], case.plan[g][t])

    Am = lil_matrix((len(rows), V.n))
    for j, coefs in enumerate(rows):
        for col, v in coefs.items():
            Am[j, col] = v
    res = milp(np.array(V.c), constraints=LinearConstraint(Am.tocsr(), lo, hi),
               integrality=np.array(V.integ), bounds=Bounds(V.lb, V.ub),
               options={"time_limit": time_limit, "disp": False})
    if res.x is None:
        raise RuntimeError(f"Ullage MILP failed: {res.message}")
    X = res.x
    alloc = []
    for p, pc in enumerate(parcels):
        if X[w[p, 'X']] > 0.5:
            alloc.append(dict(parcel=pc.id, vessel=pc.vessel, grade=pc.grade, arrival_day=pc.arrival_day,
                              receive_day=None, delay_days=T - pc.arrival_day, tank="(not received)",
                              tonnes=pc.qty_t))
            continue
        k = int(np.argmax([X[w[p, k]] for k in range(K + 1)]))
        for i, tk in enumerate(tanks):
            q = sum(X[x[p, i, kk]] for kk in range(K + 1))
            if q > 1:
                alloc.append(dict(parcel=pc.id, vessel=pc.vessel, grade=pc.grade, arrival_day=pc.arrival_day,
                                  receive_day=pc.arrival_day + k, delay_days=k, tank=tk.id,
                                  tonnes=round(q, -2)))
    desig = {tk.id: next(g for g in G if X[u[i, g]] > 0.5) for i, tk in enumerate(tanks)}
    inv = pd.DataFrame({tk.id: [X[I[i, t]] for t in range(T)] for i, tk in enumerate(tanks)})
    short = sum(X[s[g, t]] for g in G for t in range(T))
    return dict(status=res.message, objective_inr=res.fun, alloc=pd.DataFrame(alloc),
                designation=desig, inventory=inv, shortfall_t=short,
                summary=_summary(case, pd.DataFrame(alloc), short,
                                 sum(X[sw[i]] for i in range(len(tanks)))))


def _summary(case, alloc, short_t, switches=0):
    delay = alloc.groupby("parcel").delay_days.first()
    rate = {p.id: p.dem_rate_usd_day for p in case.parcels}
    dem_inr = sum(delay[p] * rate[p] * case.fx for p in delay.index)
    tanks_used = alloc.groupby("parcel").tank.nunique()
    chg = int((tanks_used - 1).clip(lower=0).sum())
    return dict(total_delay_days=int(delay.sum()), demurrage_inr=dem_inr,
                changeovers=chg, cdu_shortfall_t=round(short_t),
                total_cost_inr=dem_inr + chg * case.changeover_cost_inr
                + short_t * case.shortfall_cost_inr_per_t + switches * case.switch_cost_inr)


# ----------------------------------------------------------------------------------
def greedy_baseline(case: UllageCase):
    """Typical manual practice: FIFO feed (oldest-received tank first), receive into the
    compatible tanks with most ullage on the day the ship arrives, wait if not enough."""
    T, S = case.days, case.settle_days
    inv = {tk.id: tk.inv0_t for tk in case.tanks}
    grade = {tk.id: tk.grade0 for tk in case.tanks}
    last_recv = {tk.id: -99 for tk in case.tanks}
    order_key = {tk.id: k for k, tk in enumerate(case.tanks)}   # FIFO proxy: older first
    pending = {p.id: p for p in case.parcels}
    alloc, short, hist = [], 0.0, []
    for t in range(T):
        # receipts first (same convention as the MILP)
        for pid, pc in list(pending.items()):
            if pc.arrival_day > t:
                continue
            cands = [tk for tk in case.tanks if t not in tk.maint_days and
                     (grade[tk.id] in case.compat[pc.grade] or (grade[tk.id] is None))]
            cands.sort(key=lambda tk: tk.cap_t - inv[tk.id], reverse=True)
            top = cands[:case.max_tanks_per_parcel]
            room = sum(tk.cap_t - inv[tk.id] for tk in top)
            if room >= pc.qty_t:
                left = pc.qty_t
                for tk in top:
                    q = min(left, tk.cap_t - inv[tk.id])
                    if q <= 0:
                        continue
                    inv[tk.id] += q; left -= q; last_recv[tk.id] = t
                    if grade[tk.id] is None:
                        grade[tk.id] = pc.grade
                    alloc.append(dict(parcel=pc.id, vessel=pc.vessel, grade=pc.grade,
                                      arrival_day=pc.arrival_day, receive_day=t,
                                      delay_days=t - pc.arrival_day, tank=tk.id, tonnes=round(q, -2)))
                del pending[pid]
        # CDU draws: FIFO - feed from the tank that received longest ago, until heel
        for g in GRADES:
            need = case.plan[g][t]
            feeders = [tk for tk in case.tanks if grade[tk.id] == g and t not in tk.maint_days
                       and t - last_recv[tk.id] > S]
            feeders.sort(key=lambda tk: (last_recv[tk.id], order_key[tk.id]))
            for tk in feeders:
                avail = min(inv[tk.id] - tk.heel_t, tk.pumpout_tpd)
                q = max(0.0, min(need, avail))
                inv[tk.id] -= q; need -= q
                if need <= 1e-6:
                    break
            short += need
        hist.append(dict(inv))
    for pid, pc in pending.items():     # never received within horizon
        alloc.append(dict(parcel=pc.id, vessel=pc.vessel, grade=pc.grade, arrival_day=pc.arrival_day,
                          receive_day=None, delay_days=T - pc.arrival_day, tank="(not received)", tonnes=pc.qty_t))
    al = pd.DataFrame(alloc)
    return dict(alloc=al, inventory=pd.DataFrame(hist), shortfall_t=short,
                summary=_summary(case, al, short))
