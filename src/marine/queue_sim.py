"""Monte Carlo discrete-event berth scheduling simulator for Jawahar Dweep.

One replay = one plausible future: sampled arrival times, document readiness, service durations, berth releases,
weather closures and (optionally) unannounced arrivals. Vessels are allocated non-pre-emptively: whenever a berth can
take a vessel, the candidate with the earliest feasible start wins; ties go to the higher priority class, then the
earlier ready time (configurable rules - replace with MbPA's actual berthing policy). A vessel can only use berths in
its eligible list (compatibility engine). Common random numbers: the same seed gives the same futures, so scenarios
are compared on identical replays.

Every vessel's waiting time is split without double counting into, in order:
documents / clearance -> berth congestion -> no compatible berth free (while an incompatible one was) -> berth outage
-> scheduling hold -> weather closure -> awaiting tide -> pilot / tug. The parts add up exactly to the total wait.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

COMPONENTS = ["docs_h", "congestion_h", "incompatibility_h", "outage_h", "hold_h", "weather_h", "tide_h", "pilot_h"]
COMPONENT_LABEL = {"docs_h": "Documents / port clearance", "congestion_h": "Berth occupied (congestion)",
                   "incompatibility_h": "No compatible berth free", "outage_h": "Berth outage / maintenance",
                   "hold_h": "Scheduling hold (requested arrival window)", "weather_h": "Weather closure",
                   "tide_h": "Awaiting tide (draft / under-keel clearance)",
                   "pilot_h": "Pilot / tug availability"}


@dataclass
class SimVessel:
    vid: str
    name: str
    category: str
    priority: int
    eligible: List[str]
    arrival: np.ndarray            # (n,) hours from t0 at port limits / anchorage (negative = already arrived)
    docs: np.ndarray               # (n,) hours from arrival until ready to berth (NOR accepted, clearance done)
    service: np.ndarray            # (n,) hours all-fast -> hoses off
    pilot: np.ndarray              # (n,) extra hours waiting for pilot / tugs once a berth is free
    kind: str = "expected"         # waiting | expected | unannounced (synthetic placeholder)
    hpcl: bool = False
    not_before: float = -np.inf    # requested arrival-window start for berthing (scenario)
    cargo_t: float = np.nan
    meta: dict = field(default_factory=dict)
    min_tide: Dict[str, float] = field(default_factory=dict)   # berth -> tide (m above CD) needed to berth


@dataclass
class SimBerth:
    berth_id: str
    free_at: np.ndarray            # (n,) hours from t0 when the current occupant clears (0 if empty)
    occupant: Optional[str] = None
    maintenance: List[tuple] = field(default_factory=list)   # [(start_h, end_h)]
    rank: float = 0.0              # lower = preferred when two berths are equally early (keep big berths free)
    occupant_name: Optional[str] = None


@dataclass
class SimResult:
    vessels: List[SimVessel]
    berths: List[SimBerth]
    n: int
    arrays: Dict[str, np.ndarray]  # each (n, V)
    allowed: np.ndarray            # (n, H) berthing allowed by weather
    horizon_h: int

    def vessel_index(self, vid: str) -> int:
        return [v.vid for v in self.vessels].index(vid)

    def wait(self, vid: str) -> np.ndarray:
        i = self.vessel_index(vid)
        return self.arrays["start"][:, i] - self.arrays["arrival"][:, i]


def _next_allowed_table(allowed: np.ndarray) -> np.ndarray:
    """nxt[r, h] = first hour >= h when berthing is allowed (H if none)."""
    n, H = allowed.shape
    idx = np.where(allowed, np.arange(H, dtype=np.int32)[None, :], np.int32(H))
    nxt = np.minimum.accumulate(idx[:, ::-1], axis=1)[:, ::-1]
    return np.concatenate([nxt, np.full((n, 1), H, np.int32)], axis=1)


def simulate(vessels: Sequence[SimVessel], berths: Sequence[SimBerth], allowed: np.ndarray, *,
             shift_h: float = 2.5, unberth_h: float = 1.5, use_priority: bool = True,
             tide: Optional[np.ndarray] = None) -> SimResult:
    n, H = allowed.shape
    V = len(vessels)
    nxt = _next_allowed_table(allowed)
    bid = [b.berth_id for b in berths]
    bpos = {b: i for i, b in enumerate(bid)}
    elig = [[bpos[b] for b in v.eligible if b in bpos] for v in vessels]
    rank = np.array([b.rank for b in berths])
    maint = [b.maintenance for b in berths]
    keys = ["arrival", "ready", "start", "all_fast", "hoses_off", "release", "berth"] + COMPONENTS
    out = {k: np.full((n, V), np.nan) for k in keys}
    prio = np.array([v.priority if use_priority else 0 for v in vessels])
    # (vessel, berth) -> next hour with weather AND tide OK; only for tide-restricted pairs
    tide_nxt, by_need = {}, {}
    if tide is not None:
        for i, v in enumerate(vessels):
            for b, need in (v.min_tide or {}).items():
                if b in bpos and np.isfinite(need):
                    k = round(float(need), 2)
                    if k not in by_need:
                        by_need[k] = _next_allowed_table(allowed & (tide[:, :H] >= k))
                    tide_nxt[(i, bpos[b])] = by_need[k]

    def weather_tide(r, i, j, t):
        h = int(t) if t > 0 else 0
        t_w = max(t, float(nxt[r, h])) if h < H else t
        tbl = tide_nxt.get((i, j))
        if tbl is None:
            return t_w, t_w
        h2 = int(t_w) if t_w > 0 else 0
        return t_w, (max(t_w, float(tbl[r, h2])) if h2 < H else t_w)

    def after_maint(j, t):
        for s, e in maint[j]:
            if s <= t < e:
                t = e
        return t

    for r in range(n):
        free = np.array([b.free_at[r] for b in berths], float)
        arr = np.array([v.arrival[r] for v in vessels])
        ready = arr + np.array([v.docs[r] for v in vessels])
        nb = np.array([v.not_before for v in vessels])
        nxt_r = nxt[r]
        pending = sorted((i for i in range(V) if np.isfinite(arr[i]) and elig[i]), key=lambda i: ready[i])
        for i in range(V):
            out["arrival"][r, i], out["ready"][r, i] = arr[i], ready[i]
        while pending:
            best, best_key = None, None
            for i in pending:
                if best_key is not None and ready[i] > best_key[0]:
                    break                       # sorted by ready time: no later vessel can start earlier
                for j in elig[i]:
                    t = after_maint(j, max(ready[i], free[j]))
                    t = max(t, nb[i])
                    t = weather_tide(r, i, j, t)[1]
                    key = (t, prio[i], ready[i], rank[j])
                    if best_key is None or key < best_key:
                        best_key, best = key, (i, j)
            i, j = best
            t_ready = ready[i]
            t1 = max(t_ready, free[j])
            others = [after_maint(k, max(t_ready, free[k])) for k in range(len(berths)) if k not in elig[i]]
            any_other = min(others) if others else np.inf
            incompat = float(np.clip(t1 - max(t_ready, any_other), 0, t1 - t_ready))
            t2 = after_maint(j, t1)
            t3 = max(t2, nb[i])
            t4, t5 = weather_tide(r, i, j, t3)
            start = t5 + vessels[i].pilot[r]
            af = start + shift_h
            ho = af + vessels[i].service[r]
            rel = ho + unberth_h
            free[j] = rel
            o = out
            o["start"][r, i], o["all_fast"][r, i], o["hoses_off"][r, i], o["release"][r, i] = start, af, ho, rel
            o["berth"][r, i] = j
            o["docs_h"][r, i] = t_ready - arr[i]
            o["congestion_h"][r, i] = (t1 - t_ready) - incompat
            o["incompatibility_h"][r, i] = incompat
            o["outage_h"][r, i] = t2 - t1
            o["hold_h"][r, i] = t3 - t2
            o["weather_h"][r, i] = t4 - t3
            o["tide_h"][r, i] = t5 - t4
            o["pilot_h"][r, i] = start - t5
            pending.remove(i)
    res = SimResult(list(vessels), list(berths), n, out, allowed, H)
    res.tide = tide
    return res


# ------------------------------------------------------------------------------------------- timelines
def berth_timeline(res: SimResult, hours: np.ndarray) -> Dict[str, np.ndarray]:
    """Per replay and hour: occupancy of each berth (bool) -> dict berth -> (n, len(hours))."""
    out = {}
    hrs = np.asarray(hours, float)[None, :]
    for j, b in enumerate(res.berths):
        occ = (b.free_at[:, None] > hrs)                      # current occupant
        mask = res.arrays["berth"] == j
        st = np.where(mask, res.arrays["start"], np.nan)
        rl = np.where(mask, res.arrays["release"], np.nan)
        for i in range(len(res.vessels)):
            s, e = st[:, i][:, None], rl[:, i][:, None]
            occ = occ | ((hrs >= s) & (hrs < e))
        out[b.berth_id] = occ
    return out


def waiting_timeline(res: SimResult, hours: np.ndarray) -> np.ndarray:
    """(n, V, len(hours)) bool: vessel has arrived and not yet started berthing."""
    hrs = np.asarray(hours, float)[None, None, :]
    a = res.arrays["arrival"][:, :, None]
    s = res.arrays["start"][:, :, None]
    return (hrs >= a) & (hrs < s)


def summary(res: SimResult, vid: str) -> dict:
    i = res.vessel_index(vid)
    w = res.wait(vid)
    w = w[np.isfinite(w)]
    berth = res.arrays["berth"][:, i]
    shares = pd.Series(berth[np.isfinite(berth)]).map(lambda j: res.berths[int(j)].berth_id).value_counts(normalize=True)
    comps = {c: float(np.nanmean(res.arrays[c][:, i])) for c in COMPONENTS}
    return dict(p10=float(np.percentile(w, 10)), p50=float(np.percentile(w, 50)), p90=float(np.percentile(w, 90)),
                mean=float(w.mean()), p_gt12=float((w > 12).mean()), p_gt24=float((w > 24).mean()),
                p_gt48=float((w > 48).mean()), berth_shares=shares.to_dict(),
                berthing_p50=float(np.nanpercentile(res.arrays["all_fast"][:, i], 50)),
                release_p50=float(np.nanpercentile(res.arrays["release"][:, i], 50)), components=comps,
                se_mean=float(w.std(ddof=1) / np.sqrt(len(w))) if len(w) > 1 else np.nan)
