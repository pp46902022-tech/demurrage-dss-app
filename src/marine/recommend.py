"""Demurrage-avoidance options for an HPCL vessel, each tested on the same simulated futures (common random
numbers) and priced by the contract engine. Nothing here instructs a vessel: every option names the approval it
needs and stays subject to marine, terminal, chartering and safety decisions.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import demurrage, engine
from .queue_sim import summary


def _exposure(run, vid, terms, shift_h, fx):
    return demurrage.exposure(run.res, vid, run.snapshot.as_of, terms, shift_h, fx)


def _conf(base_runs: pd.DataFrame, alt_runs: pd.DataFrame) -> str:
    d = base_runs["demurrage_usd"].to_numpy()[:len(alt_runs)] - alt_runs["demurrage_usd"].to_numpy()[:len(base_runs)]
    if len(d) < 20:
        return "Low"
    se = d.std(ddof=1) / np.sqrt(len(d))
    z = d.mean() / se if se > 0 else (np.inf if d.mean() > 0 else 0)
    return "High" if z > 4 else "Medium" if z > 2 else "Low"


def evaluate(snap, terminal, models, wx, focus: dict, terms, fx: float, *, n: int, seed: int,
             base: Optional[engine.Run] = None, latest_arrival: Optional[datetime] = None,
             shifts=(6, 12, 24)) -> Dict:
    shift_h = terminal.marine["shift_anchorage_to_berth_h"]
    vid = focus["vessel_id"]
    base = base or engine.build_and_run(snap, terminal, models, wx, focus, n=n, seed=seed)
    b_ex = _exposure(base, vid, terms, shift_h, fx)
    b_sum = summary(base.res, vid)
    recs: List[Dict] = []
    rows = []

    def add(action, reason, run, feasible, feas_note, approval, kind):
        ex = _exposure(run, vid, terms, shift_h, fx)
        s = summary(run.res, vid)
        saving = b_ex["e_total_usd"] - ex["e_total_usd"]
        rows.append(dict(option=action, kind=kind, wait_p50=s["p50"], wait_p90=s["p90"],
                         e_demurrage_usd=ex["e_total_usd"], saving_usd=saving))
        recs.append(dict(action=action, reason=reason, wait_reduction_h=b_sum["mean"] - s["mean"],
                         saving_usd=saving, saving_inr=saving * fx, feasible=feasible, feasibility=feas_note,
                         approval=approval, confidence=_conf(b_ex["runs"], ex["runs"]), kind=kind,
                         wait_p50_after=s["p50"]))

    rows.append(dict(option="As planned", kind="baseline", wait_p50=b_sum["p50"], wait_p90=b_sum["p90"],
                     e_demurrage_usd=b_ex["e_total_usd"], saving_usd=0.0))
    eta = pd.Timestamp(focus["ais_eta"])
    laycan = focus.get("laycan_end")
    # A. arrival window
    for h in shifts:
        new_eta = eta + timedelta(hours=h)
        ok, notes = True, []
        if laycan is not None and not pd.isna(laycan) and new_eta > pd.Timestamp(laycan):
            ok = False; notes.append(f"after laycan end {pd.Timestamp(laycan):%d %b %H:%M}")
        if latest_arrival is not None and new_eta > pd.Timestamp(latest_arrival):
            ok = False; notes.append(f"after latest arrival allowed by crude stock ({pd.Timestamp(latest_arrival):%d %b %H:%M})")
        run = engine.build_and_run(snap, terminal, models, wx, focus, n=n, seed=seed,
                                   sc=engine.Scenario(name=f"+{h} h", eta_shift_h={vid: h}))
        add(f"Request arrival {h} h later (about {new_eta:%d %b %H:%M})",
            f"Waiting moves from anchorage (counts against laytime once NOR is tendered) to sea time. "
            f"P50 wait now {b_sum['p50']:.0f} h.", run, ok,
            "; ".join(notes) or "within the limits entered (check charter-party speed / ETA clauses and bunker cost)",
            "Chartering with owner / master; marine operations", "arrival")
    # B. berth allocation
    elig = engine.compat.eligible_berths(focus, terminal)
    if len(elig) > 1:
        for b in elig:
            run = engine.build_and_run(snap, terminal, models, wx, focus, n=n, seed=seed,
                                       sc=engine.Scenario(name=f"berth {b}", forced_berth={vid: b}))
            add(f"Plan berth {b}", f"Compatible berths: {', '.join(elig)}. Tests {b} as the only choice.", run, True,
                "compatible on configured limits - confirm pipeline / line-up with the terminal", "Mumbai Port (berth allocation) and terminal",
                "berth")
    # C. documentation in advance
    run = engine.build_and_run(snap, terminal, models, wx, focus, n=n, seed=seed,
                               sc=engine.Scenario(name="docs", docs_ready=[vid]))
    add("Complete documents and port clearance before arrival",
        f"Documents / clearance add {b_ex['components']['docs_h']:.1f} h on average to the wait.", run, True,
        "requires agent to file in advance", "Shipping agent; customs", "docs")
    # D. berth release coordination
    likely = max(b_sum["berth_shares"], key=b_sum["berth_shares"].get) if b_sum["berth_shares"] else None
    occ = next((x for x in base.res.berths if x.berth_id == likely and x.occupant), None)
    if occ is not None:
        p50 = float(np.median(occ.free_at))
        if p50 > 8:
            f = (p50 - 6) / p50
            run = engine.build_and_run(snap, terminal, models, wx, focus, n=n, seed=seed,
                                       sc=engine.Scenario(name="release", service_factor={occ.occupant: f}))
            add(f"Coordinate earlier release of {likely} (6 h sooner)",
                f"{likely} is expected to clear in {p50:.0f} h (P50); your vessel most often berths there.", run, True,
                "only if the current vessel's discharge / disconnection can be sped up safely", "Terminal; current vessel's charterer",
                "release")
    recs_df = pd.DataFrame(recs).sort_values("saving_usd", ascending=False) if recs else pd.DataFrame()
    return dict(base=base, base_exposure=b_ex, base_summary=b_sum, recs=recs_df, compare=pd.DataFrame(rows))


def bunching(run: engine.Run, focus_vid: Optional[str] = None) -> pd.DataFrame:
    """Expected arrivals (P50 arrival) in rolling 6 / 12 / 24 h windows, for announced vessels."""
    arr = []
    for v in run.res.vessels:
        if v.kind in ("expected", "scenario"):
            arr.append((v.vid, v.name, float(np.nanmedian(v.arrival)), tuple(v.eligible)))
    if not arr:
        return pd.DataFrame()
    df = pd.DataFrame(arr, columns=["vessel_id", "name", "arr_h", "eligible"]).sort_values("arr_h")
    out = []
    for w in (6, 12, 24):
        best = 0
        best_t = None
        for t in df["arr_h"]:
            c = ((df["arr_h"] >= t) & (df["arr_h"] < t + w)).sum()
            if c > best:
                best, best_t = c, t
        out.append(dict(window_h=w, max_arrivals=int(best), starting_h=best_t))
    return pd.DataFrame(out)
