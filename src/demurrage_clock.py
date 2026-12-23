"""
LIVE IN-PORT DEMURRAGE CLOCK  (v2.4.0)
=====================================
Once the ship is in port, the contract engine (src/laytime_engine.py) is run twice on every refresh:

  1. POSITION NOW   - the statement of facts so far, cut at 'now' (ongoing stoppages run to now):
                      laytime allowed / used / remaining, current demurrage.
  2. PROJECTION     - the same facts plus the forecast remainder: remaining cargo at the current
                      (or scenario) rate, remaining tank switches, planned stoppages, hoses-off time:
                      projected final demurrage, the time laytime runs out, completion time.

Every exception, half-rate period, SHEX day and the 'once on demurrage' rule come from the active
contract terms, so the clock and the final bill use the same rules.

Data provenance: each figure is tagged MEASURED (terminal / flow-meter feed), MANUAL (typed by a user)
or FORECAST (calculated projection). Flow-meter feed: TERMINAL_DISCHARGE_SOURCE (URL or file; CSV / JSON
with columns ts, cumulative_t [, rate_tph]); not configured = readings are typed.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import List, Optional

import numpy as np
import pandas as pd

from .laytime_engine import ContractTerms, Interval, VoyageSOF, calculate

H = timedelta(hours=1)


@dataclass
class ClockInputs:
    cargo_t: float
    arrival_anchorage: datetime
    nor_tendered: datetime
    free_pratique: Optional[datetime]
    all_fast: Optional[datetime]
    discharge_commenced: Optional[datetime]
    readings: pd.DataFrame                    # ts, cumulative_t  (sorted)
    stoppages: List[Interval]                 # end may be None = ongoing
    planned_stoppages_h: float = 0.0          # future planned stoppage (e.g. tank switches, sampling)
    remaining_switches: int = 0
    changeover_h: float = 1.25
    prep_h: float = 3.0                       # all fast -> commenced, if not commenced yet
    post_h: float = 2.0                       # completion -> hoses off
    assumed_rate_tph: float = 4000.0          # used until readings give a measured rate
    rate_window_h: float = 3.0
    shore_pressure_restricted: bool = False   # shore restriction recorded -> pumping warranty cannot be deducted
    completed: Optional[datetime] = None      # discharge completed (if already)
    hoses_off: Optional[datetime] = None


def measured_rate(rd: pd.DataFrame, now: datetime, window_h: float) -> Optional[float]:
    if rd is None or len(rd) < 2:
        return None
    r = rd[rd.ts <= now].sort_values("ts")
    if len(r) < 2:
        return None
    w = r[r.ts >= r.ts.iloc[-1] - pd.Timedelta(hours=window_h)]
    if len(w) < 2:
        w = r.iloc[-2:]
    dt = (w.ts.iloc[-1] - w.ts.iloc[0]).total_seconds() / 3600
    return float((w.cumulative_t.iloc[-1] - w.cumulative_t.iloc[0]) / dt) if dt > 0 else None


def _sof(ci: ClockInputs, now: datetime, completed: datetime, hoses: datetime, extra: List[Interval]) -> VoyageSOF:
    af = ci.all_fast or max(now, ci.nor_tendered)
    com = ci.discharge_commenced or max(af + timedelta(hours=ci.prep_h) if ci.all_fast else af, now if ci.all_fast else af)
    com = max(com, af)
    completed = max(completed, com)
    hoses = max(hoses, completed)
    ivs = [Interval(i.cause, i.start, i.end or now, i.note) for i in ci.stoppages if (i.end or now) > i.start]
    return VoyageSOF("CLOCK", ci.cargo_t, ci.arrival_anchorage, ci.nor_tendered, ci.free_pratique, af, com,
                     completed, hoses, ivs + extra, shore_pressure_restricted=ci.shore_pressure_restricted)


def position_now(ci: ClockInputs, terms: ContractTerms, now: datetime):
    """Contract position at 'now' (facts so far)."""
    end = ci.hoses_off or now
    if ci.completed and ci.completed <= now:
        comp = ci.completed
    else:
        comp = now
    sof = _sof(ci, now, comp, max(end, comp), [])
    try:
        return calculate(sof, terms)
    except ValueError:
        return None          # laytime has not started yet


def project(ci: ClockInputs, terms: ContractTerms, now: datetime, rate_tph: float, extra_stop_h: float = 0.0,
            extra_cause: str = "SHORE_BREAKDOWN", switches: Optional[int] = None):
    """Projected final position with the remainder pumped at rate_tph."""
    done = float(ci.readings.cumulative_t.iloc[-1]) if len(ci.readings) else 0.0
    remaining = max(0.0, ci.cargo_t - done)
    sw = ci.remaining_switches if switches is None else switches
    extra = []
    if ci.completed:
        comp = ci.completed
    else:
        start = max(now, ci.discharge_commenced or (now + timedelta(hours=ci.prep_h)))
        t = start + timedelta(hours=remaining / max(rate_tph, 1.0))
        stops = [("TANK_CHANGEOVER", ci.changeover_h)] * sw
        cur = start
        for cause, h in stops:
            if h > 0:
                extra.append(Interval(cause, cur, cur + timedelta(hours=h), "forecast"))
                cur += timedelta(hours=h)
        planned = ci.planned_stoppages_h + extra_stop_h
        if planned > 0:
            extra.append(Interval("BERTH_PREP" if extra_cause == "PLANNED" else extra_cause, cur,
                                  cur + timedelta(hours=planned), "forecast stoppage"))
        comp = t + timedelta(hours=sw * ci.changeover_h + planned)
    hoses = ci.hoses_off or comp + timedelta(hours=ci.post_h)
    sof = _sof(ci, now, comp, hoses, extra)
    return calculate(sof, terms), comp, hoses, remaining


def scenarios(ci: ClockInputs, terms: ContractTerms, now: datetime, rate: float, planned_h: float,
              unexpected_h: float, extra_switches: int, line_cap_tph: float, fx: float) -> pd.DataFrame:
    base, *_ = project(ci, terms, now, rate)
    rows = []

    def add(name, res, comp, how):
        rows.append(dict(scenario=name, basis=how, completion=comp, demurrage_h=res.demurrage_h,
                         demurrage_inr=res.demurrage_usd * fx,
                         difference_inr=(res.demurrage_usd - base.demurrage_usd) * fx))
    r, c, _, _ = project(ci, terms, now, rate)
    add("Current rate", r, c, f"{rate:,.0f} t/h")
    r, c, _, _ = project(ci, terms, now, rate * 1.2)
    add("Improved rate (+20%)", r, c, f"{rate * 1.2:,.0f} t/h")
    r, c, _, _ = project(ci, terms, now, rate * 0.8)
    add("Reduced rate (−20%)", r, c, f"{rate * 0.8:,.0f} t/h")
    if planned_h > 0:
        r, c, _, _ = project(ci, terms, now, rate, planned_h, "PLANNED")
        add(f"Planned stoppage {planned_h:.1f} h", r, c, "counts in full (baseline activity)")
    if unexpected_h > 0:
        r, c, _, _ = project(ci, terms, now, rate, unexpected_h, "SHORE_BREAKDOWN")
        add(f"Unexpected shore stoppage {unexpected_h:.1f} h", r, c, "treated as shore breakdown (contract rate)")
    if extra_switches > 0:
        r, c, _, _ = project(ci, terms, now, rate, switches=ci.remaining_switches + extra_switches)
        add(f"{extra_switches} extra tank switch(es)", r, c, f"{ci.changeover_h:.2f} h each")
    if line_cap_tph and line_cap_tph < rate:
        r, c, _, _ = project(ci, terms, now, line_cap_tph)
        add(f"Jetty / pipeline cap {line_cap_tph:,.0f} t/h", r, c, "rate limited by the line")
    return pd.DataFrame(rows)
