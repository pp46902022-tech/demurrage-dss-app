"""Congestion-attributable demurrage: every simulated future is turned into a statement of facts and priced by the
application's existing contract (laytime) engine, so only time that the contract actually counts is charged.

Attribution without false precision: the congestion share is computed two ways -
  (a) remove congestion last  : D(all delays) - D(all delays except congestion)
  (b) remove congestion first : D(congestion only) - D(no delays)
When delays interact with the free time (laytime) the two differ; the app shows the range [min, max].
'Congestion' here = berth occupied + no compatible berth free (both mean the vessel waited for a berth).
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict

import numpy as np
import pandas as pd

from src.laytime_engine import ContractTerms, Interval, VoyageSOF, calculate
from .queue_sim import COMPONENTS, SimResult

CAUSE_OF = {"docs_h": "CUSTOMS_DOCS", "congestion_h": "PORT_CONGESTION", "incompatibility_h": "NO_COMPATIBLE_BERTH",
            "outage_h": "BERTH_OUTAGE", "hold_h": "SCHEDULE_HOLD", "weather_h": "WEATHER_BERTHING",
            "tide_h": "AWAITING_TIDE",
            "pilot_h": "PILOT_TUG"}
CONGESTION = ("congestion_h", "incompatibility_h")
TIDE = ("tide_h",)


def _sof(vid, t0: datetime, arrival_h, comps: Dict[str, float], shift_h, service_h, cargo_t, prep_h=3.0, post_h=2.0):
    arr = t0 + timedelta(hours=float(arrival_h))
    t = arr
    ivs = []
    for c in COMPONENTS:
        d = max(0.0, float(comps.get(c, 0.0)))
        if d > 1e-6:
            ivs.append(Interval(CAUSE_OF[c], t, t + timedelta(hours=d)))
        t += timedelta(hours=d)
    start = t
    af = start + timedelta(hours=shift_h)
    ivs.append(Interval("SHIFTING_ANCH_TO_BERTH", start, af))
    dc = af + timedelta(hours=prep_h)
    ho = af + timedelta(hours=max(service_h, prep_h + post_h + 0.5))
    comp = ho - timedelta(hours=post_h)
    return VoyageSOF(vid, cargo_t, arr, arr, None, af, dc, comp, ho, ivs, shore_pressure_restricted=True)


def exposure(res: SimResult, vid: str, t0: datetime, terms: ContractTerms, shift_h: float, fx: float,
             max_runs: int = 400) -> Dict:
    """Per-replay demurrage for one vessel and the congestion share, using the contract engine."""
    i = res.vessel_index(vid)
    v = res.vessels[i]
    A = res.arrays
    n = min(res.n, max_runs)
    rows = []
    for r in range(n):
        if not np.isfinite(A["start"][r, i]):
            continue
        comps = {c: A[c][r, i] for c in COMPONENTS}
        service = A["hoses_off"][r, i] - A["all_fast"][r, i]
        args = (vid, t0, A["arrival"][r, i])

        def D(cm):
            return calculate(_sof(*args, cm, shift_h, service, v.cargo_t), terms, want_segments=False)
        full = D(comps)
        no_cong = D({k: (0.0 if k in CONGESTION else x) for k, x in comps.items()})
        cong_only = D({k: (x if k in CONGESTION else 0.0) for k, x in comps.items()})
        none = D({k: 0.0 for k in comps})
        a = full.demurrage_usd - no_cong.demurrage_usd
        b = cong_only.demurrage_usd - none.demurrage_usd
        if comps.get("tide_h", 0) > 1e-6:
            ta = full.demurrage_usd - D({k: (0.0 if k in TIDE else x) for k, x in comps.items()}).demurrage_usd
            tb = D({k: (x if k in TIDE else 0.0) for k, x in comps.items()}).demurrage_usd - none.demurrage_usd
        else:
            ta = tb = 0.0
        wait = sum(comps.values())
        cong_h = sum(comps[k] for k in CONGESTION)
        rows.append(dict(run=r, wait_h=wait, cong_total_h=cong_h, chargeable_wait_h=full.counted_before_allfast_h,
                         demurrage_h=full.demurrage_h, demurrage_usd=full.demurrage_usd,
                         cong_usd_low=min(a, b), cong_usd_high=max(a, b), cong_usd_mid=(a + b) / 2,
                         tide_usd_low=min(ta, tb), tide_usd_high=max(ta, tb), tide_usd_mid=(ta + tb) / 2,
                         base_usd=none.demurrage_usd, **{c: comps[c] for c in COMPONENTS}))
    df = pd.DataFrame(rows)
    if df.empty:
        return {"runs": df}
    q = lambda s: tuple(float(np.percentile(s, p)) for p in (10, 50, 90))           # noqa: E731
    comp_mean = df[list(COMPONENTS)].mean()
    return dict(runs=df, rate=terms.demurrage_rate_usd_day, fx=fx,
                wait=q(df.wait_h), congestion_h=q(df.cong_total_h), chargeable=q(df.chargeable_wait_h),
                total_usd=q(df.demurrage_usd), cong_usd=q(df.cong_usd_mid),
                cong_range_mean=(float(df.cong_usd_low.mean()), float(df.cong_usd_high.mean())),
                e_total_usd=float(df.demurrage_usd.mean()), e_cong_usd=float(df.cong_usd_mid.mean()),
                e_base_usd=float(df.base_usd.mean()),
                e_tide_usd=float(df.tide_usd_mid.mean()),
                tide_range_mean=(float(df.tide_usd_low.mean()), float(df.tide_usd_high.mean())),
                tide_h=q(df.tide_h), p_tide=float((df.tide_h > 0.05).mean()),
                p_any=float((df.demurrage_usd > 0).mean()),
                indicative_gross_usd=float(df.cong_total_h.mean() / 24 * terms.demurrage_rate_usd_day),
                main_cause=str(comp_mean.idxmax()) if comp_mean.max() > 0 else "none",
                components=comp_mean.to_dict(), n=len(df))
