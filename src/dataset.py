"""
Build the labelled SYNTHETIC historical voyage dataset (150 voyages, FY2023-24 to FY2025-26)
and the SOF event table, by running every simulated SOF through the laytime engine.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from . import assumptions as A
from .voyage_model import sample_plan, simulate_voyage
from .laytime_engine import calculate

H = timedelta(hours=1)


def fiscal_year(d: datetime) -> str:
    y = d.year if d.month >= 4 else d.year - 1
    return f"FY{y}-{str(y + 1)[-2:]}"


def build(n: int = 150, seed: int = 2026, start=datetime(2023, 4, 3)):
    rng = np.random.default_rng(seed)
    span_days = 3 * 365
    gaps = rng.gamma(4.0, span_days / n / 4.0, size=n)
    gaps = gaps / gaps.sum() * (span_days - 5)
    etas = [start + timedelta(days=float(x)) for x in np.cumsum(gaps)]
    rows, events, segs = [], [], []
    for i, eta in enumerate(etas):
        vid = f"SYN-{i + 1:03d}"
        plan = sample_plan(rng, vid, eta.replace(hour=int(rng.integers(0, 24)), minute=0,
                                                 second=0, microsecond=0))
        sof, info = simulate_voyage(plan, A.BASELINE, rng, with_claim=True)
        r = calculate(sof, plan.contract)
        c = plan.contract
        dur = lambda cause: sum((iv.end - iv.start) / H for iv in sof.intervals if iv.cause == cause)
        shore_int = sum((iv.end - iv.start) / H for iv in sof.intervals
                        if iv.cause in ("TANK_CHANGEOVER", "SHORE_BREAKDOWN"))
        vessel_int = sum((iv.end - iv.start) / H for iv in sof.intervals
                         if iv.cause in ("VESSEL_PUMP", "VESSEL_OTHER"))
        disch_h = (sof.discharge_completed - sof.discharge_commenced) / H
        orig_eta = plan.eta - plan.eta_deviation_h * H
        rows.append(dict(
            data_label=A.DATA_LABEL, voyage_id=vid, fiscal_year=fiscal_year(sof.arrival_anchorage),
            # A. vessel
            vessel_id=f"VSL-{rng.integers(100, 999)}", vessel_type=plan.vessel_class,
            dwt_t=plan.dwt_t, cargo_t=plan.cargo_t, load_port=plan.load_port,
            discharge_port="Refinery jetty (anonymised)", purchase_basis="FOB" if c.layer == "CHARTER_PARTY" else "CFR",
            contract_layer=c.layer, contract_form=c.form,
            contract_discharge_rate_tph=round(plan.cargo_t / 24.0), demurrage_rate_usd_day=c.demurrage_rate_usd_day,
            vessel_pump_rate_tph=plan.vessel_pump_rate_tph,
            # B. voyage
            original_eta=orig_eta, revised_eta=plan.eta, eta_deviation_h=plan.eta_deviation_h,
            actual_arrival=sof.arrival_anchorage, month=sof.arrival_anchorage.month,
            monsoon=plan.monsoon, queue_index=plan.queue_index,
            # C. NOR / contract
            nor_tendered=sof.nor_tendered, free_pratique=sof.free_pratique,
            nor_valid=r.nor_valid, nor_tender_window=str(c.nor_tender_window),
            laytime_commenced=r.laytime_commenced, laytime_allowed_h=c.laytime_allowed_h,
            notice_period_h=c.notice_period_h,
            # D. berthing
            all_fast=sof.all_fast, anchorage_wait_h=round((sof.all_fast - sof.arrival_anchorage) / H, 2),
            wait_congestion_h=round(dur("PORT_CONGESTION"), 2), wait_ullage_h=round(dur("ULLAGE_NOT_READY"), 2),
            wait_customs_h=round(dur("CUSTOMS_DOCS"), 2), wait_weather_h=round(dur("WEATHER_BERTHING"), 2),
            shifting_h=round(dur("SHIFTING_ANCH_TO_BERTH"), 2),
            # E. refinery ops
            ullage_tight_flag=plan.ullage_tight_flag, ullage_short_on_arrival=info["ullage_short"],
            n_receiving_tanks=info["n_receiving_tanks"], shore_cap_tph=info["shore_cap_tph"],
            shore_pressure_restricted=sof.shore_pressure_restricted,
            vessel_pressure_records_ok=sof.vessel_pressure_records_ok,
            planned_rate_tph=round(min(plan.vessel_pump_rate_tph, A.BASELINE.shore_cap_mean_tph)),
            actual_rate_tph=round(plan.cargo_t / disch_h),
            # F. discharge
            discharge_commenced=sof.discharge_commenced, discharge_completed=sof.discharge_completed,
            hoses_disconnected=sof.hoses_disconnected, quantity_discharged_t=plan.cargo_t,
            discharge_duration_h=round(disch_h, 2), shore_interruptions_h=round(shore_int, 2),
            slow_receipt_h=round(dur("SLOW_RECEIPT_SHORE"), 2), vessel_interruptions_h=round(vessel_int, 2),
            weather_stoppage_h=round(dur("WEATHER_STORM") + dur("STRIKE"), 2),
            turnaround_h=round((sof.hoses_disconnected - sof.arrival_anchorage) / H, 2),
            # G. financial (engine output)
            laytime_used_h=r.laytime_used_h, time_excluded_h=r.time_excluded_h,
            demurrage_h=r.demurrage_h, overrun_flag=int(r.demurrage_h > 0),
            warranty_deduction_h=r.warranty_deduction_h,
            demurrage_validated_usd=r.demurrage_usd, demurrage_claimed_usd=sof.claimed_usd,
            claim_variance_usd=r.claim_variance_usd, claim_submitted=sof.claim_submitted,
            time_barred=r.time_barred,
            demurrage_validated_inr=round(r.demurrage_usd * A.INR_PER_USD),
            demurrage_per_t_inr=round(r.demurrage_usd * A.INR_PER_USD / plan.cargo_t, 2),
            n_flags=len(r.flags), n_ambiguity_flags=sum(f.startswith("AMBIGUITY") for f in r.flags),
            flags=" | ".join(r.flags),
        ))
        for iv in sof.intervals:
            events.append(dict(data_label=A.DATA_LABEL, voyage_id=vid, cause=iv.cause,
                               start=iv.start, end=iv.end,
                               hours=round((iv.end - iv.start) / H, 3)))
        s = r.segments.copy()
        s.insert(0, "voyage_id", vid)
        s["demurrage_rate_usd_day"] = c.demurrage_rate_usd_day
        s["laytime_allowed_h"] = c.laytime_allowed_h
        segs.append(s)
    return pd.DataFrame(rows), pd.DataFrame(events), pd.concat(segs, ignore_index=True)
