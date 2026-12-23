"""
CONTRACT-CONFIGURABLE LAYTIME & DEMURRAGE ENGINE (two contract layers)
=====================================================================
Layer 1  CHARTER_PARTY  - FOB purchases: refinery is charterer; liability arises under the
                          executed charter party (modelled on ASBATANKVOY-style logic + riders).
Layer 2  SALE_CONTRACT  - CFR/delivered purchases: liability arises under the purchase
                          contract / seller's GT&Cs; the seller's own CP is not visible.

The engine applies a *configured interpretation* of each clause consistently and
auditably. It does NOT adjudicate disputes: where the treatment of an interval is
uncertain it raises an AMBIGUITY FLAG for chartering / legal review.

Core method (interval algebra, no double counting)
---------------------------------------------------
1. Determine the valid NOR time (tender window, arrival, free pratique conditions).
2. Laytime commences per the commencement rule (default: earlier of NOR + notice
   period, or all fast).
3. Every SOF delay interval is clipped to [commencement, hoses disconnected]. All interval
   boundaries are merged into elementary segments. In each segment exactly ONE cause is
   chosen by precedence (vessel fault > shifting > half-rate cause > other delay >
   baseline activity), so overlapping events are never counted twice.
4. Segments are walked chronologically. Each carries a weight (1 = full, 0.5 = half,
   0 = excluded). Laytime is consumed until exhausted; thereafter time is on demurrage
   ("once on demurrage, always on demurrage": laytime exceptions stop applying unless
   the clause expressly extends them to demurrage).
5. Pumping-warranty deduction is applied to demurrage time, unless shore restriction
   was recorded.
6. Demurrage payable = demurrage hours / 24 x daily rate; despatch if contracted.
7. Time-bar and claim-comparison checks.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import List, Optional, Tuple, Dict

import pandas as pd

H = timedelta(hours=1)

# ---------------------------------------------------------------------------------
# Cause taxonomy: (side, controllability, description, contractual note)
# ---------------------------------------------------------------------------------
CAUSES: Dict[str, Tuple[str, str, str]] = {
    # waiting at anchorage
    "PORT_CONGESTION":        ("PORT",     "Influenced", "Berth occupied by another vessel"),
    "ULLAGE_NOT_READY":       ("SHORE",    "Controlled", "Refinery unable to receive - insufficient ullage"),
    "CUSTOMS_DOCS":           ("PORT",     "Influenced", "Customs / port clearance / documents"),
    "WEATHER_BERTHING":       ("EXTERNAL", "External",   "Berthing suspended - weather"),
    "SHIFTING_ANCH_TO_BERTH": ("CONTRACT", "Contractual", "Shifting from anchorage to berth"),
    # at berth
    "BERTH_PREP":             ("JOINT",    "Baseline",   "Hose connection, sampling, ullaging"),
    "DISCHARGE_NORMAL":       ("JOINT",    "Baseline",   "Pumping at unconstrained rate"),
    "SLOW_RECEIPT_SHORE":     ("SHORE",    "Controlled", "Extra pumping time - shore receiving limit / backpressure"),
    "TANK_CHANGEOVER":        ("SHORE",    "Controlled", "Stoppage for shore tank changeover"),
    "SHORE_BREAKDOWN":        ("SHORE",    "Controlled", "Shore pump/line/equipment breakdown"),
    "WEATHER_STORM":          ("EXTERNAL", "External",   "Discharge stopped - storm"),
    "STRIKE":                 ("EXTERNAL", "External",   "Strike / labour stoppage"),
    "VESSEL_PUMP":            ("VESSEL",   "Vessel",     "Vessel pump breakdown"),
    "VESSEL_OTHER":           ("VESSEL",   "Vessel",     "Other vessel-caused stoppage"),
    "POST_DISCHARGE":         ("JOINT",    "Baseline",   "Completion to hoses disconnected"),
    "WAITING_OTHER":          ("PORT",     "Influenced", "Waiting - unrecorded reason"),
    # Jawahar Dweep congestion module (pre-berthing causes from the berth scheduler)
    "NO_COMPATIBLE_BERTH":    ("PORT",     "Influenced", "No compatible berth free (another berth free but unsuitable)"),
    "BERTH_OUTAGE":           ("PORT",     "Influenced", "Berth out of service / maintenance"),
    "SCHEDULE_HOLD":          ("CONTRACT", "Contractual", "Held for agreed arrival / berthing window"),
    "PILOT_TUG":              ("PORT",     "Influenced", "Pilot / tug not available"),
    "AWAITING_TIDE":          ("EXTERNAL", "External",   "Awaiting tide - draft needs higher water on the approach / berth"),
    # v2.4.0: generated from the contract (SHEX / holidays), never typed by users
    "EXCEPTED_PERIOD":        ("CONTRACT", "Contractual", "Excepted period under the contract (e.g. SHEX Sundays / holidays)"),
}
BASELINE_CAUSES = {"BERTH_PREP", "DISCHARGE_NORMAL", "POST_DISCHARGE"}
PUMPING_CAUSES = {"DISCHARGE_NORMAL", "SLOW_RECEIPT_SHORE"}

# Clause references used in explanations (standard-form logic; verify against executed CP)
CLAUSE_NOTE = {
    "CHARTER_PARTY": {
        "commence": "ASBATANKVOY Pt II cl.7: laytime starts on expiry of 6 h after NOR or on arrival at berth, whichever first",
        "shifting": "ASBATANKVOY Pt II cl.7: time moving from anchorage to berth does not count as used laytime",
        "half": "ASBATANKVOY Pt II cl.8: delay from fire, explosion, storm, strike, breakdown of charterer/terminal plant counts at half rate",
        "vessel": "General principle: time lost through vessel's own breakdown/fault does not count",
        "warranty": "ASBATANKVOY Pt II cl.9-type pumping warranty: discharge in 24 h or maintain 100 psi at manifold, provided shore permits",
        "full": "Time counts in full (no applicable exception)",
        "excepted": "Charter party excepted periods (e.g. SHEX: Sundays and holidays excepted) - configured from the approved contract",
        "excluded": "Charter party exception: cause does not count as laytime (e.g. weather working days) - configured",
    },
    "SALE_CONTRACT": {
        "commence": "Purchase contract / seller GT&C laytime clause (configured: NOR + 6 h or all fast, whichever first)",
        "shifting": "Purchase contract: shifting anchorage-to-berth excluded (configured)",
        "half": "Purchase contract: half-rate causes as configured (mirrors seller CP)",
        "vessel": "Purchase contract: delays attributable to vessel excluded",
        "warranty": "Purchase contract pumping performance clause (configured 24 h / 100 psi)",
        "full": "Time counts in full (no applicable exception)",
        "excepted": "Purchase contract excepted periods (configured from the approved contract)",
        "excluded": "Purchase contract: cause does not count as laytime (configured)",
    },
}


@dataclass
class ContractTerms:
    layer: str = "CHARTER_PARTY"              # or "SALE_CONTRACT"
    form: str = "ASBATANKVOY-based + riders (configured)"
    laytime_allowed_h: float = 36.0
    notice_period_h: float = 6.0
    commence_rule: str = "EARLIER_OF_NOTICE_OR_ALLFAST"  # | NOTICE_ONLY | ALLFAST_ONLY
    nor_tender_window: Optional[Tuple[int, int]] = None  # (06, 18) => office hours only
    nor_requires_free_pratique: bool = False
    demurrage_rate_usd_day: float = 45_000.0
    despatch_rate_usd_day: float = 0.0
    half_rate_causes: Tuple[str, ...] = ("WEATHER_STORM", "STRIKE", "SHORE_BREAKDOWN")
    half_rate_applies_on_demurrage: bool = True
    vessel_fault_causes: Tuple[str, ...] = ("VESSEL_PUMP", "VESSEL_OTHER")
    exclude_shifting: bool = True
    shifting_on_demurrage: str = "COUNT"       # COUNT (once on demurrage...) | EXCLUDE
    pumping_warranty_h: Optional[float] = 24.0
    time_bar_days: Optional[int] = 90
    # v2.4.0 - from the approved charter party (Contract intelligence screen); defaults change nothing
    excluded_causes: Tuple[str, ...] = ()            # cause does not count as laytime (e.g. WWD -> weather)
    excepted_weekdays: Tuple[int, ...] = ()          # SHEX: (6,) = Sundays excepted (0 = Monday)
    excepted_dates: Tuple[str, ...] = ()             # holidays, "YYYY-MM-DD"
    exceptions_apply_on_demurrage: bool = False      # False = once on demurrage, always on demurrage


@dataclass
class Interval:
    cause: str
    start: datetime
    end: datetime
    note: str = ""


@dataclass
class VoyageSOF:
    voyage_id: str
    cargo_t: float
    arrival_anchorage: datetime
    nor_tendered: datetime
    free_pratique: Optional[datetime]
    all_fast: datetime
    discharge_commenced: datetime
    discharge_completed: datetime
    hoses_disconnected: datetime
    intervals: List[Interval] = field(default_factory=list)
    shore_pressure_restricted: bool = False
    vessel_pressure_records_ok: Optional[bool] = None  # True = logs show 100 psi maintained
    claim_submitted: Optional[datetime] = None
    claimed_usd: Optional[float] = None


@dataclass
class LaytimeResult:
    voyage_id: str
    layer: str
    nor_valid: datetime
    laytime_commenced: datetime
    laytime_ended: datetime
    laytime_allowed_h: float
    laytime_used_h: float
    time_excluded_h: float
    half_rate_reduction_h: float
    gross_elapsed_h: float
    demurrage_start: Optional[datetime]
    demurrage_h_before_warranty: float
    pumping_excess_h: float
    warranty_deduction_h: float
    demurrage_h: float
    overrun_h: float
    demurrage_usd: float
    despatch_usd: float
    time_barred: bool
    claimed_usd: Optional[float]
    claim_variance_usd: Optional[float]
    flags: List[str]
    segments: pd.DataFrame
    counted_before_allfast_h: float = 0.0

    def summary(self) -> Dict:
        d = {k: v for k, v in asdict(self).items() if k != "segments"}
        d["flags"] = " | ".join(self.flags)
        return d


# ---------------------------------------------------------------------------------
def _valid_nor(sof: VoyageSOF, c: ContractTerms, flags: List[str]) -> Optional[datetime]:
    nor = sof.nor_tendered
    if nor < sof.arrival_anchorage:
        flags.append("AMBIGUITY: NOR tendered before arrival at customary anchorage - "
                     "invalid NOR; laytime treated as starting at commencement of discharge "
                     "(cf. The Happy Day [2002]) unless waiver/acceptance is shown. LEGAL REVIEW.")
        return None
    if c.nor_tender_window:
        s, e = c.nor_tender_window
        if not (s <= nor.hour < e):
            nxt = nor.replace(hour=s, minute=0, second=0, microsecond=0)
            if nor.hour >= e:
                nxt += timedelta(days=1)
            flags.append(f"NOR tendered {nor:%d-%b %H:%M} outside contractual window "
                         f"{s:02d}:00-{e:02d}:00; deemed tendered {nxt:%d-%b %H:%M}.")
            nor = nxt
    if sof.free_pratique and sof.free_pratique > nor:
        if c.nor_requires_free_pratique:
            flags.append(f"Free pratique granted {sof.free_pratique:%d-%b %H:%M} after NOR; "
                         f"NOR effective from free pratique (clause requires it).")
            nor = sof.free_pratique
        else:
            flags.append("AMBIGUITY: free pratique granted after NOR and clause silent on "
                         "WIFPON - NOR treated as valid at tender; CHECK local practice/law.")
    return nor


def _commencement(sof: VoyageSOF, c: ContractTerms, nor: Optional[datetime]) -> datetime:
    if nor is None:
        return sof.discharge_commenced
    notice_end = nor + c.notice_period_h * H
    if c.commence_rule == "NOTICE_ONLY":
        return notice_end
    if c.commence_rule == "ALLFAST_ONLY":
        return sof.all_fast
    return min(notice_end, sof.all_fast)


def _baseline_cause(t: datetime, sof: VoyageSOF) -> str:
    if t < sof.all_fast:
        return "WAITING_OTHER"
    if t < sof.discharge_commenced:
        return "BERTH_PREP"
    if t < sof.discharge_completed:
        return "DISCHARGE_NORMAL"
    return "POST_DISCHARGE"


def _rank(cause: str, c: ContractTerms) -> int:
    if cause in c.vessel_fault_causes:
        return 0
    if cause == "SHIFTING_ANCH_TO_BERTH" or cause == "EXCEPTED_PERIOD" or cause in c.excluded_causes:
        return 1
    if cause in c.half_rate_causes:
        return 2
    if cause not in BASELINE_CAUSES:
        return 3
    return 4


def _treatment(cause: str, on_dem: bool, c: ContractTerms) -> Tuple[float, str, str]:
    """Return (weight, treatment label, clause key)."""
    if cause in c.vessel_fault_causes:
        return 0.0, "EXCLUDED", "vessel"
    if cause == "EXCEPTED_PERIOD" or cause in c.excluded_causes:
        key = "excepted" if cause == "EXCEPTED_PERIOD" else "excluded"
        if on_dem and not c.exceptions_apply_on_demurrage:
            return 1.0, "FULL (on demurrage)", key
        return 0.0, "EXCLUDED", key
    if cause == "SHIFTING_ANCH_TO_BERTH" and c.exclude_shifting:
        if not on_dem or c.shifting_on_demurrage == "EXCLUDE":
            return 0.0, "EXCLUDED", "shifting"
        return 1.0, "FULL (on demurrage)", "shifting"
    if cause in c.half_rate_causes:
        if on_dem and not c.half_rate_applies_on_demurrage:
            return 1.0, "FULL (on demurrage)", "full"
        return 0.5, "HALF", "half"
    return 1.0, "FULL", "full"


def excepted_intervals(c: ContractTerms, t0: datetime, t_end: datetime) -> List[Interval]:
    """Whole calendar days excepted by the contract (SHEX weekdays, listed holidays) between t0 and t_end."""
    if not (c.excepted_weekdays or c.excepted_dates):
        return []
    dates = {str(x)[:10] for x in c.excepted_dates}
    out, d = [], datetime(t0.year, t0.month, t0.day)
    while d < t_end:
        if d.weekday() in c.excepted_weekdays or d.strftime("%Y-%m-%d") in dates:
            out.append(Interval("EXCEPTED_PERIOD", d, d + timedelta(days=1),
                                "SHEX / holiday" if d.weekday() in c.excepted_weekdays else "Holiday"))
        d += timedelta(days=1)
    return out


def calculate(sof: VoyageSOF, c: ContractTerms, want_segments: bool = True) -> LaytimeResult:
    """want_segments=False skips building the segment table (same numbers, ~4x faster);
    used inside Monte Carlo where only the totals are needed."""
    flags: List[str] = []
    nor = _valid_nor(sof, c, flags)
    t0 = _commencement(sof, c, nor)
    t_end = sof.hoses_disconnected
    if t_end <= t0:
        raise ValueError(f"{sof.voyage_id}: hoses disconnected before laytime commencement")

    # --- 1. elementary segments ------------------------------------------------
    pts = {t0, t_end, sof.all_fast, sof.discharge_commenced, sof.discharge_completed}
    ivs = []
    exc = excepted_intervals(c, t0, t_end)            # calendar overlay: never masks the underlying activity
    for x in exc:
        s_, e_ = max(x.start, t0), min(x.end, t_end)
        if e_ > s_:
            pts.update({s_, e_})
    for iv in sof.intervals:
        if iv.end <= iv.start:
            flags.append(f"DATA: zero/negative interval {iv.cause} ignored")
            continue
        s, e = max(iv.start, t0), min(iv.end, t_end)
        if e > s:
            ivs.append(Interval(iv.cause, s, e, iv.note))
            pts.update({s, e})
    pts = sorted(p for p in pts if t0 <= p <= t_end)

    # overlap check (for transparency - precedence resolves it)
    for i, a in enumerate(ivs):
        for b in ivs[i + 1:]:
            if a.start < b.end and b.start < a.end and a.cause != b.cause:
                sa, sb = CAUSES.get(a.cause, ("?",))[0], CAUSES.get(b.cause, ("?",))[0]
                if {sa, sb} == {"SHORE", "VESSEL"}:
                    flags.append(f"AMBIGUITY: concurrent shore ({a.cause if sa=='SHORE' else b.cause}) "
                                 f"and vessel ({a.cause if sa=='VESSEL' else b.cause}) delay "
                                 f"{max(a.start,b.start):%d-%b %H:%M}; vessel-fault precedence "
                                 f"applied - concurrent-delay treatment is disputed. REVIEW.")

    # --- 2. walk segments --------------------------------------------------------
    allowed = c.laytime_allowed_h
    used = 0.0
    dem_h = 0.0
    dem_start = None
    excluded = 0.0
    half_red = 0.0
    rows = []
    notes = CLAUSE_NOTE[c.layer]

    def pick(s, e):
        mid = s + (e - s) / 2
        active = [iv for iv in ivs if iv.start <= mid < iv.end]
        if not active:
            return _baseline_cause(mid, sof)
        active.sort(key=lambda iv: (_rank(iv.cause, c), iv.start))
        return active[0].cause

    queue = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    while queue:
        s, e = queue.pop(0)
        if e <= s:
            continue
        cause = pick(s, e)
        on_dem = used >= allowed - 1e-9
        w, label, ck = _treatment(cause, on_dem, c)
        if exc and w > 0 and (not on_dem or c.exceptions_apply_on_demurrage):
            mid_ = s + (e - s) / 2
            if any(x.start <= mid_ < x.end for x in exc):
                w, label, ck = 0.0, "EXCLUDED (excepted period)", "excepted"
        dur = (e - s) / H
        # split segment where laytime expires part-way
        if not on_dem and w > 0 and used + w * dur > allowed + 1e-9:
            split = s + ((allowed - used) / w) * H
            queue.insert(0, (split, e))
            e, dur = split, (split - s) / H
        counted = w * dur
        if on_dem:
            if dem_start is None:
                dem_start = s
            dem_h += counted
            phase = "DEMURRAGE"
        else:
            used += counted
            phase = "LAYTIME"
        if w == 0:
            excluded += dur
        elif w == 0.5:
            half_red += dur * 0.5
        if cause == "SHIFTING_ANCH_TO_BERTH" and on_dem and c.shifting_on_demurrage == "COUNT":
            flags.append("AMBIGUITY: shifting occurred while on demurrage - counted in full "
                         "('once on demurrage, always on demurrage'); owners/charterers may "
                         "argue cl.7 exclusion extends to demurrage. REVIEW.")
        side, ctrl, desc = CAUSES.get(cause, ("?", "?", cause))
        rows.append(dict(start=s, end=e, hours=round(dur, 4), cause=cause, description=desc,
                         side=side, controllability=ctrl, phase=phase, treatment=label,
                         weight=w, counted_h=round(counted, 4),
                         basis=notes.get(ck, "")))
        if dem_start is None and used >= allowed - 1e-9:
            dem_start = e

    seg = pd.DataFrame(rows) if want_segments else pd.DataFrame()
    counted_before_allfast = sum(r['counted_h'] for r in rows if r['end'] <= sof.all_fast)

    # --- 3. pumping warranty --------------------------------------------------------
    pump_excess = 0.0
    deduction = 0.0
    if c.pumping_warranty_h:
        p = sum(r['hours'] for r in rows if r['cause'] in PUMPING_CAUSES)
        pump_excess = max(0.0, p - c.pumping_warranty_h)
        if pump_excess > 0:
            if sof.shore_pressure_restricted:
                flags.append(f"Pumping time exceeded warranty by {pump_excess:.1f} h but shore "
                             f"restriction recorded - no warranty deduction (vessel excused).")
                if sof.vessel_pressure_records_ok is None:
                    flags.append("DATA: manifold pressure logs not available - cannot test "
                                 "whether vessel would have failed warranty anyway.")
            elif sof.vessel_pressure_records_ok:
                flags.append("Pumping exceeded 24 h but vessel pressure logs show warranty "
                             "pressure maintained - no deduction.")
            else:
                deduction = pump_excess
                if sof.vessel_pressure_records_ok is None:
                    flags.append("AMBIGUITY: warranty deduction applied without manifold "
                                 "pressure logs - owners will dispute. Obtain pressure records.")
    dem_before = dem_h
    take = min(deduction, dem_h)
    dem_h -= take
    unused_extra = deduction - take
    if dem_h <= 1e-9 and unused_extra > 0:
        used = max(0.0, used - unused_extra)

    overrun = max(0.0, used + dem_h - allowed) if dem_h > 0 else 0.0
    dem_usd = round(dem_h / 24.0 * c.demurrage_rate_usd_day, 2)
    desp = 0.0
    if c.despatch_rate_usd_day and dem_h == 0:
        desp = round(max(0.0, allowed - used) / 24.0 * c.despatch_rate_usd_day, 2)

    # --- 4. time bar & claim comparison ---------------------------------------------
    barred = False
    if c.time_bar_days and sof.claim_submitted:
        if sof.claim_submitted > sof.hoses_disconnected + timedelta(days=c.time_bar_days):
            barred = True
            flags.append(f"TIME BAR: claim submitted {sof.claim_submitted:%d-%b-%Y}, more than "
                         f"{c.time_bar_days} days after completion - claim may be rejected "
                         f"(subject to documentation requirements in clause).")
    var = None
    if sof.claimed_usd is not None:
        var = round(sof.claimed_usd - dem_usd, 2)

    return LaytimeResult(
        voyage_id=sof.voyage_id, layer=c.layer, nor_valid=nor or sof.discharge_commenced,
        laytime_commenced=t0, laytime_ended=t_end, laytime_allowed_h=allowed,
        laytime_used_h=round(min(used, allowed), 3), time_excluded_h=round(excluded, 3),
        half_rate_reduction_h=round(half_red, 3),
        gross_elapsed_h=round((t_end - t0) / H, 3), demurrage_start=dem_start if dem_before > 0 else None,
        demurrage_h_before_warranty=round(dem_before, 3), pumping_excess_h=round(pump_excess, 3),
        warranty_deduction_h=round(deduction, 3), demurrage_h=round(dem_h, 3),
        overrun_h=round(overrun, 3), demurrage_usd=dem_usd, despatch_usd=desp,
        time_barred=barred, claimed_usd=sof.claimed_usd, claim_variance_usd=var,
        flags=list(dict.fromkeys(flags)), segments=seg,
        counted_before_allfast_h=round(counted_before_allfast, 3))


def laytime_statement(r: LaytimeResult) -> str:
    """Human-readable laytime statement (for reports / prototype)."""
    L = [f"LAYTIME STATEMENT - {r.voyage_id}  [{r.layer}]",
         f"Valid NOR            : {r.nor_valid:%d-%b-%Y %H:%M}",
         f"Laytime commenced    : {r.laytime_commenced:%d-%b-%Y %H:%M}",
         f"Hoses disconnected   : {r.laytime_ended:%d-%b-%Y %H:%M}",
         f"Gross elapsed        : {r.gross_elapsed_h:8.2f} h",
         f"  less excluded time : {r.time_excluded_h:8.2f} h",
         f"  less half-rate red.: {r.half_rate_reduction_h:8.2f} h",
         f"Laytime allowed      : {r.laytime_allowed_h:8.2f} h",
         f"Laytime used         : {r.laytime_used_h:8.2f} h",
         f"Demurrage (pre-warr.): {r.demurrage_h_before_warranty:8.2f} h",
         f"Warranty deduction   : {r.warranty_deduction_h:8.2f} h",
         f"Time on demurrage    : {r.demurrage_h:8.2f} h",
         f"DEMURRAGE PAYABLE    : USD {r.demurrage_usd:,.2f}",
         ]
    if r.despatch_usd:
        L.append(f"DESPATCH PAYABLE     : USD {r.despatch_usd:,.2f}")
    if r.claimed_usd is not None:
        L.append(f"Claimed              : USD {r.claimed_usd:,.2f}  (variance USD {r.claim_variance_usd:,.2f})")
    if r.flags:
        L.append("FLAGS:")
        L += [f"  - {f}" for f in r.flags]
    return "\n".join(L)
