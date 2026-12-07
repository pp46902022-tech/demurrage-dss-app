"""
Three worked examples (Workstream 2 demonstration). Timestamps are ILLUSTRATIVE
(synthetic), constructed so the expected answer can be verified by hand - see
tests/test_engine.py for the hand calculations.
"""
from datetime import datetime as D
from .laytime_engine import ContractTerms, VoyageSOF, Interval, calculate

# ---------------------------------------------------------------------------------
# A. Normal voyage - no demurrage (FOB / charter party)
# ---------------------------------------------------------------------------------
CP_A = ContractTerms(layer="CHARTER_PARTY", laytime_allowed_h=40.0,   # 72 h reversible - 32 h used at load port
                     demurrage_rate_usd_day=42_000, nor_tender_window=None)
SOF_A = VoyageSOF(
    voyage_id="EX-A (Normal, FOB/CP)", cargo_t=90_000,
    arrival_anchorage=D(2025, 11, 3, 5, 30), nor_tendered=D(2025, 11, 3, 6, 0),
    free_pratique=D(2025, 11, 3, 5, 45),
    all_fast=D(2025, 11, 3, 10, 0), discharge_commenced=D(2025, 11, 3, 13, 0),
    discharge_completed=D(2025, 11, 4, 11, 0), hoses_disconnected=D(2025, 11, 4, 13, 0),
    intervals=[
        Interval("SHIFTING_ANCH_TO_BERTH", D(2025, 11, 3, 8, 0), D(2025, 11, 3, 10, 0)),
        Interval("TANK_CHANGEOVER", D(2025, 11, 3, 23, 0), D(2025, 11, 4, 0, 0)),
    ],
    shore_pressure_restricted=False, vessel_pressure_records_ok=True,
)

# ---------------------------------------------------------------------------------
# B. Demurrage driven by port congestion (CFR / sale contract)
# ---------------------------------------------------------------------------------
SC_B = ContractTerms(layer="SALE_CONTRACT", form="Seller GT&C (configured)",
                     laytime_allowed_h=36.0, demurrage_rate_usd_day=45_000)
SOF_B = VoyageSOF(
    voyage_id="EX-B (Congestion, CFR/Sale)", cargo_t=135_000,
    arrival_anchorage=D(2026, 1, 1, 7, 30), nor_tendered=D(2026, 1, 1, 8, 0),
    free_pratique=D(2026, 1, 1, 7, 45),
    all_fast=D(2026, 1, 3, 5, 0), discharge_commenced=D(2026, 1, 3, 8, 0),
    discharge_completed=D(2026, 1, 4, 8, 0), hoses_disconnected=D(2026, 1, 4, 10, 0),
    intervals=[
        Interval("PORT_CONGESTION", D(2026, 1, 1, 8, 0), D(2026, 1, 3, 2, 0), "berth occupied"),
        Interval("SHIFTING_ANCH_TO_BERTH", D(2026, 1, 3, 2, 0), D(2026, 1, 3, 5, 0)),
    ],
    shore_pressure_restricted=False, vessel_pressure_records_ok=True,
    claim_submitted=D(2026, 2, 10), claimed_usd=60_000.0,
)

# ---------------------------------------------------------------------------------
# C. Ullage constraints + interruptions + contractual exceptions (FOB / CP)
# ---------------------------------------------------------------------------------
CP_C = ContractTerms(layer="CHARTER_PARTY", laytime_allowed_h=36.0,  # 72 - 36 used at load port
                     demurrage_rate_usd_day=48_000, nor_tender_window=(6, 18))
SOF_C = VoyageSOF(
    voyage_id="EX-C (Ullage + interruptions, FOB/CP)", cargo_t=95_000,
    arrival_anchorage=D(2025, 7, 14, 19, 0), nor_tendered=D(2025, 7, 14, 20, 0),
    free_pratique=D(2025, 7, 14, 21, 0),
    all_fast=D(2025, 7, 16, 0, 30), discharge_commenced=D(2025, 7, 16, 3, 30),
    discharge_completed=D(2025, 7, 17, 17, 30), hoses_disconnected=D(2025, 7, 17, 19, 30),
    intervals=[
        Interval("ULLAGE_NOT_READY", D(2025, 7, 15, 6, 0), D(2025, 7, 15, 22, 0), "refinery held vessel"),
        Interval("SHIFTING_ANCH_TO_BERTH", D(2025, 7, 15, 22, 0), D(2025, 7, 16, 0, 30)),
        Interval("TANK_CHANGEOVER", D(2025, 7, 16, 9, 0), D(2025, 7, 16, 10, 30)),
        Interval("SHORE_BREAKDOWN", D(2025, 7, 16, 14, 0), D(2025, 7, 16, 18, 0), "shore booster trip"),
        Interval("VESSEL_PUMP", D(2025, 7, 16, 22, 0), D(2025, 7, 17, 0, 0), "COP no.2 trip"),
        Interval("TANK_CHANGEOVER", D(2025, 7, 17, 4, 0), D(2025, 7, 17, 5, 30)),
        Interval("WEATHER_STORM", D(2025, 7, 17, 9, 0), D(2025, 7, 17, 12, 0), "squall - hoses drained"),
        Interval("SLOW_RECEIPT_SHORE", D(2025, 7, 17, 12, 0), D(2025, 7, 17, 17, 30), "backpressure limit"),
    ],
    shore_pressure_restricted=True, vessel_pressure_records_ok=None,
    claim_submitted=D(2025, 8, 20), claimed_usd=None,  # set below from owner-style calc
)


def owner_style_claim_C() -> float:
    """Owner's typical presentation: shifting counted, half-rate causes at full rate."""
    from dataclasses import replace
    owner = replace(CP_C, half_rate_causes=(), exclude_shifting=False)
    return calculate(SOF_C, owner).demurrage_usd


SOF_C.claimed_usd = None


def run_all():
    out = {}
    for name, sof, c in [("A", SOF_A, CP_A), ("B", SOF_B, SC_B), ("C", SOF_C, CP_C)]:
        if name == "C":
            sof.claimed_usd = owner_style_claim_C()
        out[name] = calculate(sof, c)
    return out
