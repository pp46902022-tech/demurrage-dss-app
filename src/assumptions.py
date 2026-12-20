"""
ASSUMPTIONS REGISTER
====================
Every numeric parameter used by the synthetic data generator, the simulator and the
financial model lives here, with its basis. NONE of these values are actual refinery,
HPCL or port data. They are research assumptions chosen to be plausible for an Indian
coastal refinery receiving crude at a conventional jetty, and every important one is
sensitivity-tested in src/financial.py.

To plug in real data: replace the values below with figures estimated from the
refinery's own SOFs, operations logs and settled claims (see report Section 15).
"""
from dataclasses import dataclass, field, replace
from typing import Dict, Tuple

DATA_LABEL = "SYNTHETIC - ILLUSTRATIVE ONLY - NOT REFINERY DATA"

# ---------------------------------------------------------------------------------
# Commercial / macro assumptions
# ---------------------------------------------------------------------------------
INR_PER_USD = 88.0               # ASSUMPTION: planning FX rate; sensitivity-tested
VOYAGES_PER_YEAR_BASE = 50       # ASSUMPTION: jetty-only receipts, single refinery
FOB_SHARE = 0.50                 # USER INPUT (Phase 1): ~50:50 FOB vs CFR purchases

VESSEL_CLASSES: Dict[str, Dict] = {
    # cargo range (t), demurrage rate range (USD/day) - ASSUMPTIONS for illustration
    "Aframax": {"share": 0.60, "cargo": (80_000, 100_000), "dem_rate": (38_000, 48_000)},
    "Suezmax": {"share": 0.40, "cargo": (125_000, 145_000), "dem_rate": (45_000, 58_000)},
}

# Contract layer assumptions (see laytime_engine.ContractTerms for clause logic)
CP_REVERSIBLE_LAYTIME_H = 72.0   # ASBATANKVOY-style total laytime (load + discharge)
CP_LOAD_PORT_USED_H = (24.0, 42.0)   # ASSUMPTION: laytime already used at load port
SALE_DISCHARGE_LAYTIME_H = 36.0  # ASSUMPTION: typical seller GT&C discharge allowance;
                                 # must be replaced by the actual purchase-contract figure
TIME_BAR_DAYS = 90               # ASSUMPTION: claim time bar (both layers)


@dataclass(frozen=True)
class OpsParams:
    """Stochastic operating parameters for one scenario (all ASSUMPTIONS)."""
    # --- Anchorage / berth ---
    p_berth_occupied: float = 0.55           # P(berth occupied by another vessel on arrival)
    mean_congestion_wait_h: float = 18.0     # mean wait when occupied (exponential)
    congestion_coordination_factor: float = 1.0  # <1 = better ETA/berth coordination (S4)
    p_ullage_not_ready: float = 0.30         # P(refinery cannot receive on arrival)
    ullage_wait_h: Tuple[float, float] = (6.0, 30.0)
    p_customs_delay: float = 0.10
    customs_wait_h: Tuple[float, float] = (2.0, 8.0)
    p_weather_berthing_monsoon: float = 0.35
    p_weather_berthing_other: float = 0.08
    weather_berthing_h: Tuple[float, float] = (4.0, 24.0)
    shifting_h: Tuple[float, float] = (2.0, 4.0)
    # --- At berth ---
    prep_h: Tuple[float, float] = (2.0, 4.0)     # hose connection, sampling, ullaging
    post_h: Tuple[float, float] = (1.0, 3.0)     # completion to hoses disconnected
    shore_cap_mean_tph: float = 4_000.0          # shore receiving capacity (backpressure/line)
    shore_cap_sd_tph: float = 600.0
    shore_cap_multiplier: float = 1.0            # >1 = booster/line improvement (S3)
    p_weak_vessel_pumps: float = 0.15            # vessel cannot meet 24 h warranty
    tank_ullage_per_tank_t: float = 45_000.0     # ullage available per receiving tank
    changeover_h: Tuple[float, float] = (0.5, 2.0)
    changeover_reduction: float = 1.0            # <1 = pre-lined tanks / sequencing (S3)
    p_shore_breakdown: float = 0.15
    shore_breakdown_h: Tuple[float, float] = (1.0, 6.0)
    p_vessel_pump_breakdown: float = 0.07
    vessel_pump_breakdown_h: Tuple[float, float] = (1.0, 6.0)
    p_storm_monsoon: float = 0.25
    p_storm_other: float = 0.05
    storm_h: Tuple[float, float] = (2.0, 12.0)
    p_strike: float = 0.02
    strike_h: Tuple[float, float] = (4.0, 12.0)
    p_fp_late: float = 0.10                      # free pratique granted after NOR
    # --- Demurrage-avoidance levers (neutral defaults; consume no random numbers) ---
    ullage_ready_advance_h: float = 0.0          # ullage ready this many hours earlier
    shore_cap_add_tph: float = 0.0               # extra shore receipt rate (t/h)
    berth_occupied_override: float = -1.0        # >=0: P(berth occupied) for a chosen berth window
    berth_queue_override: float = -1.0           # >=0: congestion index for a chosen berth window
    prep_reduction_h: float = 0.0                # hose/line-up prep shortened (tank switched pre-arrival)
    # --- Historical resampling (src/history_resampling.py); None = draw from the odds above ---
    history: object = field(default=None, compare=False, repr=False)
    # --- Automatic tank readiness (src/tank_readiness.py); None = use p_ullage_not_ready odds ---
    tank_projection: object = field(default=None, compare=False, repr=False)


BASELINE = OpsParams()

# Monthly congestion multiplier (ASSUMPTION: busier Oct-Mar, monsoon Jun-Sep)
MONTH_CONGESTION = {1: 1.15, 2: 1.10, 3: 1.20, 4: 1.0, 5: 0.95, 6: 0.85, 7: 0.80,
                    8: 0.85, 9: 0.95, 10: 1.05, 11: 1.10, 12: 1.20}
MONSOON_MONTHS = {6, 7, 8, 9}

# ---------------------------------------------------------------------------------
# Intervention definitions (Scenarios 2-5) and their incremental costs (ASSUMPTIONS)
# ---------------------------------------------------------------------------------
SCENARIOS = {
    "S1 Baseline": BASELINE,
    "S2 Ullage readiness": replace(BASELINE, p_ullage_not_ready=0.08),
    "S3 Shore receiving capacity": replace(BASELINE, shore_cap_multiplier=1.20,
                                           changeover_reduction=0.5,
                                           p_shore_breakdown=0.08),
    "S4 Arrival & berth coordination": replace(BASELINE, congestion_coordination_factor=0.70,
                                               p_customs_delay=0.04),
    "S5 Integrated": replace(BASELINE, p_ullage_not_ready=0.08, shore_cap_multiplier=1.20,
                             changeover_reduction=0.5, p_shore_breakdown=0.08,
                             congestion_coordination_factor=0.70, p_customs_delay=0.04),
}

# Incremental cost per voyage (INR) and annual fixed cost (INR) - ASSUMPTIONS
INTERVENTION_COSTS = {
    # ullage: cost of drawing tanks down early (inventory carrying, throughput re-plan)
    "S2 Ullage readiness": {"per_voyage": 350_000, "annual_fixed": 0, "capex": 0},
    # shore: booster power + manpower per voyage; line/booster modification capex
    "S3 Shore receiving capacity": {"per_voyage": 150_000, "annual_fixed": 1_500_000,
                                    "capex": 30_000_000},
    # coordination: marine coordination cell + AIS/ETA data subscription
    "S4 Arrival & berth coordination": {"per_voyage": 0, "annual_fixed": 6_000_000,
                                        "capex": 0},
}
INTERVENTION_COSTS["S5 Integrated"] = {
    k: sum(INTERVENTION_COSTS[s][k] for s in ["S2 Ullage readiness",
                                              "S3 Shore receiving capacity",
                                              "S4 Arrival & berth coordination"])
    for k in ["per_voyage", "annual_fixed", "capex"]
}
INTERVENTION_COSTS["S1 Baseline"] = {"per_voyage": 0, "annual_fixed": 0, "capex": 0}

# Decision-support system (the prototype taken to production) - ASSUMPTIONS
DSS_CAPEX_INR = 12_000_000        # build, integration, data digitisation
DSS_ANNUAL_OPEX_INR = 3_000_000   # support, licences, analyst time
CLAIM_VALIDATION_CAPTURE = 0.70   # share of identified over-claim actually recovered
DISCOUNT_RATE = 0.10
HORIZON_YEARS = 5
