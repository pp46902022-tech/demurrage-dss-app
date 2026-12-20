"""v2.0.0 calculation checks: history recompute, cache freshness, fast path = full path, worked example."""
import os
import sys
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))
from app_core import make_plan, decide
from src import assumptions as A
from src import history_analytics as HA
from src.laytime_engine import ContractTerms, Interval, VoyageSOF, calculate
from src.prescriptive import mc_risk, clear_cache, MC_STATS
from src.voyage_model import simulate_voyage

V = pd.read_csv(os.path.join(ROOT, "data", "synthetic_voyages.csv"))
E = pd.read_csv(os.path.join(ROOT, "data", "synthetic_sof_events.csv"))


def test_history_recompute_matches_stored_results():
    vv, seg, problems = HA.recompute(V, E)
    assert not problems and len(vv) == len(V)
    assert (vv.engine_demurrage_usd - vv.demurrage_validated_usd).abs().max() < 0.01


def test_attribution_adds_up():
    vv, seg, _ = HA.recompute(V, E)
    a = HA.attribution(vv, seg)
    k = HA.kpis(vv, a)
    assert abs(k["avoidable_inr"] + k["partly_inr"] + k["noncontrol_inr"] - k["total_inr"]) / k["total_inr"] < 1e-6


def test_classification_override_moves_money():
    vv, seg, _ = HA.recompute(V, E)
    base = HA.kpis(vv, HA.attribution(vv, seg))
    moved = HA.kpis(vv, HA.attribution(vv, seg, {"PORT_CONGESTION": "Controlled"}))
    assert moved["avoidable_inr"] > base["avoidable_inr"]


def test_fast_engine_path_equals_full_path():
    plan = make_plan()
    for i in range(50):
        sof, _ = simulate_voyage(plan, A.BASELINE, np.random.default_rng([5, i]))
        a, b = calculate(sof, plan.contract), calculate(sof, plan.contract, want_segments=False)
        assert a.demurrage_usd == b.demurrage_usd and a.laytime_used_h == b.laytime_used_h


def test_cache_is_never_stale():
    clear_cache()
    plan = make_plan()
    r1 = mc_risk(plan, A.BASELINE, 200)
    r2 = mc_risk(plan, A.BASELINE, 200)
    assert r1 is r2                                            # reused
    r3 = mc_risk(plan, replace(A.BASELINE, p_ullage_not_ready=0.05), 200)
    assert r3 is not r1 and r3["e_dem_usd"] != r1["e_dem_usd"]  # any parameter change recomputes
    r4 = mc_risk(replace(plan, cargo_t=plan.cargo_t + 1000), A.BASELINE, 200)
    assert r4 is not r1
    r5 = mc_risk(plan, A.BASELINE, 300)
    assert r5 is not r1


def test_worked_example_matches_deck():
    sof = VoyageSOF("EX", 95_000, datetime(2025, 7, 14, 19), datetime(2025, 7, 14, 20), datetime(2025, 7, 14, 21),
                    datetime(2025, 7, 16, 0, 30), datetime(2025, 7, 16, 3, 30), datetime(2025, 7, 17, 17, 30),
                    datetime(2025, 7, 17, 19, 30),
                    [Interval("ULLAGE_NOT_READY", datetime(2025, 7, 15, 6), datetime(2025, 7, 15, 22)),
                     Interval("SHIFTING_ANCH_TO_BERTH", datetime(2025, 7, 15, 22), datetime(2025, 7, 16, 0, 30)),
                     Interval("SHORE_BREAKDOWN", datetime(2025, 7, 16, 14), datetime(2025, 7, 16, 18)),
                     Interval("VESSEL_PUMP", datetime(2025, 7, 16, 22), datetime(2025, 7, 17, 0)),
                     Interval("WEATHER_STORM", datetime(2025, 7, 17, 9), datetime(2025, 7, 17, 12))],
                    shore_pressure_restricted=True, claimed_usd=35_000.0, claim_submitted=datetime(2025, 8, 5, 12))
    r = calculate(sof, ContractTerms(laytime_allowed_h=36, demurrage_rate_usd_day=48_000, nor_tender_window=(6, 18)))
    assert r.laytime_commenced == datetime(2025, 7, 15, 12)
    assert abs(r.gross_elapsed_h - 55.5) < 1e-6 and abs(r.time_excluded_h - 4.5) < 1e-6
    assert abs(r.half_rate_reduction_h - 3.5) < 1e-6 and abs(r.demurrage_h - 11.5) < 1e-6
    assert r.demurrage_usd == 23_000 and r.claim_variance_usd == 12_000 and not r.time_barred


def test_decision_rule_never_recommends_a_loss():
    plan = make_plan()
    opts = {"None": A.BASELINE, "Costly": replace(A.BASELINE, p_ullage_not_ready=0.29)}
    d = decide(plan, opts, {"None": 0, "Costly": 10_000_000}, {}, 200)
    assert d.loc[d.recommended, "option"].iloc[0] == "None"


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("v2 calculation tests passed")
