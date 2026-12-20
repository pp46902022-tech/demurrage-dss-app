"""Historical resampling checks: pool never collapses, levers act, removing a delay removes it."""
import os
import sys
from dataclasses import replace

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))
from app_core import make_plan
from src import assumptions as A
from src import history_resampling as HR
from src.prescriptive import mc_risk

V = pd.read_csv(os.path.join(ROOT, "data", "synthetic_voyages.csv"))
E = pd.read_csv(os.path.join(ROOT, "data", "synthetic_sof_events.csv"))


def _p(plan):
    return replace(A.BASELINE, history=HR.prepare(HR.load(V, E), plan))


def test_pool_never_collapses():
    for q in (0.3, 1.0, 2.5):
        R = HR.prepare(HR.load(V, E), make_plan(queue_index=q))
        assert R.ess["wait"] >= 29.9 and R.ess["season"] >= 29.9


def test_levers_reduce_demurrage_and_neutral_is_neutral():
    plan = make_plan()
    p = _p(plan)
    base = mc_risk(plan, p, 300)["e_dem_usd"]
    assert mc_risk(plan, replace(p), 300)["e_dem_usd"] == base           # same params -> identical (CRN)
    assert mc_risk(plan, replace(p, p_ullage_not_ready=0.0), 300)["e_dem_usd"] <= base
    assert mc_risk(plan, replace(p, berth_occupied_override=0.0), 300)["e_dem_usd"] <= base
    assert mc_risk(plan, replace(p, shore_cap_add_tph=1500), 300)["e_dem_usd"] <= base


def test_removed_delay_never_appears():
    from src.voyage_model import simulate_voyage
    import numpy as np
    plan = make_plan()
    p = replace(_p(plan), p_ullage_not_ready=0.0, berth_occupied_override=0.0)
    for i in range(200):
        sof, _ = simulate_voyage(plan, p, np.random.default_rng(i))
        assert not any(iv.cause in ("ULLAGE_NOT_READY", "PORT_CONGESTION") for iv in sof.intervals)


if __name__ == "__main__":
    test_pool_never_collapses(); test_levers_reduce_demurrage_and_neutral_is_neutral(); test_removed_delay_never_appears()
    print("History resampling tests passed")
