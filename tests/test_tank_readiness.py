"""Automatic tank readiness: optimiser beats rule of thumb on the demo case, waits feed the simulator,
early draw-down lever reduces the wait, and data-editor edits are rebuilt correctly."""
import os
import sys
from dataclasses import replace

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))
from app_core import make_plan
from src import assumptions as A
from src import tank_readiness as TR
from src.prescriptive import mc_risk
from src.ullage_optimizer import demo_case

C = demo_case()
SHIP = dict(grade="HS", qty_t=95_000, arrival_day=11, dem_rate_usd_day=45_000)


def test_optimiser_keeps_tank_free_rule_of_thumb_does_not():
    pr = TR.project(C.tanks, C.parcels, C.plan, C.days, SHIP, "P3", 8.0)
    assert pr.expected_wait("optimiser") == 0.0
    assert pr.expected_wait("rule") > 24.0


def test_projection_drives_simulator_and_lever():
    pr = TR.project(C.tanks, C.parcels, C.plan, C.days, SHIP, "P3", 8.0, basis="rule")
    plan = make_plan()
    p = replace(A.BASELINE, tank_projection=pr)
    base = mc_risk(plan, p, 200)["e_dem_usd"]
    prep = mc_risk(plan, replace(p, p_ullage_not_ready=0.08), 200)["e_dem_usd"]
    adv = mc_risk(plan, replace(p, ullage_ready_advance_h=48), 200)["e_dem_usd"]
    assert prep < base and adv < base
    pr.basis = "optimiser"
    assert mc_risk(plan, replace(p, tank_projection=pr), 200)["e_dem_usd"] < base


def test_apply_edits():
    df = pd.DataFrame({"id": ["T1", "T2"], "inv0_t": [1.0, 2.0]})
    out = TR.apply_edits(df, {"edited_rows": {"0": {"inv0_t": 9.0}}, "deleted_rows": [1],
                              "added_rows": [{"id": "T9", "inv0_t": 3.0}]})
    assert list(out.id) == ["T1", "T9"] and list(out.inv0_t) == [9.0, 3.0]


if __name__ == "__main__":
    test_optimiser_keeps_tank_free_rule_of_thumb_does_not(); test_projection_drives_simulator_and_lever(); test_apply_edits()
    print("Tank readiness tests passed")
