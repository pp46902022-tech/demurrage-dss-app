"""v2.5.0: tank inputs - maintenance flag, arrival dates, plant throughput from the crude plan."""
import os
import sys
from datetime import date

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import tank_readiness as TR  # noqa: E402

TDF = pd.DataFrame([dict(id="T1", cap_t=65000, heel_t=3000, inv0_t=33000, grade0="MS", under_maint="No"),
                    dict(id="T2", cap_t=65000, heel_t=3000, inv0_t=13000, grade0="HS", under_maint="Yes")])
ADF = pd.DataFrame([dict(id="P1", vessel="A", mmsi_imo="", grade="LS", qty_t=60000, arrival_date=date(2026, 12, 9),
                         dem_rate_usd_day=40000)])


def test_under_maintenance_means_whole_horizon():
    t = {x.id: x for x in TR.tanks_from_df(TDF)}
    assert t["T1"].maint_days == set() and len(t["T2"].maint_days) >= 45


def test_arrival_date_becomes_day_from_day0():
    p = TR.arrivals_to_parcels_df(ADF, date(2026, 12, 4))
    assert int(p.arrival_day.iloc[0]) == 5 and TR.parcels_from_df(p)[0].arrival_day == 5


def test_grade_shares_follow_available_crude():
    sh = TR.grade_shares(TDF, ADF)
    assert sh["MS"] == pytest.approx(30000 / 100000) and sh["LS"] == pytest.approx(0.6) and sum(sh.values()) == pytest.approx(1)


def test_crude_plan_total_only_is_split_and_family_columns_win():
    d0 = date(2026, 12, 4)
    tot = TR.parse_crude_plan(pd.DataFrame({"date": ["2026-12-05", "2026-12-06"], "throughput_tpd": [20000, 18000]}), d0)
    sh = {"LS": 0.25, "MS": 0.5, "HS": 0.25}
    plan = TR.plan_from_throughput(10, 16000, sh, tot)
    assert plan["MS"][0] == 8000 and plan["MS"][1] == 10000 and plan["HS"][2] == 4500
    fam = TR.parse_crude_plan(pd.DataFrame({"day": [3], "LS_tpd": [1000], "MS_tpd": [2000], "HS_tpd": [3000]}), d0)
    p2 = TR.plan_from_throughput(10, 16000, sh, fam)
    assert (p2["LS"][3], p2["MS"][3], p2["HS"][3]) == (1000, 2000, 3000) and fam.total_tpd.iloc[0] == 6000
    with pytest.raises(ValueError):
        TR.parse_crude_plan(pd.DataFrame({"x": [1]}), d0)
