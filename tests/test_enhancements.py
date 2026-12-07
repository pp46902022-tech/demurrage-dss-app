"""Checks for the three enhancements.  python3 tests/test_enhancements.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import assumptions as A
from src.ullage_optimizer import demo_case, optimise, COMPAT_DEFAULT
from src.discharge_rate import calculate, RateInputs
from src.prescriptive import monte_carlo
from src.avoidance import make_params


def test_ullage_constraints():
    case = demo_case()
    o = optimise(case)
    al, inv = o["alloc"], o["inventory"]
    tk = {t.id: t for t in case.tanks}
    # every parcel fully received, in compatible tanks, never in a tank under maintenance
    for p in case.parcels:
        rows = al[al.parcel == p.id]
        assert abs(rows.tonnes.sum() - p.qty_t) <= 200 * len(rows)
        for r in rows.itertuples():
            assert o["designation"][r.tank] in COMPAT_DEFAULT[p.grade]
            assert r.receive_day not in tk[r.tank].maint_days
    # capacity and heel respected every day
    for t in case.tanks:
        assert inv[t.id].max() <= t.cap_t + 1
        if t.inv0_t >= t.heel_t:
            assert inv[t.id].min() >= t.heel_t - 1
    assert o["summary"]["total_delay_days"] == 0


def test_rate_formula():
    ri = RateInputs(cargo_t=96_000, laytime_allowed_h=40, expected_countable_wait_h=4, prep_h=3, post_h=2,
                    receiving_tanks=2, changeover_h=1.0, other_stoppage_h=0.0, slow_fill_h_per_tank=0.0)
    out = calculate(ri)
    # available = 40 - 4 - 3 - 2 - 1 changeover = 30 h  ->  required = 3,200 t/h
    assert abs(out["available_pumping_h"] - 30.0) < 1e-9
    assert abs(out["required_tph"] - 3_200.0) < 1e-6


def test_neutral_levers_change_nothing():
    a = monte_carlo(A.BASELINE, 300, 3).dem_usd.mean()
    b = monte_carlo(make_params(), 300, 3).dem_usd.mean()
    assert a == b


if __name__ == "__main__":
    test_ullage_constraints(); test_rate_formula(); test_neutral_levers_change_nothing()
    print("All enhancement tests passed")
