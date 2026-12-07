"""Hand-verified expectations for the worked examples. Run: python3 -m pytest -q  (or python3 tests/test_engine.py)"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataclasses import replace
from src.worked_examples import run_all, SOF_B, SC_B
from src.laytime_engine import calculate


def test_examples():
    r = run_all()
    # A: commence = min(NOR 06:00+6h=12:00, all fast 10:00) = 10:00 ; end 04-Nov 13:00 => 27 h < 40 h
    assert r["A"].laytime_used_h == 27.0 and r["A"].demurrage_usd == 0
    # B: commence 14:00 01-Jan; 36 h exhausted 02:00 03-Jan; demurrage 02:00 03-Jan -> 10:00 04-Jan = 32 h
    assert r["B"].demurrage_h == 32.0 and r["B"].demurrage_usd == 60_000
    # B alternative interpretation: shifting excluded even on demurrage -> 29 h
    alt = calculate(SOF_B, replace(SC_B, shifting_on_demurrage="EXCLUDE"))
    assert alt.demurrage_h == 29.0 and round(alt.demurrage_usd, 2) == 54_375.0
    # C: NOR 20:00 outside window -> 06:00 15-Jul; commence 12:00; counted laytime 36 h;
    #    demurrage = 2.5 full + 3.0 storm @ half (1.5) + 5.5 slow receipt + 2.0 post = 11.5 h
    assert r["C"].demurrage_h == 11.5 and r["C"].demurrage_usd == 23_000
    assert r["C"].time_excluded_h == 4.5          # shifting 2.5 + vessel pump 2.0
    assert r["C"].warranty_deduction_h == 0.0     # shore restriction recorded
    # owner-style claim counts shifting (2.5) and half-rate at full (+2.0 +1.5) -> 17.5 h = 35,000
    assert r["C"].claimed_usd == 35_000 and r["C"].claim_variance_usd == 12_000


def test_no_double_counting():
    # overlapping shore + vessel stoppage: elapsed time must equal sum of segment hours
    r = run_all()
    for v in r.values():
        assert abs(v.segments.hours.sum() - v.gross_elapsed_h) < 1e-6


if __name__ == "__main__":
    test_examples(); test_no_double_counting(); print("All engine tests passed")
