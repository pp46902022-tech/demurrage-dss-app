"""Runs every screen of the app headlessly, in every delay mode and tank-readiness mode, plus
invalid inputs and cross-screen consistency. Slow (a few minutes)."""
import os
import sys
import time

from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app", "streamlit_app.py")
SECTIONS = None


def _app():
    at = AppTest.from_file(APP, default_timeout=900)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _go(at, label_part):
    nav = [r for r in at.radio if r.key == "nav"][0]
    nav.set_value([o for o in nav.options if label_part in o][0])
    t = time.time(); at.run(); dt = time.time() - t
    assert not at.exception, (label_part, [e.value for e in at.exception])
    return dt


def _radio(at, label):
    return [r for r in at.sidebar.radio if r.label == label][0]


def test_every_screen_every_mode():
    times = {}
    for delay in ["Fixed assumptions", "Historical resampling, ML-matched", "ML-predicted odds"]:
        for ready in ["Auto: optimiser's tank plan (recommended)", "Manual"]:
            at = _app()
            _radio(at, "Where the delays in each replay come from").set_value(delay)
            _radio(at, "Tank readiness").set_value(ready)
            at.run()
            for sec in ["Overview", "Next-ship risk", "What-if", "Fix values", "Recommendation", "Tank plan",
                        "Discharge rate", "Laytime", "History", "Forecast log", "Voyage readiness", "Alerts",
                        "Demurrage clock", "Contract intelligence", "Calibration"]:
                times[(delay[:8], ready[:10], sec)] = _go(at, sec)
    worst = max(times.values())
    print(f"screens run: {len(times)}, slowest {worst:.1f}s")
    assert worst < 10.0


def test_risk_and_overview_agree():
    import re
    pat = re.compile(r'Expected penalty</div><div class="v">(₹[\d,.]+ lakh)')

    def penalty(at):
        for m in at.markdown:
            g = pat.search(m.value)
            if g:
                return g.group(1)
        raise AssertionError("expected-penalty card not found")
    at = _app()
    _go(at, "Overview")
    a = penalty(at)
    _go(at, "Next-ship risk")
    assert a == penalty(at), "Overview and Risk screens disagree"


def test_invalid_inputs_are_reported_not_crashing():
    sys.path.insert(0, os.path.dirname(APP))
    from app_core import validate_sof
    import pandas as pd
    ok = {"Arrived at anchorage": "2025-07-14 19:00", "Ready notice (NOR) tendered": "2025-07-14 20:00",
          "All fast (tied up)": "2025-07-16 00:30", "Discharge commenced": "2025-07-16 03:30",
          "Discharge completed": "2025-07-17 17:30", "Hoses disconnected": "2025-07-17 19:30"}
    assert validate_sof(ok) == []
    bad = dict(ok, **{"Discharge commenced": "2025-07-15 03:30"})
    assert any("before" in e for e in validate_sof(bad))
    assert validate_sof(dict(ok, **{"All fast (tied up)": None}))[0].startswith("Missing")
    at = _app()
    _go(at, "Laytime")
    [n for n in at.number_input if n.label.startswith("Owner's bill")][0].set_value(0.0)
    [n for n in at.number_input if n.label.startswith("Laytime allowed")][0].set_value(0.0)
    at.run()
    assert not at.exception
    sl = [s_ for s_ in at.sidebar.number_input if s_.label.startswith("Cargo quantity")][0]
    sl.set_value(160_000); at.run()                     # large cargo for an Aframax -> warning, not crash
    assert not at.exception and any("Aframax" in w.value for w in at.sidebar.warning)


def test_missing_optional_precomputed_files():
    import json, shutil
    root = os.path.dirname(os.path.dirname(APP))
    src = os.path.join(root, "outputs", "results.json")
    bak = src + ".bak"
    shutil.move(src, bak)
    try:
        at = _app()
        _go(at, "Overview")
        _go(at, "History")
    finally:
        shutil.move(bak, src)


if __name__ == "__main__":
    test_risk_and_overview_agree(); test_every_screen_every_mode(); test_invalid_inputs_are_reported_not_crashing()
    test_missing_optional_precomputed_files()
    print("App screen tests passed")
