"""Benchmark: time for the app to respond to an input change on every screen.
Usage: python tools/benchmark.py [path/to/streamlit_app.py]
Method: Streamlit AppTest (same script execution as the server, without the browser). For each
screen: open it, then change the congestion index to a new value (cold cache) and time the rerun."""
import sys
import time

from streamlit.testing.v1 import AppTest

import os
APP = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app", "streamlit_app.py")


def run(depth_label):
    at = AppTest.from_file(APP, default_timeout=1800)
    t = time.time(); at.run(); first = time.time() - t
    if depth_label:
        [r for r in at.sidebar.radio if r.label == "Simulation depth"][0].set_value(depth_label); at.run()
    nav = [r for r in at.radio if r.key == "nav"][0]
    rows, q = [], 1.05
    for opt in nav.options:
        nav = [r for r in at.radio if r.key == "nav"][0]
        nav.set_value(opt); t = time.time(); at.run(); open_s = time.time() - t
        sl = [s for s in at.sidebar.slider if s.label.startswith("Congestion")][0]
        q = round(q + 0.05, 2)
        sl.set_value(q); t = time.time(); at.run(); change_s = time.time() - t
        rows.append((opt, open_s, change_s, len(at.exception)))
    return first, rows


for depth in ["Standard (600 replays)", "Detailed (2,000 replays, slower)"]:
    first, rows = run(depth)
    print(f"\n{depth}: first load {first:.1f} s")
    print(f"{'Screen':30s} {'open (s)':>9s} {'input change (s)':>17s}")
    for opt, o, c, e in rows:
        print(f"{opt:30s} {o:9.2f} {c:17.2f}" + ("  ERROR" if e else ""))
    print(f"slowest input change: {max(r[2] for r in rows):.2f} s")
