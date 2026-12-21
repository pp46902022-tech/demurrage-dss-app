"""Jawahar Dweep module: acceptance cases (master prompt section 17) and engine checks."""
import os
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.laytime_engine import ContractTerms                                         # noqa: E402
from src.marine import (ais, compat, config, db, demurrage, engine, geo, ingest, jci, models,  # noqa: E402
                        queue_sim as Q, synthetic, tracking)

N = 50
T0 = datetime(2026, 12, 13, 8)


def V(vid, elig, arr, service=20.0, docs=1.0, prio=2, pilot=0.0, cat="POL_PRODUCT"):
    f = lambda x: np.full(N, float(x))                                                   # noqa: E731
    return Q.SimVessel(vid, vid, cat, prio, elig, f(arr), f(docs), f(service), f(pilot))


def B(bid, free=0.0, maint=(), rank=0.0):
    return Q.SimBerth(bid, np.full(N, float(free)), "occ" if free > 0 else None, list(maint), rank)


def ok(H=400):
    return np.ones((N, H), bool)


def run(vs, bs, allowed=None, prio=True):
    return Q.simulate(vs, bs, ok() if allowed is None else allowed, shift_h=2.0, unberth_h=1.0, use_priority=prio)


def no_overlap(res):
    A = res.arrays
    for r in range(res.n):
        for j in range(len(res.berths)):
            m = np.where(A["berth"][r] == j)[0]
            iv = sorted(zip(A["start"][r, m], A["release"][r, m]))
            for (s1, e1), (s2, e2) in zip(iv, iv[1:]):
                assert s2 >= e1 - 1e-9
            if len(iv):
                assert iv[0][0] >= res.berths[j].free_at[r] - 1e-9


def components_add_up(res):
    A = res.arrays
    tot = sum(A[c] for c in Q.COMPONENTS)
    w = A["start"] - A["arrival"]
    m = np.isfinite(w)
    assert np.allclose(tot[m], w[m], atol=1e-6)


# ------------------------------------------------------------------ 17.1 - 17.15
def test_01_simultaneous_arrivals_queue_and_never_share_a_berth():
    res = run([V(f"v{i}", ["JD1"], 0) for i in range(4)], [B("JD1")])
    no_overlap(res); components_add_up(res)
    waits = sorted(np.median(res.wait(f"v{i}")) for i in range(4))
    assert waits[0] < 3 and waits[-1] > 60


def test_02_extended_discharge_delays_next_vessel():
    res = run([V("a", ["JD4"], 0)], [B("JD4", free=50)])
    assert np.all(res.wait("a") >= 49)
    assert np.allclose(res.arrays["congestion_h"][:, 0], 49)


def test_03_same_berth_queue_respects_priority_then_ready_time():
    vs = [V("prod", ["JD4"], 0, prio=2), V("crude", ["JD4"], 1, prio=1, cat="CRUDE"), V("prod2", ["JD4"], 2, prio=2)]
    res = run(vs, [B("JD4", free=10)])
    st = {v.vid: res.arrays["start"][0, i] for i, v in enumerate(vs)}
    assert st["crude"] < st["prod"] < st["prod2"]
    res2 = run(vs, [B("JD4", free=10)], prio=False)
    st2 = {v.vid: res2.arrays["start"][0, i] for i, v in enumerate(vs)}
    assert st2["prod"] < st2["crude"]


def test_04_incompatible_vessel_never_uses_that_berth_and_waits_as_incompatibility():
    res = run([V("x", ["JD5"], 0)], [B("JD4"), B("JD5", free=30)])
    assert set(np.unique(res.arrays["berth"][:, 0])) == {1}
    assert np.median(res.arrays["incompatibility_h"][:, 0]) > 25
    t = config.load_terminal()
    aframax = dict(cargo_category="CRUDE", loa_m=245, beam_m=42.0, draft_m=11.0, dwt_t=110_000, cargo_t=90_000)
    st, why = compat.check(aframax, t.berths.set_index("berth_id").loc["JD4"].rename("JD4"))
    assert st == compat.INELIGIBLE and "beam" in why[0]


def test_05_unexpected_berth_outage():
    res = run([V("a", ["JD1"], 5)], [B("JD1", maint=[(0, 40)])])
    assert np.all(res.arrays["start"][:, 0] >= 40)
    assert np.allclose(res.arrays["outage_h"][:, 0], 40 - 6)
    components_add_up(res)


def test_06_adverse_weather_blocks_berthing():
    al = ok(); al[:, 0:30] = False
    res = run([V("a", ["JD1"], 0)], [B("JD1")], allowed=al)
    assert np.all(res.arrays["start"][:, 0] >= 30)
    assert np.allclose(res.arrays["weather_h"][:, 0], 29)


def test_07_eta_change_moves_arrival():
    t = config.load_terminal()
    w = synthetic.generate(t, T0, seed=27)
    m = engine.fit_models(w.history)
    snap = engine.snapshot_from_world(w)
    f = engine.focus_vessel("Aframax", 95_000, T0 + timedelta(hours=48))
    a = engine.build_and_run(snap, t, m, w.weather, f, n=100, seed=3)
    b = engine.build_and_run(snap, t, m, w.weather, f, n=100, seed=3, sc=engine.Scenario(eta_shift_h={"YOUR-VESSEL": 24}))
    ia, ib = a.res.vessel_index("YOUR-VESSEL"), b.res.vessel_index("YOUR-VESSEL")
    assert np.allclose(b.res.arrays["arrival"][:, ib] - a.res.arrays["arrival"][:, ia], 24)


def _track(xs, ys, sog, dest, t_end=T0, mmsi=1, step=10):
    n = len(xs)
    ts = [t_end - timedelta(minutes=step * (n - 1 - k)) for k in range(n)]
    return pd.DataFrame(dict(mmsi=mmsi, name=f"T{mmsi}", x_km=xs, y_km=ys, sog_kn=sog, destination=dest, ts=ts,
                             lat=np.nan, lon=np.nan))


GS = geo.schematic_demo()


def test_08_ais_gap_single_jump_ignored_and_stale_flagged():
    xs = [-8.0] * 10 + [0.0] + [-8.0] * 10                           # one GPS jump into the channel
    tr = _track(xs, [-2.0] * 21, [0.1] * 21, "MUMBAI")
    st, ev = tracking.classify_tracks(tr, GS, now=T0)
    assert st.iloc[0]["status"] == "WAITING FOR BERTH" and len(ev) == 1
    st2, _ = tracking.classify_tracks(tr, GS, now=T0 + timedelta(hours=3))
    assert "STALE" in st2.iloc[0]["status"] and st2.iloc[0]["symbol"] == "uncertain"
    fr = ais.freshness(ais.normalise(tr, "t", "MANUAL"), T0 + timedelta(hours=3))
    assert (fr["freshness"] == "STALE").all()


def test_09_passing_through_anchorage_is_not_waiting():
    tr = _track(np.linspace(-11.5, -4.5, 20), [-2.0] * 20, [9.0] * 20, "KANDLA")
    st, _ = tracking.classify_tracks(tr, GS, now=T0)
    assert "WAITING" not in st.iloc[0]["status"]


def test_10_stationary_outside_anchorage():
    tr = _track([-2.0] * 20, [6.0] * 20, [0.1] * 20, "MUMBAI")
    st, _ = tracking.classify_tracks(tr, GS, now=T0)
    assert st.iloc[0]["status"] == "STATIONARY OUTSIDE ZONES"


def test_11_incorrect_destination_not_counted_as_demand():
    tr = _track([-8.0] * 20, [-2.0] * 20, [0.1] * 20, "SINGAPORE")
    st, _ = tracking.classify_tracks(tr, GS, now=T0)
    assert st.iloc[0]["status"] == "AT ANCHORAGE"                       # anchored, but no evidence of berth demand
    st2, _ = tracking.classify_tracks(tr, GS, now=T0, known_demand={1})  # port-call record confirms demand
    assert st2.iloc[0]["status"] == "WAITING FOR BERTH"


def test_12_vessels_for_different_berths_do_not_interfere():
    res = run([V("c", ["JD5"], 0, cat="CRUDE", prio=1), V("p", ["JD1"], 0)], [B("JD1"), B("JD5")])
    assert np.median(res.wait("c")) < 3 and np.median(res.wait("p")) < 3


def test_13_berth_release_later_than_history_still_positive():
    svc = models.ServiceModel.fit(synthetic.generate(config.load_terminal(), T0, seed=27).history)
    v = dict(cargo_category="POL_PRODUCT", cargo_t=36_000)
    rem = models.remaining_occupancy(svc, v, 500.0, 200, np.random.default_rng(0))
    assert np.all(rem["release"] > 0) and np.all(rem["release"] >= rem["hoses_off"]) and np.all(rem["hoses_off"] >= rem["cargo_end"])
    rem2 = models.remaining_occupancy(svc, dict(v), 10.0, 200, np.random.default_rng(0), progress=0.9, rate_tph=2_000)
    assert np.median(rem2["cargo_end"]) < 3


def test_14_earlier_arrival_berths_earlier_when_berth_free():
    a = run([V("a", ["JD1"], 20)], [B("JD1")])
    b = run([V("a", ["JD1"], 8)], [B("JD1")])
    assert np.median(b.arrays["start"]) < np.median(a.arrays["start"])


def test_15_congestion_spreads_to_other_compatible_berth():
    vs = [V("a", ["JD1", "JD3"], 0), V("b", ["JD1", "JD3"], 1), V("c", ["JD3"], 2)]
    res = run(vs, [B("JD1", free=40), B("JD3")])
    berth_b = res.arrays["berth"][0, 1]
    assert berth_b == 1 or berth_b == 0
    assert np.median(res.wait("c")) > 15                                  # JD3 absorbed the overflow from JD1


# ------------------------------------------------------------------ other engine checks
def test_compatibility_unknown_limits_are_uncertain_not_assumed():
    t = config.load_terminal()
    v = dict(cargo_category="CRUDE", loa_m=333, beam_m=60, draft_m=15.0, dwt_t=300_000, cargo_t=140_000)
    jd5 = t.berths.set_index("berth_id").loc["JD5"].rename("JD5")
    assert compat.check(v, jd5, "flag")[0] == compat.UNCERTAIN
    assert compat.check(v, jd5, "strict")[0] == compat.INELIGIBLE
    assert compat.check(dict(cargo_category=None), jd5)[0] == compat.UNCERTAIN


def test_demurrage_attribution_within_total_and_contract_based():
    t = config.load_terminal()
    w = synthetic.generate(t, T0, seed=27)
    r = engine.build_and_run(engine.snapshot_from_world(w), t, engine.fit_models(w.history), w.weather,
                             engine.focus_vessel("Aframax", 95_000, T0 + timedelta(hours=48)), n=150, seed=3)
    terms = ContractTerms(laytime_allowed_h=36, demurrage_rate_usd_day=45_000)
    ex = demurrage.exposure(r.res, "YOUR-VESSEL", T0, terms, 2.5, 88)
    runs = ex["runs"]
    assert (runs["cong_usd_low"] <= runs["cong_usd_high"] + 1e-6).all()
    assert (runs["cong_usd_high"] <= runs["demurrage_usd"] + 1e-6).all()
    assert (runs["chargeable_wait_h"] <= runs["wait_h"] + 1e-6).all()


def test_jci_weights_and_contributions():
    t = config.load_terminal()
    w = jci.default_weights(t.jci)
    assert abs(sum(w.values()) - 1) < 1e-9
    sc = {f: np.array([1.0]) for f in jci.FAMILIES}
    total, con = jci.jci_from_scores(sc, w)
    assert abs(total[0] - 100) < 1e-6 and abs(sum(c[0] for c in con.values()) - total[0]) < 1e-6
    assert jci.band(78, t.jci["bands"]) == "Very High"


def test_geofence_shapes_and_geojson_roundtrip():
    g = geo.schematic_demo()
    z = g.classify(np.array([-8.0, 4.0, 1.0, 30.0]), np.array([-2.0, 0.5, 0.2, 0.0]))
    assert list(z["zone_type"]) == ["ANCHORAGE", "BERTH", "CHANNEL", "OUTSIDE"]
    g2 = geo.from_geojson(g.to_geojson(), crs="local_km")
    assert len(g2.zones) == len(g.zones)
    with pytest.raises(ValueError):
        geo.from_geojson({"features": [{"geometry": {"type": "Point", "coordinates": [0, 0]}, "properties": {"zone_type": "SPM"}}]})


def test_ipa_report_parser():
    txt = "Indian Port Association - Daily Vessels Position\nAll Ports, ( As on 03 March 2026 at 1100 Hrs )\nMumbai 21 9\nJ.N.P.A 14 0"
    f = ingest.parse_ipa_mumbai(txt)
    assert f["at_berth"] == 21 and f["at_anchorage"] == 9
    assert "not reported" in ingest.parse_ipa_mumbai("Mumbai NFORMATION NOT RECEIVED DUE TO CLOSED HOLIDAY")["status"]


def test_database_is_append_only_log():
    con = db.connect(":memory:")
    df = pd.DataFrame([dict(made_at="t1", vessel_key="v", wait_p50=10.0)])
    db.log_frame(con, "waiting_time_predictions", df, "test")
    db.log_frame(con, "waiting_time_predictions", df.assign(made_at="t2", wait_p50=12.0), "test")
    assert len(db.read(con, "waiting_time_predictions")) == 2


def test_providers_unavailable_without_keys_and_never_fabricate():
    for name, cls in ais.PROVIDERS.items():
        os.environ.pop(cls.key_name, None)
        a = cls()
        ok, why = a.available()
        assert not ok
        r = a.fetch((0, 0, 1, 1), 1) if name.startswith("AISStream") else a.fetch()
        assert not r.ok and r.data.empty


def test_every_sub_screen_renders_under_10_seconds():
    import time
    from streamlit.testing.v1 import AppTest
    app = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app", "streamlit_app.py")
    at = AppTest.from_file(app, default_timeout=300)
    at.run()
    assert not at.exception
    for label in ["🛰️ Control tower", "📡 Vessel tracking", "⚓ Jetty-wise", "📈 Congestion forecast", "⏳ Waiting time",
                  "🔓 Berth release", "💵 Demurrage exposure", "✅ Avoidance actions", "🧪 What-if",
                  "🩺 Model & data quality", "⚙️ Data sources & setup", "🌊 Tide & draft"]:
        t = time.time()
        at.radio(key="jd_tab").set_value(label).run()
        assert not at.exception, (label, at.exception[0].value if at.exception else "")
        assert time.time() - t < 10, label


# ------------------------------------------------------------------ tide
def test_harmonic_fit_recovers_constituents():
    from src.marine import tide
    m0 = tide.synthetic_model(T0)
    times = pd.date_range(T0, periods=24 * 30, freq="h")
    m = tide.fit_harmonics(times, m0.predict(times))
    assert abs(m.amp["M2"] - 1.23) < 0.02 and abs(m.mean - 2.5) < 0.02
    fut = pd.date_range(T0 + timedelta(days=30), periods=48, freq="h")
    assert np.max(np.abs(m.predict(fut) - m0.predict(fut))) < 0.1


def test_tide_restriction_delays_berthing_and_adds_up():
    tide_m = np.tile(np.where((np.arange(400) % 12) < 4, 4.0, 1.0), (N, 1))   # high water 4 h in every 12
    v = V("deep", ["JD5"], 5)
    v.min_tide = {"JD5": 2.0}
    res = Q.simulate([v], [B("JD5")], ok(), shift_h=2.0, unberth_h=1.0, tide=tide_m)
    st = res.arrays["start"][:, 0]
    assert np.all((st.astype(int) % 12) < 4) and np.allclose(res.arrays["tide_h"][:, 0], 12 - 6)
    components_add_up(res)
    res0 = Q.simulate([v], [B("JD5")], ok(), shift_h=2.0, unberth_h=1.0, tide=None)
    assert np.allclose(res0.arrays["tide_h"][:, 0], 0)


def test_tide_table_hw_lw_interpolation_and_requirement():
    from src.marine import tide
    tbl = pd.DataFrame(dict(time=["2026-12-13 03:00", "2026-12-13 09:12", "2026-12-13 15:24"], height_m=[4.0, 1.0, 4.0]))
    h = tide.hourly_from_table(tbl)
    assert h.tide_cd_m.max() <= 4.0 + 1e-9 and h.tide_cd_m.min() >= 1.0 - 1e-9
    assert tide.required_tide(14.0, 14.5, 0.10, 1.0) == pytest.approx(0.9)
    assert tide.required_tide(11.0, 14.5, 0.10, 1.0) == -np.inf
