"""v2.3.0: live feeds for the voyage inputs and the forecast log."""
import os
import sys
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import assumptions as A          # noqa: E402
from src import forecast_log as FL        # noqa: E402
from src import live_feeds as LF          # noqa: E402
from src.marine import ais as AIS         # noqa: E402

NOW = datetime(2026, 12, 22, 10, 0)


def test_index_matches_next_ship_berth_wait():
    for w in (2.0, 9.9, 20.0, 40.0):
        q = LF.index_from_wait(w)
        # next-ship model: P(berth busy) x mean wait
        expected = min(0.95, A.BASELINE.p_berth_occupied * q) * A.BASELINE.mean_congestion_wait_h * q
        assert expected == pytest.approx(w, rel=0.02)
        assert LF.wait_from_index(q) == pytest.approx(w, rel=0.02)
    assert LF.index_from_wait(0) == LF.Q_MIN and LF.index_from_wait(500) == LF.Q_MAX


def _ais(ts, eta="2026-12-23 06:00", sog=12.0):
    raw = pd.DataFrame([dict(mmsi=419000123, name="TEST TANKER", lat=18.5, lon=71.0, sog=sog, ts=ts,
                             eta=eta, destination="INBOM")])
    return AIS.normalise(raw, "file", "MANUAL")


def test_fresh_position_uses_reported_eta_without_geofences():
    p = LF.incoming_ship(_ais("2026-12-22 09:45"), "419000123", NOW)
    assert p.found and p.freshness == "FRESH"
    assert p.eta == datetime(2026, 12, 23, 6, 0) and "reported" in p.eta_basis


def test_stale_position_is_never_live():
    p = LF.incoming_ship(_ais("2026-12-21 09:00"), "419000123", NOW)
    assert p.freshness == "STALE" and "STALE" in p.message


def test_unknown_ship_and_no_data():
    assert not LF.incoming_ship(None, "1", NOW).found
    assert not LF.incoming_ship(_ais("2026-12-22 09:45"), "999", NOW).found
    assert not LF.incoming_ship(_ais("2026-12-22 09:45"), "", NOW).found


def test_unverified_geofences_give_no_distance_eta():
    from src.marine import geo as GEO
    p = LF.incoming_ship(_ais("2026-12-22 09:45"), "419000123", NOW, GEO.schematic_demo())
    assert np.isnan(p.distance_km) and p.computed_eta is None


def test_plant_feeds_not_configured(monkeypatch):
    for k in ("PLANT_GAUGING_SOURCE", "PIMS_PLAN_SOURCE"):
        monkeypatch.delenv(k, raising=False)
    g = LF.gauging(NOW)
    assert not g.configured and not g.ok


def test_plant_feeds_from_files(tmp_path, monkeypatch):
    gf, pf = tmp_path / "g.csv", tmp_path / "p.json"
    gf.write_text("ID,Inv0_t,ts\nT1,50000,2026-12-22T09:00:00Z\nT2,1000,2026-12-22T09:00:00Z\n")
    pf.write_text('[{"date": "2026-12-05", "LS_tpd": 5000, "MS_tpd": 8000, "HS_tpd": 4000}]')
    monkeypatch.setenv("PLANT_GAUGING_SOURCE", str(gf))
    monkeypatch.setenv("PIMS_PLAN_SOURCE", str(pf))
    g = LF.gauging(NOW)
    assert g.ok and g.freshness == "FRESH" and len(g.data) == 2
    assert LF.gauging(NOW + timedelta(days=2)).freshness == "STALE"
    p = LF.crude_plan(date(2026, 12, 4))
    assert p.ok and int(p.data.day.iloc[0]) == 1


def test_forecast_log_round_trip_and_monthly_has_no_look_ahead(tmp_path):
    path = str(tmp_path / "log.sqlite")
    assert FL.load(path).empty
    for i, (m, p, act) in enumerate([("2026-01", 0.8, 10.0), ("2026-01", 0.2, 0.0), ("2026-02", 0.7, 5.0),
                                       ("2026-02", 0.6, 0.0)]):
        FL.append(path, dict(vessel_id=f"V{i}", eta=f"{m}-15 08:00", p_demurrage=p, expected_inr_lakh=p * 10,
                             p90_inr_lakh=20.0, actual_inr_lakh=act, stage="48 h before arrival", synthetic=0))
    FL.append(path, dict(vessel_id="OPEN", eta="2026-03-01 08:00", p_demurrage=0.5, expected_inr_lakh=3.0))
    df = FL.load(path)
    assert len(df) == 5
    d = FL.closed(df)
    assert len(d) == 4                      # the open forecast is not scored
    m = FL.monthly(d)
    assert m.loc[0, "Brier (naive)"] == pytest.approx(0.25)          # first month: 50%
    assert m.loc[1, "Brier (naive)"] == pytest.approx(0.25)          # Jan paid share 0.5 only
    assert m.loc[0, "Brier (app)"] == pytest.approx((0.2 ** 2 + 0.2 ** 2) / 2)
    assert m["Within bad case (P90)"].eq(1.0).all()
    df.loc[df.vessel_id == "OPEN", "actual_inr_lakh"] = 2.0
    FL.save_all(path, df)
    assert len(FL.closed(FL.load(path))) == 5
