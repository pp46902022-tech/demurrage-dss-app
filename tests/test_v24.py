"""v2.4.0: readiness optimiser, alerts, demurrage clock, contract intelligence, calibration, SAP export."""
import os
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "app")]
from src import alerts as AL                 # noqa: E402
from src import calibration as CAL           # noqa: E402
from src import contract_store as CS         # noqa: E402
from src import cp_extract as CX             # noqa: E402
from src import demurrage_clock as DC        # noqa: E402
from src import readiness as RD              # noqa: E402
from src import sap_export as SAP            # noqa: E402
from src.laytime_engine import ContractTerms, Interval, VoyageSOF, calculate  # noqa: E402
from src.ullage_optimizer import demo_case    # noqa: E402

T0 = datetime(2026, 12, 14, 0)          # Monday


def _sof(**kw):
    base = dict(voyage_id="T", cargo_t=95_000, arrival_anchorage=T0, nor_tendered=T0 + timedelta(hours=7),
                free_pratique=None, all_fast=T0 + timedelta(hours=20), discharge_commenced=T0 + timedelta(hours=23),
                discharge_completed=T0 + timedelta(hours=60), hoses_disconnected=T0 + timedelta(hours=62))
    base.update(kw)
    return VoyageSOF(**base)


def test_shex_excludes_whole_days_before_demurrage_only():
    sat = datetime(2026, 12, 19, 0)       # Saturday: the Sunday falls inside laytime
    sof = _sof(arrival_anchorage=sat, nor_tendered=sat + timedelta(hours=7), all_fast=sat + timedelta(hours=20),
               discharge_commenced=sat + timedelta(hours=23), discharge_completed=sat + timedelta(hours=60),
               hoses_disconnected=sat + timedelta(hours=62), shore_pressure_restricted=True)
    shinc = calculate(sof, ContractTerms(laytime_allowed_h=36, nor_tender_window=None))
    shex = calculate(sof, ContractTerms(laytime_allowed_h=36, nor_tender_window=None, excepted_weekdays=(6,)))
    assert shex.demurrage_h < shinc.demurrage_h
    assert shex.segments.treatment.str.contains("excepted").any()
    # a Sunday that falls after laytime has run out still counts (once on demurrage, always on demurrage)
    late = _sof(all_fast=T0 + timedelta(days=5, hours=20), discharge_commenced=T0 + timedelta(days=5, hours=23),
                discharge_completed=T0 + timedelta(days=7, hours=12), hoses_disconnected=T0 + timedelta(days=7, hours=14))
    a = calculate(late, ContractTerms(laytime_allowed_h=72, nor_tender_window=None))
    b = calculate(late, ContractTerms(laytime_allowed_h=72, nor_tender_window=None, excepted_weekdays=(6,)))
    assert a.demurrage_h == b.demurrage_h


def test_excluded_cause_counts_zero_in_laytime():
    iv = [Interval("WEATHER_STORM", T0 + timedelta(hours=30), T0 + timedelta(hours=36))]
    half = calculate(_sof(intervals=iv), ContractTerms(laytime_allowed_h=36))
    wwd = calculate(_sof(intervals=iv), ContractTerms(laytime_allowed_h=36, excluded_causes=("WEATHER_STORM",)))
    assert wwd.demurrage_h == pytest.approx(half.demurrage_h - 3.0, abs=0.01)


def test_defaults_unchanged():
    a = calculate(_sof(), ContractTerms())
    b = calculate(_sof(), ContractTerms(excepted_weekdays=(), excluded_causes=()))
    assert a.demurrage_usd == b.demurrage_usd


def test_extraction_from_sample_and_terms():
    ex = {e.key: e for e in CX.extract_rules(CX.read_text(CX.SAMPLE_RECAP))}
    assert ex["laytime_allowed_h"].value == 72 and ex["demurrage_rate_usd_day"].value == 48_500
    assert ex["nor_tender_window"].value == (6, 18) and ex["notice_period_h"].value == 6
    assert ex["time_bar_days"].value == 90 and set(ex["half_rate_causes"].value) >= {"STRIKE", "WEATHER_STORM"}
    assert all(e.clause_text and e.page for e in ex.values())
    t = CX.to_terms({k: e.value for k, e in ex.items()})
    ct = ContractTerms(**t)
    assert ct.despatch_rate_usd_day == 24_250 and ct.excepted_weekdays == ()


def test_contract_store_review_and_audit(tmp_path):
    p = str(tmp_path / "c.sqlite")
    ex = CX.extract_rules(CX.read_text(CX.SAMPLE_RECAP))
    d = CS.add_document(p, str(tmp_path), "CP-1", "Fixture recap", "x.txt", None, 1, "tester", "Demo", "Local rules", ex)
    cl = CS.clauses(p, d)
    assert (cl.status == "PENDING").all()
    ed = cl[["key", "value", "status", "comment"]].copy()
    ed["status"] = "APPROVED"
    ed.loc[ed.key == "laytime_allowed_h", "value"] = "60.0"
    CS.review(p, d, ed, "tester", "Demo")
    cl = CS.clauses(p, d)
    assert cl.set_index("key").loc["laytime_allowed_h", "status"] == "MODIFIED"
    CS.approve_contract(p, d, {"laytime_allowed_h": 60.0}, "tester", "Demo")
    assert len(CS.active_contracts(p)) == 1
    acts = set(CS.audit_log(p).action)
    assert {"UPLOAD", "CLAUSE MODIFIED", "CONTRACT ACTIVATED"} <= acts
    d2 = CS.add_document(p, str(tmp_path), "CP-1", "Amendment", "y.txt", None, 1, "tester", "Demo", "Local rules", ex)
    assert "-v2-" in d2


def test_readiness_assessment_and_actions():
    c = demo_case()
    a = RD.assess(c.tanks, c.parcels, c.plan, 21, dict(grade="HS", qty_t=95_000, arrival_day=11, dem_rate_usd_day=45_000),
                  "P3", datetime(2026, 12, 4), datetime(2026, 12, 15, 8), 4000)
    assert a.ok and a.feasible and a.received_t == pytest.approx(95_000, abs=1000)
    assert {l.tank for l in a.lines} and all(l.tonnes > 0 for l in a.lines)
    assert all(RD._compatible(t, "HS") for t in a.alternatives.designated.replace("free", None))
    sc = RD.readiness_score(a, 0, 0.0, 10, 1.1, 0.3, 0.5)
    assert 0 <= sc.score.sum() <= 100 and set(sc.factor) == set(RD.WEIGHTS)
    rec = RD.recommend(a, datetime(2026, 12, 15, 8), 45_000, 85, 0, 48, 3, "Add capacity", 20, 0.4)
    assert {"priority", "action", "reason", "deadline", "waiting_avoided_h", "demurrage_avoided_inr"} <= set(rec.columns)
    b = RD.assess(c.tanks, c.parcels, c.plan, 21, dict(grade="HS", qty_t=95_000, arrival_day=11, dem_rate_usd_day=45_000),
                  "P3", datetime(2026, 12, 4), datetime(2026, 12, 15, 8), 4000, unavailable=tuple(l.tank for l in a.lines))
    assert not ({l.tank for l in b.lines} & {l.tank for l in a.lines})


def _snap(**kw):
    s = dict(vessel="TEST", imo="1", eta=(datetime.now() + timedelta(hours=40)).isoformat(timespec="minutes"), p_dem=0.3,
             e_dem_lakh=4.0, p90_dem_lakh=12.0, readiness=75, congestion_index=1.0, tank_wait_h=0, rate_tph=4000,
             nor_risk=False, berth_wait_h=10, berth_wait_p90_h=30, actions=[])
    s.update(kw)
    return s


def test_alert_stages_triggers_ack_and_escalation(tmp_path, monkeypatch):
    monkeypatch.setenv("ALERT_OUTBOX_DIR", str(tmp_path / "out"))
    monkeypatch.delenv("SMTP_HOST", raising=False)
    p = str(tmp_path / "a.sqlite")
    AL.save_recipients(p, pd.DataFrame([dict(email=f"{r[:4].lower()}@example.com", name=r, role=r, active=True) for r in AL.ROLES]))
    now = datetime.now()
    sent = AL.run_checks(p, str(tmp_path), "V1", _snap(), now)
    assert [s["kind"] for s in sent] == ["48 h"] and sent[0]["delivery"] == "outbox"
    assert AL.run_checks(p, str(tmp_path), "V1", _snap(), now) == []                       # stage sent once
    worse = _snap(p_dem=0.8, e_dem_lakh=25.0, congestion_index=1.6)
    sent = AL.run_checks(p, str(tmp_path), "V1", worse, now)
    assert sent and sent[0]["kind"] == "Risk change" and sent[0]["severity"] == "CRITICAL"
    assert any("congestion" in t.lower() for t in AL.triggers(worse, _snap(), AL.DEFAULT_RULES))
    assert len(os.listdir(tmp_path / "out")) >= 2
    esc = AL.escalate_due(p, str(tmp_path), AL.load_rules(p), now + timedelta(hours=2))
    assert esc and esc[0]["kind"] == "Escalation" and "mana@" in esc[0]["recipients"]
    lg = AL.log(p)
    code = lg[lg.kind == "48 h"].ack_code.iloc[0]
    assert AL.acknowledge(p, code, "officer")
    assert not AL.acknowledge(p, code, "officer")


def test_clock_position_projection_and_scenarios():
    now = T0 + timedelta(hours=40)
    rd = pd.DataFrame({"ts": pd.to_datetime([T0 + timedelta(hours=h) for h in (23, 30, 37, 40)]),
                       "cumulative_t": [0, 26_000, 52_000, 63_000]})
    ci = DC.ClockInputs(95_000, T0, T0 + timedelta(hours=7), None, T0 + timedelta(hours=20), T0 + timedelta(hours=23), rd,
                        [Interval("SHORE_BREAKDOWN", T0 + timedelta(hours=38), None)], remaining_switches=1,
                        shore_pressure_restricted=True)
    pos = DC.position_now(ci, ContractTerms(laytime_allowed_h=36, nor_tender_window=None), now)
    assert pos.laytime_used_h > 0
    rate = DC.measured_rate(rd, now, 3)
    assert 3000 < rate < 4500
    res, comp, hoses, rem = DC.project(ci, ContractTerms(laytime_allowed_h=36, nor_tender_window=None), now, rate)
    assert rem == 32_000 and comp > now and hoses > comp
    sc = DC.scenarios(ci, ContractTerms(laytime_allowed_h=36, nor_tender_window=None), now, rate, 2, 4, 1, 2500, 85)
    s = sc.set_index("scenario")
    assert s.loc["Improved rate (+20%)", "demurrage_inr"] <= s.loc["Current rate", "demurrage_inr"]
    assert s.loc["Reduced rate (−20%)", "demurrage_inr"] >= s.loc["Current rate", "demurrage_inr"]


def test_calibration_improves_miscalibrated_probabilities():
    rng = np.random.default_rng(0)
    true = rng.uniform(0.05, 0.6, 400)
    y = (rng.uniform(size=400) < true).astype(int)
    p_model = np.clip(true * 1.6, 0, 0.99)                     # over-confident model
    cal = CAL.fit_probability(p_model, y)
    assert cal.ok and cal.brier_cal < cal.brier_raw
    assert CAL.ece(cal.model.predict(p_model), y) < CAL.ece(p_model, y)
    assert not CAL.fit_probability(p_model[:10], y[:10]).ok


def test_conformal_widens_too_narrow_bands():
    rng = np.random.default_rng(1)
    y = rng.gamma(2, 5, 200)
    d = pd.DataFrame({"actual_inr_lakh": y, "p10_inr_lakh": 8.0, "p90_inr_lakh": 12.0})
    cf = CAL.fit_conformal(d)["demurrage"]
    assert cf.ok and cf.adjust > 0 and cf.coverage_cal >= 0.78 > cf.coverage_raw


def test_quantile_regression_cross_check():
    v = pd.read_csv(os.path.join(ROOT, "data", "synthetic_voyages.csv"))
    qm = CAL.fit_quantile(v)
    assert set(qm.models) == set(CAL.QR_TARGETS)
    assert all(0.4 < c <= 1.0 for c in qm.coverage.values())


def test_sap_export_layout():
    rows = SAP.liability("V", "VOY1", "CP-1", 20_000, 26_000, 85, 36, 36, 10.7, 45_000)
    assert [r["record_type"] for r in rows] == ["DEMURRAGE_LIABILITY", "CLAIM_VARIANCE"]
    assert rows[1]["amount_doc_ccy"] == 6_000
    csv = SAP.to_csv(rows + [SAP.provision("V", "", "VOY1", "CP-1", datetime(2026, 12, 15), 10_000, 30_000, 0.4, 85, 95_000, 36, 45_000)])
    assert csv.splitlines()[0].split(",") == SAP.FIELDS


def test_monte_carlo_ranges():
    from app_core import make_plan
    from src.prescriptive import mc_risk
    r = mc_risk(make_plan(), n=200)
    rg = r["ranges"].set_index("key")
    assert {"dem_usd", "wait_h", "berth_delay_h", "discharge_h", "delay_h"} <= set(rg.index)
    assert (rg.p10 <= rg.p50).all() and (rg.p50 <= rg.p90).all()
