"""Operational screens added in v2.4.0: Voyage readiness, Alerts, Demurrage clock, Contract intelligence and
Calibration. Each page receives a context dict `c` built by streamlit_app.py (sidebar inputs, risk engine,
tank data, helpers); calculations live in src/."""
from __future__ import annotations

import copy
import io
import json
import os
from dataclasses import replace
from datetime import datetime, timedelta

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import ui
from src import alerts as AL
from src import calibration as CAL
from src import contract_store as CS
from src import cp_extract as CX
from src import demurrage_clock as DC
from src import forecast_log as FL
from src import live_feeds as LF
from src import readiness as RD
from src import sap_export as SAP
from src import tank_readiness as TR
from src.discharge_rate import RateInputs, calculate as rate_calc
from src.laytime_engine import CAUSES, ContractTerms, Interval, calculate as lt_calc

APP_VERSION = "2.5.0"
ss = st.session_state
NOW = datetime.now


# ============================================================================ shared calculations
@st.cache_data(show_spinner="Optimising tank allocation for this ship...")
def _assess(tdf_json, pdf_json, plan_json, horizon, grade, qty, arrival_day, rate, vessel, replace_id, day0_iso,
            eta_iso, discharge_tph, unavailable=()):
    tdf, pdf = pd.read_json(io.StringIO(tdf_json)), pd.read_json(io.StringIO(pdf_json))
    return RD.assess(TR.tanks_from_df(tdf), TR.parcels_from_df(pdf), json.loads(plan_json), int(horizon),
                     dict(grade=grade, qty_t=qty, arrival_day=arrival_day, dem_rate_usd_day=rate, vessel=vessel),
                     replace_id or None, datetime.fromisoformat(day0_iso), datetime.fromisoformat(eta_iso),
                     discharge_tph, unavailable=tuple(unavailable))


@st.cache_data(show_spinner="Re-running the tank planner for the scenario...")
def _project(tdf_json, pdf_json, plan_json, horizon, grade, qty, arrival_day, arrival_hour, rate, vessel, replace_id,
             unavailable=()):
    tdf, pdf = pd.read_json(io.StringIO(tdf_json)), pd.read_json(io.StringIO(pdf_json))
    tanks = TR.tanks_from_df(tdf)
    for t in tanks:
        if t.id in unavailable:
            t.maint_days = set(range(int(horizon)))
    return TR.project(tanks, TR.parcels_from_df(pdf), json.loads(plan_json), int(horizon),
                      dict(grade=grade, qty_t=qty, arrival_day=arrival_day, dem_rate_usd_day=rate, vessel=vessel),
                      replace_id or None, arrival_hour)


def rate_check(c, cargo=None, wait_h=None, factor=1.0):
    return rate_calc(RateInputs(cargo_t=cargo or c["cargo"], laytime_allowed_h=c["laytime"],
                                expected_countable_wait_h=wait_h if wait_h is not None else 8.0,
                                receiving_tanks=3 if (cargo or c["cargo"]) > 90_000 else 2,
                                vessel_pump_tph=c["vpump"] * factor, demurrage_rate_usd_day=c["rate"],
                                shore_receiving_tph=c["shore"] * factor))


def berth_wait(c, r=None):
    cg = c.get("cong")
    if cg is not None and cg.ok:
        return float(cg.berth_wait_h), float(cg.wait_p90), "Jawahar Dweep forecast" + (" (SYNTHETIC terminal)" if cg.source.startswith("Synthetic") else "")
    w = LF.wait_from_index(c["queue"])
    return w, float(r["ranges"].set_index("key").loc["wait_h", "p90"]) if r is not None else w * 2, "congestion index (manual)"


def bundle(c):
    """Readiness assessment, score and recommendations for the sidebar ship (cached pieces)."""
    r = c["risk"](c["base_p"])
    out = rate_check(c, wait_h=round(r["e_prewait_countable_h"] * 2) / 2)
    disch = min(out["achievable_tph"], c["vpump"])
    a = None
    if 0 <= c["arrival_day"] < c["horizon"]:
        a = _assess(c["TDF_JSON"], c["PDF_JSON"], c["PLAN_JSON"], c["horizon"], c["crude"], float(c["cargo"]),
                    c["arrival_day"], float(c["rate"]), f"{c['vclass']} (incoming ship)", c["replace_id"],
                    datetime.combine(c["day0"], datetime.min.time()).isoformat(), c["eta_dt"].isoformat(), float(disch))
    proj = c["proj"]
    if proj is not None:
        tw, pw, tw_rule = proj.expected_wait(), proj.chance_of_wait(), proj.expected_wait("rule")
    else:
        pw = 1 - c["ullage_ready"]
        tw, tw_rule = pw * 18, pw * 18
    bw, bw90, bbasis = berth_wait(c, r)
    mi = RD.missing_inputs(c["mi_ctx"])
    comp = float((mi.status == "Provided").mean())
    ratio = out["achievable_tph"] / out["required_tph"] if out["required_tph"] not in (0, np.inf) else 0.0
    sc = RD.readiness_score(a or RD.Assessment(False, ""), tw, pw, bw, ratio, r["p_demurrage"], comp)
    score = float(sc.score.sum())
    lever = (f"Add about {out['extra_capacity_needed_tph']:,.0f} t/h at the bottleneck ({out['bottleneck'].lower()}): "
             "line up an extra receiving tank or a booster")
    recs = (RD.recommend(a, c["eta_dt"], c["rate"], c["FX"], tw, tw_rule, out["expected_overrun_h"], lever, bw,
                         r["p_demurrage"]) if a is not None else
            pd.DataFrame([dict(priority="HIGH", action="Move the ETA inside the tank planning horizon (Tank plan screen)",
                               reason="The tank plan does not cover the arrival day", deadline="now",
                               waiting_avoided_h=0.0, demurrage_avoided_inr=0.0)]))
    return dict(r=r, rate=out, a=a, tank_wait=tw, p_tank=pw, berth_wait=bw, berth_p90=bw90, berth_basis=bbasis,
                missing=mi, completeness=comp, factors=sc, score=score, recs=recs)


def calibrator(c, include_synthetic: bool = False):
    try:
        df = FL.load(c["LOG_PATH"])
        d = FL.closed(df if include_synthetic else df[df["synthetic"].eq(0)], "latest")
        return CAL.fit_from_log(d), CAL.fit_conformal(d), d
    except Exception as e:
        return CAL.Calibrator(False, f"Forecast log unavailable ({e})"), {}, pd.DataFrame()


def snapshot(c, B) -> dict:
    r = B["r"]
    rg = r["ranges"].set_index("key")
    cal, _, _ = calibrator(c)
    pc = cal.apply(r["p_demurrage"], c["vclass"])
    eta = c["eta_dt"]
    proj = c["proj"]
    tank_status = (f"expected wait {B['tank_wait']:.0f} h ({B['p_tank']:.0%} chance)" if proj is not None
                   else f"manual estimate, {1 - B['p_tank']:.0%} ready")
    if B["a"] is not None and B["a"].ok:
        tank_status += f"; planned tanks {', '.join(l.tank for l in B['a'].lines)}"
    win = c["plan"].contract.nor_tender_window
    nor_risk = bool(win) and not (win[0] <= eta.hour < win[1])
    return dict(vessel=c["vessel_name"], imo=c["imo"], eta=eta.isoformat(timespec="minutes"), eta_basis=c["eta_basis"],
                berth_wait_h=round(B["berth_wait"], 1), berth_wait_p90_h=round(B["berth_p90"], 1),
                berthing_p50=(eta + timedelta(hours=float(rg.loc["wait_h", "p50"]))).strftime("%d %b %H:%M"),
                completion_p50=(eta + timedelta(hours=float(rg.loc["turnaround_h", "p50"]))).strftime("%d %b %H:%M"),
                e_dem_lakh=round(r["e_dem_usd"] * c["FX"] / 1e5, 2), p90_dem_lakh=round(r["p90_dem_usd"] * c["FX"] / 1e5, 2),
                p_dem=round(r["p_demurrage"], 3), p_dem_cal=None if pc is None else round(pc, 3),
                tank_status=tank_status, tank_wait_h=round(B["tank_wait"], 1), congestion_index=round(c["queue"], 2),
                congestion_status=f"index {c['queue']:.2f} ({B['berth_basis']})", rate_tph=round(B["rate"]["achievable_tph"]),
                nor_risk=nor_risk, readiness=round(B["score"], 1),
                actions=B["recs"].head(5).to_dict("records"),
                data_basis=f"tanks: {c['TANK_SRC']}; delays: {c['DELAY_SRC']}; contract: {c['contract_label']}")


def voyage_key(c) -> str:
    return c["imo"] or c["vessel_id"] or f"{c['vclass']}@{c['eta_dt']:%Y-%m-%d}"


# ============================================================================ 1. VOYAGE READINESS
def page_readiness(c):
    chart, table = c["chart"], c["table"]
    ui.page("🎯", "Voyage readiness & tank allocation",
            "Will the refinery be ready to receive this ship? Advance assessment with actions and deadlines.",
            ["The assessment is made for the ship in the sidebar. It is generated automatically 48 h before ETA in the "
             "alerts (Alerts screen) and can be opened at any time here.",
             "**Readiness score (0–100)** = tank readiness 30 + berth / jetty 20 + discharge capability 20 + demurrage "
             "risk 20 + data completeness 10. Each factor shows its basis.",
             "**Tank allocation** comes from the tank MILP run with this ship in the arrivals list: tonnes per tank, "
             "minimum evacuation before arrival, readiness time, alternatives and the discharge sequence.",
             "**Missing inputs** are listed, never assumed silently. **What-if** re-runs the tank planner and the "
             "simulation for each scenario."],
            [("USER INPUT", "input"), ("OPTIMISED", "calculated"), ("SIMULATED", "simulated")])
    hrs = (c["eta_dt"] - NOW()).total_seconds() / 3600
    stage = ("after arrival" if hrs < 0 else "inside 24 h" if hrs <= 24 else "48 h assessment window" if hrs <= 48
             else "72 h window" if hrs <= 72 else f"{hrs / 24:.0f} days ahead")
    st.caption(f"{c['ship_line']()} · {hrs:+.0f} h to ETA ({stage})")
    opts = c["match_opts"]

    def _keep():
        ss["t_ship_match_val"] = ss["rd_match"]
    adf = c["adf"].set_index(c["adf"]["id"].astype(str))
    st.selectbox("Which listed arrival is the incoming ship?", opts, index=opts.index(c["ship_match"]),
                 key="rd_match", on_change=_keep,
                 format_func=lambda o: o if o not in adf.index else f"{o} · {adf.loc[o, 'vessel']} · arriving {adf.loc[o, 'arrival_date']}",
                 help="The arrival in the Tank plan list that is this ship. Its tonnes, crude family and penalty rate come "
                      "from the sidebar and its arrival day from the ETA, so it is not counted twice.")
    B = bundle(c)
    a, r = B["a"], B["r"]
    lbl, tone = RD.band(B["score"])
    ui.kpis([ui.kpi("Voyage readiness score", f"{B['score']:.0f} / 100", lbl, tone),
             ui.kpi("Cargo receivable on arrival?", "Yes" if (a and a.feasible) else "No",
                    (a.message if a else "outside tank horizon"), "good" if (a and a.feasible) else "bad"),
             ui.kpi("Receiving tanks", ", ".join(l.tank for l in a.lines) if (a and a.ok and a.lines) else "-",
                    f"{a.switches} switch(es) · {a.switch_stoppage_h:.1f} h stoppage" if (a and a.ok) else "", "info"),
             ui.kpi("Demurrage exposure", ui.lakh(r["e_dem_usd"] * c["FX"]),
                    f"{r['p_demurrage']:.0%} chance (model) · P90 {ui.lakh(r['p90_dem_usd'] * c['FX'])}", "warn" if r["p_demurrage"] > 0.4 else "neutral")])
    c1, c2 = st.columns([1, 1.3])
    with c1:
        f = B["factors"].assign(lost=lambda d: d.weight - d.score)
        long = pd.concat([f.assign(part="Score", v=f.score), f.assign(part="Not achieved", v=f.lost)])
        ch = alt.Chart(long, title="Readiness score by factor").mark_bar().encode(
            y=alt.Y("factor:N", sort=list(f.factor), title=None, axis=alt.Axis(labelLimit=200)),
            x=alt.X("v:Q", title="points", stack="zero"),
            color=alt.Color("part:N", scale=alt.Scale(domain=["Score", "Not achieved"], range=[ui.TEAL, "#E4E7EC"]), title=None,
                            legend=alt.Legend(orient="bottom")),
            tooltip=["factor", "score", "weight", "basis"])
        chart(ui._base(ch, 230))
    with c2:
        table(B["factors"][["factor", "score", "weight", "basis"]].rename(columns=str.capitalize))
    ui.section("Tank readiness for the incoming ship", "tank optimiser on three plant-throughput cases (low / as planned / high)")
    proj = c["proj"]
    if proj is not None:
        ew, pw_ = proj.expected_wait("optimiser"), proj.chance_of_wait("optimiser")
        w3 = proj.waits.get("optimiser", [])
        ui.kpis([ui.kpi("Expected wait for tank space", f"{ew:.0f} h", f"{pw_:.0%} chance of any wait", "good" if ew == 0 else "warn"),
                 ui.kpi("Wait by plant throughput case", " / ".join(f"{w:.0f}" for w in w3) + " h" if w3 else "-",
                        "throughput −15% / as planned / +10%", "neutral")])
    else:
        ui.insight(f"Tank readiness is typed in the sidebar (manual): {c['ullage_ready']:.0%} chance the tanks are ready. "
                   "Choose Auto tank readiness to use the tank optimiser.", "info")
    ui.section("Recommended actions", "Ordered by priority; deadlines in port time")
    rec = B["recs"].copy()
    rec["demurrage_avoided_inr"] = rec.demurrage_avoided_inr.map(lambda v: ui.lakh(v) if v else "-")
    table(rec.rename(columns={"priority": "Priority", "action": "Action", "reason": "Reason", "deadline": "Deadline",
                              "waiting_avoided_h": "Waiting avoided (h)", "demurrage_avoided_inr": "Demurrage avoided"}))
    if a is None or not a.ok:
        ui.insight(f"Tank allocation not available: {a.message if a else 'ETA outside the tank planning horizon'}.", "warn")
    else:
        ui.section("Tank allocation (optimiser)", f"Solver {a.solve_s:.1f} s · {a.status}")
        tl = pd.DataFrame([dict(Tank=l.tank, **{"Grade now": l.grade_now, "Allocated (t)": f"{l.tonnes:,.0f}",
                                                 "Free today (t)": f"{l.free_now_t:,.0f}",
                                                 "Free just before arrival (t)": f"{l.free_before_arrival_t:,.0f}",
                                                 "Planned draw-down before arrival (t)": f"{l.draw_before_arrival_t:,.0f}",
                                                 "Minimum evacuation needed (t)": f"{l.required_evac_t:,.0f}",
                                                 "Has room from": l.ready_time.strftime("%d %b") if l.ready_time else "not before arrival",
                                                 "Relies on draw during discharge (t)": f"{l.short_at_arrival_t:,.0f}"})
                           for l in a.lines])
        table(tl)
        k1, k2 = st.columns(2)
        with k1:
            st.markdown("**Discharge sequence**")
            sq = a.sequence.copy()
            if len(sq):
                sq["start"] = sq.start.dt.strftime("%d %b %H:%M")
                sq["end"] = sq.end.dt.strftime("%d %b %H:%M")
            table(sq.rename(columns=str.capitalize))
            st.caption(f"At {min(B['rate']['achievable_tph'], c['vpump']):,.0f} t/h (Discharge rate screen), "
                       f"{a.switches} tank switch(es) of 1.25 h. Tank with most free room first.")
        with k2:
            st.markdown("**Alternative receiving tanks**")
            alt_ = a.alternatives.copy()
            if len(alt_):
                alt_["free_space_at_arrival_t"] = alt_.free_space_at_arrival_t.map("{:,.0f}".format)
                alt_["share_of_cargo"] = alt_.share_of_cargo.map("{:.0%}".format)
            table(alt_.rename(columns={"tank": "Tank", "designated": "Crude family", "free_space_at_arrival_t": "Free at arrival (t)",
                                       "share_of_cargo": "Share of cargo"}))
        bn = list(a.bottlenecks)
        if B["rate"]["status"] != "FEASIBLE":
            bn.append(f"Discharge rate: {B['rate']['status'].lower()} - bottleneck {B['rate']['bottleneck'].lower()}")
        if B["berth_wait"] >= 12:
            bn.append(f"Jetty: expected berth wait {B['berth_wait']:.0f} h")
        if a.conflicts:
            bn.append("Competing arrivals into the same tanks: " + "; ".join(a.conflicts))
        ui.insight("<b>Bottlenecks:</b> " + ("; ".join(bn) if bn else "none found - full cargo receivable on arrival"),
                   "warn" if bn else "good")
    ui.section("Inputs: provided or missing", f"{B['completeness']:.0%} of key inputs provided")
    table(B["missing"].rename(columns=str.capitalize))
    ui.section("What-if scenarios")
    _whatif(c, B)


def _scenario(c, B, name, shift_h=0.0, rate_f=1.0, evac_h=0.0, unavailable=(), prio_h=0.0, cong_f=1.0, cargo_f=1.0, n=300):
    eta = c["eta_dt"] + timedelta(hours=shift_h)
    cargo = c["cargo"] * cargo_f
    q = c["queue"]
    if prio_h:
        q = LF.index_from_wait(LF.wait_from_index(q) + prio_h)
    if cong_f != 1.0:
        q = LF.index_from_wait(LF.wait_from_index(q) * cong_f)
    p = c["base_p"]
    if p.berth_queue_override >= 0:
        p = replace(p, berth_queue_override=q, berth_occupied_override=min(0.95, 0.55 * q))
    p = replace(p, shore_cap_multiplier=p.shore_cap_multiplier * rate_f)
    tank_changed = shift_h or evac_h or unavailable or cargo_f != 1.0
    proj = c["proj"]
    if proj is not None and tank_changed:
        tank_t = eta - timedelta(hours=evac_h)
        tot_h = (tank_t - datetime.combine(c["day0"], datetime.min.time())).total_seconds() / 3600
        ad, ah = int(tot_h // 24), tot_h % 24
        if 0 <= ad < c["horizon"]:
            proj = copy.copy(_project(c["TDF_JSON"], c["PDF_JSON"], c["PLAN_JSON"], c["horizon"], c["crude"], float(cargo),
                                      ad, ah, float(c["rate"]), f"{c['vclass']} (incoming ship)", c["replace_id"], tuple(unavailable)))
            proj.basis = "optimiser"
            p = replace(p, tank_projection=proj)
    plan = c["plan_fn"](eta=eta, cargo=cargo, queue=q, vpump=c["vpump"] * rate_f)
    r = c["risk"](p, n, plan)
    rt = rate_check(c, cargo=cargo, wait_h=r["e_prewait_countable_h"], factor=rate_f)
    tw, pw = (proj.expected_wait(), proj.chance_of_wait()) if proj is not None else (B["tank_wait"], B["p_tank"])
    bw = LF.wait_from_index(q) if not (c.get("cong") and c["cong"].ok) else B["berth_wait"] * LF.wait_from_index(q) / max(1e-6, LF.wait_from_index(c["queue"]))
    ratio = rt["achievable_tph"] / rt["required_tph"] if rt["required_tph"] not in (0, np.inf) else 0
    sc = RD.readiness_score(RD.Assessment(False, ""), tw, pw, bw, ratio, r["p_demurrage"], B["completeness"]).score.sum()
    return dict(Scenario=name, **{"Readiness": round(sc), "Tank wait (h)": round(tw, 1), "Berth wait (h)": round(bw, 1),
                                  "Unloading in time?": rt["status"].title(), "Chance of demurrage": r["p_demurrage"],
                                  "Expected ₹ lakh": r["e_dem_usd"] * c["FX"] / 1e5, "P90 ₹ lakh": r["p90_dem_usd"] * c["FX"] / 1e5})


def _whatif(c, B):
    used = [l.tank for l in B["a"].lines] if (B["a"] and B["a"].ok) else []
    tanks = list(pd.read_json(io.StringIO(c["TDF_JSON"])).id.astype(str))
    if st.button("Run the standard scenarios", key="rd_run_std", help="About 10–30 s the first time; cached afterwards."):
        ss["rd_std"] = True
    if ss.get("rd_std"):
        rows = [_scenario(c, B, "Base plan")]
        specs = [("Arrives 12 h early", dict(shift_h=-12)), ("Arrives 24 h late", dict(shift_h=24)),
                 ("Discharge rate −10%", dict(rate_f=0.9)), ("Discharge rate −20%", dict(rate_f=0.8)),
                 ("Discharge rate −30%", dict(rate_f=0.7)), ("Tank evacuation delayed 24 h", dict(evac_h=24)),
                 (f"Tank {used[0]} unavailable" if used else "One receiving tank unavailable",
                  dict(unavailable=(used[0],) if used else ())),
                 ("Another vessel gets berth priority (+30 h)", dict(prio_h=30)), ("Jetty congestion +50%", dict(cong_f=1.5)),
                 ("Cargo +10%", dict(cargo_f=1.1)), ("Cargo −10%", dict(cargo_f=0.9))]
        prog = st.progress(0.0, "Running scenarios")
        for i, (nm, kw) in enumerate(specs):
            rows.append(_scenario(c, B, nm, **kw))
            prog.progress((i + 1) / len(specs), nm)
        prog.empty()
        df = pd.DataFrame(rows)
        base = df.iloc[0]
        df["Change in expected ₹ lakh"] = df["Expected ₹ lakh"] - base["Expected ₹ lakh"]
        c["table"](df.style.format({"Chance of demurrage": "{:.0%}", "Expected ₹ lakh": "{:.1f}", "P90 ₹ lakh": "{:.1f}",
                                    "Change in expected ₹ lakh": "{:+.1f}"}))
        st.caption("300 replays per scenario. Tank scenarios re-run the tank MILP on three plant-throughput cases.")
    with st.expander("Build your own scenario"):
        k = st.columns(4)
        shift = k[0].number_input("Arrival change (h, + = late)", -72.0, 96.0, 0.0, 6.0, key="rd_shift")
        rf = k[1].slider("Discharge rate change", -40, 20, 0, 5, format="%d%%", key="rd_rate") / 100
        evac = k[2].number_input("Tank evacuation delay (h)", 0.0, 96.0, 0.0, 6.0, key="rd_evac")
        unav = k[3].multiselect("Tanks unavailable", tanks, key="rd_unav")
        k2 = st.columns(3)
        prio = k2[0].number_input("Another vessel gets priority: extra berth wait (h)", 0.0, 96.0, 0.0, 6.0, key="rd_prio")
        cf = k2[1].slider("Jetty congestion change", -50, 150, 0, 10, format="%d%%", key="rd_cong") / 100
        qf = k2[2].slider("Cargo quantity change", -30, 30, 0, 5, format="%d%%", key="rd_cargo") / 100
        if st.button("Run this scenario", key="rd_custom"):
            res = pd.DataFrame([_scenario(c, B, "Base plan"),
                                _scenario(c, B, "Your scenario", shift, 1 + rf, evac, tuple(unav), prio, 1 + cf, 1 + qf)])
            c["table"](res.style.format({"Chance of demurrage": "{:.0%}", "Expected ₹ lakh": "{:.1f}", "P90 ₹ lakh": "{:.1f}"}))


# ============================================================================ 2. ALERTS
def page_alerts(c):
    path, root = c["ALERT_PATH"], c["ROOT"]
    ui.page("🔔", "Alerts & notifications",
            "72 / 48 / 24-hour voyage alerts and immediate alerts when risk turns HIGH or CRITICAL.",
            ["**Watch** a voyage to include it in automatic checks. A watched voyage is checked every time the app "
             "recalculates it, and by the scheduled runner (`python tools/run_alerts.py`, e.g. every 30 min).",
             "Scheduled alerts go out once per stage (72, 48, 24 h before ETA). Immediate alerts go out when the risk "
             "category becomes HIGH / CRITICAL with a trigger (ETA slip, congestion up, tank readiness slip, rate down, "
             "NOR-window risk, demurrage over the threshold).",
             "Without SMTP settings the app runs in **test mode**: messages are written to the outbox as .eml files and "
             "shown below. Set SMTP_* secrets to send through HPCL's mail relay.",
             "CRITICAL alerts not acknowledged in time are escalated to the escalation roles."],
            [("USER INPUT", "input"), ("CALCULATED", "calculated")])
    rules = AL.load_rules(path)
    smtp = AL.smtp_configured()
    test_mode = st.toggle("Test mode (write to outbox, do not send)", value=not smtp, disabled=not smtp,
                          help="Always on until SMTP_HOST is configured.")
    st.caption(("📮 SMTP configured: " + (CS.secret("SMTP_HOST") or "")) if smtp else
               f"📮 Test mode: messages go to `{os.path.relpath(AL.outbox_dir(root), root)}` (no SMTP configured)")
    key = voyage_key(c)
    B = bundle(c)
    snap = snapshot(c, B)
    sev = AL.category(snap, rules)
    w = AL.watched(path)
    is_w = key in set(w.vessel_key) if len(w) else False
    ui.kpis([ui.kpi("This voyage", key, c["ship_line"]().split(" · ")[0], "info"),
             ui.kpi("Risk category now", sev, f"{snap['p_dem']:.0%} chance · ₹{snap['e_dem_lakh']:.1f} lakh expected",
                    {"LOW": "good", "MEDIUM": "info", "HIGH": "warn", "CRITICAL": "bad"}[sev]),
             ui.kpi("Watched", "Yes" if is_w else "No", "automatic checks on" if is_w else "not checked automatically",
                    "good" if is_w else "neutral"),
             ui.kpi("Hours to ETA", f"{(c['eta_dt'] - NOW()).total_seconds() / 3600:+.0f} h", "stages at 72 / 48 / 24 h", "neutral")])
    b = st.columns(4)
    if b[0].button("👁 Unwatch this voyage" if is_w else "👁 Watch this voyage", key="al_watch"):
        (AL.unwatch(path, key) if is_w else AL.watch(path, key, c["watch_inputs"]))
        st.rerun()
    if b[1].button("Check alerts now", key="al_check", disabled=not is_w, help="Watch the voyage first"):
        sent = AL.run_checks(path, root, key, snap, NOW(), test_mode)
        st.success(f"{len(sent)} alert(s) issued." if sent else "No alert due (stage already sent, no trigger fired).")
    if b[2].button("Send a test alert", key="al_test"):
        rowx = AL.deliver(path, root, key, snap, AL.compose(snap, "Test", sev, ["Test message from the Alerts screen"]), rules, test_mode)
        st.success(f"Test alert {rowx['alert_id']}: {rowx['delivery']} - {rowx['delivery_note']}")
    with st.expander("Preview of the message for this voyage"):
        al = AL.compose(snap, "48 h", sev, [])
        st.code(al.subject + "\n\n" + al.body, language=None)
    ui.section("Alert log", "acknowledge by alert or by the code in the email")
    lg = AL.log(path)
    if lg.empty:
        st.caption("No alerts yet.")
    else:
        show = lg[["created", "vessel", "kind", "severity", "subject", "recipients", "delivery", "ack_by", "ack_at", "escalated_at", "alert_id"]]
        c["table"](show)
        k = st.columns([2, 1.5, 1])
        pick = k[0].text_input("Alert id or acknowledgement code", key="al_ack_id")
        who = k[1].text_input("Acknowledged by", key="al_ack_by", value=CS.current_user()[0] or "")
        if k[2].button("Acknowledge", key="al_ack"):
            st.success("Acknowledged.") if AL.acknowledge(path, pick, who) else st.warning("No open alert with that id / code.")
        if st.button("Run escalation check", key="al_esc"):
            n_ = AL.escalate_due(path, root, rules, NOW(), test_mode)
            st.info(f"{len(n_)} escalation(s) sent.")
    ui.section("Recipients")
    rc = AL.recipients(path)
    if rc.empty:
        rc = pd.DataFrame(columns=["email", "name", "role", "active"])
    ed = st.data_editor(rc, num_rows="dynamic", hide_index=True, width="stretch", key="al_rc",
                        column_config={"role": st.column_config.SelectboxColumn("Role", options=AL.ROLES),
                                       "active": st.column_config.CheckboxColumn("Active")})
    k = st.columns(3)
    if k[0].button("Save recipients", key="al_rc_save"):
        AL.save_recipients(path, ed.assign(active=ed.active.fillna(True)))
        st.rerun()
    if k[1].button("Add demo recipients (example.com)", key="al_demo"):
        demo = pd.DataFrame([dict(email=f"{r_.lower().replace(' ', '.')}@example.com", name=f"Demo {r_}", role=r_, active=True)
                             for r_ in AL.ROLES])
        AL.save_recipients(path, pd.concat([rc, demo]).drop_duplicates("email"))
        st.rerun()
    with st.expander("Alert rules, routing and escalation"):
        k = st.columns(4)
        rules["eta_slip_h"] = k[0].number_input("ETA slip trigger (h)", 1.0, 96.0, float(rules["eta_slip_h"]))
        rules["congestion_rise"] = k[1].number_input("Congestion index rise", 0.05, 2.0, float(rules["congestion_rise"]))
        rules["tank_wait_rise_h"] = k[2].number_input("Tank wait rise (h)", 1.0, 96.0, float(rules["tank_wait_rise_h"]))
        rules["rate_drop_pct"] = k[3].number_input("Discharge rate drop (%)", 1.0, 80.0, float(rules["rate_drop_pct"]))
        k = st.columns(4)
        rules["demurrage_threshold_lakh"] = k[0].number_input("Demurrage threshold (₹ lakh)", 0.5, 500.0, float(rules["demurrage_threshold_lakh"]))
        rules["p_high"] = k[1].number_input("HIGH: chance ≥", 0.05, 0.95, float(rules["p_high"]))
        rules["p_critical"] = k[2].number_input("CRITICAL: chance ≥", 0.1, 0.99, float(rules["p_critical"]))
        rules["escalate_min"] = k[3].number_input("Escalate unacknowledged CRITICAL after (min)", 5, 1440, int(rules["escalate_min"]))
        for sv in AL.SEVERITIES:
            rules["routing"][sv] = st.multiselect(f"{sv} alerts go to", AL.ROLES, rules["routing"].get(sv, []), key=f"al_route_{sv}")
        rules["escalation_roles"] = st.multiselect("Escalation goes to", AL.ROLES, rules["escalation_roles"], key="al_esc_roles")
        if st.button("Save rules", key="al_rules"):
            AL.save_rules(path, rules)
            st.success("Saved.")
    with st.expander("Outbox (test mode messages)"):
        d = AL.outbox_dir(root)
        files = sorted(os.listdir(d), reverse=True)[:20] if os.path.isdir(d) else []
        if not files:
            st.caption("Empty.")
        for fn in files[:8]:
            with open(os.path.join(d, fn), "rb") as fh:
                raw = fh.read()
            st.download_button(f"⬇ {fn}", raw, fn, "message/rfc822", key=f"eml_{fn}")
    if len(w):
        ui.section("Watched voyages")
        c["table"](w[["vessel_key", "added"]])


# ============================================================================ 3. DEMURRAGE CLOCK
def _demo_clock(c):
    now = NOW().replace(second=0, microsecond=0)
    t = lambda h: now - timedelta(hours=h)  # noqa: E731
    ev = pd.DataFrame({"Event": ["Arrived at anchorage", "NOR tendered", "NOR accepted", "Free pratique", "All fast",
                                 "Discharge commenced", "Discharge completed", "Hoses disconnected"],
                       "Timestamp": [t(34), t(33.5), t(33), t(30), t(17), t(14), pd.NaT, pd.NaT]})
    rd = pd.DataFrame({"ts": [t(14), t(11), t(8), t(5), t(2), now], "cumulative_t": [0, 11_400, 22_600, 30_700, 41_900, 49_400]})
    stp = pd.DataFrame({"cause": ["SHORE_BREAKDOWN", "TANK_CHANGEOVER"], "start": [t(7), t(3)], "end": [t(5.5), t(2.2)]})
    return ev, rd, stp


def page_clock(c):
    ui.page("⏱️", "Live demurrage clock",
            "Once the ship is in port: laytime used and left, demurrage now, and the projected final bill.",
            ["Enter the statement-of-facts times as they happen, discharge readings (or connect the terminal feed "
             "TERMINAL_DISCHARGE_SOURCE) and any stoppages with their cause.",
             "The contract engine is run twice: on the facts so far (**position now**) and on the facts plus the forecast "
             "remainder (**projection**). Exceptions, half-rate causes, SHEX and 'once on demurrage' come from the "
             "contract in use.",
             "Labels: **MEASURED** = terminal feed, **MANUAL** = typed, **FORECAST** = calculated projection.",
             "Turn on live refresh to recalculate every minute."],
            [("ACTUAL / MANUAL", "actual"), ("FORECAST", "simulated")])
    terms = c["plan"].contract
    st.caption(f"Contract in use: {c['contract_label']} · laytime {terms.laytime_allowed_h:.1f} h · USD {terms.demurrage_rate_usd_day:,.0f}/day")
    if "ck_ev" not in ss or st.button("Load the example (synthetic ship in mid-discharge)", key="ck_demo"):
        ss["ck_ev"], ss["ck_rd"], ss["ck_stp"] = _demo_clock(c)
        ss["ck_example"] = True
        for k_ in ("ck_ev_ed", "ck_rd_ed", "ck_stp_ed"):
            ss.pop(k_, None)
    if ss.get("ck_example"):
        st.warning("EXAMPLE: the times and readings below are a synthetic ship placed relative to the current time. "
                   "Replace them with the actual statement of facts.")
    k1, k2 = st.columns([1, 1])
    with k1:
        st.markdown("**Statement-of-facts times** (MANUAL)")
        ev = st.data_editor(ss["ck_ev"], hide_index=True, width="stretch", key="ck_ev_ed", disabled=["Event"],
                            column_config={"Timestamp": st.column_config.DatetimeColumn(format="DD MMM HH:mm", step=60)})
        cargo = st.number_input("Bill-of-lading cargo (t)", 1_000.0, 400_000.0, float(c["cargo"]), 500.0, key="ck_cargo")
    feed = None
    src = CS.secret("TERMINAL_DISCHARGE_SOURCE")
    if src:
        try:
            raw = LF._read(src)
            raw.columns = [x.lower() for x in raw.columns]
            feed = pd.DataFrame({"ts": pd.to_datetime(raw["ts"]), "cumulative_t": pd.to_numeric(raw["cumulative_t"])})
        except Exception as e:
            st.warning(f"Terminal discharge feed unreachable ({e}); readings below are used.")
    with k2:
        st.markdown("**Discharge readings** " + ("(MEASURED - terminal feed)" if feed is not None else "(MANUAL)"))
        if feed is not None:
            rd = feed.sort_values("ts")
            c["table"](rd.tail(8))
        else:
            rd = st.data_editor(ss["ck_rd"], hide_index=True, num_rows="dynamic", width="stretch", key="ck_rd_ed",
                                column_config={"ts": st.column_config.DatetimeColumn("Time", format="DD MMM HH:mm", step=60),
                                               "cumulative_t": st.column_config.NumberColumn("Cumulative discharged (t)")})
        st.markdown("**Stoppages** (MANUAL; leave End blank if ongoing)")
        stp = st.data_editor(ss["ck_stp"], hide_index=True, num_rows="dynamic", width="stretch", key="ck_stp_ed",
                             column_config={"cause": st.column_config.SelectboxColumn("Cause", options=list(CAUSES)),
                                            "start": st.column_config.DatetimeColumn(format="DD MMM HH:mm", step=60),
                                            "end": st.column_config.DatetimeColumn(format="DD MMM HH:mm", step=60)})
    k = st.columns(5)
    sw = k[0].number_input("Tank switches still to come", 0, 6, 1, key="ck_sw")
    plan_h = k[1].number_input("Planned stoppage still to come (h)", 0.0, 48.0, 0.0, 0.5, key="ck_plan")
    unexp = k[2].number_input("Unexpected stoppage to test (h)", 0.0, 48.0, 4.0, 0.5, key="ck_unexp")
    cap = k[3].number_input("Jetty / pipeline cap to test (t/h)", 0.0, 10_000.0, 3_000.0, 100.0, key="ck_cap")
    shore_r = k[4].checkbox("Shore restriction recorded", True, key="ck_shore",
                            help="If the shore restricted the rate, the ship's pumping warranty cannot be used to deduct time.")
    live = st.toggle("Live refresh every 60 s", value=False, key="ck_live")

    def body():
        now = NOW().replace(microsecond=0)
        E = dict(zip(ev["Event"], pd.to_datetime(ev["Timestamp"])))
        g = lambda k_: (E.get(k_).to_pydatetime() if pd.notna(E.get(k_)) else None)  # noqa: E731
        if g("Arrived at anchorage") is None or g("NOR tendered") is None:
            st.info("Enter at least the anchorage arrival and NOR tendered times.")
            return
        rdd = rd.dropna().copy()
        rdd["ts"] = pd.to_datetime(rdd["ts"])
        rdd = rdd[rdd.ts <= now].sort_values("ts")
        ivs = [Interval(r_.cause, pd.Timestamp(r_.start).to_pydatetime(),
                        pd.Timestamp(r_.end).to_pydatetime() if pd.notna(r_.end) else None)
               for r_ in stp.itertuples() if pd.notna(r_.cause) and pd.notna(r_.start)]
        ci = DC.ClockInputs(cargo, g("Arrived at anchorage"), g("NOR tendered"), g("Free pratique"), g("All fast"),
                            g("Discharge commenced"), rdd, ivs, plan_h, int(sw), shore_pressure_restricted=shore_r,
                            assumed_rate_tph=min(c["vpump"], c["shore"]), completed=g("Discharge completed"),
                            hoses_off=g("Hoses disconnected"))
        mr = DC.measured_rate(rdd, now, 3.0)
        rate = mr or ci.assumed_rate_tph
        pos = DC.position_now(ci, terms, now)
        res, comp, hoses, remaining = DC.project(ci, terms, now, rate)
        done = float(rdd.cumulative_t.iloc[-1]) if len(rdd) else 0.0
        per_h = terms.demurrage_rate_usd_day / 24 * c["FX"]
        used = pos.laytime_used_h if pos else 0.0
        left = max(0.0, terms.laytime_allowed_h - used)
        expiry = res.demurrage_start
        cur_dem = (pos.demurrage_usd if pos else 0.0) * c["FX"]
        tag = "MEASURED" if feed is not None else "MANUAL"
        ui.kpis([ui.kpi("Laytime used / allowed", f"{used:.1f} / {terms.laytime_allowed_h:.0f} h", f"{left:.1f} h left · {tag} facts", "info"),
                 ui.kpi("Laytime runs out", expiry.strftime("%d %b %H:%M") if expiry else "not on current rate",
                        (f"in {(expiry - now).total_seconds() / 3600:.1f} h" if expiry and expiry > now else
                         "already on demurrage" if expiry else "finishes within laytime") + " · FORECAST",
                        "bad" if expiry and expiry <= now else "warn" if expiry else "good"),
                 ui.kpi("Demurrage now", ui.lakh(cur_dem), f"{pos.demurrage_h if pos else 0:.1f} h on demurrage · {tag}", "bad" if cur_dem else "good"),
                 ui.kpi("Projected final demurrage", ui.lakh(res.demurrage_usd * c["FX"]), f"{res.demurrage_h:.1f} h · FORECAST",
                        "bad" if res.demurrage_usd else "good"),
                 ui.kpi("Each extra hour of delay", ui.lakh(per_h), "once on demurrage", "neutral")])
        st.progress(min(1.0, done / cargo), f"Discharged {done:,.0f} of {cargo:,.0f} t ({done / cargo:.0%}) · {tag}")
        chain = rate_check(c)["chain"]
        lim = chain.loc[chain["Capacity (t/h)"].idxmin()]
        cap_ = float(lim["Capacity (t/h)"])
        bott = ("below every modelled link: check line-up, valves and ship's pumps" if rate < 0.8 * cap_
                else f"at the {lim['Link'].lower()} limit" if rate <= 1.05 * cap_
                else "measured rate is above the modelled capacities: update the Discharge rate inputs")
        ui.kpis([ui.kpi("Discharge rate", f"{rate:,.0f} t/h", "MEASURED (last 3 h)" if mr else "ASSUMED (no readings yet)", "info"),
                 ui.kpi("Expected completion", comp.strftime("%d %b %H:%M"), f"{remaining:,.0f} t left · hoses off {hoses:%H:%M} · FORECAST", "neutral"),
                 ui.kpi("Bottleneck indicator", bott, f"weakest link {lim['Link'].lower()} {lim['Capacity (t/h)']:,.0f} t/h", "warn")])
        sc = DC.scenarios(ci, terms, now, rate, plan_h or 2.0, unexp, 1, cap, c["FX"])
        sc["completion"] = pd.to_datetime(sc.completion).dt.strftime("%d %b %H:%M")
        sc["Final demurrage"] = sc.demurrage_inr.map(ui.lakh)
        sc["Difference"] = sc.difference_inr.map(lambda v: ("+" if v > 0 else "") + ui.lakh(v) if abs(v) > 1 else "-")
        ui.section("Projection under different conditions", "FORECAST · difference against the current rate")
        c["table"](sc[["scenario", "basis", "completion", "demurrage_h", "Final demurrage", "Difference"]]
                   .rename(columns={"scenario": "Scenario", "basis": "Basis", "completion": "Completion", "demurrage_h": "Demurrage (h)"}))
        if pos is not None:
            with st.expander("Hour-by-hour statement so far (contract engine)"):
                seg = pos.segments.copy()
                c["table"](seg)
                if pos.flags:
                    st.warning(" · ".join(pos.flags))
        st.caption(f"Recalculated {now:%d %b %H:%M:%S}")
    if live:
        st.fragment(run_every="60s")(body)()
    else:
        body()


# ============================================================================ 4. CONTRACT INTELLIGENCE
def page_contract(c):
    path, root = c["CONTRACT_PATH"], c["ROOT"]
    ui.page("📄", "Contract intelligence",
            "Read charter parties and recaps, review every extracted clause, approve, and use the approved terms everywhere.",
            ["Upload a charter party, fixture recap, amendment or NOR (PDF or text). The **local extractor** runs inside the "
             "app: no document leaves the server. An HPCL-hosted model can be connected (CP_LLM_ENDPOINT).",
             "Every clause is shown with its value, the original sentence, page and confidence. Approve, modify or reject "
             "each one. Nothing is used until a reviewer activates the approved terms.",
             "Activated terms feed the laytime engine, Next-ship risk, the demurrage clock, the bill check, the readiness "
             "assessment and the forecasts (sidebar: Contract terms from).",
             "Every upload, decision and activation is recorded in the audit trail with user and time."],
            [("USER INPUT", "input"), ("EXTRACTED - NEEDS REVIEW", "assumption")])
    n_purged = CS.purge_expired(path)
    user, role, signed = CS.current_user()
    if not signed:
        st.warning("DEMO MODE: no sign-in is configured, so anyone can approve. Enable Streamlit sign-in and APP_ROLES for "
                   "role-based approval (Chartering / Admin).")
        user = st.text_input("Your name (recorded in the audit trail)", key="cp_user", value=ss.get("cp_user", ""))
    else:
        st.caption(f"Signed in as {user} · role {role}")
    st.caption(f"Document storage: {CS.storage_mode()} · retention {CS.secret('DOC_RETENTION_DAYS') or 365} days"
               + (f" · {n_purged} purged now" if n_purged else ""))
    ui.section("1. Upload and extract")
    k = st.columns([1, 1, 1.2])
    ref = k[0].text_input("Contract reference", key="cp_ref", value=ss.get("cp_ref", "CP-DEMO-001"))
    dtype = k[1].selectbox("Document type", ["Charter party", "Fixture recap", "Amendment / addendum", "NOR document", "Other"], key="cp_type")
    avail = CX.llm_available()
    opts = ["Local rules (inside the app)"] + [k_ for k_, v in avail.items() if v]
    ext = k[2].selectbox("Extractor", opts, key="cp_ext",
                         help="Enterprise LLM / Anthropic appear only when configured in secrets.")
    auth = True
    if not ext.startswith("Local"):
        auth = st.checkbox(f"I am authorised to send this document's text to {CX.llm_host(ext)}", key="cp_auth")
    up = st.file_uploader("Charter party / recap / amendment / NOR (PDF or .txt)", type=["pdf", "txt"], key="cp_file")
    k = st.columns(2)
    go = k[0].button("Extract clauses", type="primary", disabled=(up is None) or not auth or not user, key="cp_go",
                     help=None if user else "Enter your name first")
    sample = k[1].button("Use the synthetic sample recap", key="cp_sample", disabled=not user)
    if go or sample:
        if sample:
            data, fname, doc = None, "SYNTHETIC_SAMPLE_RECAP.txt", CX.read_text(CX.SAMPLE_RECAP)
        else:
            data, fname = up.getvalue(), up.name
            doc = CX.read_pdf(data) if fname.lower().endswith(".pdf") else CX.read_text(data.decode("utf-8", "ignore"))
        try:
            found = CX.extract_rules(doc)
            method = "Local rules"
            if not ext.startswith("Local"):
                CS.audit(path, user, role, "EXTERNAL TRANSFER AUTHORISED" if "Anthropic" in ext else "ENTERPRISE MODEL CALL",
                         ref, "", f"{fname} -> {CX.llm_host(ext)}")
                found = CX.merge(found, CX.extract_llm(doc, ext))
                method = f"Local rules + {ext}"
            doc_id = CS.add_document(path, root, ref, dtype, fname, data, len(doc.pages), user, role, method, found, doc.note)
            ss["cp_doc"] = doc_id
            st.success(f"{len(found)} clause(s) proposed from {fname} → {doc_id}. Review them below.")
            if doc.note:
                st.warning(doc.note)
        except Exception as e:
            st.error(f"Extraction failed: {e}")
    docs = CS.documents(path)
    if docs.empty:
        st.info("No documents yet. Upload one, or use the synthetic sample recap.")
        return
    ui.section("2. Review & approval")
    doc_id = st.selectbox("Document", list(docs.doc_id), index=list(docs.doc_id).index(ss["cp_doc"]) if ss.get("cp_doc") in set(docs.doc_id) else 0,
                          format_func=lambda d: f"{d} · {docs.set_index('doc_id').loc[d, 'filename']}", key="cp_pick")
    cl = CS.clauses(path, doc_id)
    ok_role = CS.can_approve(role, signed)
    if cl.empty:
        st.warning("No clauses were found in this document. Check that the PDF has a text layer.")
    else:
        view = cl[["key", "label", "extracted_value", "value", "clause_text", "page", "confidence", "method", "status", "comment", "reviewer"]]
        ed = st.data_editor(view, hide_index=True, width="stretch", key=f"cp_ed_{doc_id}",
                            disabled=["key", "label", "extracted_value", "clause_text", "page", "confidence", "method", "reviewer"],
                            column_config={"value": st.column_config.TextColumn("Value (edit to modify)"),
                                           "extracted_value": st.column_config.TextColumn("Extracted value"),
                                           "clause_text": st.column_config.TextColumn("Original clause text", width="large"),
                                           "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f"),
                                           "status": st.column_config.SelectboxColumn("Decision", options=CS.STATUSES),
                                           "comment": st.column_config.TextColumn("Reviewer comment")})
        k = st.columns(3)
        if k[0].button("Save review decisions", disabled=not (ok_role and user), key="cp_save"):
            CS.review(path, doc_id, ed, user, role)
            st.rerun()
        if k[1].button("Approve all as extracted", disabled=not (ok_role and user), key="cp_all"):
            CS.review(path, doc_id, ed.assign(status=ed.status.replace("PENDING", "APPROVED")), user, role)
            st.rerun()
        pend = cl[cl.status == "PENDING"]
        appr = cl[cl.status.isin(["APPROVED", "MODIFIED"])]
        vals = {}
        for r_ in appr.itertuples():
            try:
                vals[r_.key] = json.loads(r_.value)
            except Exception:
                vals[r_.key] = r_.value
        terms = CX.to_terms(vals)
        st.caption(f"{len(appr)} approved · {len(pend)} pending · {int((cl.status == 'REJECTED').sum())} rejected")
        if k[2].button("✅ Activate approved terms for calculations", disabled=not (ok_role and user) or len(pend) > 0 or not terms,
                       key="cp_act", help="All clauses must be decided (no PENDING)."):
            CS.approve_contract(path, doc_id, terms, user, role)
            st.success(f"Contract {doc_id.split('-v')[0]} activated. Choose it in the sidebar under Contract terms.")
            st.rerun()
        if terms:
            try:
                ct = ContractTerms(**terms)
                st.markdown("**Engine terms from the approved clauses**")
                c["table"](pd.DataFrame([dict(term=k_, value=str(getattr(ct, k_))) for k_ in terms]))
            except TypeError as e:
                st.error(f"Approved values do not form valid contract terms: {e}")
    ui.section("Active contracts")
    act = CS.contracts(path)
    if act.empty:
        st.caption("None activated yet.")
    else:
        c["table"](act[["contract_ref", "doc_id", "version", "approved_by", "approved_at", "active", "terms"]])
        k = st.columns(3)
        de = k[0].selectbox("Deactivate", ["-"] + list(act[act.active == 1].contract_ref), key="cp_deact")
        if de != "-" and k[1].button("Deactivate", disabled=not (ok_role and user), key="cp_deact_b"):
            CS.deactivate(path, de, user, role)
            st.rerun()
    with st.expander("Document versions"):
        c["table"](docs[["doc_id", "contract_ref", "doc_type", "filename", "version", "pages", "uploaded_by", "uploaded_at",
                         "encrypted", "extractor", "note", "purged_at", "sha256"]])
    with st.expander("Audit trail"):
        au = CS.audit_log(path)
        c["table"](au)
        st.download_button("⬇ Audit trail (CSV)", au.to_csv(index=False), "contract_audit.csv", "text/csv", key="cp_audit_dl")


# ============================================================================ 5. CALIBRATION & RANGES
@st.cache_resource(show_spinner="Fitting quantile-regression cross-check on the voyage history...")
def _qr(v_bytes):
    v = pd.read_csv(io.BytesIO(v_bytes)) if v_bytes else pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "synthetic_voyages.csv"))
    return CAL.fit_quantile(v)


def page_calibration(c):
    ui.page("🎚️", "Calibration & prediction ranges",
            "Are the forecast probabilities and P10–P90 ranges reliable on real, settled voyages?",
            ["Model probabilities are NOT proven real-world probabilities. They are compared with settled voyages in the "
             "Forecast log (actual demurrage entered) using the Brier score, the expected calibration error (ECE) and a "
             "reliability diagram.",
             f"With at least {CAL.MIN_CALIB} settled voyages, isotonic regression and Platt scaling are tested on held-out "
             "voyages; the better one is used only if it beats the raw probability. Per vessel class where that class alone "
             f"has {CAL.MIN_CALIB}.",
             f"Ranges: each voyage gets P10 / P50 / P90 for demurrage, waiting, berthing delay, discharge duration and total "
             f"delay. With {CAL.MIN_CONFORMAL}+ settled voyages, split-conformal prediction widens or narrows the bands so "
             "about 80% of actuals fall inside P10–P90.",
             "A quantile-regression model trained on the voyage history gives an independent cross-check of the ranges."],
            [("CALCULATED", "calculated"), ("SIMULATED", "simulated")])
    syn = st.checkbox("Include SYNTHETIC demo rows from the Forecast log (demonstration only)", False, key="cal_syn")
    cal, conf, d = calibrator(c, syn)
    if syn:
        st.warning("SYNTHETIC demo rows are included: the figures below show how the screen works, not real accuracy. "
                   "Calibration fitted here is NOT used anywhere else in the app.")
    r = c["risk"](c["base_p"])
    pc = cal.apply(r["p_demurrage"], c["vclass"])
    ui.kpis([ui.kpi("Settled voyages in the log", f"{cal.n}", f"needs {CAL.MIN_CALIB} for calibration", "info"),
             ui.kpi("Method in use", cal.method if cal.ok else "Raw model", cal.message[:90], "good" if cal.ok else "neutral"),
             ui.kpi("Brier score", f"{cal.brier_raw:.3f}" if cal.n else "-",
                    f"calibrated {cal.brier_cal:.3f}" if cal.ok else "lower is better", "neutral"),
             ui.kpi("Calibration error (ECE)", f"{cal.ece_raw:.3f}" if cal.n else "-",
                    f"calibrated {cal.ece_cal:.3f}" if cal.ok else "0 = perfectly calibrated", "neutral"),
             ui.kpi("This voyage: chance of demurrage", f"{(pc if pc is not None else r['p_demurrage']):.0%}",
                    "calibrated" if pc is not None else "model probability, NOT calibrated", "good" if pc is not None else "warn")])
    if not cal.ok:
        ui.insight(cal.message + " The probabilities shown across the app are model probabilities.", "info")
    if cal.n and len(cal.reliability_raw):
        rel = cal.reliability_raw.assign(series="Raw model")
        if cal.ok and len(cal.reliability_cal):
            rel = pd.concat([rel, cal.reliability_cal.assign(series=f"Calibrated ({cal.method}, held-out)")])
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="#9aa4b2").encode(x="x:Q", y="y:Q")
        pts = alt.Chart(rel, title="Reliability diagram").mark_line(point=True).encode(
            x=alt.X("forecast:Q", title="Forecast chance", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("actual:Q", title="Actual share with demurrage", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("series:N", title=None, scale=alt.Scale(range=["#9aa4b2", ui.TEAL])), size=alt.Size("n:Q", legend=None),
            tooltip=["bin", "n", alt.Tooltip("forecast:Q", format=".2f"), alt.Tooltip("actual:Q", format=".2f")])
        k1, k2 = st.columns([1.3, 1])
        with k1:
            c["chart"](ui._base(diag + pts, 300))
        with k2:
            st.markdown("**Held-out Brier score by method**")
            c["table"](pd.DataFrame([dict(method=k_, brier=round(v, 4)) for k_, v in cal.cv_scores.items()]))
            if cal.by_category:
                st.markdown("**By vessel class**")
                c["table"](pd.DataFrame([dict(category=k_, n=v.n, method=v.method, brier_raw=round(v.brier_raw, 3),
                                              brier_calibrated=round(v.brier_cal, 3) if v.ok else None) for k_, v in cal.by_category.items()]))
    ui.section("Prediction ranges for this voyage", "P10 = only 1 in 10 lower · P90 = only 1 in 10 higher")
    rg = r["ranges"].copy()
    fx = c["FX"]
    rows = []
    cmap = {"dem_usd": "demurrage", "wait_h": "wait", "discharge_h": "discharge", "delay_h": "delay"}
    for x in rg.itertuples():
        scale = fx / 1e5 if x.key == "dem_usd" else 1.0
        unit = "₹ lakh" if x.key == "dem_usd" else "h"
        lo, mid, hi = x.p10 * scale, x.p50 * scale, x.p90 * scale
        cf = conf.get(cmap.get(x.key, ""), None)
        clo, chi = cf.band(lo, hi) if (cf is not None and cf.ok) else (None, None)
        rows.append({"Quantity": x.quantity.replace("(USD)", f"({unit})"), "P10": lo, "P50": mid, "P90": hi,
                     "Calibrated P10": clo, "Calibrated P90": chi,
                     "Calibration": (f"conformal, {cf.n} voyages, coverage {cf.coverage_raw:.0%} → {cf.coverage_cal:.0%}"
                                     if (cf is not None and cf.ok) else (f"not yet ({cf.message})" if cf is not None else "not logged"))})
    c["table"](pd.DataFrame(rows).style.format({k_: "{:,.1f}" for k_ in ["P10", "P50", "P90", "Calibrated P10", "Calibrated P90"]}, na_rep="-"))
    try:
        from src.ml_inputs import voyage_features
        qm = _qr(c.get("v_bytes"))
        X = voyage_features(c["plan"])
        q = CAL.predict_quantile(qm, X)
        q.loc[q.quantity.str.contains("USD"), ["p10", "p50", "p90"]] *= fx / 1e5
        q["quantity"] = q.quantity.str.replace("(USD)", "(₹ lakh)", regex=False)
        st.markdown("**Cross-check: quantile regression on the voyage history**")
        c["table"](q.rename(columns={"quantity": "Quantity", "p10": "P10", "p50": "P50", "p90": "P90", "held_out_coverage": "Held-out P10–P90 coverage"})
                   .style.format({"P10": "{:,.1f}", "P50": "{:,.1f}", "P90": "{:,.1f}", "Held-out P10–P90 coverage": "{:.0%}"}))
        st.caption(f"Gradient-boosting quantile regression; trained on {qm.n_train} voyages, tested on the latest {qm.n_test} "
                   "(history is SYNTHETIC unless uploaded on History & accuracy). Coverage near 80% = honest band.")
    except Exception as e:
        st.caption(f"Quantile-regression cross-check unavailable: {e}")
    ui.section("Range reliability on settled voyages (conformal)")
    c["table"](pd.DataFrame([dict(quantity=v.label, settled=v.n, ready=v.ok, coverage_before=v.coverage_raw,
                                  coverage_after=v.coverage_cal, adjustment=v.adjust, note=v.message) for v in conf.values()])
               .style.format({"coverage_before": "{:.0%}", "coverage_after": "{:.0%}", "adjustment": "{:+.2f}"}, na_rep="-"))
