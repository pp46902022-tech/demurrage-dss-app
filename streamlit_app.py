"""
Crude Discharge Demurrage Decision-Support Prototype
Run locally:   pip install streamlit pandas numpy scipy scikit-learn matplotlib
               streamlit run app/streamlit_app.py
ALL PARAMETERS ARE SYNTHETIC ASSUMPTIONS - NOT REFINERY DATA.
"""
import copy
import os
import sys
from datetime import date, datetime, time, timedelta

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app_core import (make_plan, ops_from_inputs, risk, driver_contributions, whatif,
                      INTERVENTION_COST, confidence)
from src import assumptions as A
from src.prescriptive import voyage_decision
from src.laytime_engine import ContractTerms, VoyageSOF, Interval, calculate, laytime_statement, CAUSES
from src.ullage_optimizer import Tank, Parcel, UllageCase, optimise, greedy_baseline, demo_case, GRADES
from src.discharge_rate import RateInputs, Pipeline, Crude, calculate as rate_calc
from src.avoidance import voyage_simulator, BERTH_WINDOWS
from src import ml_inputs as ML
from src import history_resampling as HR
from src import tank_readiness as TR
from dataclasses import replace

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


@st.cache_resource(show_spinner="Training delay models on voyage history...")
def load_models(csv_bytes: bytes = None):
    src = (pd.read_csv(__import__("io").BytesIO(csv_bytes)) if csv_bytes
           else pd.read_csv(os.path.join(DATA_DIR, "synthetic_voyages.csv")))
    return ML.train(src), len(src)


@st.cache_data(show_spinner="Running the tank planner in the background...")
def run_projection(tdf_json: str, pdf_json: str, plan_json: str, horizon: int, grade: str, qty: float,
                   arrival_day: int, dem_rate: float, vessel: str, replace_id: str, arrival_hour: float):
    import json
    tdf = pd.read_json(__import__("io").StringIO(tdf_json))
    pdf = pd.read_json(__import__("io").StringIO(pdf_json))
    return TR.project(TR.tanks_from_df(tdf), TR.parcels_from_df(pdf), json.loads(plan_json), horizon,
                      dict(grade=grade, qty_t=qty, arrival_day=arrival_day, dem_rate_usd_day=dem_rate, vessel=vessel),
                      replace_id or None, arrival_hour)


@st.cache_resource(show_spinner="Loading the past-delay database...")
def load_history(v_bytes: bytes = None, e_bytes: bytes = None):
    io = __import__("io")
    v = pd.read_csv(io.BytesIO(v_bytes)) if v_bytes else pd.read_csv(os.path.join(DATA_DIR, "synthetic_voyages.csv"))
    e = pd.read_csv(io.BytesIO(e_bytes)) if e_bytes else pd.read_csv(os.path.join(DATA_DIR, "synthetic_sof_events.csv"))
    return HR.load(v, e), v, e


@st.cache_data(show_spinner="Back-testing on the latest voyages (about a minute)...")
def run_backtest(v_bytes: bytes = None, e_bytes: bytes = None, n_runs: int = 200):
    _, v, e = load_history(v_bytes, e_bytes)
    return HR.backtest(v, e, n_runs)

st.set_page_config(page_title="Demurrage Prevention DSS", layout="wide")
st.title("Crude Discharge - Demurrage Prevention Decision Support")
st.error("PROTOTYPE on SYNTHETIC parameters - illustrative only. Not refinery data. "
         "Contract logic must be reviewed by chartering/legal before operational use.")

# ------------------------------ MODULE 1: VOYAGE INPUT ------------------------------
with st.sidebar:
    st.header("1 · Voyage input")
    vclass = st.selectbox("Vessel class", ["Aframax", "Suezmax"])
    cargo = st.number_input("Cargo quantity (t)", 50_000, 160_000, 95_000 if vclass == "Aframax" else 135_000, 1_000)
    crude = st.selectbox("Crude family", ["HS · Heavy sour", "MS · Medium sour", "LS · Light sweet"],
                         help="Decides which tanks can receive this cargo (no mixing of incompatible crudes).")[:2]
    d = st.date_input("ETA date", datetime(2026, 12, 15))
    tm = st.time_input("ETA time", time(8, 0))
    basis = st.radio("Purchase basis / contract layer", ["FOB", "CFR"], horizontal=True,
                     help="FOB = refinery is charterer (charter-party layer); CFR = purchase-contract layer")
    laytime = st.number_input("Laytime allowed at discharge (h)", 12.0, 96.0, 36.0, 0.5)
    rate = st.number_input("Demurrage rate (USD/day)", 10_000, 150_000, 45_000, 500)
    window = st.checkbox("NOR tender restricted to 06:00-18:00", value=(basis == "FOB"))
    st.subheader("Port & refinery status")
    queue = st.slider("Congestion forecast index (1.0 = normal)", 0.3, 2.5, 1.0, 0.05)
    ready_mode = st.radio("Tank readiness", ["Auto: optimiser's tank plan (recommended)",
                                             "Auto: rule-of-thumb tank plan", "Manual"],
                          help="Auto: worked out from tank levels, the crude plan and expected arrivals by running "
                               "the tank planner in the background (inputs in the Tank ullage optimiser tab). "
                               "Manual: type a probability instead.")
    ready_auto = ready_mode.startswith("Auto")
    ready_manual = None if ready_auto else st.slider("Probability tank space ready on arrival", 0.0, 1.0, 0.70, 0.05)
    vpump = st.number_input("Vessel demonstrated pump rate (t/h)", 2_000, 9_000, int(cargo / 22), 100)
    shore = st.number_input("Shore receiving capacity (t/h)", 2_000, 9_000, 4_000, 100)
    n = st.select_slider("Simulation runs", [300, 600, 1000, 2000], 600)
    st.subheader("Delay odds")
    odds_mode = st.radio("Where the delays in each replay come from",
                         ["Historical resampling, ML-matched (recommended)", "ML-predicted odds",
                          "Fixed assumptions"], index=2,
                         help="Historical resampling: every replay is built from delays that actually happened "
                              "on past visits that resemble this ship (ML similarity). ML-predicted odds: one model "
                              "per delay predicts its odds. Fixed assumptions: the original assumed odds. In all "
                              "three, Monte Carlo replays the visit and the contract engine prices it.")
    use_hist = odds_mode.startswith("Historical")
    use_ml = odds_mode.startswith("ML")
    hist_file = ev_file = None
    vessel_id = ""
    if use_hist or use_ml:
        hist_file = st.file_uploader("Past voyages CSV (optional; default = bundled synthetic history)", type="csv")
    if use_hist:
        ev_file = st.file_uploader("Past delay events CSV (optional; one row per delay)", type="csv")
        vessel_id = st.text_input("Vessel ID (optional)", "",
                                  help="If this ship has called before, its own past pump breakdowns weigh 5x.")

# ---- shared tank-farm inputs (edited in the Tank ullage optimiser tab, read here first) ----
dc_ = demo_case()
TDF0 = pd.DataFrame([dict(id=t.id, cap_t=t.cap_t, heel_t=t.heel_t, inv0_t=t.inv0_t, grade0=t.grade0 or "",
                          maint_from=min(t.maint_days) if t.maint_days else -1,
                          maint_to=max(t.maint_days) if t.maint_days else -1) for t in dc_.tanks])
PDF0 = pd.DataFrame([dict(id=p.id, grade=p.grade, qty_t=p.qty_t, arrival_day=p.arrival_day,
                          dem_rate_usd_day=p.dem_rate_usd_day, vessel=p.vessel) for p in dc_.parcels])
ss = st.session_state
tdf_cur = TR.apply_edits(TDF0, ss.get("tanks"))
pdf_cur = TR.apply_edits(PDF0, ss.get("parcels"))
tank_src = "Tank table (typed in the Tank ullage optimiser tab)"
if ss.get("gauge_file") is not None:
    try:
        g = pd.read_csv(ss["gauge_file"])
        m = dict(zip(g["id"].astype(str), g["inv0_t"].astype(float)))
        tdf_cur["inv0_t"] = [m.get(str(i), v) for i, v in zip(tdf_cur.id, tdf_cur.inv0_t)]
        tank_src = f"Gauging snapshot '{ss['gauge_file'].name}'"
    except Exception:
        st.sidebar.warning("Tank gauging file could not be read (needs columns id, inv0_t); using the tank table.")
horizon_cur = int(ss.get("t_horizon", dc_.days))
pims_df, plan_src = None, "Constant daily rates (Tank ullage optimiser tab)"
if ss.get("pims_file") is not None:
    try:
        pims_df = pd.read_csv(ss["pims_file"]); plan_src = f"Crude plan file '{ss['pims_file'].name}'"
    except Exception:
        st.sidebar.warning("Crude plan file could not be read (needs columns day, LS_tpd, MS_tpd, HS_tpd).")
cdu_plan = TR.plan_from_inputs(horizon_cur, ss.get("t_ls", 4_000), ss.get("t_ms", 8_000), ss.get("t_hs", 4_000), pims_df)
day0 = ss.get("t_day0", date(2026, 12, 4))
match_opts = ["Add it as a new arrival"] + [str(x) for x in pdf_cur.id.dropna()]
ship_match = ss.get("t_ship_match", "P3" if "P3" in match_opts else match_opts[0])
eta_dt = datetime.combine(d, tm)
arr_total_h = (eta_dt - datetime.combine(day0, time(0))).total_seconds() / 3600
arrival_day, arrival_hour = int(arr_total_h // 24), arr_total_h % 24
proj = None
if ready_auto:
    if 0 <= arrival_day < horizon_cur:
        try:
            proj = copy.copy(run_projection(tdf_cur.to_json(), pdf_cur.to_json(), __import__("json").dumps(cdu_plan),
                                            horizon_cur, crude, float(cargo), arrival_day, float(rate),
                                            f"{vclass} (sidebar ship)",
                                            "" if ship_match.startswith("Add") else ship_match, arrival_hour))
            proj.basis = "optimiser" if "optimiser" in ready_mode else "rule"
        except Exception as e:
            st.sidebar.warning(f"Tank planner failed ({e}); using manual readiness 0.70.")
    else:
        st.sidebar.warning("The ETA falls outside the tank planning horizon (Tank ullage optimiser tab); "
                           "using manual readiness 0.70.")
    if proj is None:
        ready_auto, ready_manual = False, 0.70
if proj is not None:
    ullage_tight = proj.waits[proj.basis][1] > 0.25          # "as planned" case needs a wait
    ullage_ready = 1 - proj.chance_of_wait()
    other = "rule" if proj.basis == "optimiser" else "optimiser"
    st.sidebar.caption(f"Auto readiness ({TR.PLANS[proj.basis]}): chance of waiting for tank space "
                       f"{proj.chance_of_wait():.0%}, expected wait {proj.expected_wait():.0f} h. "
                       f"With the {TR.PLANS[other].lower()}: {proj.expected_wait(other):.0f} h. "
                       "Details in the Tank ullage optimiser tab.")
else:
    ullage_ready = ready_manual
    ullage_tight = ready_manual < 0.70
# raw simulator parameter that gives exactly the chosen chance (simulator scales x1.9 if tight, x0.5 if not)
raw_p_manual = (1 - ullage_ready) / (1.9 if ullage_tight else 0.5)
plan = make_plan(vclass, cargo, datetime.combine(d, tm), basis, laytime, rate, window, queue,
                 ullage_tight, vpump)
models, n_hist = None, 0
odds_base = A.BASELINE
if use_ml:
    try:
        models, n_hist = load_models(hist_file.getvalue() if hist_file else None)
        odds_base = ML.apply_to_params(models, plan, A.BASELINE)
    except ValueError as e:
        st.sidebar.error(f"{e}. Falling back to fixed assumptions.")
        use_ml, models = False, None
resampler = None
if use_hist:
    try:
        hdb, _, _ = load_history(hist_file.getvalue() if hist_file else None, ev_file.getvalue() if ev_file else None)
        resampler = HR.prepare(hdb, plan, vessel_id)
        odds_base = replace(A.BASELINE, history=resampler)
    except ValueError as e:
        st.sidebar.error(f"{e}. Falling back to fixed assumptions.")
        use_hist = False
ml_ullage = bool((use_ml and models["ullage_short"].used) or use_hist or proj is not None)
ml_shore = bool((use_ml and models["shore_speed"].used) or use_hist)
if use_hist:
    st.sidebar.caption("Historical mode: shore speed comes from similar past visits, so the shore capacity box "
                       "is not used. Tank space comes from the tank plan when readiness is Auto, otherwise from "
                       "similar past visits. Congestion index, month, cargo and tank situation choose which past "
                       "visits count as similar.")
elif use_ml and models["ullage_short"].used and proj is None:
    st.sidebar.caption("ML mode: the readiness slider is replaced by the ML prediction for tank space.")
if proj is not None:   # tank wait comes from the tank plan in every delay mode
    odds_base = replace(odds_base, tank_projection=proj, p_ullage_not_ready=A.BASELINE.p_ullage_not_ready)

base_p = ops_from_inputs(base=odds_base, ullage_ready_prob=None if ml_ullage else 1 - raw_p_manual,
                         shore_cap_tph=None if ml_shore else shore)
ODDS_NOTE = ("Delays: **resampled from similar past visits** (see the Prediction method & accuracy tab)" if use_hist
             else "Delays: **ML-predicted odds** for this ship (see the Prediction method & accuracy tab)" if use_ml
             else "Delays: **fixed assumptions** (change in the sidebar)")
ODDS_NOTE += (f" · Tank readiness: **auto, {TR.PLANS[proj.basis].lower()}**" if proj is not None
              else f" · Tank readiness: **manual, {ullage_ready:.0%}**")

tab2, tab3, tabA, tab4, tabU, tabR, tab5, tabML = st.tabs(["2 · Risk dashboard", "3 · What-if simulator",
                                  "3b · Demurrage avoidance", "4 · Recommended strategy",
                                  "Tank ullage optimiser", "Discharge rate check", "Laytime calculator (SOF)",
                                  "Prediction method & accuracy"])

# ------------------------------ MODULE 2: RISK DASHBOARD -----------------------------
with tab2:
    st.caption(ODDS_NOTE)
    r = risk(plan, base_p, n)
    c = st.columns(4)
    c[0].metric("Demurrage risk", r["band"])
    c[1].metric("P(demurrage)", f"{r['p_demurrage']:.0%}")
    c[2].metric("Expected demurrage", f"₹{r['e_dem_usd'] * A.INR_PER_USD / 1e5:,.1f} lakh")
    c[3].metric("Expected laytime utilisation", f"{r['e_countable_h'] / laytime:.0%}")
    s = r["samples"]
    c2 = st.columns(4)
    c2[0].metric("Expected turnaround", f"{r['e_turnaround_h']:.1f} h")
    c2[1].metric("Expected countable time", f"{r['e_countable_h']:.1f} h")
    c2[2].metric("Expected time on demurrage", f"{r['e_dem_h']:.1f} h")
    c2[3].metric("Bad case (1 ship in 10 pays more)", f"₹{r['p90_dem_usd'] * A.INR_PER_USD / 1e5:,.1f} lakh")
    st.subheader("Major contributing risk factors")
    dc = driver_contributions(plan, base_p, max(300, n // 2))
    dc["Expected demurrage removed if neutralised (₹ lakh)"] = dc.e_dem_removed_usd * A.INR_PER_USD / 1e5
    st.dataframe(dc.drop(columns="e_dem_removed_usd"), hide_index=True, use_container_width=True)
    st.caption(confidence(s.dem_usd))

# ------------------------------ MODULE 3: WHAT-IF -------------------------------------
with tab3:
    st.write("Change refinery-side levers and compare against the current plan.")
    a, b = st.columns(2)
    with a:
        if proj is not None:
            w_pct = st.slider("Projected tank-space wait removed by early draw-down (%)", 0, 100, 73, 1)
            w_raw = A.BASELINE.p_ullage_not_ready * (1 - w_pct / 100)
            ull_cost = w_pct > 0
        else:
            w_ull = st.slider("Probability tank space ready (after preparation)", 0.0, 1.0, max(ullage_ready, 0.92), 0.01)
            w_raw = (1 - w_ull) / (1.9 if ullage_tight else 0.5)
            ull_cost = w_ull > ullage_ready + 0.05
        w_boost = st.radio("Shore booster pumps deployed", [0, 1, 2], horizontal=True)
        w_pipe = st.checkbox("Pipeline pre-lined & tanks sequenced (fewer changeovers)")
    with b:
        w_berth = st.checkbox("Berth priority / ETA-readiness coordination")
        w_prep = st.checkbox("Pump/hose crew pre-positioned (faster start)")
        w_delay = st.slider("Additional delay to discharge start (h)", 0.0, 12.0, 0.0, 0.5)
    new_p = ops_from_inputs(base=odds_base, ullage_ready_prob=1 - w_raw, boosters=w_boost, shore_cap_tph=shore,
                            pipeline_ready=w_pipe, berth_priority=w_berth, prep_fast=w_prep,
                            extra_start_delay_h=w_delay)
    cost = ((INTERVENTION_COST["ullage"] if ull_cost else 0)
            + w_boost * INTERVENTION_COST["booster_each"] + (INTERVENTION_COST["pipeline"] if w_pipe else 0)
            + (INTERVENTION_COST["prep"] if w_prep else 0))
    st.dataframe(whatif(plan, base_p, new_p, cost, n).round(2), hide_index=True, use_container_width=True)
    if vpump <= shore:
        st.info("Discharge is vessel-limited (vessel pump rate ≤ shore capacity): extra shore boosters add little.")

# ------------------------------ MODULE 4: RECOMMENDATION ------------------------------
with tab4:
    f1, f2 = st.columns(2)
    ull_ok = f1.checkbox("A compatible tank can be drawn down before arrival (segregation OK)", True)
    boost_ok = f2.checkbox("Booster / line available and within pressure limits", True)
    st.caption(ODDS_NOTE)
    boost = dict(shore_cap_multiplier=1.20, changeover_reduction=0.5, p_shore_breakdown=0.08)
    prep = dict(p_ullage_not_ready=min(base_p.p_ullage_not_ready, 0.08))
    options = {"None": base_p, "Ullage prep": replace(base_p, **prep), "Shore boost": replace(base_p, **boost),
               "Ullage prep + Shore boost": replace(base_p, **prep, **boost)}
    dec = voyage_decision(plan, n=n, ullage_feasible=ull_ok, boost_feasible=boost_ok, options=options)
    best = dec[dec.recommended]
    if len(best) and best.option.iloc[0] != "None":
        b = best.iloc[0]
        st.success(f"RECOMMENDED: **{b.option}** - expected net benefit ₹{b.net_inr / 1e5:,.1f} lakh")
        k = st.columns(4)
        k[0].metric("Expected time saved", f"{b.gross_h_saved:.1f} h")
        k[1].metric("Countable time saved", f"{b.countable_h_saved:.1f} h")
        k[2].metric("Expected demurrage avoided", f"₹{b.avoided_inr / 1e5:,.1f} lakh")
        k[3].metric("Additional cost", f"₹{b.cost_inr / 1e5:,.1f} lakh")
    else:
        st.warning("No intervention has a positive expected net benefit and established feasibility - "
                   "recommend NO ACTION (monitor in Stage B).")
    show = dec.copy()
    for col in ["avoided_inr", "cost_inr", "net_inr"]:
        show[col] = show[col] / 1e5
    st.dataframe(show.rename(columns={"avoided_inr": "avoided (₹ lakh)", "cost_inr": "cost (₹ lakh)",
                                      "net_inr": "net (₹ lakh)"}).round(2), hide_index=True, use_container_width=True)
    st.markdown("**Operational constraints checked:** crude segregation/tank compatibility, booster and "
                "line pressure limits, vessel pump capability (faster shore receipt cannot exceed vessel rate), "
                "single-jetty berth sequence.  \n**Assumptions:** synthetic parameters in `src/assumptions.py`; "
                "intervention costs are illustrative; recommend only when net benefit > 0 AND feasible.")

# ------------------------------ LAYTIME CALCULATOR -------------------------------------
with tab5:
    st.write("Enter actual SOF timestamps and delay intervals to produce an auditable laytime statement.")
    c1, c2, c3 = st.columns(3)
    def dt(col, label, default):
        return pd.to_datetime(col.text_input(label, default))
    arr = dt(c1, "Arrived anchorage", "2025-07-14 19:00")
    nor = dt(c1, "NOR tendered", "2025-07-14 20:00")
    fp = dt(c1, "Free pratique", "2025-07-14 21:00")
    af = dt(c2, "All fast", "2025-07-16 00:30")
    dcm = dt(c2, "Discharge commenced", "2025-07-16 03:30")
    dco = dt(c2, "Discharge completed", "2025-07-17 17:30")
    ho = dt(c3, "Hoses disconnected", "2025-07-17 19:30")
    shore_r = c3.checkbox("Shore pressure restriction recorded", True)
    default_iv = pd.DataFrame([
        ["ULLAGE_NOT_READY", "2025-07-15 06:00", "2025-07-15 22:00"],
        ["SHIFTING_ANCH_TO_BERTH", "2025-07-15 22:00", "2025-07-16 00:30"],
        ["SHORE_BREAKDOWN", "2025-07-16 14:00", "2025-07-16 18:00"],
        ["VESSEL_PUMP", "2025-07-16 22:00", "2025-07-17 00:00"],
        ["WEATHER_STORM", "2025-07-17 09:00", "2025-07-17 12:00"]], columns=["cause", "start", "end"])
    ivs = st.data_editor(default_iv, num_rows="dynamic", use_container_width=True,
                         column_config={"cause": st.column_config.SelectboxColumn(options=list(CAUSES))})
    lt = st.number_input("Laytime allowed (h)", 0.0, 200.0, 36.0, 0.5, key="lt2")
    rt = st.number_input("Demurrage rate (USD/day)", 0, 200_000, 48_000, 500, key="rt2")
    layer = st.radio("Contract layer", ["CHARTER_PARTY", "SALE_CONTRACT"], horizontal=True)
    shift_rule = st.radio("Shifting while on demurrage", ["COUNT", "EXCLUDE"], horizontal=True)
    if st.button("Calculate laytime statement"):
        sof = VoyageSOF("USER-SOF", cargo, arr, nor, fp, af, dcm, dco, ho,
                        [Interval(r.cause, pd.to_datetime(r.start), pd.to_datetime(r.end)) for r in ivs.itertuples()],
                        shore_pressure_restricted=shore_r)
        res = calculate(sof, ContractTerms(layer=layer, laytime_allowed_h=lt, demurrage_rate_usd_day=rt,
                                           nor_tender_window=(6, 18) if window else None,
                                           shifting_on_demurrage=shift_rule))
        st.code(laytime_statement(res))
        st.dataframe(res.segments, use_container_width=True)


# ------------------------------ DEMURRAGE AVOIDANCE SIMULATOR ---------------------------
with tabA:
    st.write("Answer management's what-if questions in money for THIS voyage. Each lever is simulated "
             "through the contract engine, alone and combined.")
    a1, a2 = st.columns(2)
    with a1:
        lv_ull = st.slider("Ullage readiness improves by (hours)", 0.0, 24.0, 4.0, 1.0)
        lv_shore = st.slider("Shore receipt increases by (t/h)", 0, 1500, 500, 50)
    with a2:
        lv_win = st.selectbox("Berth window", list(BERTH_WINDOWS))
        lv_sw = st.checkbox("Tank switching completed before arrival", True)
        lv_disp = st.number_input("Waiting displaced onto another vessel by re-sequencing (₹)", 0, 5_000_000, 0, 50_000)
    av = voyage_simulator(plan, ullage_h=lv_ull, shore_tph=lv_shore, berth_window=lv_win, tank_switch=lv_sw,
                          displaced_inr=lv_disp, base=base_p, n=n)
    show = av.copy()
    for col in ["avoided_inr", "cost_inr", "net_inr"]:
        show[col] = show[col] / 1e5
    st.dataframe(show.rename(columns={"avoided_inr": "demurrage avoided (₹ lakh)", "cost_inr": "lever cost (₹ lakh)",
                                      "net_inr": "net (₹ lakh)", "e_dem_usd": "E[demurrage] USD"}).round(2),
                 hide_index=True, use_container_width=True)
    st.caption(f"Overlap between levers: ₹{av.attrs['interaction_inr'] / 1e5:,.1f} lakh (negative = levers remove the same hours). "
               "Berth window: a demurrage saving needs the window changed BEFORE NOR (ETA/laycan re-nomination or berth "
               "re-sequencing). Under a Virtual Arrival clause laytime runs from the virtual arrival time, so slow steaming "
               "saves fuel, not demurrage.")

# ------------------------------ TANK ULLAGE OPTIMISER ----------------------------------
with tabU:
    st.write("Recommend which tanks receive which parcels, and when, given inventory, arrivals, capacities, "
             "compatibility, the CDU crude schedule and tank maintenance. Compared with a greedy FIFO plan. "
             "The same inputs drive the **automatic tank readiness** for the ship in the sidebar.")
    c0 = st.columns(3)
    c0[0].date_input("Tank data as of (day 0)", value=date(2026, 12, 4), key="t_day0",
                     help="Day 0 of the plan. The sidebar ship's arrival day is counted from here.")
    c0[1].selectbox("Which listed arrival is the sidebar ship?", match_opts,
                    index=match_opts.index(ship_match) if ship_match in match_opts else 0, key="t_ship_match",
                    help="Its tonnes, crude family and penalty rate are taken from the sidebar; its arrival "
                         "day from the sidebar ETA.")
    c0[2].number_input("Horizon (days)", 7, 45, dc_.days, key="t_horizon")

    st.subheader("Tanks")
    st.data_editor(TDF0, num_rows="dynamic", use_container_width=True, key="tanks")
    st.file_uploader("Tank gauging snapshot (optional CSV: id, inv0_t) - overrides the stock column",
                     type="csv", key="gauge_file")
    st.subheader("Expected arrivals")
    st.data_editor(PDF0, num_rows="dynamic", use_container_width=True, key="parcels")
    c1, c2, c3 = st.columns(3)
    c1.number_input("CDU plan LS (t/day)", 0, 40_000, 4_000, 500, key="t_ls")
    c2.number_input("CDU plan MS (t/day)", 0, 40_000, 8_000, 500, key="t_ms")
    c3.number_input("CDU plan HS (t/day)", 0, 40_000, 4_000, 500, key="t_hs")
    st.file_uploader("Crude plan by day, e.g. from PIMS / CDU schedule (optional CSV: day, LS_tpd, MS_tpd, HS_tpd) "
                     "- overrides the constant rates for the days it covers", type="csv", key="pims_file")

    st.subheader("Automatic tank readiness for the sidebar ship")
    st.caption(f"Tank levels: {tank_src} · Crude plan: {plan_src} · Sidebar ship arrives on day {arrival_day} "
               f"at {arrival_hour:04.1f} h ({crude}, {cargo:,.0f} t) · Matched to: {ship_match}")
    if proj is not None:
        k = st.columns(4)
        k[0].metric("Chance of waiting (optimiser plan)", f"{proj.chance_of_wait('optimiser'):.0%}")
        k[1].metric("Expected wait (optimiser plan)", f"{proj.expected_wait('optimiser'):.0f} h")
        k[2].metric("Chance of waiting (rule of thumb)", f"{proj.chance_of_wait('rule'):.0%}")
        k[3].metric("Expected wait (rule of thumb)", f"{proj.expected_wait('rule'):.0f} h")
        st.dataframe(proj.table, hide_index=True, use_container_width=True)
        st.caption(f"The simulation uses the **{TR.PLANS[proj.basis].lower()}** (sidebar). The gap between the two "
                   "plans is the value of following the optimiser. Each replay picks one of the three draw-rate "
                   "cases (25/50/25). Planning is in whole days; an hourly view of the 48 h around arrival is the "
                   "next step.")
        if proj.note:
            st.warning(proj.note)
    else:
        st.info("Tank readiness is set manually in the sidebar. Choose an Auto option there to use these inputs.")

    if st.button("Optimise tank allocation"):
        tanks = TR.tanks_from_df(tdf_cur)
        parcels = TR.parcels_from_df(pdf_cur)
        case = UllageCase(tanks, parcels, cdu_plan, int(horizon_cur))
        g, o = greedy_baseline(case), optimise(case)
        cmpd = pd.DataFrame([{"Plan": "Greedy FIFO", **g["summary"]}, {"Plan": "Ullage MILP", **o["summary"]}])
        for col in ["demurrage_inr", "total_cost_inr"]:
            cmpd[col] = cmpd[col] / 1e5
        st.dataframe(cmpd.rename(columns={"demurrage_inr": "demurrage (₹ lakh)", "total_cost_inr": "total cost (₹ lakh)"}),
                     hide_index=True, use_container_width=True)
        st.subheader("Recommended allocation"); st.dataframe(o["alloc"], hide_index=True, use_container_width=True)
        st.write("Tank designations:", o["designation"])
        st.subheader("Planned tank inventory (t)"); st.line_chart(o["inventory"])

# ------------------------------ DISCHARGE RATE CHECK ----------------------------------
with tabR:
    st.write("Required discharge rate = cargo ÷ available discharge time, compared with vessel pumps, "
             "pipeline hydraulics and tank fill limits - before the vessel arrives.")
    r1, r2, r3 = st.columns(3)
    with r1:
        wait = st.number_input("Expected countable wait before all fast (h)", 0.0, 96.0, 8.0, 0.5)
        tanks_n = st.number_input("Receiving tanks for this parcel", 1, 6, 3 if cargo > 90_000 else 2)
        chg = st.number_input("Stoppage per tank changeover (h)", 0.0, 6.0, 1.25, 0.25)
        other = st.number_input("Other expected stoppages (h)", 0.0, 24.0, 1.0, 0.5)
    with r2:
        diam = st.number_input("Pipeline inner diameter (m)", 0.2, 1.5, 0.762, 0.01)
        length = st.number_input("Pipeline length (m)", 100.0, 20_000.0, 4_500.0, 100.0)
        pmax = st.number_input("Max manifold pressure (bar)", 2.0, 15.0, 7.0, 0.5)
        head = st.number_input("Static head to tank (m)", 0.0, 80.0, 25.0, 1.0)
    with r3:
        dens = st.number_input("Crude density (kg/m³)", 750.0, 1000.0, 860.0, 5.0)
        visc = st.number_input("Viscosity at line temperature (cSt)", 1.0, 500.0, 12.0, 1.0)
        tfill = st.number_input("Max fill rate per tank (t/h)", 500.0, 10_000.0, 3_000.0, 100.0)
        tpar = st.number_input("Tanks receiving in parallel", 1, 4, 2)
        boost = st.number_input("Shore booster capacity added (t/h)", 0.0, 5_000.0, 0.0, 100.0)
    out = rate_calc(RateInputs(cargo_t=cargo, laytime_allowed_h=laytime, expected_countable_wait_h=wait,
                               receiving_tanks=int(tanks_n), changeover_h=chg, other_stoppage_h=other,
                               vessel_pump_tph=vpump, tank_max_fill_tph=tfill, tanks_in_parallel=int(tpar),
                               booster_tph=boost, demurrage_rate_usd_day=rate),
                    Pipeline(inner_diameter_m=diam, length_m=length, static_head_m=head, max_manifold_pressure_bar=pmax),
                    Crude(density_kg_m3=dens, viscosity_cst=visc))
    k = st.columns(4)
    k[0].metric("Required rate", f"{out['required_tph']:,.0f} t/h")
    k[1].metric("Achievable rate", f"{out['achievable_tph']:,.0f} t/h")
    k[2].metric("Status", out["status"])
    k[3].metric("Expected demurrage if unchanged", f"₹{out['expected_demurrage_usd'] * A.INR_PER_USD / 1e5:,.1f} lakh")
    st.dataframe(out["chain"], hide_index=True, use_container_width=True)
    st.caption(f"Bottleneck: {out['bottleneck']}. Extra capacity needed: {out['extra_capacity_needed_tph']:,.0f} t/h. "
               f"Pipeline velocity at limit {out['pipeline']['velocity_ms']:.2f} m/s (check against the terminal's "
               f"velocity and static-electricity limits). Engineering defaults are illustrative.")


# ------------------------------ PREDICTION METHOD & ACCURACY ------------------------
with tabML:
    st.markdown("**How a forecast is built:** past-delay database -> ML picks the past visits that resemble this "
                "ship -> 600 replays built from real delays -> this ship's cargo, pumps and contract -> contract "
                "engine -> rupees -> decision. ML is never used for the contract rules or the decision rule.")
    st.caption(ODDS_NOTE)
    v_b = hist_file.getvalue() if hist_file else None
    e_b = ev_file.getvalue() if ev_file else None

    st.subheader("1 · Historical resampling, ML-matched")
    st.write("Each replay takes the **waiting delays as one package** from a single similar past visit (berth "
             "busy, tank space, customs and weather tend to happen together), and **mixes the at-berth "
             "stoppages** (tank-switch times, breakdowns, storms, strikes) from different similar visits. "
             "Similarity is learned by weighted nearest neighbours: every past visit keeps a weight, closer visits "
             "count more, recent years count more, and the pool is never allowed to shrink below about 30 "
             "visits' worth of weight.")
    try:
        hdb_show, _, _ = load_history(v_b, e_b)
        R_show = resampler or HR.prepare(hdb_show, plan, vessel_id)
        st.dataframe(HR.pool_table(R_show), hide_index=True, use_container_width=True)
        st.write("Past visits that most resemble this ship (waiting package):")
        st.dataframe(HR.similar_visits(R_show, 10), hide_index=True, use_container_width=True)
    except ValueError as e:
        st.error(str(e))

    st.subheader("2 · ML-predicted odds (alternative)")
    try:
        m_all, n_all = (models, n_hist) if (use_ml and models) else load_models(v_b)
        st.dataframe(ML.summary_table(m_all, plan, ops_from_inputs(ullage_ready_prob=1 - raw_p_manual, shore_cap_tph=shore)),
                     hide_index=True, use_container_width=True)
        with st.expander("How well each odds model predicted the latest voyages"):
            st.dataframe(ML.test_table(m_all), hide_index=True, use_container_width=True)
    except ValueError as e:
        st.error(str(e))

    st.subheader("3 · Back-test: which method predicts later ships best?")
    st.write("For each of the latest third of voyages, the app forecasts using **only earlier voyages**, then "
             "compares with what actually happened. Lower scores are better. Keep a method only if it beats the "
             "naive average.")
    if st.button("Run back-test"):
        summ, detail = run_backtest(v_b, e_b, 200)
        st.dataframe(summ, hide_index=True, use_container_width=True)
        with st.expander("Ship-by-ship forecasts vs actual"):
            st.dataframe(detail, hide_index=True, use_container_width=True)
        st.caption("Brier score: average squared gap between the forecast chance and what happened (0 = perfect). "
                   "On the bundled synthetic history the fixed assumptions are the data's own generator, so they "
                   "are expected to score about as well as resampling; real timesheets are needed to tell the "
                   "methods apart.")

    st.subheader("4 · Keep a forecast log")
    log = pd.DataFrame([{
        "forecast_made": datetime.now().strftime("%Y-%m-%d %H:%M"), "vessel_id": vessel_id or "(not entered)",
        "vessel_class": vclass, "eta": datetime.combine(d, tm).strftime("%Y-%m-%d %H:%M"), "cargo_t": cargo,
        "method": odds_mode, "p_demurrage": round(r["p_demurrage"], 3),
        "expected_demurrage_inr_lakh": round(r["e_dem_usd"] * A.INR_PER_USD / 1e5, 2),
        "bad_case_inr_lakh": round(r["p90_dem_usd"] * A.INR_PER_USD / 1e5, 2),
        "actual_demurrage_inr_lakh": "", "notes": ""}])
    st.dataframe(log, hide_index=True, use_container_width=True)
    st.download_button("Download this forecast (CSV)", log.to_csv(index=False), "forecast_log_row.csv", "text/csv")
    st.caption("Append each row to one log file and fill in the actual penalty after the ship sails. Comparing "
               "predicted with actual is how accuracy is measured and improved (point 6 below).")

    st.subheader("5 · Best ways to improve accuracy, most important first")
    st.markdown("""
1. **Clean data.** Tag every delay in every past timesheet with a consistent cause code and start and end times. This matters more than any clever model. *In this app: upload the past voyages and past delay events files above.*
2. **Better early information:** live berth line-up and ship tracking (AIS), tank gauging and the processing plan, weather forecasts, each ship's past pumping record, and ETA updates. A prediction can only use what is known 48 hours ahead. *In this app: congestion index, ullage view, month, cargo and vessel ID drive the matching; live feeds are the next step.*
3. **Re-forecast as the ship approaches:** at 48 hours, 24 hours, when the ready notice arrives, and at berthing. Accuracy rises as uncertainty shrinks. *In this app: update the sidebar and re-run at each stage; save each forecast in the log.*
4. **Calculate what can be calculated.** Pumping time and contract rules are worked out exactly, not predicted. Only the genuinely uncertain delays are predicted. *In this app: the contract engine and pumping arithmetic are exact; only delays are resampled.*
5. **Test honestly on later ships.** Check that a "60% chance" really means about 6 in 10 such ships pay a penalty. Measure the error in rupees, and keep a method only if it beats a simple average. *In this app: the back-test above.*
6. **Close the loop.** After every ship, record predicted versus actual. Retrain every few months, and watch for changes such as a new berth or new pumps that make old data outdated. *In this app: the forecast log above; recent years already weigh more (half-life 2 years).*
""")
    st.warning("All bundled history is SYNTHETIC. It demonstrates the method, not real accuracy. Breakdowns and "
               "sudden storms can never be predicted precisely; the goal is honest odds and ranges that lead to "
               "the right decision.")
    with st.expander("Columns the history files need"):
        st.write("**Past voyages:** " + ", ".join(sorted(set(HR.VOYAGE_COLUMNS) | set(ML.REQUIRED_COLUMNS))))
        st.write("**Past delay events:** " + ", ".join(HR.EVENT_COLUMNS) +
                 " (cause codes as in the Laytime calculator, e.g. TANK_CHANGEOVER, SHORE_BREAKDOWN, VESSEL_PUMP, "
                 "WEATHER_STORM, STRIKE)")
        st.caption("For the back-test, past voyages also need: revised_eta, contract_layer, laytime_allowed_h, "
                   "demurrage_rate_usd_day, nor_tender_window, vessel_pump_rate_tph, overrun_flag, "
                   "demurrage_validated_usd. Same names as data/synthetic_voyages.csv.")
