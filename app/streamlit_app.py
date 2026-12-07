"""
Crude Discharge Demurrage Decision-Support Prototype
Run locally:   pip install streamlit pandas numpy scipy scikit-learn matplotlib
               streamlit run app/streamlit_app.py
ALL PARAMETERS ARE SYNTHETIC ASSUMPTIONS - NOT REFINERY DATA.
"""
import os
import sys
from datetime import datetime, time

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

st.set_page_config(page_title="Demurrage Prevention DSS", layout="wide")
st.title("Crude Discharge - Demurrage Prevention Decision Support")
st.error("PROTOTYPE on SYNTHETIC parameters - illustrative only. Not refinery data. "
         "Contract logic must be reviewed by chartering/legal before operational use.")

# ------------------------------ MODULE 1: VOYAGE INPUT ------------------------------
with st.sidebar:
    st.header("1 · Voyage input")
    vclass = st.selectbox("Vessel class", ["Aframax", "Suezmax"])
    cargo = st.number_input("Cargo quantity (t)", 50_000, 160_000, 95_000 if vclass == "Aframax" else 135_000, 1_000)
    d = st.date_input("ETA date", datetime(2026, 12, 15))
    tm = st.time_input("ETA time", time(8, 0))
    basis = st.radio("Purchase basis / contract layer", ["FOB", "CFR"], horizontal=True,
                     help="FOB = refinery is charterer (charter-party layer); CFR = purchase-contract layer")
    laytime = st.number_input("Laytime allowed at discharge (h)", 12.0, 96.0, 36.0, 0.5)
    rate = st.number_input("Demurrage rate (USD/day)", 10_000, 150_000, 45_000, 500)
    window = st.checkbox("NOR tender restricted to 06:00-18:00", value=(basis == "FOB"))
    st.subheader("Port & refinery status")
    queue = st.slider("Congestion forecast index (1.0 = normal)", 0.3, 2.5, 1.0, 0.05)
    ullage_tight = st.checkbox("Planner flags ullage as tight on arrival", False)
    ullage_ready = st.slider("Probability ullage ready on arrival", 0.0, 1.0, 0.70, 0.05)
    vpump = st.number_input("Vessel demonstrated pump rate (t/h)", 2_000, 9_000, int(cargo / 22), 100)
    shore = st.number_input("Shore receiving capacity (t/h)", 2_000, 9_000, 4_000, 100)
    n = st.select_slider("Simulation runs", [300, 600, 1000, 2000], 600)

plan = make_plan(vclass, cargo, datetime.combine(d, tm), basis, laytime, rate, window, queue,
                 ullage_tight, vpump)
base_p = ops_from_inputs(ullage_ready_prob=ullage_ready, shore_cap_tph=shore)

tab2, tab3, tabA, tab4, tabU, tabR, tab5 = st.tabs(["2 · Risk dashboard", "3 · What-if simulator",
                                  "3b · Demurrage avoidance", "4 · Recommended strategy",
                                  "Tank ullage optimiser", "Discharge rate check", "Laytime calculator (SOF)"])

# ------------------------------ MODULE 2: RISK DASHBOARD -----------------------------
with tab2:
    r = risk(plan, base_p, n)
    c = st.columns(4)
    c[0].metric("Demurrage risk", r["band"])
    c[1].metric("P(demurrage)", f"{r['p_demurrage']:.0%}")
    c[2].metric("Expected demurrage", f"₹{r['e_dem_usd'] * A.INR_PER_USD / 1e5:,.1f} lakh")
    c[3].metric("Expected laytime utilisation", f"{r['e_countable_h'] / laytime:.0%}")
    s = r["samples"]
    c2 = st.columns(3)
    c2[0].metric("Expected turnaround", f"{r['e_turnaround_h']:.1f} h")
    c2[1].metric("Expected countable time", f"{r['e_countable_h']:.1f} h")
    c2[2].metric("Expected time on demurrage", f"{r['e_dem_h']:.1f} h")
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
        w_ull = st.slider("Ullage ready probability (after preparation)", 0.0, 1.0, max(ullage_ready, 0.92), 0.01)
        w_boost = st.radio("Shore booster pumps deployed", [0, 1, 2], horizontal=True)
        w_pipe = st.checkbox("Pipeline pre-lined & tanks sequenced (fewer changeovers)")
    with b:
        w_berth = st.checkbox("Berth priority / ETA-readiness coordination")
        w_prep = st.checkbox("Pump/hose crew pre-positioned (faster start)")
        w_delay = st.slider("Additional delay to discharge start (h)", 0.0, 12.0, 0.0, 0.5)
    new_p = ops_from_inputs(ullage_ready_prob=w_ull, boosters=w_boost, shore_cap_tph=shore,
                            pipeline_ready=w_pipe, berth_priority=w_berth, prep_fast=w_prep,
                            extra_start_delay_h=w_delay)
    cost = ((INTERVENTION_COST["ullage"] if w_ull > ullage_ready + 0.05 else 0)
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
    dec = voyage_decision(plan, n=n, ullage_feasible=ull_ok, boost_feasible=boost_ok)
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
             "compatibility, the CDU crude schedule and tank maintenance. Compared with a greedy FIFO plan.")
    dc_ = demo_case()
    tdf = pd.DataFrame([dict(id=t.id, cap_t=t.cap_t, heel_t=t.heel_t, inv0_t=t.inv0_t, grade0=t.grade0 or "",
                             maint_from=min(t.maint_days) if t.maint_days else -1,
                             maint_to=max(t.maint_days) if t.maint_days else -1) for t in dc_.tanks])
    pdf = pd.DataFrame([dict(id=p.id, grade=p.grade, qty_t=p.qty_t, arrival_day=p.arrival_day,
                             dem_rate_usd_day=p.dem_rate_usd_day, vessel=p.vessel) for p in dc_.parcels])
    st.subheader("Tanks"); tdf = st.data_editor(tdf, num_rows="dynamic", use_container_width=True, key="tanks")
    st.subheader("Expected arrivals"); pdf = st.data_editor(pdf, num_rows="dynamic", use_container_width=True, key="parcels")
    c1, c2, c3, c4 = st.columns(4)
    horizon = c1.number_input("Horizon (days)", 7, 45, dc_.days)
    ls = c2.number_input("CDU plan LS (t/day)", 0, 40_000, 4_000, 500)
    ms = c3.number_input("CDU plan MS (t/day)", 0, 40_000, 8_000, 500)
    hs = c4.number_input("CDU plan HS (t/day)", 0, 40_000, 4_000, 500)
    if st.button("Optimise tank allocation"):
        tanks = [Tank(r.id, float(r.cap_t), float(r.heel_t), float(r.inv0_t), (r.grade0 or None),
                      set(range(int(r.maint_from), int(r.maint_to) + 1)) if r.maint_from >= 0 else set())
                 for r in tdf.itertuples()]
        parcels = [Parcel(r.id, r.grade, float(r.qty_t), int(r.arrival_day), float(r.dem_rate_usd_day), r.vessel)
                   for r in pdf.itertuples()]
        case = UllageCase(tanks, parcels, {"LS": [ls] * horizon, "MS": [ms] * horizon, "HS": [hs] * horizon}, int(horizon))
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
