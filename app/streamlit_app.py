"""
Crude Demurrage Decision Support System (DSS) - v2.0.0
Run locally:   pip install -r requirements.txt
               streamlit run app/streamlit_app.py
ALL BUNDLED DATA AND PARAMETERS ARE SYNTHETIC ASSUMPTIONS - NOT REFINERY DATA.

Architecture: this file is the user interface only. Calculations live in src/ (contract engine,
simulator, optimisers, analytics) and app/app_core.py. Only the screen that is open is computed;
simulation results are cached by their full set of inputs (src/prescriptive.mc_risk).
"""
import copy
import io
import json
import os
import sys
from dataclasses import replace
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import importlib  # noqa: E402
import src as _src_pkg  # noqa: E402
if getattr(_src_pkg, "APP_VERSION", None) != "2.5.0":        # stale calculation modules after an update: reload in order
    for _m in ["src", "src.assumptions", "src.laytime_engine", "src.voyage_model", "src.history_resampling",
               "src.prescriptive", "src.predictive", "src.ml_inputs", "src.discharge_rate", "src.ullage_optimizer",
               "src.tank_readiness", "src.live_feeds", "src.forecast_log", "app_core"]:
        if _m in sys.modules:
            importlib.reload(sys.modules[_m])
    st.cache_data.clear()
    st.cache_resource.clear()
from app_core import (make_plan, ops_from_inputs, risk, driver_contributions, whatif, decide, sensitivity,
                      INTERVENTION_COST, confidence, validate_sof)
from perf import Perf
import marine_page  # noqa: E402  (also reloads stale src.marine modules after an update)
if getattr(marine_page, "APP_VERSION", None) != "2.5.0":     # server kept an older copy of this page module
    marine_page = importlib.reload(marine_page)
import ops_pages  # noqa: E402
if getattr(ops_pages, "APP_VERSION", None) != "2.5.0":
    ops_pages = importlib.reload(ops_pages)
import ui
from src import assumptions as A
from src import history_analytics as HA
from src import history_resampling as HR
from src import ml_inputs as ML
from src import alerts as AL
from src import contract_store as CS
from src import cp_extract as CX
from src import forecast_log as FL
from src import sap_export as SAP
from src import live_feeds as LF
from src import tank_readiness as TR
from src.avoidance import voyage_simulator, BERTH_WINDOWS, LEVER_COST_INR, make_params, lever_cost
from src.discharge_rate import RateInputs, Pipeline, Crude, calculate as rate_calc
from src.laytime_engine import ContractTerms, VoyageSOF, Interval, calculate, laytime_statement, CAUSES, CLAUSE_NOTE
from src.prescriptive import MC_STATS, mc_risk
from src.ullage_optimizer import UllageCase, optimise, greedy_baseline, demo_case, GRADES, GRADE_NAME

VERSION, RELEASE = "2.5.0", "2026-12-24"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTRACT_PATH = CS.default_path(ROOT)
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")
FX = A.INR_PER_USD
BERTH_COORD_PER_SHIP = A.INTERVENTION_COSTS["S4 Arrival & berth coordination"]["annual_fixed"] / A.VOYAGES_PER_YEAR_BASE

perf = Perf()
_hits0, _miss0 = MC_STATS["hits"], MC_STATS["misses"]
st.set_page_config(page_title="Crude Demurrage DSS", page_icon="⛽", layout="wide")
ui.inject_css()


# ======================================================================== cached loaders
@st.cache_resource(show_spinner="Training delay models on voyage history...")
def load_models(csv_bytes: bytes = None):
    src = (pd.read_csv(io.BytesIO(csv_bytes)) if csv_bytes
           else pd.read_csv(os.path.join(DATA_DIR, "synthetic_voyages.csv")))
    return ML.train(src), len(src)


@st.cache_data(show_spinner="Running the tank planner in the background...")
def run_projection(tdf_json: str, pdf_json: str, plan_json: str, horizon: int, grade: str, qty: float,
                   arrival_day: int, dem_rate: float, vessel: str, replace_id: str, arrival_hour: float):
    tdf = pd.read_json(io.StringIO(tdf_json))
    pdf = pd.read_json(io.StringIO(pdf_json))
    return TR.project(TR.tanks_from_df(tdf), TR.parcels_from_df(pdf), json.loads(plan_json), horizon,
                      dict(grade=grade, qty_t=qty, arrival_day=arrival_day, dem_rate_usd_day=dem_rate, vessel=vessel),
                      replace_id or None, arrival_hour)


@st.cache_data(show_spinner="Optimising the tank plan...")
def run_full_plan(tdf_json: str, pdf_json: str, plan_json: str, horizon: int):
    import time as _t
    tdf = pd.read_json(io.StringIO(tdf_json))
    pdf = pd.read_json(io.StringIO(pdf_json))
    case = UllageCase(TR.tanks_from_df(tdf), TR.parcels_from_df(pdf), json.loads(plan_json), int(horizon))
    t0 = _t.perf_counter()
    o = optimise(case)
    t1 = _t.perf_counter()
    g = greedy_baseline(case)
    return dict(milp=o, greedy=g, solve_s=t1 - t0)


@st.cache_resource(show_spinner="Loading the past-delay database...")
def load_history(v_bytes: bytes = None, e_bytes: bytes = None):
    v = pd.read_csv(io.BytesIO(v_bytes)) if v_bytes else pd.read_csv(os.path.join(DATA_DIR, "synthetic_voyages.csv"))
    e = pd.read_csv(io.BytesIO(e_bytes)) if e_bytes else pd.read_csv(os.path.join(DATA_DIR, "synthetic_sof_events.csv"))
    return HR.load(v, e), v, e


@st.cache_data(show_spinner="Re-checking every past voyage through the contract engine...")
def history_bundle(v_bytes: bytes = None, e_bytes: bytes = None, ctrl_json: str = "{}"):
    _, v, e = load_history(v_bytes, e_bytes)
    vv, seg, problems = HA.recompute(v, e)
    a = HA.attribution(vv, seg, json.loads(ctrl_json))
    return vv, a, problems


@st.cache_data(show_spinner="Back-testing on the latest voyages (about a minute)...")
def run_backtest(v_bytes: bytes = None, e_bytes: bytes = None, n_runs: int = 200):
    _, v, e = load_history(v_bytes, e_bytes)
    return HR.backtest(v, e, n_runs)


@st.cache_data
def precomputed():
    out = {}
    for f in ("results.json", "enhancements.json"):
        p = os.path.join(OUT_DIR, f)
        if os.path.exists(p):
            with open(p) as fh:
                out.update(json.load(fh))
    return out


# ======================================================================== live feeds (v2.3.0)
PORT_UTC_OFFSET = timedelta(hours=5, minutes=30)      # Asia/Kolkata: AIS times are UTC, app times are port local time
st.session_state.setdefault("eta_d", date(2026, 12, 15))
st.session_state.setdefault("eta_t", time(8, 0))


@st.cache_data(ttl=900, show_spinner=False)
def plant_gauging():
    return LF.gauging(datetime.utcnow())


@st.cache_data(ttl=900, show_spinner=False)
def plant_plan(day0: date):
    return LF.crude_plan(day0)


def _apply_eta(eta_local: datetime):
    st.session_state["eta_d"], st.session_state["eta_t"] = eta_local.date(), eta_local.time().replace(second=0, microsecond=0)


def live_eta_box():
    """Live AIS position and ETA of the incoming ship (sidebar, above the ETA inputs)."""
    ss_ = st.session_state
    mmsi = st.text_input("MMSI / IMO for live tracking (optional)", key="v_mmsi",
                         help="Looks the ship up in the AIS positions loaded on Jawahar Dweep > Data sources & setup, "
                              "or fetches it from AISStream when an AISSTREAM_API_KEY is configured.")
    if not mmsi.strip():
        return
    from src.marine import ais as AIS
    adapter = AIS.AISStreamAdapter()
    ok, why = adapter.available()
    if st.button("Fetch this ship's position now", disabled=not ok, key="v_fetch",
                 help=why if not ok else "Listens to AISStream for 30 s for this MMSI anywhere in the world."):
        res = adapter.fetch_vessel(mmsi, 30)
        if res.ok:
            prev = ss_.get("live_ship_ais")
            ss_["live_ship_ais"] = pd.concat([prev, res.data]) if prev is not None else res.data
        else:
            st.caption(f"⛔ {res.message}")
    frames = [x for x in (ss_.get("jd_ais"), ss_.get("live_ship_ais")) if x is not None and len(x)]
    ais_all = pd.concat(frames, ignore_index=True) if frames else None
    pos = LF.incoming_ship(ais_all, mmsi, datetime.utcnow(), ss_.get("jd_geofences"))
    if not pos.found:
        st.caption(f"📡 {pos.message}. ETA below is typed.")
        return
    age = f"{pos.age_min / 60:,.1f} h ago" if np.isfinite(pos.age_min) else "time unknown"
    where = f"{pos.lat:.3f}, {pos.lon:.3f}" if np.isfinite(pos.lat) else "no position"
    st.caption(f"📡 **{pos.name or pos.mmsi}** · {pos.freshness} · last report {age} · {where} · "
               f"{pos.sog_kn:.1f} kn · to '{pos.destination or '-'}' · source {pos.source}")
    if pos.message:
        st.caption(f"⚠️ {pos.message}")
    if pos.eta is None:
        st.caption("No usable ETA in the AIS data (no reported ETA, and no verified anchorage geofence to measure "
                   "distance). ETA below is typed.")
        return
    eta_local = pos.eta + PORT_UTC_OFFSET
    st.caption(f"AIS ETA: **{eta_local:%d %b %Y %H:%M}** port time ({pos.eta_basis}).")
    follow = st.checkbox("Keep the ETA in step with AIS", value=pos.freshness == "FRESH", key="v_follow",
                         disabled=pos.freshness != "FRESH",
                         help="Only for a FRESH position. A stale position is never applied automatically.")
    if follow and pos.freshness == "FRESH":
        _apply_eta(eta_local)
    else:
        st.button("Use this ETA", key="v_use_eta", on_click=_apply_eta, args=(eta_local,))


# ======================================================================== sidebar inputs
SECTIONS = {"jd": "⚓ Jawahar Dweep congestion", "overview": "📊 Overview", "risk": "🎯 Next-ship risk", "whatif": "🔧 What-if",
            "avoid": "💰 Fix values", "recommend": "✅ Recommendation", "tanks": "🛢️ Tank plan",
            "rate": "⏱️ Discharge rate", "laytime": "🧾 Laytime & bill check", "history": "📈 History & accuracy",
            "log": "📒 Forecast log", "ready": "🎯 Voyage readiness", "alerts": "🔔 Alerts", "clock": "⏱️ Demurrage clock",
            "contract": "📄 Contract intelligence", "calib": "🎚️ Calibration"}
SECTION_KEYS = list(SECTIONS)

with perf.stage("inputs"):
    with st.sidebar:
        st.markdown(f"### Incoming ship")
        st.caption("Enter the ship once; every screen uses these values.")
        with st.expander("🚢 Vessel and cargo", expanded=True):
            vessel_name = st.text_input("Ship name", "", key="v_name", placeholder="e.g. M.T. Example Spirit",
                                        help="Shown on every screen, in alerts, the forecast log and exports.")
            vclass = st.selectbox("Vessel class", ["Aframax", "Suezmax"],
                                  help="Aframax ≈ 80,000–120,000 t cargo; Suezmax ≈ 120,000–160,000 t.")
            cargo = st.number_input("Cargo quantity (t)", 50_000, 160_000, 95_000 if vclass == "Aframax" else 135_000, 1_000)
            crude = st.selectbox("Crude family", ["HS · Heavy sour", "MS · Medium sour", "LS · Light sweet"],
                                 help="Decides which tanks can receive this cargo (incompatible crudes are never mixed).")[:2]
            live_eta_box()
            d = st.date_input("ETA date", key="eta_d")
            tm = st.time_input("ETA time", key="eta_t")
            vpump = st.number_input("Ship's demonstrated pump rate (t/h)", 2_000, 9_000, int(cargo / 22), 100,
                                    help="From the ship's questionnaire (Q88) or its previous calls. Unloading can never be faster.")
            vessel_id = st.text_input("Vessel ID (optional)", "",
                                      help="If this ship has called before, its own past pump breakdowns weigh 5x in history-based mode.")
        with st.expander("📄 Contract", expanded=True):
            basis = st.radio("Purchase basis", ["FOB", "CFR"], horizontal=True,
                             help="FOB = refinery hired the ship (charter-party rules). CFR = seller delivered (purchase-contract rules).")
            try:
                act_c = CS.active_contracts(CONTRACT_PATH)
            except Exception:
                act_c = pd.DataFrame()
            c_opts = [f"Approved contract {r_.contract_ref} (v{r_.version})" for r_ in act_c.itertuples()] + ["Typed below"]
            csrc = st.radio("Contract terms from", c_opts, key="c_src",
                            help="Approved contracts come from the Contract intelligence screen.") if len(act_c) else "Typed below"
            terms_override, contract_label = None, "typed in the sidebar"
            if not csrc.startswith("Typed"):
                crow = act_c.iloc[c_opts.index(csrc)]
                terms_override = {k_: (tuple(v_) if isinstance(v_, list) else v_) for k_, v_ in json.loads(crow.terms).items()}
                contract_label = f"approved contract {crow.contract_ref} v{crow.version}"
            to_ = terms_override or {}
            laytime = st.number_input("Free time to unload, laytime (h)", 12.0, 200.0, float(to_.get("laytime_allowed_h", 36.0)), 0.5,
                                      disabled="laytime_allowed_h" in to_)
            rate = st.number_input("Demurrage rate (USD/day)", 10_000, 200_000, int(to_.get("demurrage_rate_usd_day", 45_000)), 500,
                                   disabled="demurrage_rate_usd_day" in to_)
            st.caption(f"= {ui.lakh(rate * FX)} per day · {ui.lakh(rate * FX / 24, 2)} per hour at ₹{FX:.0f}/USD (assumption)")
            window = st.checkbox("Ready notice (NOR) only counts 06:00–18:00",
                                 value=bool(to_["nor_tender_window"]) if "nor_tender_window" in to_ else (basis == "FOB"),
                                 disabled="nor_tender_window" in to_)
            if terms_override:
                st.caption("🔒 From the " + contract_label + ": " + ", ".join(sorted(to_)))
        with st.expander("⚓ Port and refinery status", expanded=True):
            cong_mode = st.radio("Congestion index from", ["Jawahar Dweep forecast (auto)", "Manual"],
                                 help="Auto: the Jawahar Dweep berth-queue forecast for this ship sets the index, so both "
                                      "screens expect the same berth wait. Manual: set it yourself.")
            cong_auto = cong_mode.startswith("Jawahar")
            cong_box = st.container()
            queue = 1.0 if cong_auto else st.slider(
                "Congestion forecast index (1.0 = normal)", 0.3, 2.5, 1.0, 0.05,
                help="How busy the port is expected to be. Rule of thumb: if the agent expects W hours of "
                     "berth wait, index ≈ √(W ÷ 10). 1.5 means 50% busier than normal.")
            ready_mode = st.radio("Tank readiness", ["Auto: optimiser's tank plan (recommended)", "Manual"],
                                  help="Auto: worked out from tank levels, the crude plan and expected arrivals by running "
                                       "the tank planner in the background (tank levels and crude plan from the plant feeds "
                                       "when configured, otherwise the Tank plan screen). Manual: type a probability.")
            ready_auto = ready_mode.startswith("Auto")
            ready_manual = None if ready_auto else st.slider("Probability tank space is ready on arrival", 0.0, 1.0, 0.70, 0.05)
            shore = st.number_input("Shore receiving capacity (t/h)", 2_000, 9_000, 4_000, 100,
                                    help="Operations' figure for how fast the shore can take crude.")
        with st.expander("⚙️ Analysis settings"):
            run_mode = st.radio("Simulation depth", ["Fast preview (300 replays)", "Standard (600 replays)",
                                                     "Detailed (2,000 replays, slower)"], index=1,
                                help="More replays = steadier numbers. Detailed mode can take several seconds on "
                                     "screens that compare many options.")
            n = {"F": 300, "S": 600, "D": 2000}[run_mode[0]]
            odds_mode = st.radio("Where the delays in each replay come from",
                                 ["Fixed assumptions", "Historical resampling, ML-matched", "ML-predicted odds"],
                                 help="Fixed assumptions: assumed odds for each delay. Historical resampling: each replay "
                                      "is built from delays on similar past visits. ML-predicted odds: one model per delay.")
            use_hist = odds_mode.startswith("Historical")
            use_ml = odds_mode.startswith("ML")
            hist_file = st.file_uploader("Past voyages CSV (optional)", type="csv",
                                         help="Default: bundled SYNTHETIC history (150 voyages).")
            ev_file = st.file_uploader("Past delay events CSV (optional)", type="csv")
        perf_box = st.empty()

    # ---------------------------------------------------------------- validation messages
    warn = []
    if vclass == "Aframax" and cargo > 125_000:
        warn.append("Cargo is large for an Aframax (usually ≤ 120,000 t). Check vessel class.")
    if vclass == "Suezmax" and cargo < 110_000:
        warn.append("Cargo is small for a Suezmax (usually ≥ 120,000 t). Check vessel class.")
    if cargo / vpump > laytime:
        warn.append(f"Pumping alone takes {cargo / vpump:.0f} h at the ship's pump rate, more than the "
                    f"{laytime:.0f} free hours: a penalty is almost certain.")

    v_b = hist_file.getvalue() if hist_file else None
    e_b = ev_file.getvalue() if ev_file else None

    # ---------------------------------------------------------------- shared tank-farm inputs
    dc_ = demo_case()
    ss = st.session_state
    day0 = ss.get("t_day0", date(2026, 12, 4))
    TDF0 = pd.DataFrame([dict(id=t.id, cap_t=t.cap_t, heel_t=t.heel_t, inv0_t=t.inv0_t, grade0=t.grade0 or "",
                              under_maint="No") for t in dc_.tanks])
    ADF0 = pd.DataFrame([dict(id=p.id, vessel=p.vessel, mmsi_imo="", grade=p.grade, qty_t=p.qty_t,
                              arrival_date=date(2026, 12, 4) + timedelta(days=p.arrival_day),
                              dem_rate_usd_day=p.dem_rate_usd_day) for p in dc_.parcels])
    tdf_cur = TR.apply_edits(TDF0, ss.get("tanks"))
    adf_cur = TR.apply_edits(ss.get("arr_base", ADF0), ss.get("arrivals"))
    adf_cur["arrival_date"] = pd.to_datetime(adf_cur["arrival_date"], errors="coerce").dt.date
    adf_cur["eta_source"] = "typed"
    if ss.get("arr_ais_follow", True) and "mmsi_imo" in adf_cur:      # arrival dates from AIS where the ship is tracked
        _frames = [x for x in (ss.get("jd_ais"), ss.get("live_ship_ais"), ss.get("arr_ais")) if x is not None and len(x)]
        _ais_all = pd.concat(_frames, ignore_index=True) if _frames else None
        for i_, r_ in adf_cur.iterrows():
            k_ = str(r_.get("mmsi_imo") or "").strip()
            if not k_ or k_ == "nan":
                continue
            pos_ = LF.incoming_ship(_ais_all, k_, datetime.utcnow(), ss.get("jd_geofences"))
            if pos_.found and pos_.eta is not None and pos_.freshness == "FRESH":
                adf_cur.at[i_, "arrival_date"] = (pos_.eta + PORT_UTC_OFFSET).date()
                adf_cur.at[i_, "eta_source"] = f"AIS {(pos_.eta + PORT_UTC_OFFSET):%d %b %H:%M} ({pos_.eta_basis.split(' (')[0]})"
            else:
                adf_cur.at[i_, "eta_source"] = "typed (" + (f"AIS {pos_.freshness}" if pos_.found else "not in AIS data") + ")"
    pdf_cur = TR.arrivals_to_parcels_df(adf_cur, day0)
    tank_src = "Tank table (typed on the Tank plan screen)"
    gfeed, pfeed = plant_gauging(), plant_plan(day0)
    if gfeed.ok:
        m = dict(zip(gfeed.data["id"], gfeed.data["inv0_t"]))
        unknown = sorted(set(m) - set(tdf_cur.id.astype(str)))
        tdf_cur["inv0_t"] = [m.get(str(i), v) for i, v in zip(tdf_cur.id, tdf_cur.inv0_t)]
        age = f", as of {gfeed.as_of:%d %b %H:%M} UTC" if gfeed.as_of else ""
        tank_src = f"Plant gauging feed ({gfeed.freshness}{age})"
        if gfeed.freshness == "STALE":
            warn.append(f"Plant gauging feed is STALE{age}; tank levels may be out of date.")
        if unknown:
            warn.append(f"Gauging feed has tanks not in the tank table: {', '.join(unknown[:6])}. Add them on the Tank plan screen.")
    elif gfeed.configured:
        warn.append(f"{gfeed.message}. The tank table is used.")
    horizon_cur = int(ss.get("t_horizon", dc_.days))
    crude_df, plan_src = None, "Constant plant throughput (Tank plan screen)"
    if pfeed.ok:
        crude_df, plan_src = pfeed.data, f"PIMS crude plan feed ({pfeed.message})"
    elif pfeed.configured:
        warn.append(f"{pfeed.message}. The typed plant throughput is used.")
    if crude_df is None and ss.get("pims_file") is not None:
        try:
            crude_df = TR.parse_crude_plan(pd.read_csv(ss["pims_file"]), day0)
            plan_src = f"PIMS crude plan '{ss['pims_file'].name}'"
        except Exception as e_:
            warn.append(f"Crude plan file could not be read ({e_}); the typed plant throughput is used.")
    shares = TR.grade_shares(tdf_cur, pdf_cur)
    thru_typed = float(ss.get("t_thru", 16_000))
    if crude_df is not None and crude_df["total_tpd"].notna().any():
        _in = crude_df[(crude_df.day >= 0) & (crude_df.day < horizon_cur)]["total_tpd"].dropna()
        thru_now = float(_in.mean()) if len(_in) else thru_typed
    else:
        thru_now = thru_typed
    cdu_plan = TR.plan_from_throughput(horizon_cur, thru_now, shares, crude_df)
    match_opts = ["Add it as a new arrival"] + [str(x) for x in pdf_cur.id.dropna()]
    ship_match = ss.get("t_ship_match_val", "P3" if "P3" in match_opts else match_opts[0])
    if ship_match not in match_opts:
        ship_match = match_opts[0]
    eta_dt = datetime.combine(d, tm)
    arr_total_h = (eta_dt - datetime.combine(day0, time(0))).total_seconds() / 3600
    arrival_day, arrival_hour = int(arr_total_h // 24), arr_total_h % 24
    TDF_JSON, PDF_JSON, PLAN_JSON = tdf_cur.to_json(), pdf_cur.to_json(), json.dumps(cdu_plan)

proj = None
if ready_auto:
    if 0 <= arrival_day < horizon_cur:
        try:
            with perf.stage("solver"):
                proj = copy.copy(run_projection(TDF_JSON, PDF_JSON, PLAN_JSON, horizon_cur, crude, float(cargo),
                                                arrival_day, float(rate), f"{vclass} (incoming ship)",
                                                "" if ship_match.startswith("Add") else ship_match, arrival_hour))
            proj.basis = "optimiser"
        except Exception as e:
            warn.append(f"Tank planner failed ({e}); manual readiness 0.70 is used.")
    else:
        warn.append("The ETA falls outside the tank planning horizon (Tank plan screen); manual readiness 0.70 is used.")
    if proj is None:
        ready_auto, ready_manual = False, 0.70

with perf.stage("inputs"):
    if proj is not None:
        ullage_tight = proj.waits[proj.basis][1] > 0.25
        ullage_ready = 1 - proj.chance_of_wait()
    else:
        ullage_ready = ready_manual
        ullage_tight = ready_manual < 0.70
    raw_p_manual = (1 - ullage_ready) / (1.9 if ullage_tight else 0.5)   # simulator scales x1.9 / x0.5
    cong = None
    if cong_auto:
        with perf.stage("congestion feed"):
            cong, jd_cfg = marine_page.congestion_feed(dict(chart=None, table=None, FX=FX, n=n, vclass=vclass, cargo=cargo,
                                                            eta_dt=eta_dt, laytime=laytime, rate=rate, window=window, basis=basis))
        with cong_box:
            if cong.ok:
                queue = cong.index
                st.markdown(f"**Index {queue:.2f}** from the Jawahar Dweep forecast")
                st.caption(f"Expected berth wait {cong.berth_wait_h:.1f} h for this ship (all causes P50 {cong.wait_p50:.0f} h, "
                           f"P90 {cong.wait_p90:.0f} h) · likely berth {cong.likely_berth or '-'} · forecast at "
                           f"{cong.as_of:%d %b %H:%M} · terminal state: {cong.source}"
                           + (" (SYNTHETIC)" if cong.source.startswith("Synthetic") else ""))
            else:
                queue = 1.0
                st.warning(f"{cong.message}. Index 1.0 (normal) is used; choose Manual to set it.")
    plan = make_plan(vclass, cargo, eta_dt, basis, laytime, rate, window, queue, ullage_tight, vpump,
                     terms_override=terms_override)

    models, n_hist = None, 0
    odds_base = A.BASELINE
    if use_ml:
        try:
            models, n_hist = load_models(v_b)
            odds_base = ML.apply_to_params(models, plan, A.BASELINE)
        except ValueError as e:
            warn.append(f"{e}. Fixed assumptions are used instead.")
            use_ml, models = False, None
    resampler = None
    if use_hist:
        try:
            hdb, _, _ = load_history(v_b, e_b)
            resampler = HR.prepare(hdb, plan, vessel_id)
            odds_base = replace(A.BASELINE, history=resampler)
        except ValueError as e:
            warn.append(f"{e}. Fixed assumptions are used instead.")
            use_hist = False
    ml_ullage = bool((use_ml and models["ullage_short"].used) or use_hist or proj is not None)
    ml_shore = bool((use_ml and models["shore_speed"].used) or use_hist)
    if proj is not None:
        odds_base = replace(odds_base, tank_projection=proj, p_ullage_not_ready=A.BASELINE.p_ullage_not_ready)
    base_p = ops_from_inputs(base=odds_base, ullage_ready_prob=None if ml_ullage else 1 - raw_p_manual,
                             shore_cap_tph=None if ml_shore else shore)
    DELAY_SRC = ("resampled from similar past visits" if use_hist else "ML-predicted odds" if use_ml else "fixed assumptions")
    TANK_SRC = (f"auto, {TR.PLANS[proj.basis].lower()}" if proj is not None else f"manual, {ullage_ready:.0%} ready")
    ctrl_override = {k: v for k, v in (ss.get("ctrl_override") or {}).items()}

for w in warn:
    st.sidebar.warning(w)

# ======================================================================== header + navigation
ui.banner(VERSION, RELEASE, "Bundled data: SYNTHETIC" if not (v_b or e_b) else "History: uploaded files")
qp = st.query_params.get("section", "jd")
default_idx = SECTION_KEYS.index(qp) if qp in SECTION_KEYS else 0
choice = st.radio("Screen", [SECTIONS[k] for k in SECTION_KEYS], index=default_idx, horizontal=True,
                  label_visibility="collapsed", key="nav")
section = SECTION_KEYS[[SECTIONS[k] for k in SECTION_KEYS].index(choice)]
SRC_PILLS = [("SIMULATED", "simulated"), ("SYNTHETIC PARAMETERS", "synthetic")]


def chart(ch):
    with perf.stage("charts"):
        st.altair_chart(ch, width="stretch", theme=None)


def table(df, **kw):
    with perf.stage("charts"):
        st.dataframe(df, hide_index=True, width="stretch", **kw)


def sim(p, runs=None, pl=None):
    with perf.stage("engine"):
        return risk(pl or plan, p, runs or n)


# ======================================================================== bill check: contract terms source (v2.5.0)
WEEKDAYS = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}
BILL_DEFAULTS = dict(b_layer="CHARTER_PARTY", b_rev=False, b_tot_lt=72.0, b_used_load=36.0, b_lt=36.0, b_rt=48_000,
                     b_notice=6.0, b_rule="EARLIER_OF_NOTICE_OR_ALLFAST", b_nwin=True, b_fpreq=False,
                     b_half=["WEATHER_STORM", "STRIKE", "SHORE_BREAKDOWN"], b_half_dem=True, b_shift="COUNT",
                     b_warranty=24.0, b_desp=0, b_tbar=90, b_shex=[], b_wwd=False)


def _bill_widgets_from_terms(t: dict):
    """Engine terms (ContractTerms keyword values) -> the bill-check fields."""
    m = {}
    if "layer" in t:
        m["b_layer"] = t["layer"]
    if "laytime_allowed_h" in t:
        m["b_lt"], m["b_rev"] = float(t["laytime_allowed_h"]), False
    if "demurrage_rate_usd_day" in t:
        m["b_rt"] = int(float(t["demurrage_rate_usd_day"]))
    if "notice_period_h" in t:
        m["b_notice"] = float(t["notice_period_h"])
    if t.get("commence_rule") in ("EARLIER_OF_NOTICE_OR_ALLFAST", "NOTICE_ONLY", "ALLFAST_ONLY"):
        m["b_rule"] = t["commence_rule"]
    if "nor_tender_window" in t:
        m["b_nwin"] = t["nor_tender_window"] is not None
    if "nor_requires_free_pratique" in t:
        m["b_fpreq"] = bool(t["nor_requires_free_pratique"])
    if "half_rate_causes" in t:
        m["b_half"] = [c_ for c_ in t["half_rate_causes"] if c_ in CAUSES]
    if "half_rate_applies_on_demurrage" in t:
        m["b_half_dem"] = bool(t["half_rate_applies_on_demurrage"])
    if t.get("exclude_shifting"):
        m["b_shift"] = "EXCLUDE"
    if "pumping_warranty_h" in t:
        m["b_warranty"] = float(t["pumping_warranty_h"] or 0)
    if "despatch_rate_usd_day" in t:
        m["b_desp"] = int(float(t["despatch_rate_usd_day"] or 0))
    if "time_bar_days" in t:
        m["b_tbar"] = int(t["time_bar_days"] or 0)
    if "excepted_weekdays" in t:
        inv = {v: k for k, v in WEEKDAYS.items()}
        m["b_shex"] = [inv[int(x)] for x in t["excepted_weekdays"] if int(x) in inv]
    if "excluded_causes" in t:
        m["b_wwd"] = bool(t["excluded_causes"])
    return m


def _apply_bill_terms_from_source():
    """Source selector for the bill's contract terms: typed, auto-fetched from an uploaded contract, or an approved
    contract. Fills the fields below (session state) before they are drawn."""
    for k_, v_ in BILL_DEFAULTS.items():
        ss.setdefault(k_, v_)
    try:
        act_b = CS.active_contracts(CONTRACT_PATH)
    except Exception:
        act_b = pd.DataFrame()
    opts = ["Enter manually", "Auto-fetch from a contract document"] + (["Use an approved contract"] if len(act_b) else [])
    src = st.radio("Contract terms from", opts, horizontal=True, key="b_src",
                   help="Auto-fetch reads the laytime clauses from the uploaded charter party / recap and fills the fields; "
                        "check and edit them before relying on the result. Approved contracts come from 📄 Contract intelligence.")
    ss["b_locked"] = False
    if src == "Enter manually":
        if ss.get("b_contract_label", "").startswith(("approved", "auto")):
            ss["b_contract_label"] = "typed on this screen"
        return
    if src == "Use an approved contract":
        labels = [f"{r_.contract_ref} (v{r_.version}, approved by {r_.approved_by} {str(r_.approved_at)[:10]})" for r_ in act_b.itertuples()]
        pick = st.selectbox("Approved contract", labels, key="b_appr")
        row_b = act_b.iloc[labels.index(pick)]
        ov = {k_: (tuple(v_) if isinstance(v_, list) else v_) for k_, v_ in json.loads(row_b.terms).items()}
        if ss.get("b_appr_loaded") != pick:
            for k_, v_ in _bill_widgets_from_terms(ov).items():
                ss[k_] = v_
            ss["b_appr_loaded"] = pick
        ss["b_locked"], ss["b_approved_terms"] = True, ov
        ss["b_contract_label"] = f"approved contract {row_b.contract_ref} v{row_b.version}"
        st.caption(f"🔒 Fields locked to the approved contract {row_b.contract_ref} v{row_b.version}. "
                   "To change them, amend and re-approve it on 📄 Contract intelligence, or choose Enter manually.")
        return
    c1_, c2_ = st.columns([2, 1])
    up = c1_.file_uploader("Charter party / fixture recap / amendment (PDF or .txt)", type=["pdf", "txt"], key="b_cp_file")
    sample = c2_.button("Use the synthetic sample recap", key="b_cp_sample")
    if up is not None and ss.get("b_cp_done") != up.file_id:
        data = up.getvalue()
        doc = CX.read_pdf(data) if up.name.lower().endswith(".pdf") else CX.read_text(data.decode("utf-8", "ignore"))
        ss["b_cp_ex"], ss["b_cp_name"], ss["b_cp_note"], ss["b_cp_done"] = CX.extract_rules(doc), up.name, doc.note, up.file_id
        ss["b_cp_apply"] = True
    elif sample:
        doc = CX.read_text(CX.SAMPLE_RECAP)
        ss["b_cp_ex"], ss["b_cp_name"], ss["b_cp_note"], ss["b_cp_done"] = CX.extract_rules(doc), "SYNTHETIC sample recap", "", "sample"
        ss["b_cp_apply"] = True
    ex = ss.get("b_cp_ex")
    if not ex:
        st.caption("Upload the contract: its laytime clauses are read inside the app (no document leaves the server) and "
                   "filled into the fields below for you to check.")
        return
    terms_ex = CX.to_terms({e.key: e.value for e in ex})
    if ss.pop("b_cp_apply", False):
        filled = _bill_widgets_from_terms({**terms_ex, **({"exclude_shifting": True} if any(e.key == "exclude_shifting" and e.value for e in ex) else {})})
        for k_, v_ in filled.items():
            ss[k_] = v_
        ss["b_cp_filled"] = sorted(filled)
    ss["b_contract_label"] = f"auto-fetched from {ss.get('b_cp_name')} (not yet approved)"
    st.warning(f"Auto-fetched from **{ss.get('b_cp_name')}**: {len(ex)} clause(s) found and filled into the fields below. "
               "Extracted values are NOT verified - check each against the clause text and edit if needed."
               + (f" {ss['b_cp_note']}" if ss.get("b_cp_note") else ""))
    with st.expander(f"Clauses found ({len(ex)}) - value, original text, page, confidence"):
        table(pd.DataFrame([dict(Clause=e.label, Value=str(e.value), Confidence=f"{e.confidence:.0%}", Page=e.page,
                                 **{"Original clause text": e.clause_text}) for e in ex]))
        missing = [CX.CLAUSES[k_][0] for k_ in CX.CLAUSES if k_ not in {e.key for e in ex}]
        if missing:
            st.caption("Not found in the document (fields keep their current values): " + "; ".join(missing))
        who = st.text_input("Your name, to send this document for formal approval", key="b_cp_user")
        if st.button("Send to 📄 Contract intelligence for review & approval", key="b_cp_send", disabled=not who):
            d_ = CS.add_document(CONTRACT_PATH, ROOT, f"BILL-{date.today():%Y%m%d}", "Charter party", ss.get("b_cp_name", "contract"),
                                 None, 1, who, CS.current_user()[1], "Local rules", ex, "sent from Laytime & bill check")
            st.success(f"Sent as {d_}. Approve it on 📄 Contract intelligence to use it as an approved contract.")


# ======================================================================== forecast log helpers
LOG_PATH = FL.default_path(ROOT)
ALERT_PATH = AL.default_path(ROOT)


def _forecast_row(r, stage):
    return dict(forecast_made=datetime.now().strftime("%Y-%m-%d %H:%M"), stage=stage, app_version=VERSION,
                vessel_id=vessel_id or ss.get("v_mmsi", "") or "(not entered)", vessel_class=vclass,
                eta=eta_dt.strftime("%Y-%m-%d %H:%M"), lead_h=round((eta_dt - datetime.now()).total_seconds() / 3600, 1),
                cargo_t=cargo, basis=basis, laytime_h=laytime, rate_usd_day=rate, congestion_index=round(queue, 3),
                congestion_source="Jawahar Dweep forecast" + (" (SYNTHETIC terminal)" if cong and cong.source.startswith("Synthetic") else "")
                if (cong is not None and cong.ok) else "manual", delay_source=DELAY_SRC, tank_readiness=TANK_SRC, replays=n,
                p_demurrage=round(r["p_demurrage"], 4), expected_inr_lakh=round(r["e_dem_usd"] * FX / 1e5, 3),
                p_demurrage_calibrated=ops_pages.calibrator(OPS)[0].apply(r["p_demurrage"], vclass) if "OPS" in globals() else None,
                p10_inr_lakh=round(r["p10_dem_usd"] * FX / 1e5, 3),
                p50_inr_lakh=round(r["p50_dem_usd"] * FX / 1e5, 3), p90_inr_lakh=round(r["p90_dem_usd"] * FX / 1e5, 3),
                **{f"{k_}_{q_}": round(float(r["ranges"].set_index("key").loc[k_, q_]), 2)
                   for k_ in ("wait_h", "discharge_h", "delay_h") for q_ in ("p10", "p50", "p90")},
                actual_inr_lakh=None, notes="", synthetic=0)


def log_button(r, where):
    c1, c2, c3 = st.columns([1.3, 1.0, 2.2])
    lead = (eta_dt - datetime.now()).total_seconds() / 3600
    guess = (1 if lead > 72 else 2 if lead > 36 else 3 if lead > 0 else 4)
    stage = c1.selectbox("Forecast stage", FL.STAGES, index=guess, key=f"log_stage_{where}", label_visibility="collapsed")
    if c2.button("📒 Save to forecast log", key=f"log_btn_{where}"):
        try:
            FL.append(LOG_PATH, _forecast_row(r, stage))
            c3.success("Saved. Enter the actual penalty on the Forecast log screen after the ship sails.")
        except Exception as e:
            c3.error(f"Could not save the forecast: {e}")


def tone_for_band(b):
    return {"Low": "good", "Medium": "warn", "High": "bad"}.get(b, "neutral")


def ship_line():
    return ((f"{vessel_name} · " if vessel_name else "") + f"{vclass} · {cargo:,.0f} t {GRADE_NAME[crude].lower()} · ETA {eta_dt:%d %b %Y %H:%M} · {basis} · "
            f"{laytime:.0f} h free · USD {rate:,.0f}/day · congestion index {queue:.2f} "
            f"({'Jawahar Dweep forecast' if (cong is not None and cong.ok) else 'manual'}) · delays: {DELAY_SRC} · "
            f"tank readiness: {TANK_SRC}")


# ======================================================================== 1. OVERVIEW
def page_overview():
    ui.page("📊", "Executive overview", "Where demurrage comes from, how much is avoidable, and what the next ship looks like.",
            ["**Top half – history:** every past voyage is re-checked through the contract engine; the cost of each "
             "penalty hour is then shared across the delays that caused it (proportional attribution).",
             "**Avoidable** = refinery-controlled delays (tank space, shore receipt, tank changeovers, shore breakdowns). "
             "**Partly avoidable** = port and clearance delays the refinery can influence. **Non-controllable** = weather, "
             "strikes, ship faults, contractual shifting.",
             "**Potential savings** are simulated and hypothetical, not realised savings.",
             "**Bottom – next ship:** a live snapshot of the ship entered in the sidebar."],
            [("HISTORY: SYNTHETIC" if not (v_b or e_b) else "HISTORY: UPLOADED", "synthetic" if not (v_b or e_b) else "actual")])
    try:
        vv, a, problems = history_bundle(v_b, e_b, json.dumps(ctrl_override, sort_keys=True))
    except ValueError as e:
        st.error(f"History could not be analysed: {e}")
        return
    k = HA.kpis(vv, a)
    tot = max(k["total_inr"], 1e-9)
    ui.section("Historical demurrage exposure", f"{k['calls']} vessel calls over {k['years']:.1f} years · "
               "figures recomputed from timesheets by the contract engine")
    ui.kpis([ui.kpi("Vessel calls analysed", f"{k['calls']}", f"{k['pct_over_laytime']:.0f}% went over free time", "neutral"),
             ui.kpi("Total demurrage", ui.crore(k["total_inr"]), f"{ui.crore(k['annual_inr'])} a year on average", "bad"),
             ui.kpi("Avoidable", ui.crore(k["avoidable_inr"]), f"{100 * k['avoidable_inr'] / tot:.0f}% · refinery-controlled", "bad"),
             ui.kpi("Partly avoidable", ui.crore(k["partly_inr"]), f"{100 * k['partly_inr'] / tot:.0f}% · port and clearance", "warn"),
             ui.kpi("Non-controllable", ui.crore(k["noncontrol_inr"]), f"{100 * k['noncontrol_inr'] / tot:.0f}% · weather, ship, contract", "neutral")])
    st.write("")
    ui.kpis([ui.kpi("Average wait before berthing", f"{k['avg_wait_h']:.1f} h", "arrival to all fast", "neutral"),
             ui.kpi("Average time on demurrage", f"{k['avg_dem_h']:.1f} h", "per call, after free time", "warn"),
             ui.kpi("Over-billing found", ui.crore(k["overbilled_inr"]), "owners' claims above the engine's figure", "good"),
             ui.kpi("Late claims (time-barred)", f"{k['time_barred']}", "bills received after the contract deadline", "good")])
    grp = HA.by_group(a)
    top = grp.groupby("group").dem_inr.sum().sort_values(ascending=False)
    ui.insight(f"<b>{top.index[0]}</b> caused the largest share of demurrage: <b>{100 * top.iloc[0] / tot:.0f}%</b> "
               f"({ui.crore(top.iloc[0])}). The top three causes ({', '.join(top.index[:3])}) explain "
               f"<b>{100 * top.iloc[:3].sum() / tot:.0f}%</b>. Refinery-controlled delays alone cost "
               f"<b>{ui.crore(k['avoidable_inr'])}</b> over the period.", "bad")
    c1, c2 = st.columns([1, 1.4])
    with c1:
        dn = a[a.dem_inr > 0].groupby("avoidability").dem_inr.sum().reset_index()
        dn["₹ crore"] = dn.dem_inr / 1e7
        chart(ui.donut(dn, "avoidability", "₹ crore", ui.AVOID_COLOURS, "Demurrage by avoidability (₹ crore)"))
    with c2:
        g2 = grp.copy()
        g2["₹ crore"] = g2.dem_inr / 1e7
        chart(ui.hbar(g2, "group", "₹ crore", "Demurrage by cause (₹ crore)", "₹ crore", colour_field="avoidability",
                      colours=ui.AVOID_COLOURS))
    c3, c4 = st.columns([1.3, 1])
    with c3:
        mt = HA.monthly(vv, a)
        mt["₹ lakh"] = mt.dem_inr / 1e5
        chart(ui.stacked(mt, "month", "₹ lakh", "avoidability", "Demurrage by quarter (₹ lakh)", "₹ lakh", ui.AVOID_COLOURS))
    with c4:
        hm = HA.heatmap(a)
        hm["₹ lakh"] = hm.dem_inr / 1e5
        chart(ui.heat(hm, "cal_month", "group", "₹ lakh", "When each cause hurts (calendar month)", xtitle="Month"))
    if problems:
        st.warning(f"{len(problems)} voyage(s) could not be analysed and were skipped: " + "; ".join(problems[:5]))

    pre = precomputed()
    if pre.get("scenarios"):
        ui.section("Potential savings from operational fixes (simulated, hypothetical)",
                   "Annual demurrage for 50 calls a year with each fix alone, and all together; the 'overlap' step "
                   "corrects for fixes that remove the same hours. Pre-computed on the bundled synthetic assumptions.")
        sc = {s["scenario"]: s for s in pre["scenarios"]}
        base_cr = sc["S1 Baseline"]["E[demurrage] USD/voyage"] * FX * A.VOYAGES_PER_YEAR_BASE / 1e7
        s2, s3, s4 = (sc[k]["annual avoided INR cr"] for k in ["S2 Ullage readiness", "S3 Shore receiving capacity",
                                                                "S4 Arrival & berth coordination"])
        s5 = sc["S5 Integrated"]["annual avoided INR cr"]
        steps = [("Today (simulated)", base_cr, "start"), ("Tank space ready", -s2, "delta"),
                 ("Faster shore receipt", -s3, "delta"), ("Berth coordination", -s4, "delta"),
                 ("Overlap", (s2 + s3 + s4) - s5, "delta"), ("All fixes", base_cr - s5, "end")]
        c5, c6 = st.columns([1.4, 1])
        with c5:
            chart(ui.waterfall(steps, "Annual demurrage, ₹ crore", "₹ crore"))
        with c6:
            bc = pd.DataFrame(pre.get("business_case", []))
            if len(bc):
                show = bc[["Case", "Gross savings (INR cr/yr)", "Additional opex (INR cr/yr)", "Net annual benefit (INR cr)",
                           "Capex (INR cr)", "Payback (years)"]].copy()
                show["Payback (years)"] = show["Payback (years)"].apply(lambda x: "does not pay back" if x == float("inf") else f"{x:.1f}")
                show.columns = ["Case", "Gross saving ₹ cr/yr", "Running cost ₹ cr/yr", "Net ₹ cr/yr", "One-time cost ₹ cr", "Payback (yr)"]
                st.markdown("**Programme business case** " + ui.pill("HYPOTHETICAL", "assumption"), unsafe_allow_html=True)
                table(show.round(2))
                st.caption("Net = prevention + bill-checking savings − running costs. If fixes work only half as well "
                           "(Conservative), the programme does not pay back - so the free steps come first.")
        ui.insight(f"All three fixes together could cut simulated annual demurrage from <b>₹{base_cr:,.1f} crore</b> to "
                   f"<b>₹{base_cr - s5:,.1f} crore</b> before their costs - a hypothetical saving of <b>₹{s5:,.1f} crore</b> a year.", "good")

    ui.section("Next ship: live snapshot", ship_line())
    r = sim(base_p)
    out = rate_calc(RateInputs(cargo_t=cargo, laytime_allowed_h=laytime,
                               expected_countable_wait_h=round(r["e_prewait_countable_h"] * 2) / 2,
                               receiving_tanks=3 if cargo > 90_000 else 2, vessel_pump_tph=vpump,
                               demurrage_rate_usd_day=rate, shore_receiving_tph=shore))
    ui.kpis([ui.kpi("Demurrage risk", r["band"], f"{r['p_demurrage']:.0%} chance of a penalty", tone_for_band(r["band"])),
             ui.kpi("Expected penalty", ui.lakh(r["e_dem_usd"] * FX), f"bad case {ui.lakh(r['p90_dem_usd'] * FX)}", tone_for_band(r["band"])),
             ui.kpi("Wait for tank space", f"{proj.expected_wait():.0f} h" if proj else f"{1 - ullage_ready:.0%} chance",
                    TANK_SRC, "bad" if (proj and proj.expected_wait() > 24) else ("warn" if (proj and proj.expected_wait() > 0) else "good")),
             ui.kpi("Unloading in time?", out["status"].title(), f"needs {out['required_tph']:,.0f} t/h, can do {out['achievable_tph']:,.0f}",
                    {"FEASIBLE": "good", "AT RISK": "warn"}.get(out["status"], "bad"))])
    alerts = []
    if r["band"] == "High":
        alerts.append(("bad", f"High demurrage risk: expected penalty {ui.lakh(r['e_dem_usd'] * FX)}. Open <b>Recommendation</b>."))
    if proj and proj.expected_wait() > 0:
        alerts.append(("warn", f"The optimiser's tank plan expects a {proj.expected_wait():.0f} h wait for tank space."))
    if out["status"] == "NOT ACHIEVABLE":
        alerts.append(("bad", f"Unloading cannot finish in free time: bottleneck is <b>{out['bottleneck'].lower()}</b>."))
    for t, msg in alerts or [("good", "No operational alerts for the next ship.")]:
        ui.insight(msg, t)


# ======================================================================== 2. RISK
def page_risk():
    ui.page("🎯", "Next-ship risk", "Two days before arrival: will this ship cost us, how much, and why?",
            [f"The visit is replayed **{n:,} times** with realistic odds for each delay; each replay is priced by the contract engine.",
             "**Chance of a penalty** = share of replays that ran past free time. **Expected penalty** = average over all replays, "
             "including zeros.",
             "**Individual contribution to penalty** = penalty that would disappear if that cause were removed alone "
             "(causes overlap, so the bars do not add up to the total).",
             "Risk bands: Low under 30% chance, Medium 30–60%, High over 60%."], SRC_PILLS)
    st.caption(ship_line())
    r = sim(base_p)
    band = r["band"]
    ui.kpis([ui.kpi("Demurrage risk", band, f"{r['p_demurrage']:.0%} chance of a penalty", tone_for_band(band)),
             ui.kpi("Expected penalty", ui.lakh(r["e_dem_usd"] * FX), f"USD {r['e_dem_usd']:,.0f}", tone_for_band(band)),
             ui.kpi("Free time used", f"{r['e_countable_h'] / laytime:.0%}", f"{r['e_countable_h']:.1f} of {laytime:.0f} h counted", "warn" if r["e_countable_h"] > laytime else "good")])
    st.write("")
    ui.kpis([ui.kpi("Expected time in port", f"{r['e_turnaround_h']:.1f} h", "arrival to hoses off", "neutral"),
             ui.kpi("Counted by the contract", f"{r['e_countable_h']:.1f} h", "after exclusions and half-rate time", "neutral"),
             ui.kpi("On penalty", f"{r['e_dem_h']:.1f} h", "expected hours beyond free time", "neutral")])
    log_button(r, "risk")
    cal_, conf_, _ = ops_pages.calibrator(OPS)
    pc_ = cal_.apply(r["p_demurrage"], vclass)
    rg_ = r["ranges"].copy()
    rg_.loc[rg_.key == "dem_usd", ["p10", "p50", "p90"]] *= FX / 1e5
    rg_["quantity"] = rg_.quantity.str.replace("(USD)", "(₹ lakh)", regex=False)
    with st.expander("Prediction ranges (P10 / P50 / P90) and probability calibration", expanded=False):
        table(rg_[["quantity", "p10", "p50", "p90"]].rename(columns={"quantity": "Quantity", "p10": "P10", "p50": "P50", "p90": "P90"})
              .style.format({"P10": "{:,.1f}", "P50": "{:,.1f}", "P90": "{:,.1f}"}))
        st.caption(("Chance of a penalty after calibration on settled voyages: " f"**{pc_:.0%}** ({cal_.method}, {cal_.n} voyages)")
                   if pc_ is not None else
                   f"The chance shown is a MODEL probability, not yet calibrated on real outcomes ({cal_.message}) - see 🎚️ Calibration.")
    with perf.stage("engine"):
        dc = driver_contributions(plan, base_p, max(300, n // 2))
    dc["₹ lakh"] = dc.e_dem_removed_usd * FX / 1e5
    dc = dc[dc["₹ lakh"].abs() > 0.005]
    chart(ui.hbar(dc.rename(columns={"driver": "Driver"}), "Driver", "₹ lakh", "Individual contribution to penalty (₹ lakh)",
                  "₹ lakh", colour=ui.TEAL))
    if len(dc):
        top = dc.iloc[0]
        ui.insight(f"<b>{top.driver}</b> contributes most: on its own it accounts for about "
                   f"<b>{ui.lakh(top['₹ lakh'] * 1e5)}</b> of the expected {ui.lakh(r['e_dem_usd'] * FX)}. Act there first.", "warn")
    st.caption(confidence(r["samples"].dem_usd))
    if st.toggle("Show sensitivity for this ship (runs 10 more simulations)", key="sens"):
        with perf.stage("engine"):
            sv = sensitivity(plan, base_p, min(n, 600))
        long = pd.concat([pd.DataFrame({"Driver": sv.driver, "Case": "Favourable", "₹ lakh": sv.favourable / 1e5}),
                          pd.DataFrame({"Driver": sv.driver, "Case": "Adverse", "₹ lakh": sv.adverse / 1e5})])
        chart(ui.grouped_compare(long, "Driver", "Case", "₹ lakh", "Expected penalty when one input changes (₹ lakh)",
                                 "₹ lakh", {"Favourable": ui.GREEN, "Adverse": ui.RED}))
        ui.insight(f"The result is most sensitive to <b>{sv.iloc[0].driver}</b> (swing {ui.lakh(sv.iloc[0].swing)}). "
                   f"Base case: {ui.lakh(sv.iloc[0].base)}.", "info")
    with st.expander("What the simulation assumes for each delay (inputs and distributions)"):
        p = A.BASELINE
        table(pd.DataFrame([
            ["Berth busy on arrival", f"{p.p_berth_occupied:.0%} × congestion index (max 95%)", f"exponential, mean {p.mean_congestion_wait_h:.0f} h × index", "Full"],
            ["No tank space", "tank plan (Auto) or manual probability", f"from tank plan, or uniform {p.ullage_wait_h[0]:.0f}–{p.ullage_wait_h[1]:.0f} h", "Full"],
            ["Customs / documents", f"{p.p_customs_delay:.0%}", f"uniform {p.customs_wait_h[0]:.0f}–{p.customs_wait_h[1]:.0f} h", "Full"],
            ["Weather stops berthing", f"{p.p_weather_berthing_monsoon:.0%} monsoon, {p.p_weather_berthing_other:.0%} otherwise", f"uniform {p.weather_berthing_h[0]:.0f}–{p.weather_berthing_h[1]:.0f} h", "Full"],
            ["Moving anchorage → berth", "always", f"uniform {p.shifting_h[0]:.0f}–{p.shifting_h[1]:.0f} h", "Not counted"],
            ["Hose connection, sampling", "always", f"uniform {p.prep_h[0]:.0f}–{p.prep_h[1]:.0f} h", "Full"],
            ["Shore receiving speed", "always", f"normal, {p.shore_cap_mean_tph:,.0f} ± {p.shore_cap_sd_tph:,.0f} t/h", "Full (extra time)"],
            ["Tank changeover", "1 per extra tank (45,000 t per tank)", f"uniform {p.changeover_h[0]}–{p.changeover_h[1]} h each", "Full"],
            ["Shore breakdown", f"{p.p_shore_breakdown:.0%}", f"uniform {p.shore_breakdown_h[0]:.0f}–{p.shore_breakdown_h[1]:.0f} h", "Half"],
            ["Ship pump breakdown", f"{p.p_vessel_pump_breakdown:.0%}", f"uniform {p.vessel_pump_breakdown_h[0]:.0f}–{p.vessel_pump_breakdown_h[1]:.0f} h", "Not counted"],
            ["Storm stops discharge", f"{p.p_storm_monsoon:.0%} monsoon, {p.p_storm_other:.0%} otherwise", f"uniform {p.storm_h[0]:.0f}–{p.storm_h[1]:.0f} h", "Half"],
            ["Strike", f"{p.p_strike:.0%}", f"uniform {p.strike_h[0]:.0f}–{p.strike_h[1]:.0f} h", "Half"],
            ["End of pumping → hoses off", "always", f"uniform {p.post_h[0]:.0f}–{p.post_h[1]:.0f} h", "Full"],
        ], columns=["Delay", "How often", "How long", "Contract treatment"]))
        st.caption("Fixed-assumption values shown (src/assumptions.py, SYNTHETIC). In history or ML mode the odds come "
                   "from past voyages instead; see History & accuracy.")


# ======================================================================== 3. WHAT-IF
def page_whatif():
    ui.page("🔧", "What-if simulator", "Change refinery-side actions and see the effect on this ship, after their cost.",
            ["Pick actions on the left; the same replays are run with and without them, so the difference is the true effect.",
             "Costs are illustrative assumptions per ship; berth coordination carries a share of the ₹60 lakh/year coordination cell.",
             "Savings shown are **hypothetical** until the action is taken and the bill confirms it."],
            SRC_PILLS + [("HYPOTHETICAL", "assumption")])
    a_, b_ = st.columns(2)
    with a_:
        if proj is not None:
            w_pct = st.slider("Projected tank-space wait removed by early draw-down (%)", 0, 100,
                              73 if proj.expected_wait() > 0 else 0, 1,
                              help="Default 0% when the tank plan expects no wait for this ship.")
            w_raw = A.BASELINE.p_ullage_not_ready * (1 - w_pct / 100)
            ull_cost = w_pct > 0
        else:
            w_ull = st.slider("Probability tank space ready (after preparation)", 0.0, 1.0, max(ullage_ready, 0.92), 0.01)
            w_raw = (1 - w_ull) / (1.9 if ullage_tight else 0.5)
            ull_cost = w_ull > ullage_ready + 0.05
        w_boost = st.radio("Shore booster pumps deployed", [0, 1, 2], horizontal=True, help="+10% shore speed each")
        w_pipe = st.checkbox("Pipeline pre-lined and tanks sequenced (fewer, shorter tank switches)")
    with b_:
        w_berth = st.checkbox("Berth priority / ETA coordination", help="Waits 30% shorter; customs delays 10% → 4%.")
        w_prep = st.checkbox("Pump and hose crew pre-positioned (faster start)")
        w_delay = st.slider("Stress test: extra delay before pumping starts (h)", 0.0, 12.0, 0.0, 0.5)
    new_p = ops_from_inputs(base=odds_base, ullage_ready_prob=1 - w_raw, boosters=w_boost,
                            shore_cap_tph=None if ml_shore else shore, pipeline_ready=w_pipe, berth_priority=w_berth,
                            prep_fast=w_prep, extra_start_delay_h=w_delay)
    cost = ((INTERVENTION_COST["ullage"] if ull_cost else 0) + w_boost * INTERVENTION_COST["booster_each"]
            + (INTERVENTION_COST["pipeline"] if w_pipe else 0) + (INTERVENTION_COST["prep"] if w_prep else 0)
            + (BERTH_COORD_PER_SHIP if w_berth else 0))
    with perf.stage("engine"):
        wf = whatif(plan, base_p, new_p, cost, n)
        b, w = mc_risk(plan, base_p, n), mc_risk(plan, new_p, n)
    net = float(wf.iloc[-1]["What-if"]) * 1e5
    avoided = (b["e_dem_usd"] - w["e_dem_usd"]) * FX
    ui.kpis([ui.kpi("Expected penalty now", ui.lakh(b["e_dem_usd"] * FX), f"{b['p_demurrage']:.0%} chance", "neutral"),
             ui.kpi("With these actions", ui.lakh(w["e_dem_usd"] * FX), f"{w['p_demurrage']:.0%} chance", "info"),
             ui.kpi("Cost of actions", ui.lakh(cost), "per ship (assumption)", "neutral"),
             ui.kpi("Net saving", ui.lakh(net), "penalty avoided − cost", "good" if net > 0 else ("bad" if net < 0 else "neutral"))])
    comp = pd.DataFrame({"Measure": ["Expected penalty (₹ lakh)", "Bad case (₹ lakh)", "Hours on penalty", "Hours counted"] * 2,
                         "Plan": ["Current plan"] * 4 + ["What-if"] * 4,
                         "Value": [b["e_dem_usd"] * FX / 1e5, b["p90_dem_usd"] * FX / 1e5, b["e_dem_h"], b["e_countable_h"],
                                   w["e_dem_usd"] * FX / 1e5, w["p90_dem_usd"] * FX / 1e5, w["e_dem_h"], w["e_countable_h"]]})
    chart(ui.grouped_compare(comp, "Measure", "Plan", "Value", "Current plan vs what-if (₹ lakh or hours, as labelled)", "",
                             {"Current plan": ui.NAVY, "What-if": ui.TEAL}))
    if True:
        show = wf.copy()
        show["Change"] = show["What-if"] - show["Current plan"]
        table(show.round(2))
    if cost > 0:
        if net > 0:
            ui.insight(f"Worth doing: these actions avoid <b>{ui.lakh(avoided)}</b> of expected penalty for <b>{ui.lakh(cost)}</b>. "
                       f"They stay worthwhile as long as they cost less than <b>{ui.lakh(avoided)}</b> (break-even).", "good")
        else:
            ui.insight(f"Not worth it for this ship: the actions avoid only <b>{ui.lakh(avoided)}</b> but cost <b>{ui.lakh(cost)}</b>. "
                       f"Break-even cost: {ui.lakh(max(avoided, 0))}.", "bad")
    else:
        ui.insight("Select one or more actions to see their effect. The stress-test slider shows the cost of extra delay.", "info")
    if vpump <= shore:
        ui.insight("Unloading is limited by the ship's pumps (ship rate ≤ shore capacity): extra shore boosters add little.", "warn")


# ======================================================================== 4. FIX VALUES (AVOIDANCE)
def page_avoid():
    ui.page("💰", "Fix values (demurrage avoidance)", "What is each operational fix worth for this ship, alone and together?",
            ["Each lever is simulated alone, then all selected levers together; **overlap** shows hours two levers both remove.",
             "Lever costs are illustrative: tank readiness ₹15,000/h, shore speed ₹25,000 per 100 t/h, tank switching ₹40,000.",
             "A different berth window only saves demurrage if it is agreed **before** the ready notice; enter any waiting "
             "pushed onto another ship so it is netted off.", "Savings are hypothetical."],
            SRC_PILLS + [("HYPOTHETICAL", "assumption")])
    a1, a2 = st.columns(2)
    with a1:
        lv_ull = st.slider("Tank space ready earlier by (hours)", 0.0, 24.0, 4.0, 1.0)
        lv_shore = st.slider("Shore receipt faster by (t/h)", 0, 1500, 500, 50)
    with a2:
        lv_win = st.selectbox("Berth window", list(BERTH_WINDOWS))
        lv_sw = st.checkbox("Tank switching prepared before arrival", True)
        lv_disp = st.number_input("Waiting pushed onto another ship by re-sequencing (₹)", 0, 5_000_000, 0, 50_000)
    with perf.stage("engine"):
        av = voyage_simulator(plan, ullage_h=lv_ull, shore_tph=lv_shore, berth_window=lv_win, tank_switch=lv_sw,
                              displaced_inr=lv_disp, base=base_p, n=n)
    show = av[av.lever != "Current plan"].copy()
    show["Net ₹ lakh"] = show.net_inr / 1e5
    show["Outcome"] = np.where(show.net_inr >= 0, "Pays off", "Costs more than it saves")
    chart(ui.hbar(show.rename(columns={"lever": "Lever"}), "Lever", "Net ₹ lakh", "Net value per lever (₹ lakh, after cost)",
                  "₹ lakh", colour_field="Outcome", colours={"Pays off": ui.GREEN, "Costs more than it saves": ui.RED}))
    if True:
        t = av.copy()
        for col in ["avoided_inr", "cost_inr", "net_inr"]:
            t[col] = t[col] / 1e5
        table(t.rename(columns={"lever": "Lever", "p_demurrage": "Chance of penalty", "e_dem_usd": "Expected USD",
                                "dem_h_saved": "Penalty h saved", "gross_h_saved": "Port h saved",
                                "avoided_inr": "Avoided ₹ lakh", "cost_inr": "Cost ₹ lakh", "net_inr": "Net ₹ lakh"}).round(2))
    singles = show[show.lever != "All selected levers together"]
    if len(singles):
        best = singles.sort_values("net_inr", ascending=False).iloc[0]
        ui.insight(f"Best single fix: <b>{best.lever}</b>, net <b>{ui.lakh(best.net_inr)}</b>. Overlap between levers: "
                   f"{ui.lakh(av.attrs['interaction_inr'])} (negative = levers remove the same hours).",
                   "good" if best.net_inr > 0 else "warn")
    st.caption("Under a Virtual Arrival clause free time runs from the virtual arrival time, so slow steaming to meet a "
               "later window saves fuel, not demurrage.")
    if st.toggle("Show the value of each extra hour of tank readiness and each extra 100 t/h (runs 11 simulations)", key="marg"):
        rows = []
        with perf.stage("engine"):
            b0 = mc_risk(plan, base_p, min(n, 600))["e_dem_usd"]
            for h in [2, 4, 8, 12, 24]:
                rows.append(dict(Lever="Tank space earlier (h)", Step=h,
                                 Net=((b0 - mc_risk(plan, make_params(base_p, ullage_h=h), min(n, 600))["e_dem_usd"]) * FX
                                      - lever_cost(ullage_h=h)) / 1e5))
            for x in [250, 500, 750, 1000, 1500]:
                rows.append(dict(Lever="Shore faster (t/h)", Step=x,
                                 Net=((b0 - mc_risk(plan, make_params(base_p, shore_tph=x), min(n, 600))["e_dem_usd"]) * FX
                                      - lever_cost(shore_tph=x)) / 1e5))
        mv = pd.DataFrame(rows)
        import altair as alt
        for lev in mv.Lever.unique():
            sub = mv[mv.Lever == lev]
            ch = alt.Chart(sub, title=f"{lev}: net value (₹ lakh)").mark_line(point=True, color=ui.TEAL).encode(
                x=alt.X("Step:Q", title=lev), y=alt.Y("Net:Q", title="₹ lakh net"))
            chart(ui._base(ch, 200))
        st.caption("Where the line flattens or turns down, extra effort no longer pays.")
    pre = precomputed()
    if pre.get("avoid_fleet"):
        with st.expander("Across a year of 50 ships (pre-computed, synthetic)"):
            table(pd.DataFrame(pre["avoid_fleet"]["table"]).round(2))


# ======================================================================== 5. RECOMMENDATION
def page_recommend():
    ui.page("✅", "Recommendation", "So what should we do for this ship? Act only when it pays and is safe to do.",
            ["Each option is simulated on the same replays as 'do nothing'. **Net benefit** = penalty avoided − cost.",
             "An option is recommended only if it is **feasible** (tick boxes) and its net benefit is positive. "
             "'Do nothing' is a valid and often correct answer.",
             "**Cautious** mode also requires that the bad case (1 in 10) does not get worse.",
             "If the top two options are within the simulation's error margin, the screen says so."],
            SRC_PILLS + [("HYPOTHETICAL", "assumption")])
    f1, f2, f3 = st.columns(3)
    ull_ok = f1.checkbox("A compatible tank can be drawn down before arrival", True)
    boost_ok = f2.checkbox("Booster / line available within pressure limits", True)
    sw_ok = f3.checkbox("Crew available to prepare tank switching before arrival", True)
    crit = st.radio("Decision rule", ["Expected net benefit", "Cautious: bad case must not get worse"], horizontal=True)
    boost = dict(shore_cap_multiplier=1.20, changeover_reduction=0.5, p_shore_breakdown=0.08)
    prep = dict(p_ullage_not_ready=min(base_p.p_ullage_not_ready, 0.08))
    sw = dict(changeover_reduction=base_p.changeover_reduction * 0.2, prep_reduction_h=1.0)
    options = {"None": base_p, "Ullage prep": replace(base_p, **prep), "Shore boost": replace(base_p, **boost),
               "Tank switching prepared": replace(base_p, **sw),
               "Ullage prep + Shore boost": replace(base_p, **prep, **boost),
               "Ullage prep + Shore boost + Tank switching": replace(base_p, **{**prep, **boost, "changeover_reduction": 0.5 * 0.2,
                                                                        "prep_reduction_h": 1.0})}
    costs = {"None": 0, "Ullage prep": 350_000, "Shore boost": 150_000, "Tank switching prepared": LEVER_COST_INR["tank_switch"],
             "Ullage prep + Shore boost": 500_000, "Ullage prep + Shore boost + Tank switching": 500_000 + LEVER_COST_INR["tank_switch"]}
    feas = {}
    for k in options:
        why = "Feasible"
        ok = True
        if "Ullage" in k and not ull_ok:
            ok, why = False, "No compatible tank can be drawn down in time"
        if "Shore" in k and not boost_ok:
            ok, why = False, "Booster/line not available or pressure limit reached"
        if "switching" in k and not sw_ok:
            ok, why = False, "No crew to prepare tank switching"
        if ok and "Shore" in k and vpump <= shore:
            why = "Feasible, but unloading is limited by the ship's pumps"
        feas[k] = (ok, why)
    with perf.stage("engine"):
        dec = decide(plan, options, costs, feas, n, "cautious" if crit.startswith("Cautious") else "expected")
    best = dec[dec.recommended].iloc[0]
    if best.option != "None":
        ui.insight(f"<b>RECOMMENDED: {best.option}</b> - expected net benefit <b>{ui.lakh(best.net_inr)}</b> "
                   f"({ui.lakh(best.avoided_inr)} avoided for {ui.lakh(best.cost_inr)}).", "good")
        ui.kpis([ui.kpi("Time saved in port", f"{best.gross_h_saved:.1f} h", "expected", "good"),
                 ui.kpi("Counted time saved", f"{best.countable_h_saved:.1f} h", "under the contract", "good"),
                 ui.kpi("Penalty avoided", ui.lakh(best.avoided_inr), f"± {ui.lakh(1.96 * best.avoided_se_inr)} (95%)", "good"),
                 ui.kpi("Extra cost", ui.lakh(best.cost_inr), "per ship (assumption)", "neutral")])
        ranked = dec[(dec.feasible) & (dec.option != "None") & (dec.net_inr > 0)].sort_values("net_inr", ascending=False)
        if len(ranked) > 1 and abs(ranked.iloc[0].net_inr - ranked.iloc[1].net_inr) < 1.96 * max(ranked.iloc[0].avoided_se_inr, ranked.iloc[1].avoided_se_inr):
            ui.insight(f"<b>{ranked.iloc[0].option}</b> and <b>{ranked.iloc[1].option}</b> are within the simulation's error margin. "
                       "Choose on operational convenience, or switch to Detailed mode in the sidebar.", "warn")
    else:
        ui.insight("<b>RECOMMENDED: NO ACTION.</b> No feasible option has a positive expected net benefit"
                   + (" without worsening the bad case" if crit.startswith("Cautious") else "") + ". Monitor and re-check at berthing.", "warn")
    dd = dec.copy()
    dd["Net ₹ lakh"] = dd.net_inr / 1e5
    dd["Status"] = np.where(~dd.feasible, "Not feasible", np.where(dd.recommended, "Recommended",
                            np.where(dd.net_inr > 0, "Pays off", "Does not pay")))
    chart(ui.hbar(dd[dd.option != "None"].rename(columns={"option": "Option"}), "Option", "Net ₹ lakh",
                  "Net benefit by option (₹ lakh, after cost)", "₹ lakh", colour_field="Status",
                  colours={"Recommended": ui.GREEN, "Pays off": ui.TEAL, "Does not pay": ui.RED, "Not feasible": "#9AA5B1"}))
    if True:
        t = dec[["option", "note", "p_demurrage", "e_dem_inr", "p90_inr", "avoided_inr", "cost_inr", "net_inr"]].copy()
        for col in ["e_dem_inr", "p90_inr", "avoided_inr", "cost_inr", "net_inr"]:
            t[col] = t[col] / 1e5
        table(t.rename(columns={"option": "Option", "note": "Feasibility", "p_demurrage": "Chance of penalty",
                                "e_dem_inr": "Expected ₹ lakh", "p90_inr": "Bad case ₹ lakh", "avoided_inr": "Avoided ₹ lakh",
                                "cost_inr": "Cost ₹ lakh", "net_inr": "Net ₹ lakh"}).round(2))
    st.caption("Constraints checked: crude segregation and tank compatibility, booster and line pressure limits, ship pump "
               "capability (shore cannot receive faster than the ship pumps), single-jetty berth sequence.")
    with st.expander("Planning across the next 90 days of arrivals (optimisation, pre-computed on synthetic arrivals)"):
        st.markdown("When several ships compete for limited tank preparation and booster budget, an optimisation model "
                    "(mixed-integer linear programme) chooses one option per ship to minimise total expected demurrage + cost. "
                    "**Decision:** option per ship (yes/no). **Objective:** minimise Σ (expected demurrage + option cost). "
                    "**Constraints:** one option per ship; at most 2 tank preparations in any 10-day window; booster budget "
                    "₹9 lakh; no tank preparation where crude grades are incompatible. **Solver:** HiGHS via SciPy.")
        p = os.path.join(OUT_DIR, "tables", "milp_programme.csv")
        if os.path.exists(p):
            mp = pd.read_csv(p)
            mp["eta"] = pd.to_datetime(mp.eta).dt.strftime("%d %b %Y")
            for col in ["E_dem_none_inr", "E_dem_chosen_inr", "option_cost_inr", "net_saving_inr"]:
                mp[col] = mp[col] / 1e5
            table(mp[["voyage_id", "eta", "basis", "vessel", "cargo_t", "chosen", "E_dem_none_inr", "E_dem_chosen_inr",
                      "option_cost_inr", "net_saving_inr"]].rename(columns={
                "E_dem_none_inr": "Expected ₹ lakh (do nothing)", "E_dem_chosen_inr": "Expected ₹ lakh (chosen)",
                "option_cost_inr": "Cost ₹ lakh", "net_saving_inr": "Net saving ₹ lakh"}).round(2))
            ms = precomputed().get("milp", {})
            if ms:
                st.caption(f"Programme net saving vs doing nothing: {ui.lakh(ms['net_saving_vs_nothing_inr'])} "
                           f"over 12 ships (hypothetical). Solver status: {ms['status']}")


# ======================================================================== 6. TANK PLAN
def page_tanks():
    ui.page("🛢️", "Tank plan (ullage optimiser)", "Keep the right tank empty for the right ship.",
            pills=[("USER INPUT", "input"), ("OPTIMISED", "calculated")])
    c0 = st.columns(2)
    c0[0].date_input("Tank data as of (day 0)", value=date(2026, 12, 4), key="t_day0",
                     help="Day 0 of the plan. Arrival dates are counted from here.")
    c0[1].number_input("Planning horizon (days)", 7, 45, dc_.days, key="t_horizon")
    with st.expander("Tanks, arrivals and crude plan (inputs)", expanded=False):
        st.markdown("**Tanks** · cap_t capacity · heel_t unpumpable bottom · inv0_t stock now · grade0 crude family in the "
                    "tank (LS / MS / HS, blank = empty) · under_maint Yes = out of service for the whole planning horizon")
        st.data_editor(TDF0, num_rows="dynamic", width="stretch", key="tanks",
                       column_config={"under_maint": st.column_config.SelectboxColumn("under_maint", options=["No", "Yes"],
                                                                                      required=True, default="No"),
                                      "grade0": st.column_config.SelectboxColumn("grade0", options=["", "LS", "MS", "HS"])})
        if gfeed.ok:
            st.caption(f"Stock column replaced by the plant gauging feed: {tank_src}")
        st.markdown("**Expected arrivals** · arrival_date as per ETA · mmsi_imo lets the app take the date from the ship's "
                    "live AIS ETA · qty_t tonnes · dem_rate_usd_day penalty rate")
        st.data_editor(ss.get("arr_base", ADF0), num_rows="dynamic", width="stretch", key="arrivals",
                       column_config={"arrival_date": st.column_config.DateColumn("arrival_date", format="DD MMM YYYY"),
                                      "mmsi_imo": st.column_config.TextColumn("mmsi_imo", help="MMSI or IMO number for AIS lookup"),
                                      "grade": st.column_config.SelectboxColumn("grade", options=["LS", "MS", "HS"]),
                                      "vessel": st.column_config.TextColumn("vessel (ship name)")})
        k1, k2 = st.columns([1.2, 1])
        k1.checkbox("Take arrival dates from AIS where an MMSI / IMO is given (fresh positions only)", True, key="arr_ais_follow")
        from src.marine import ais as _AIS
        _ad = _AIS.AISStreamAdapter()
        _ok, _why = _ad.available()
        _ids = [str(x).strip() for x in adf_cur.get("mmsi_imo", pd.Series(dtype=str)) if str(x).strip() not in ("", "nan", "None")]
        if k2.button("Fetch these ships' ETAs from AISStream", disabled=not (_ok and _ids), key="arr_fetch",
                     help=_why if not _ok else ("Enter MMSI numbers first" if not _ids else "Listens for 30 s")):
            res_ = _ad.fetch((-90.0, -180.0, 90.0, 180.0), 30, mmsi=_ids)
            if res_.ok:
                ss["arr_ais"] = res_.data
                st.rerun()
            else:
                st.caption(f"⛔ {res_.message}")
        st.dataframe(adf_cur[["id", "vessel", "arrival_date", "eta_source"]], hide_index=True, width="stretch")
        st.markdown("**Plant throughput** (crude processed per day)")
        k1, k2 = st.columns([1, 1.4])
        if crude_df is not None:
            _in = crude_df[(crude_df.day >= 0) & (crude_df.day < horizon_cur)]["total_tpd"].dropna()
            k1.metric("Plant throughput (from the crude plan)", f"{thru_now:,.0f} t/day",
                      f"range {_in.min():,.0f}–{_in.max():,.0f}" if len(_in) else None, delta_color="off")
        else:
            k1.number_input("Plant throughput (t/day)", 1_000, 60_000, 16_000, 500, key="t_thru",
                            help="Used until a PIMS crude plan is uploaded or connected; then it is read from the plan.")
        k2.file_uploader("PIMS crude plan (CSV: date or day, throughput_tpd; optional LS_tpd, MS_tpd, HS_tpd)",
                         type="csv", key="pims_file")
        st.caption("Split by crude family (needed to keep incompatible crudes apart): "
                   + (("from the plan's family columns where given, otherwise " if crude_df is not None else "")
                      + "in proportion to the crude of each family available in tanks and arrivals: "
                      + ", ".join(f"{g} {v:.0%}" for g, v in shares.items())))
    st.caption(f"Tank levels: {tank_src} · Crude plan: {plan_src} · Incoming ship arrives on day {arrival_day} at "
               f"{arrival_hour:04.1f} h ({crude}, {cargo:,.0f} t) · matched to: {ship_match} (set on 🎯 Voyage readiness)")
    try:
        with perf.stage("solver"):
            fp = run_full_plan(TDF_JSON, PDF_JSON, PLAN_JSON, horizon_cur)
    except Exception as e:
        st.error(f"The tank plan could not be optimised: {e}")
        return
    o = fp["milp"]
    ui.section("Optimiser plan for all listed arrivals", f"solver time {fp['solve_s']:.1f} s")
    os_ = o["summary"]
    ui.kpis([ui.kpi("Ship-days waiting", f"{os_['total_delay_days']}", ui.money(os_["demurrage_inr"]) + " penalty", "good" if os_["total_delay_days"] == 0 else "warn"),
             ui.kpi("Tank switches", f"{os_['changeovers']}", "during discharge", "neutral"),
             ui.kpi("Plant short of crude plan", f"{os_['cdu_shortfall_t']:,.0f} t", "over the horizon", "neutral"),
             ui.kpi("Total plan cost", ui.money(os_["total_cost_inr"]), "penalty + switches + shortfall", "info")])
    if "not optimal" in str(o.get("status", "")).lower() or "infeasible" in str(o.get("status", "")).lower():
        st.warning(f"Solver status: {o['status']}. Check capacities, arrival days and the horizon.")
    al = o["alloc"].copy()
    rows = []
    for r_ in al.itertuples():
        if str(r_.tank).startswith("("):
            continue
        rows.append(dict(tank=r_.tank, start=r_.receive_day, end=r_.receive_day + 1, kind="Receiving",
                         label=f"{r_.parcel}"))
    for t in tdf_cur.itertuples():
        if TR.is_yes(getattr(t, "under_maint", "No")):
            rows.append(dict(tank=t.id, start=0, end=horizon_cur, kind="Maintenance", label="under maintenance"))
    c1, c2 = st.columns(2)
    with c1:
        if rows:
            chart(ui.gantt(pd.DataFrame(rows), "Optimiser plan: which tank receives which ship, by day"))
    with c2:
        inv = o["inventory"].copy()
        inv.index.name = "day"
        long = inv.reset_index().melt(id_vars="day", var_name="Tank", value_name="t")
        import altair as alt
        ch = alt.Chart(long, title="Planned tank stock (t)").mark_line().encode(
            x=alt.X("day:Q", title="Plan day"), y=alt.Y("t:Q", title="tonnes"), color=alt.Color("Tank:N", scale=alt.Scale(range=ui.CATS)))
        chart(ui._base(ch, 260))
    with st.expander("Allocation tables"):
        table(o["alloc"])
    with st.expander("How the optimiser works (decision variables, objective, constraints, solver)"):
        st.markdown("""
**Decision variables** - which crude family each tank holds; on which day each ship is received (0–4 days late);
tonnes of each ship into each tank; how much each tank feeds the plant each day; plant shortfall; tank re-designation.

**Objective (₹, minimise)** = waiting days × each ship's daily penalty + ₹2.5 lakh per extra tank switch
+ ₹1,500 per tonne the plant runs short of its crude plan + ₹5 lakh per tank changed to another crude family.

**Constraints** - no mixing of incompatible crude (light sweet only into light sweet; medium sour into medium or
heavy sour; heavy sour only into heavy sour) · tank capacity and unpumpable heel · 1 day settling after receipt before
feeding the plant · no receipt or feed during cleaning · at most 3 tanks per ship, at least 5,000 t per split · daily
crude plan by family · stock balance every day.

**Solver** - HiGHS (open-source) through SciPy, 60-second limit, daily time steps. SciPy's interface does not support
warm starts; the problem solves in about a second at this size, and results are cached until an input changes.
""")


# ======================================================================== 7. DISCHARGE RATE
def page_rate():
    ui.page("⏱️", "Discharge rate check", "Can the ship physically unload within its free time - and where is the bottleneck?",
            ["Required speed = cargo ÷ hours left for pumping after waiting, preparation, tank switches and stoppages.",
             "Achievable speed = the slowest link: ship pumps, shore pipeline at its pressure limit (physics), "
             "shore receiving figure, receiving tanks.",
             "The expected waiting hours are taken from the risk simulation by default.",
             "If the ship's pumps are the bottleneck, buying shore equipment will not help."],
            [("CALCULATED", "calculated"), ("ENGINEERING ASSUMPTIONS", "assumption")])
    with perf.stage("engine"):
        r = mc_risk(plan, base_p, n)
    sim_wait = round(r["e_prewait_countable_h"] * 2) / 2
    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown("**Time budget**")
        wait = st.number_input("Expected free time used before berthing (h)", 0.0, 500.0, float(min(sim_wait, 500.0)), 0.5,
                               help=f"Default from the risk simulation: {sim_wait:.1f} h.")
        tanks_n = st.number_input("Receiving tanks for this cargo", 1, 6, 3 if cargo > 90_000 else 2)
        chg = st.number_input("Stoppage per tank switch (h)", 0.0, 6.0, 1.25, 0.25)
        other = st.number_input("Other expected stoppages (h)", 0.0, 24.0, 1.0, 0.5)
    with r2:
        st.markdown("**Shore pipeline**")
        diam = st.number_input("Pipeline inner diameter (m)", 0.2, 1.5, 0.762, 0.01)
        length = st.number_input("Pipeline length (m)", 100.0, 20_000.0, 4_500.0, 100.0)
        pmax = st.number_input("Max pressure at ship's manifold (bar)", 2.0, 15.0, 7.0, 0.5)
        head = st.number_input("Height to lift crude into tank (m)", 0.0, 80.0, 25.0, 1.0)
    with r3:
        st.markdown("**Crude and tanks**")
        dens = st.number_input("Crude density (kg/m³)", 750.0, 1000.0, 860.0, 5.0)
        visc = st.number_input("Viscosity at line temperature (cSt)", 1.0, 500.0, 12.0, 1.0)
        tfill = st.number_input("Max fill rate per tank (t/h)", 500.0, 10_000.0, 3_000.0, 100.0)
        tpar = st.number_input("Tanks receiving at the same time", 1, 4, 2)
        boost = st.number_input("Shore booster capacity added (t/h)", 0.0, 5_000.0, 0.0, 100.0)
    prep_h, post_h, slow_h, slow_f = 3.0, 2.0, 0.5, 0.3   # hose connection & sampling, end of pumping to hoses off, slow fill
    use_ops = st.checkbox(f"Include operations' shore receiving figure ({shore:,.0f} t/h from the sidebar) as a link", True)

    def calc(wait_h):
        return rate_calc(RateInputs(cargo_t=cargo, laytime_allowed_h=laytime, expected_countable_wait_h=wait_h,
                                    prep_h=prep_h, post_h=post_h, receiving_tanks=int(tanks_n), changeover_h=chg,
                                    slow_fill_h_per_tank=slow_h, slow_fill_fraction=slow_f, other_stoppage_h=other,
                                    vessel_pump_tph=vpump, tank_max_fill_tph=tfill, tanks_in_parallel=int(tpar),
                                    booster_tph=boost, demurrage_rate_usd_day=rate,
                                    shore_receiving_tph=shore if use_ops else 0.0),
                         Pipeline(inner_diameter_m=diam, length_m=length, static_head_m=head, max_manifold_pressure_bar=pmax),
                         Crude(density_kg_m3=dens, viscosity_cst=visc))
    with perf.stage("engine"):
        out = calc(wait)
        lo, hi = calc(max(0.0, wait - 4)), calc(wait + 4)
    stone = {"FEASIBLE": "good", "AT RISK": "warn"}.get(out["status"], "bad")
    ui.kpis([ui.kpi("Required speed", f"{out['required_tph']:,.0f} t/h", f"{out['available_pumping_h']:.1f} h left for pumping", "info"),
             ui.kpi("Achievable speed", f"{out['achievable_tph']:,.0f} t/h", f"bottleneck: {out['bottleneck']}", "neutral"),
             ui.kpi("Status", out["status"].title(), f"margin {out['margin']:+.0%}", stone),
             ui.kpi("Penalty if unchanged", ui.lakh(out["expected_demurrage_usd"] * FX), f"{out['expected_overrun_h']:.1f} h over free time", stone)])
    ch = out["chain"].copy()
    import altair as alt
    bars = alt.Chart(ch, title="Capacity of each link vs required speed (t/h)").mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("Link:N", sort="x", title=None, axis=alt.Axis(labelLimit=280)), x=alt.X("Capacity (t/h):Q", title="t/h"),
        color=alt.condition(alt.datum.Bottleneck, alt.value(ui.RED), alt.value(ui.SLATE)),
        tooltip=["Link:N", "Capacity (t/h):Q", "Headroom vs required (t/h):Q"])
    rule = alt.Chart(pd.DataFrame({"x": [out["required_tph"]]})).mark_rule(color=ui.SKY, size=3).encode(x="x:Q")
    c1, c2 = st.columns([1.4, 1])
    with c1:
        chart(ui._base(alt.layer(bars, rule), 220))
        st.caption("Blue line = required speed. Red bar = bottleneck.")
    with c2:
        table(pd.DataFrame({"Waiting before berthing": [f"{max(0, wait - 4):.1f} h", f"{wait:.1f} h", f"{wait + 4:.1f} h"],
                            "Required t/h": [f"{x['required_tph']:,.0f}" for x in (lo, out, hi)],
                            "Status": [x["status"].title() for x in (lo, out, hi)],
                            "Penalty": [ui.lakh(x["expected_demurrage_usd"] * FX) for x in (lo, out, hi)]}))
        st.caption("Range: the same check with 4 hours less and more waiting.")
    if out["status"] == "NOT ACHIEVABLE":
        where = ("cutting waiting time before pumping" if "Vessel" in out["bottleneck"] else
                 f"adding about {out['extra_capacity_needed_tph']:,.0f} t/h at the {out['bottleneck'].lower()}")
        ui.insight(f"The ship cannot finish in free time. The bottleneck is <b>{out['bottleneck'].lower()}</b>, so the useful "
                   f"lever is <b>{where}</b>." + (" Buying shore equipment would be wasted money." if "Vessel" in out["bottleneck"] else ""), "bad")
    else:
        ui.insight(f"The ship can finish within free time at {out['achievable_tph']:,.0f} t/h (status: {out['status'].lower()}).", stone)
    st.caption(f"Pipeline flow speed at the pressure limit: {out['pipeline']['velocity_ms']:.2f} m/s - check against the "
               "terminal's velocity and static-electricity limits. Engineering defaults are illustrative.")


# ======================================================================== 8. LAYTIME & BILL CHECK
DEFAULT_EVENTS = pd.DataFrame({"Event": ["Arrived at anchorage", "Ready notice (NOR) tendered", "Free pratique granted",
                                         "All fast (tied up)", "Discharge commenced", "Discharge completed", "Hoses disconnected"],
                               "Timestamp": pd.to_datetime(["2025-07-14 19:00", "2025-07-14 20:00", "2025-07-14 21:00",
                                                            "2025-07-16 00:30", "2025-07-16 03:30", "2025-07-17 17:30",
                                                            "2025-07-17 19:30"])})
DEFAULT_DELAYS = pd.DataFrame({"cause": ["ULLAGE_NOT_READY", "SHIFTING_ANCH_TO_BERTH", "SHORE_BREAKDOWN", "VESSEL_PUMP", "WEATHER_STORM"],
                               "start": pd.to_datetime(["2025-07-15 06:00", "2025-07-15 22:00", "2025-07-16 14:00",
                                                        "2025-07-16 22:00", "2025-07-17 09:00"]),
                               "end": pd.to_datetime(["2025-07-15 22:00", "2025-07-16 00:30", "2025-07-16 18:00",
                                                      "2025-07-17 00:00", "2025-07-17 12:00"])})


def page_laytime():
    ui.page("🧾", "Laytime & bill check", "Is this demurrage bill correct? The contract is applied to every hour of the timesheet.",
            ["Enter the timesheet events and every delay with its cause (or upload them as CSV). The statement updates as you type.",
             "Set the contract terms under **Contract terms**; every rule the engine applies can be changed for this contract.",
             "Enter the owner's bill and the date it arrived to see over-billing and whether the claim is time-barred.",
             "Amber flags mark points where the contract is ambiguous: they need chartering or legal review, not a guess.",
             "Download the statement, the hour-by-hour table and a full audit file for the record."],
            [("USER INPUT", "input"), ("WORKED EXAMPLE (ILLUSTRATIVE)", "synthetic"), ("CALCULATED", "calculated")])
    c1, c2 = st.columns([1, 1.25])
    with c1:
        st.markdown("**Timesheet events**")
        up = st.file_uploader("Upload delays CSV (optional: cause, start, end)", type="csv", key="sof_up")
        ev = st.data_editor(DEFAULT_EVENTS, width="stretch", key="lt_events", disabled=["Event"], hide_index=True,
                            column_config={"Timestamp": st.column_config.DatetimeColumn("Timestamp", format="DD MMM YYYY HH:mm", step=60)})
    with c2:
        st.markdown("**Delays and their causes**")
        dl0 = DEFAULT_DELAYS
        if up is not None:
            try:
                dl0 = pd.read_csv(up)
                dl0["start"], dl0["end"] = pd.to_datetime(dl0["start"]), pd.to_datetime(dl0["end"])
                dl0 = dl0[["cause", "start", "end"]]
            except Exception:
                st.error("The delays file needs columns cause, start, end (dates like 2025-07-15 06:00). Using the example.")
                dl0 = DEFAULT_DELAYS
        dl = st.data_editor(dl0, num_rows="dynamic", width="stretch", key="lt_delays", hide_index=True,
                            column_config={"cause": st.column_config.SelectboxColumn("Cause", options=list(CAUSES), required=True),
                                           "start": st.column_config.DatetimeColumn("Start", format="DD MMM YYYY HH:mm", step=60),
                                           "end": st.column_config.DatetimeColumn("End", format="DD MMM YYYY HH:mm", step=60)})
    with st.expander("Contract terms for this bill", expanded=True):
        _apply_bill_terms_from_source()
        lk = ss.get("b_locked", False)
        k1, k2, k3, k4 = st.columns(4)
        layer = k1.radio("Contract layer", ["CHARTER_PARTY", "SALE_CONTRACT"], key="b_layer",
                         help="Charter party (FOB) or purchase contract (CFR).")
        rev = k1.checkbox("Reversible laytime (load + discharge share one allowance)", key="b_rev", disabled=lk)
        if rev:
            tot_lt = k2.number_input("Total laytime, load + discharge (h)", 0.0, 400.0, key="b_tot_lt", disabled=lk)
            used_load = k2.number_input("Already used at load port (h)", 0.0, 400.0, key="b_used_load")
            lt = max(0.0, tot_lt - used_load)
            k2.caption(f"Allowed at discharge = {lt:.1f} h")
        else:
            lt = k2.number_input("Laytime allowed at discharge (h)", 0.0, 400.0, key="b_lt", disabled=lk)
        rt = k2.number_input("Demurrage rate (USD/day)", 0, 300_000, step=500, key="b_rt", disabled=lk)
        notice = k3.number_input("Notice period after NOR (h)", 0.0, 48.0, step=0.5, key="b_notice", disabled=lk)
        rule = k3.selectbox("Laytime starts at", ["EARLIER_OF_NOTICE_OR_ALLFAST", "NOTICE_ONLY", "ALLFAST_ONLY"], key="b_rule",
                            disabled=lk, format_func={"EARLIER_OF_NOTICE_OR_ALLFAST": "Earlier of notice expiry or all fast",
                                                      "NOTICE_ONLY": "Notice expiry only", "ALLFAST_ONLY": "All fast only"}.get)
        nwin = k3.checkbox("NOR only valid 06:00–18:00", key="b_nwin", disabled=lk)
        fpreq = k3.checkbox("NOR needs free pratique first", key="b_fpreq", disabled=lk)
        half = k4.multiselect("Causes counted at half rate", list(CAUSES), key="b_half", disabled=lk)
        half_dem = k4.checkbox("Half rate still applies once on demurrage", key="b_half_dem", disabled=lk)
        shift_rule = k4.radio("Shifting to berth while on demurrage", ["COUNT", "EXCLUDE"], horizontal=True, key="b_shift", disabled=lk)
        k5, k6, k7, k8 = st.columns(4)
        warranty = k5.number_input("Pumping warranty (h, 0 = none)", 0.0, 96.0, step=1.0, key="b_warranty", disabled=lk)
        desp = k6.number_input("Despatch rate (USD/day, 0 = none)", 0, 300_000, step=500, key="b_desp", disabled=lk)
        tbar = k7.number_input("Claim time bar (days, 0 = none)", 0, 730, step=5, key="b_tbar", disabled=lk)
        shex = k8.multiselect("Excepted days (SHEX)", list(WEEKDAYS), key="b_shex", disabled=lk,
                              help="Days that do not count as laytime, e.g. Sunday for SHEX. Empty = SHINC.")
        wwd = k8.checkbox("Weather working days (weather time excluded)", key="b_wwd", disabled=lk)
        if st.button("Copy free time and rate from the sidebar ship", disabled=lk):
            st.info(f"Sidebar: {laytime:.1f} h, USD {rate:,.0f}/day - enter these above if this bill is for that ship.")
    b1, b2, b3, b4 = st.columns(4)
    billed = b1.number_input("Owner's bill (USD, 0 = none)", 0.0, 5_000_000.0, 35_000.0, 500.0)
    bill_date = b2.date_input("Bill received on", date(2025, 8, 5))
    shore_r = b3.checkbox("Shore pressure restriction recorded", True)
    plogs = b4.selectbox("Ship's manifold pressure logs", ["Not available", "Show warranty pressure kept", "Show pressure not kept"])

    E = dict(zip(ev["Event"], pd.to_datetime(ev["Timestamp"])))
    keys = list(DEFAULT_EVENTS.Event)
    errs = validate_sof(E)
    ivs, bad_rows = [], 0
    for r_ in dl.itertuples():
        if pd.isna(r_.cause) or pd.isna(r_.start) or pd.isna(r_.end):
            continue
        if pd.to_datetime(r_.end) <= pd.to_datetime(r_.start):
            bad_rows += 1
            continue
        ivs.append(Interval(r_.cause, pd.to_datetime(r_.start).to_pydatetime(), pd.to_datetime(r_.end).to_pydatetime()))
    if bad_rows:
        st.warning(f"{bad_rows} delay row(s) end before they start and were ignored.")
    if errs:
        for e_ in errs:
            st.error(e_)
        return
    g_ = lambda k_: None if pd.isna(E.get(k_)) else E[k_].to_pydatetime()
    sof = VoyageSOF("BILL-CHECK", cargo, g_("Arrived at anchorage"), g_("Ready notice (NOR) tendered"), g_("Free pratique granted"),
                    g_("All fast (tied up)"), g_("Discharge commenced"), g_("Discharge completed"), g_("Hoses disconnected"), ivs,
                    shore_pressure_restricted=shore_r,
                    vessel_pressure_records_ok={"Not available": None, "Show warranty pressure kept": True,
                                                "Show pressure not kept": False}[plogs],
                    claim_submitted=datetime.combine(bill_date, time(12)) if billed > 0 else None,
                    claimed_usd=billed if billed > 0 else None)
    terms = ContractTerms(layer=layer, laytime_allowed_h=lt, demurrage_rate_usd_day=rt, notice_period_h=notice,
                          commence_rule=rule, nor_tender_window=(6, 18) if nwin else None, nor_requires_free_pratique=fpreq,
                          despatch_rate_usd_day=desp, half_rate_causes=tuple(half), half_rate_applies_on_demurrage=half_dem,
                          shifting_on_demurrage=shift_rule, pumping_warranty_h=warranty or None, time_bar_days=tbar or None,
                          excepted_weekdays=tuple(WEEKDAYS[d_] for d_ in shex),
                          excluded_causes=("WEATHER_STORM", "WEATHER_BERTHING") if wwd else ())
    bill_contract = ss.get("b_contract_label", "typed on this screen")
    if ss.get("b_locked") and ss.get("b_approved_terms"):        # approved contract: its exact engine terms win
        ov = ss["b_approved_terms"]
        terms = replace(terms, **{k_: v_ for k_, v_ in ov.items() if k_ in ContractTerms.__dataclass_fields__})
    try:
        with perf.stage("engine"):
            res = calculate(sof, terms)
    except Exception as e:
        st.error(f"The statement could not be calculated: {e}")
        return
    var_pct = (res.claim_variance_usd / res.demurrage_usd * 100) if (res.claimed_usd and res.demurrage_usd) else None
    bill_pct = (res.claim_variance_usd / res.claimed_usd * 100) if res.claimed_usd else None
    ui.kpis([ui.kpi("Correct demurrage", f"USD {res.demurrage_usd:,.0f}", ui.lakh(res.demurrage_usd * FX), "neutral"),
             ui.kpi("Owner's bill", f"USD {billed:,.0f}" if billed else "not entered",
                    (f"{bill_pct:.0f}% of the bill is overstated" if (bill_pct or 0) > 0 else
                     (f"{var_pct:+.0f}% vs correct" if var_pct is not None else "")), "bad" if (var_pct or 0) > 2 else "good"),
             ui.kpi("Over-billed", f"USD {max(0, res.claim_variance_usd or 0):,.0f}", ui.lakh(max(0, res.claim_variance_usd or 0) * FX),
                    "bad" if (res.claim_variance_usd or 0) > 1000 else "good"),
             ui.kpi("Time bar", "Claim time-barred" if res.time_barred else "Within time", f"limit {tbar} days" if tbar else "no limit",
                    "good" if res.time_barred else "neutral")])
    st.write("")
    ui.kpis([ui.kpi("Free-time clock started", f"{res.laytime_commenced:%d %b %H:%M}", f"valid NOR {res.nor_valid:%d %b %H:%M}", "neutral"),
             ui.kpi("Free time allowed", f"{res.laytime_allowed_h:.1f} h", "under this contract", "neutral"),
             ui.kpi("Time on penalty", f"{res.demurrage_h:.2f} h", f"warranty deduction {res.warranty_deduction_h:.1f} h", "warn" if res.demurrage_h else "good"),
             ui.kpi("Despatch earned", f"USD {res.despatch_usd:,.0f}", "if contracted", "good" if res.despatch_usd else "neutral")])
    if res.claimed_usd and (res.claim_variance_usd or 0) > 1000:
        ui.insight(f"The bill is overstated: USD {res.claimed_usd:,.0f} billed against USD {res.demurrage_usd:,.0f} correct. "
                   f"<b>{bill_pct:.0f}% of the amount billed</b>"
                   + (f" ({var_pct:.0f}% above the correct figure)" if var_pct is not None else " (no demurrage is due under this contract)")
                   + " should be disputed: "
                   f"<b>USD {res.claim_variance_usd:,.0f}</b> ({ui.lakh(res.claim_variance_usd * FX)}).", "bad")
    for f in res.flags:
        ui.insight(("⚖️ " if f.startswith("AMBIGUITY") else "ℹ️ ") + f, "warn" if (f.startswith("AMBIGUITY") or f.startswith("DATA")) else "info")
    excl = res.time_excluded_h
    half_red = res.half_rate_reduction_h
    steps = [("Clock running", res.gross_elapsed_h, "start"), ("Not counted", -excl, "delta"),
             ("Half-rate saving", -half_red, "delta"), ("Free time", -min(res.laytime_allowed_h, res.gross_elapsed_h - excl - half_red), "delta"),
             ("Warranty deduction", -res.warranty_deduction_h, "delta"), ("On penalty", res.demurrage_h, "end")]
    seg = res.segments.copy()
    seg["controllability"] = [ctrl_override.get(c_, x_) for c_, x_ in zip(seg.cause, seg.controllability)]
    c1, c2 = st.columns([1, 1.3])
    with c1:
        import altair as alt
        chart(ui.waterfall(steps, "From clock time to penalty time (hours)", "hours"))
    with c2:
        tl = seg.copy()
        tl["Treatment"] = tl.treatment.str.replace(r" \(on demurrage\)", "", regex=True)
        cmap = {"FULL": ui.NAVY, "HALF": ui.AMBER, "EXCLUDED": "#9AA5B1"}
        ch = alt.Chart(tl, title="Timeline: how each slice of time is counted").mark_bar(height=22).encode(
            x=alt.X("start:T", title=None), x2="end:T", y=alt.Y("phase:N", title=None, sort=["LAYTIME", "DEMURRAGE"]),
            color=alt.Color("Treatment:N", scale=alt.Scale(domain=list(cmap), range=list(cmap.values())), title=None),
            tooltip=["description:N", "cause:N", "treatment:N", alt.Tooltip("hours:Q", format=".2f"), "basis:N"])
        chart(ui._base(ch, 170))
    with st.expander("Hour-by-hour table (every slice, its cause, treatment and contract clause)", expanded=False):
        table(seg[["start", "end", "hours", "cause", "description", "side", "controllability", "phase", "treatment",
                   "weight", "counted_h", "basis"]])
    with st.expander("Laytime statement (text)"):
        st.code(laytime_statement(res))
    with st.expander("Delay classification (configurable)"):
        st.caption("Side = who caused it; Controllability = can the refinery act on it. Contract treatment (full / half / "
                   "not counted) is set separately under Contract terms. Changes apply here and on the History screens.")
        cdf = pd.DataFrame([dict(cause=k_, side=v_[0], controllability=ctrl_override.get(k_, v_[1]), description=v_[2])
                            for k_, v_ in CAUSES.items()])
        new = st.data_editor(cdf, width="stretch", hide_index=True, disabled=["cause", "side", "description"], key="ctrl_editor",
                             column_config={"controllability": st.column_config.SelectboxColumn(
                                 options=["Controlled", "Influenced", "External", "Vessel", "Contractual", "Baseline"])})
        ss["ctrl_override"] = {r_.cause: r_.controllability for r_ in new.itertuples() if r_.controllability != CAUSES[r_.cause][1]}
    audit = dict(app_version=VERSION, generated=datetime.now().isoformat(timespec="seconds"),
                 events={k_: (None if pd.isna(v_) else str(v_)) for k_, v_ in E.items()},
                 events_changed_from_example=[k_ for k_ in keys if str(E.get(k_)) != str(DEFAULT_EVENTS.set_index("Event").Timestamp[k_])],
                 delays=[dict(cause=i.cause, start=str(i.start), end=str(i.end)) for i in ivs],
                 contract=json.loads(json.dumps(terms.__dict__, default=str)), owner_bill_usd=billed, bill_received=str(bill_date),
                 result=json.loads(json.dumps(res.summary(), default=str)), classification_overrides=ctrl_override)
    audit["contract_source"] = bill_contract
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("⬇ Laytime statement (.txt)", laytime_statement(res), "laytime_statement.txt")
    d2.download_button("⬇ Hour-by-hour table (.csv)", seg.to_csv(index=False), "laytime_segments.csv", "text/csv")
    d3.download_button("⬇ Full audit record (.json)", json.dumps(audit, indent=2, default=str), "laytime_audit.json", "application/json")
    sap_rows = SAP.liability(vessel_name or "BILL-CHECK", "BILL-CHECK", bill_contract, res.demurrage_usd, billed or None, FX,
                             terms.laytime_allowed_h, res.laytime_used_h, res.demurrage_h, terms.demurrage_rate_usd_day,
                             time_barred=res.time_barred, flags=" | ".join(res.flags))
    d4.download_button("⬇ SAP-ready record (.csv)", SAP.to_csv(sap_rows), "demurrage_sap_export.csv", "text/csv",
                       help="Layout for HPCL's SAP team to map (docs/SAP_INTEGRATION.md). No live SAP connection.")


# ======================================================================== 9. HISTORY & ACCURACY
def page_history():
    ui.page("📈", "History & prediction accuracy", "Recurring bottlenecks in past calls, and how well the forecasts work.",
            ["**History:** every past voyage is re-checked by the contract engine; use it to find recurring bottlenecks and "
             "compare vessel classes, load ports and contract types.",
             "**Prediction method:** shows which past visits resemble the incoming ship (history-based mode) and what the "
             "ML odds models predict.", "**Back-test:** forecasts later ships using only earlier ones and compares with what happened.",
             "**Forecast log:** each forecast is saved on the 📒 Forecast log screen; actuals entered there prove accuracy month by month."],
            [("HISTORY: SYNTHETIC" if not (v_b or e_b) else "HISTORY: UPLOADED", "synthetic" if not (v_b or e_b) else "actual")])
    try:
        vv, a, problems = history_bundle(v_b, e_b, json.dumps(ctrl_override, sort_keys=True))
    except ValueError as e:
        st.error(f"History could not be analysed: {e}")
        return
    t1, t2, t3, t4 = st.tabs(["Recurring bottlenecks", "Comparisons", "Prediction method & back-test", "Improving accuracy"])
    with t1:
        grp = a[a.dem_inr > 0].groupby("group").agg(dem_inr=("dem_inr", "sum"), calls=("voyage_id", "nunique")).reset_index()
        grp["share"] = grp.dem_inr / grp.dem_inr.sum()
        grp = grp.sort_values("dem_inr", ascending=False)
        top = grp.iloc[0]
        ui.insight(f"<b>{top.group}</b> recurs most: it added demurrage on <b>{top.calls}</b> of {len(vv)} calls "
                   f"({100 * top.share:.0f}% of all demurrage, {ui.crore(top.dem_inr)}).", "bad")
        c1, c2 = st.columns(2)
        with c1:
            g2 = grp.assign(**{"Calls affected": grp.calls})
            chart(ui.hbar(g2, "group", "Calls affected", "Calls where each cause added demurrage", "calls", colour=ui.AMBER, fmt=",.0f"))
        with c2:
            ca = a[a.dem_inr > 0].groupby("controllability").dem_inr.sum().reset_index()
            ca["₹ crore"] = ca.dem_inr / 1e7
            chart(ui.donut(ca, "controllability", "₹ crore", title="By controllability (₹ crore)"))
        ui.section("Most expensive calls")
        table(HA.worst_calls(vv, a, 10))
        pre = precomputed()
        if pre.get("tornado"):
            td = pd.DataFrame(pre["tornado"])
            long = pd.concat([pd.DataFrame({"Driver": td.driver, "Case": "Low", "₹ crore/yr": td.low_case}),
                              pd.DataFrame({"Driver": td.driver, "Case": "High", "₹ crore/yr": td.high_case})])
            ui.section("Sensitivity of the programme's annual net benefit (pre-computed, synthetic)",
                       "One input at a time moved to its low and high value.")
            chart(ui.grouped_compare(long, "Driver", "Case", "₹ crore/yr", "", "₹ crore a year", {"Low": ui.SKY, "High": ui.NAVY}, 300))
        if problems:
            st.warning(f"{len(problems)} voyage(s) skipped: " + "; ".join(problems[:5]))
    with t2:
        comps = HA.comparisons(vv)
        cols = st.columns(len(comps))
        for c_, (lab, dfc) in zip(cols, comps.items()):
            with c_:
                chart(ui.hbar(dfc, lab, "avg_demurrage_lakh", f"Average demurrage by {lab.lower()} (₹ lakh)", "₹ lakh", colour=ui.TEAL))
        for lab, dfc in comps.items():
            with st.expander(f"Table: {lab}"):
                table(dfc.round(1).rename(columns={"calls": "Calls", "avg_demurrage_lakh": "Avg ₹ lakh", "pct_over": "% over free time",
                                                   "avg_wait_h": "Avg wait h"}))
    with t3:
        st.markdown("**How a forecast is built:** past-delay database → similar past visits (weighted nearest neighbours) → "
                    "replays built from real delays → this ship's cargo, pumps and contract → contract engine → rupees.")
        try:
            hdb_show, _, _ = load_history(v_b, e_b)
            R_show = resampler or HR.prepare(hdb_show, plan, vessel_id)
            st.markdown("**Similar-visit pools** (history-based mode)")
            table(HR.pool_table(R_show))
            with st.expander("Past visits that most resemble the incoming ship"):
                table(HR.similar_visits(R_show, 10))
        except ValueError as e:
            st.error(str(e))
        try:
            m_all, n_all = (models, n_hist) if (use_ml and models) else load_models(v_b)
            st.markdown("**ML-predicted odds for this ship vs fixed assumptions**")
            table(ML.summary_table(m_all, plan, ops_from_inputs(ullage_ready_prob=1 - raw_p_manual, shore_cap_tph=shore)))
            with st.expander("How well each odds model predicted the latest voyages"):
                table(ML.test_table(m_all))
        except ValueError as e:
            st.error(str(e))
        st.markdown("**Back-test** - forecasts each of the latest third of voyages using only earlier voyages (about a minute).")
        if st.button("Run back-test"):
            with perf.stage("engine"):
                summ, detail = run_backtest(v_b, e_b, 200)
            table(summ)
            best = summ.sort_values("Brier score (chance of penalty)").iloc[0]
            ui.insight(f"Best at forecasting the chance of a penalty: <b>{best.Method}</b> (Brier {best['Brier score (chance of penalty)']:.3f}; "
                       "lower is better). Keep a method only if it beats the naive average.", "info")
            with st.expander("Ship-by-ship forecasts vs actual"):
                table(detail)
            st.caption("On the bundled synthetic history the fixed assumptions are the data's own generator, so they score about "
                       "as well as resampling; real timesheets are needed to tell the methods apart.")
    with t4:
        st.caption("Forecasts and their actual outcomes are kept on the 📒 Forecast log screen, which scores accuracy month by month.")
        ui.section("Best ways to improve accuracy, most important first")
        st.markdown("""
1. **Clean data.** Tag every delay in every past timesheet with a consistent cause code and start and end times. *In this app: upload past voyages and delay events in the sidebar.*
2. **Better early information:** live berth line-up and ship tracking (AIS), tank gauging and the processing plan, weather forecasts, each ship's past pumping record and ETA updates. *In this app: congestion index, tank plan (gauging / PIMS uploads), month, cargo and vessel ID.*
3. **Re-forecast as the ship approaches:** at 48 h, 24 h, at the ready notice and at berthing. *In this app: update the sidebar and save each forecast in the log.*
4. **Calculate what can be calculated.** Contract rules and pumping time are worked out exactly; only uncertain delays are predicted. *In this app: the contract engine and the discharge rate check.*
5. **Test honestly on later ships.** A "60% chance" should mean about 6 in 10 such ships pay. *In this app: the back-test.*
6. **Close the loop.** Record predicted vs actual after every ship, retrain every few months, watch for changes (new berth, new pumps). *In this app: the forecast log; recent years weigh more (half-life 2 years).*
""")


# ======================================================================== 11. FORECAST LOG
def page_log():
    ui.page("📒", "Forecast log", "Do the forecasts come true? Proof month by month, on our own ships.",
            ["Save a forecast from **Next-ship risk** (button under the headline figures) or below - ideally at 7 days, "
             "48 h, 24 h, at the ready notice and at berthing.",
             "After the ship sails, type the **validated demurrage** (₹ lakh, 0 if none) in the table and press Save.",
             "Accuracy is scored per month of arrival against a **naive rule** (the share of ships that paid in earlier "
             "months). Skill above 0 means the app beats the naive rule; P90 coverage near 90% means the bad-case figures are honest.",
             f"Stored in `{os.path.relpath(LOG_PATH, ROOT) if LOG_PATH.startswith(ROOT) else LOG_PATH}`. On Streamlit Cloud the "
             "disk is wiped on restart: download the CSV regularly, or set FORECAST_LOG_PATH to persistent storage."],
            [("USER INPUT", "input"), ("CALCULATED", "calculated")])
    try:
        df = FL.load(LOG_PATH)
    except Exception as e:
        st.error(f"The forecast log could not be opened ({e}).")
        return
    with st.container(border=True):
        st.markdown(f"**Current forecast** · {ship_line()}")
        r_now = sim(base_p)
        log_button(r_now, "log")
        prov = SAP.provision(vessel_name or vclass, str(ss.get("v_mmsi", "") or ""), vessel_id, contract_label, eta_dt,
                             r_now["e_dem_usd"], r_now["p90_dem_usd"], r_now["p_demurrage"], FX, cargo, laytime, rate)
        st.download_button("⬇ SAP-ready provision proposal (.csv)", SAP.to_csv([prov]), "demurrage_provision_sap.csv", "text/csv",
                           help="Forecast exposure as a provision proposal for HPCL's SAP team (docs/SAP_INTEGRATION.md). Not posted anywhere.")
    if df["synthetic"].eq(1).any():
        st.warning("The log contains SYNTHETIC demonstration rows (notes = 'SYNTHETIC DEMO'). They show how the "
                   "screen works and say nothing about real accuracy. Remove them before reporting.")
    ui.section("Accuracy month by month")
    c1, c2 = st.columns([1.2, 1])
    which = c1.selectbox("Which forecast per ship to score", ["latest"] + FL.STAGES,
                         format_func=lambda x: "Latest forecast before arrival" if x == "latest" else x)
    excl = c2.checkbox("Leave out SYNTHETIC demo rows", True)
    d = FL.closed(df[df["synthetic"].eq(0)] if excl else df, which)
    if d.empty:
        ui.insight("No closed forecasts yet: accuracy appears once actual penalties are entered for ships that have "
                   "sailed. Nothing is estimated or filled in for you.", "info")
    else:
        o = FL.overall(d)
        sk = 1 - o["brier"] / o["brier_naive"] if o["brier_naive"] > 0 else float("nan")
        ui.kpis([ui.kpi("Ships scored", f"{o['ships']}", f"over {o['months']} month(s)", "info"),
                 ui.kpi("Chance of penalty: Brier", f"{o['brier']:.3f}", f"naive rule {o['brier_naive']:.3f} · lower is better",
                        "good" if o["brier"] < o["brier_naive"] else "bad"),
                 ui.kpi("Skill vs naive", f"{sk:+.0%}" if sk == sk else "-", "> 0 = better than the naive rule",
                        "good" if sk > 0 else "bad"),
                 ui.kpi("Average rupee error", ui.lakh(o["mae"] * 1e5), "per ship, expected vs actual", "neutral"),
                 ui.kpi("Within bad case (P90)", f"{o['coverage']:.0%}" if o["coverage"] == o["coverage"] else "-",
                        "about 90% if ranges are honest", "neutral")])
        m = FL.monthly(d)
        import altair as alt
        long = m.melt(id_vars="Month", value_vars=["Brier (app)", "Brier (naive)"], var_name="Method", value_name="Brier")
        ch = alt.Chart(long, title="Brier score by month (lower is better)").mark_line(point=True).encode(
            x=alt.X("Month:N", title=None), y=alt.Y("Brier:Q"),
            color=alt.Color("Method:N", scale=alt.Scale(range=[ui.TEAL, "#9aa4b2"])))
        cc1, cc2 = st.columns([1.4, 1])
        with cc1:
            chart(ui._base(ch, 260))
        with cc2:
            cal = FL.calibration(d)
            st.markdown("**Do the risk bands come true?**")
            table(cal.round(2))
            st.caption("For honest forecasts the actual share paid sits close to the forecast chance in each band.")
        table(m.round(3))
    ui.section("Log entries", "Enter actual penalties here; Save writes them to the log.")
    ed = st.data_editor(df, hide_index=True, width="stretch", key="log_ed", num_rows="dynamic",
                        disabled=[c for c in FL.COLUMNS if c not in ("actual_inr_lakh", "notes", "stage", "vessel_id")],
                        column_config={"actual_inr_lakh": st.column_config.NumberColumn("Actual penalty (₹ lakh)", min_value=0.0),
                                       "p_demurrage": st.column_config.NumberColumn("Chance of penalty", format="%.2f"),
                                       "stage": st.column_config.SelectboxColumn("Stage", options=FL.STAGES)})
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("💾 Save changes", type="primary"):
        FL.save_all(LOG_PATH, ed)
        st.rerun()
    b2.download_button("⬇ Download log (CSV)", df.to_csv(index=False), "forecast_log.csv", "text/csv")
    up = b3.file_uploader("Import a log CSV (merges by log_id)", type="csv", key="log_up", label_visibility="collapsed")
    if up is not None and ss.get("log_up_done") != up.file_id:
        k = FL.merge(LOG_PATH, pd.read_csv(up))
        ss["log_up_done"] = up.file_id
        st.success(f"{k} rows imported.")
        st.rerun()
    with b4.popover("Demo rows"):
        st.caption("Fills the log with SYNTHETIC forecasts and outcomes from the bundled history back-test (about a "
                   "minute), so the screen can be shown before real ships are logged. Labelled and removable.")
        if st.button("Add SYNTHETIC demo rows"):
            with perf.stage("engine"):
                _, det = run_backtest(None, None, 200)
                _, vv_, _ = load_history(None, None)
            vv_ = vv_.set_index("voyage_id")
            rows = []
            for r_ in det.itertuples():
                v_ = vv_.loc[r_.voyage_id]
                rows.append(dict(forecast_made="", stage="48 h before arrival", app_version=VERSION, vessel_id=str(r_.voyage_id),
                                 vessel_class=v_.get("vessel_type", ""), eta=pd.Timestamp(v_["actual_arrival"]).strftime("%Y-%m-%d %H:%M"),
                                 delay_source="historical resampling (back-test)", p_demurrage=r_.hist_p,
                                 expected_inr_lakh=r_.hist_inr_lakh, actual_inr_lakh=r_.actual_inr_lakh,
                                 notes="SYNTHETIC DEMO", synthetic=1))
            FL.merge(LOG_PATH, pd.DataFrame(rows))
            st.rerun()
        if st.button("Remove demo rows"):
            FL.save_all(LOG_PATH, df[df["synthetic"].eq(0)])
            st.rerun()


# ======================================================================== dispatch
def page_jd():
    marine_page.render(dict(chart=chart, table=table, FX=FX, n=n, vclass=vclass, cargo=cargo, eta_dt=eta_dt,
                            laytime=laytime, rate=rate, window=window, basis=basis))


# ======================================================================== v2.4.0 operational screens
def _plan_fn(eta, cargo, queue, vpump):
    return make_plan(vclass, cargo, eta, basis, laytime, rate, window, queue, ullage_tight, vpump, terms_override=terms_override)


OPS = dict(FX=FX, n=n, plan=plan, base_p=base_p, vclass=vclass, cargo=cargo, crude=crude, eta_dt=eta_dt, laytime=laytime,
           rate=rate, basis=basis, window=window, vpump=vpump, shore=shore, queue=queue, cong=cong, proj=proj,
           ullage_ready=ullage_ready, TDF_JSON=TDF_JSON, PDF_JSON=PDF_JSON, PLAN_JSON=PLAN_JSON, horizon=horizon_cur,
           day0=day0, arrival_day=arrival_day, replace_id="" if ship_match.startswith("Add") else ship_match,
           match_opts=match_opts, ship_match=ship_match, adf=adf_cur,
           TANK_SRC=TANK_SRC, DELAY_SRC=DELAY_SRC, contract_label=contract_label, vessel_id=vessel_id,
           vessel_name=vessel_name or vessel_id or f"{vclass} (incoming ship)", imo=str(ss.get("v_mmsi", "") or "").strip(),
           eta_basis="AIS (live)" if ss.get("v_follow") else "typed in the sidebar", ship_line=ship_line, risk=sim,
           plan_fn=_plan_fn, chart=chart, table=table, perf=perf, ROOT=ROOT, VERSION=VERSION, LOG_PATH=LOG_PATH,
           ALERT_PATH=ALERT_PATH, CONTRACT_PATH=CONTRACT_PATH, v_bytes=v_b,
           watch_inputs=dict(vclass=vclass, cargo=cargo, crude=crude, eta=eta_dt.isoformat(), basis=basis, laytime=laytime,
                             rate=rate, window=window, queue=queue, vpump=vpump, terms_override=terms_override),
           mi_ctx=dict(imo=str(ss.get("v_mmsi", "") or "").strip(), eta_live=bool(ss.get("v_follow")),
                       eta_basis="AIS (live)" if ss.get("v_follow") else "typed in the sidebar",
                       tank_live=gfeed.ok, tank_src=tank_src, plan_live=pfeed.ok, plan_src=plan_src,
                       maint_given=bool(tdf_cur["under_maint"].map(TR.is_yes).any()) if "under_maint" in tdf_cur else False,
                       arrivals_n=len(pdf_cur), rate_given=False,
                       rate_basis=f"sidebar pump rate {vpump:,} t/h, shore {shore:,} t/h (defaults unless changed)",
                       jetty_live=bool(cong is not None and cong.ok and not cong.source.startswith("Synthetic")),
                       jetty_basis=(f"Jawahar Dweep forecast ({cong.source})" if (cong is not None and cong.ok) else "manual index")))


def page_ready():
    ops_pages.page_readiness(OPS)


def page_alerts():
    ops_pages.page_alerts(OPS)


def page_clock():
    ops_pages.page_clock(OPS)


def page_contract():
    ops_pages.page_contract(OPS)


def page_calib():
    ops_pages.page_calibration(OPS)


# automatic check for a WATCHED voyage whenever it is recalculated (no e-mail for voyages not watched)
try:
    _wk = ops_pages.voyage_key(OPS)
    _w = AL.watched(ALERT_PATH)
    if len(_w) and _wk in set(_w.vessel_key) and section not in ("alerts",):
        with perf.stage("alerts"):
            _sent = AL.run_checks(ALERT_PATH, ROOT, _wk, ops_pages.snapshot(OPS, ops_pages.bundle(OPS)), datetime.now(),
                                  test_mode=not AL.smtp_configured())
        for _a in _sent:
            st.toast(f"🔔 {_a['severity']} {_a['kind']} alert issued for {_a['vessel']} ({_a['delivery']})")
except Exception as _e:
    st.sidebar.caption(f"Alert check skipped: {_e}")

PAGES = {"jd": page_jd, "overview": page_overview, "risk": page_risk, "whatif": page_whatif, "avoid": page_avoid,
         "recommend": page_recommend, "tanks": page_tanks, "rate": page_rate, "laytime": page_laytime,
         "history": page_history, "log": page_log, "ready": page_ready, "alerts": page_alerts, "clock": page_clock,
         "contract": page_contract, "calib": page_calib}
PAGES[section]()
st.markdown(f'<div class="perf" style="margin-top:24px;border-top:1px solid {ui.BORDER};padding-top:8px">'
            f'Crude Demurrage DSS v{VERSION} · release {RELEASE} · prototype on synthetic data and illustrative assumptions - '
            'contract logic must be reviewed by chartering / legal before operational use.</div>', unsafe_allow_html=True)
perf_box.markdown(perf.html(MC_STATS["hits"] - _hits0, MC_STATS["misses"] - _miss0), unsafe_allow_html=True)
