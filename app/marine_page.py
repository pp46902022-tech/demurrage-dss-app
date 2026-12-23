"""Jawahar Dweep - marine congestion prediction, berth scheduling and demurrage avoidance (first screen of the DSS).

Rendering only: all calculations live in src/marine/. Sub-screens are selected with a pill bar so that only the
open one is computed (keeps every input change well under the 10 s target).
"""
from __future__ import annotations

import io
import json
from datetime import datetime, timedelta
from typing import Dict, Optional

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import ui


APP_VERSION = "2.4.0"


def _refresh_stale_modules(expected: str = APP_VERSION):
    """After a code update Streamlit re-runs this page but may keep older copies of the calculation modules in
    memory (they are only loaded once per server process). If the loaded version is not the expected one, reload
    them in dependency order and clear the result caches."""
    import importlib
    import sys
    import src.marine as pkg
    if getattr(pkg, "API_VERSION", None) == expected:
        return
    importlib.reload(pkg)
    order = ["src.laytime_engine", "src.marine.config", "src.marine.geo", "src.marine.compat", "src.marine.queue_sim",
             "src.marine.tide", "src.marine.weather", "src.marine.models", "src.marine.ais", "src.marine.tracking",
             "src.marine.ingest", "src.marine.db", "src.marine.synthetic", "src.marine.engine", "src.marine.jci",
             "src.marine.demurrage", "src.marine.recommend", "src.marine.backtest"]
    for name in order:
        if name in sys.modules:
            importlib.reload(sys.modules[name])
    st.cache_resource.clear()
    st.cache_data.clear()


_refresh_stale_modules()
from src.laytime_engine import ContractTerms  # noqa: E402
from src.marine import (ais as AIS, backtest as BT, compat, config as CFG, db as DB, demurrage as DEM,  # noqa: E402
                        engine as EN,
                        geo as GEO, ingest as ING, jci as JCI, recommend as REC, synthetic as SYN, tide as TIDE,
                        tracking as TRK, weather as WX)
from src.marine.queue_sim import COMPONENT_LABEL, COMPONENTS, berth_timeline

SUBS = {"tower": "🛰️ Control tower", "track": "📡 Vessel tracking", "jetty": "⚓ Jetty-wise", "fcst": "📈 Congestion forecast",
        "tide": "🌊 Tide & draft",
        "wait": "⏳ Waiting time", "release": "🔓 Berth release", "dem": "💵 Demurrage exposure",
        "rec": "✅ Avoidance actions", "whatif": "🧪 What-if", "perf": "🩺 Model & data quality", "setup": "⚙️ Data sources & setup"}
SYMBOL_STYLE = {"waiting": ("triangle-up", ui.AMBER), "approaching": ("circle", ui.TEAL), "berthed": ("square", ui.NAVY),
                "departing": ("diamond", ui.SLATE), "uncertain": ("cross", ui.RED)}
BAND_TONE = {"Low": "good", "Moderate": "neutral", "High": "warn", "Very High": "bad", "Severe": "bad"}
DEMO_SEED = 27
CSS = f"""<style>
.st-key-jd_tab div[role="radiogroup"] {{gap: 5px; flex-wrap: wrap;}}
.st-key-jd_tab label[data-testid="stRadioOption"] {{background: {ui.LIGHT}; border: 1px solid {ui.BORDER}; border-radius: 8px;
    padding: 3px 11px !important; margin: 0 !important;}}
.st-key-jd_tab label[data-testid="stRadioOption"] > div > div:first-child {{display: none !important;}}
.st-key-jd_tab label[data-testid="stRadioOption"]:has(input:checked) {{background: {ui.TEAL}; border-color: {ui.TEAL};}}
.st-key-jd_tab label[data-testid="stRadioOption"]:has(input:checked) p {{color: white !important; font-weight: 600;}}
.jcicard {{border-radius: 12px; padding: 10px 12px; color: white; text-align: center; margin-bottom: 10px;}}
.jcicard .b {{font-size: .8rem; opacity: .9; font-weight: 600;}} .jcicard .v {{font-size: 1.7rem; font-weight: 800; line-height: 1.1;}}
.jcicard .s {{font-size: .75rem; opacity: .9;}}
</style>"""


# ===================================================================================== cached computation
def _terminal(tkey: str) -> CFG.Terminal:
    t = CFG.load_terminal()
    if tkey:
        d = json.loads(tkey)
        t.berths = pd.DataFrame(d["berths"])
        t.unknown_limit_policy = d.get("policy", t.unknown_limit_policy)
        t.rules["use_priority"] = d.get("use_priority", True)
    return t


@st.cache_resource(show_spinner="Building the synthetic demonstration terminal…", max_entries=6)
def _world(as_of_iso: str, seed: int, tkey: str):
    return SYN.generate(_terminal(tkey), datetime.fromisoformat(as_of_iso), seed=seed)


@st.cache_resource(show_spinner="Fitting prediction models…", max_entries=6)
def _models(hist_key: str, _hist: pd.DataFrame):
    return EN.fit_models(_hist)


@st.cache_resource(show_spinner="Simulating berth schedule…", max_entries=24)
def _run(key: str, _snap, tkey, _models, _wx, focus_json, n, seed, sc_json):
    sc = EN.Scenario(**json.loads(sc_json)) if sc_json else EN.Scenario()
    focus = json.loads(focus_json) if focus_json else None
    if focus:
        for k in ("ais_eta", "laycan_end"):
            focus[k] = pd.Timestamp(focus[k]) if focus.get(k) else pd.NaT
        focus["all_fast"] = pd.NaT
        focus["arrival"] = pd.NaT
    return EN.build_and_run(_snap, _terminal(tkey), _models, _wx, focus, n=n, seed=seed, sc=sc)


@st.cache_resource(show_spinner=False, max_entries=24)
def _exposure(key: str, _run_obj, vid, terms_json, shift_h, fx):
    t = json.loads(terms_json)
    t["nor_tender_window"] = tuple(t["nor_tender_window"]) if t.get("nor_tender_window") else None
    return DEM.exposure(_run_obj.res, vid, _run_obj.snapshot.as_of, ContractTerms(**t), shift_h, fx)


@st.cache_resource(show_spinner="Scoring history for the congestion index…", max_entries=6)
def _jci_fit(hist_key: str, _hist, tkey):
    t = _terminal(tkey)
    hs = JCI.history_scores(_hist, t.berth_ids, hs_limit_m=t.marine["berthing_max_hs_m"])
    fw = JCI.fit_weights(hs, JCI.default_weights(t.jci), t.jci["severe_wait_h"])
    return hs, fw


@st.cache_data(ttl=3600, show_spinner="Fetching Open-Meteo marine forecast…")
def _open_meteo(lat, lon):
    return WX.fetch_open_meteo(lat, lon, 7)


@st.cache_resource(show_spinner="Running the historical back-test (about a minute)…", max_entries=3)
def _backtest(hist_key: str, _hist, tkey):
    return BT.run(_hist, _terminal(tkey), n_hybrid=80, runs=50)


@st.cache_resource(show_spinner="Testing avoidance options on the same simulated futures…", max_entries=8)
def _recs(key, _snap, tkey, _models, _wx, focus_json, terms_json, fx, n, seed, latest_iso):
    t = json.loads(terms_json)
    t["nor_tender_window"] = tuple(t["nor_tender_window"]) if t.get("nor_tender_window") else None
    f = json.loads(focus_json)
    f["ais_eta"] = pd.Timestamp(f["ais_eta"])
    f["laycan_end"] = pd.Timestamp(f["laycan_end"]) if f.get("laycan_end") else pd.NaT
    f["all_fast"], f["arrival"] = pd.NaT, pd.NaT
    return REC.evaluate(_snap, _terminal(tkey), _models, _wx, f, ContractTerms(**t), fx, n=n, seed=seed,
                        latest_arrival=datetime.fromisoformat(latest_iso) if latest_iso else None)


# ===================================================================================== helpers
def rnd(df: pd.DataFrame, d: int = 2) -> pd.DataFrame:
    """Round numeric columns only (datetimes untouched)."""
    out = df.copy()
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(d)
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%d %b %H:%M")
        elif out[c].dtype == object and len(out[c].dropna()) and isinstance(out[c].dropna().iloc[0], (datetime, pd.Timestamp)):
            out[c] = out[c].map(_fmt_t)
    return out


def _h(as_of, hours) -> datetime:
    return as_of + timedelta(hours=float(hours))


def _fmt_t(t) -> str:
    return "–" if t is None or pd.isna(t) else pd.Timestamp(t).strftime("%d %b %H:%M")


def _poly_features(gs: GEO.GeofenceSet):
    feats = []
    for z in gs.zones:
        c = z.coords
        if z.shape == "circle":
            a = np.linspace(0, 2 * np.pi, 33)
            if gs.crs == "lonlat":
                k = z.radius_km / 111.0
                ring = np.column_stack([c[0, 0] + k * np.cos(a) / np.cos(np.radians(c[0, 1])), c[0, 1] + k * np.sin(a)])
            else:
                ring = np.column_stack([c[0, 0] + z.radius_km * np.cos(a), c[0, 1] + z.radius_km * np.sin(a)])
        elif z.shape == "corridor":
            w = z.radius_km / (111.0 if gs.crs == "lonlat" else 1.0)
            left, right = [], []
            for i in range(len(c)):
                p0, p1 = c[max(i - 1, 0)], c[min(i + 1, len(c) - 1)]
                d = p1 - p0
                nrm = np.array([-d[1], d[0]]) / (np.hypot(*d) or 1)
                left.append(c[i] + nrm * w); right.append(c[i] - nrm * w)
            ring = np.vstack([left, right[::-1]])
        else:
            ring = c
        ring = np.vstack([ring, ring[:1]])
        feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring.tolist()]},
                      "properties": {"zone": z.zone_id, "type": z.zone_type}})
    return feats


ZONE_FILL = {"PORT_AREA": "#F5F7FA", "ANCHORAGE": "#FFF4E5", "CHANNEL": "#E8F1FB", "MANOEUVRING": "#EEF0F4",
             "BERTH": "#DDE7F3", "SPM": "#EAF6F6", "WAITING": "#FFF4E5"}


def map_chart(gs: GEO.GeofenceSet, status: pd.DataFrame, last_pos: pd.DataFrame, height=500, track=None):
    feats = _poly_features(gs)
    zdf = alt.Data(values=feats)
    order = list(GEO.ZONE_PRIORITY)
    zones = alt.Chart(zdf).mark_geoshape(stroke="#9AA5B1", strokeWidth=0.8).encode(
        color=alt.Color("properties.type:N", scale=alt.Scale(domain=order, range=[ZONE_FILL[k] for k in order]),
                        legend=None), tooltip=[alt.Tooltip("properties.zone:N", title="zone"), alt.Tooltip("properties.type:N", title="type")])
    xcol, ycol = ("x_km", "y_km") if gs.crs == "local_km" else ("lon", "lat")
    pts = last_pos.merge(status[["mmsi", "status", "symbol", "reasoning"]], on="mmsi", how="left")
    pts["symbol"] = pts["symbol"].fillna("uncertain")
    dom = list(SYMBOL_STYLE)
    layers = [zones]
    if track is not None and len(track):
        layers.append(alt.Chart(track).mark_line(color=ui.SKY, strokeDash=[3, 2], clip=True).encode(
            longitude=f"{xcol}:Q", latitude=f"{ycol}:Q", order="ts:T"))
    layers.append(alt.Chart(pts).mark_point(filled=True, size=110, opacity=.95, clip=True).encode(
        longitude=f"{xcol}:Q", latitude=f"{ycol}:Q",
        shape=alt.Shape("symbol:N", scale=alt.Scale(domain=dom, range=[SYMBOL_STYLE[k][0] for k in dom]), title="Vessel"),
        color=alt.Color("symbol:N", scale=alt.Scale(domain=dom, range=[SYMBOL_STYLE[k][1] for k in dom]), title="Vessel"),
        tooltip=["name:N", "mmsi:N", "status:N", alt.Tooltip("sog_kn:Q", format=".1f", title="SOG kn"),
                 "destination:N", alt.Tooltip("ts:T", format="%d %b %H:%M", title="last report"), "freshness:N",
                 "reasoning:N"]))
    lab = pts[pts["symbol"].isin(["berthed", "waiting"])]
    layers.append(alt.Chart(lab).mark_text(dy=-11, fontSize=9, color=ui.SLATE, clip=True).encode(
        longitude=f"{xcol}:Q", latitude=f"{ycol}:Q", text="name:N"))
    fit = {"type": "FeatureCollection", "features": feats}
    proj = dict(type="identity", reflectY=True, fit=fit) if gs.crs == "local_km" else dict(type="mercator", fit=fit)
    ch = alt.layer(*layers).project(**proj).properties(height=height)
    return ch.configure_legend(orient="bottom", columns=5, labelFontSize=11).configure_view(stroke=None)


def gantt_chart(rows: pd.DataFrame, as_of, title=""):
    dom = ["Alongside now", "Scheduled (P50 future)", "Your vessel", "Maintenance"]
    rng = [ui.NAVY, ui.SKY, ui.AMBER, "#9AA5B1"]
    base = alt.Chart(rows, title=title).mark_bar(cornerRadius=3, height=16).encode(
        y=alt.Y("berth:N", title=None, sort=sorted(rows.berth.unique())),
        x=alt.X("start:T", title=None, axis=alt.Axis(format="%d %b %Hh")), x2="end:T",
        color=alt.Color("kind:N", scale=alt.Scale(domain=dom, range=rng), title=None),
        tooltip=["berth:N", "vessel:N", "kind:N", alt.Tooltip("start:T", format="%d %b %H:%M"),
                 alt.Tooltip("end:T", format="%d %b %H:%M")])
    txt = alt.Chart(rows).mark_text(align="left", dx=3, color="white", fontSize=9).encode(
        y=alt.Y("berth:N", sort=sorted(rows.berth.unique())), x="start:T", text="short:N")
    now = alt.Chart(pd.DataFrame({"t": [as_of]})).mark_rule(color=ui.RED, strokeDash=[4, 3]).encode(x="t:T")
    return ui._base(alt.layer(base, txt, now), 60 + 34 * rows.berth.nunique())


def _vname(run, vid):
    m = run.meta.set_index("vessel_id")
    return str(m.loc[vid, "name"]) if vid in m.index else str(vid)


def representative_run(res, vid=None) -> int:
    if vid:
        w = res.wait(vid)
    else:
        w = np.nansum(res.arrays["start"] - res.arrays["arrival"], axis=1)
    return int(np.nanargmin(np.abs(w - np.nanmedian(w))))


def schedule_rows(res, as_of, r, focus_vid=None, horizon_h=168):
    rows = []
    for j, b in enumerate(res.berths):
        if b.occupant and b.free_at[r] > 0:
            rows.append(dict(berth=b.berth_id, vessel=b.occupant_name, short=str(b.occupant_name).replace("SYN-", ""), kind="Alongside now",
                             start=as_of - timedelta(hours=2), end=_h(as_of, b.free_at[r])))
        for s, e in b.maintenance:
            if e > 0 and s < horizon_h:
                rows.append(dict(berth=b.berth_id, vessel="maintenance", short="maint.", kind="Maintenance",
                                 start=_h(as_of, max(s, 0)), end=_h(as_of, min(e, horizon_h))))
    A = res.arrays
    for i, v in enumerate(res.vessels):
        if not np.isfinite(A["start"][r, i]) or A["start"][r, i] > horizon_h:
            continue
        kind = "Your vessel" if v.vid == focus_vid else "Scheduled (P50 future)"
        nm = v.name if v.kind != "unannounced" else "unannounced arrival"
        short = "YOUR VESSEL" if v.vid == focus_vid else ("(unannounced)" if v.kind == "unannounced" else nm.replace("SYN-", ""))
        rows.append(dict(berth=res.berths[int(A["berth"][r, i])].berth_id, vessel=nm, short=short, kind=kind,
                         start=_h(as_of, A["start"][r, i]), end=_h(as_of, A["release"][r, i])))
    return pd.DataFrame(rows)


def explain(vrow: dict, run: EN.Run, terminal) -> list:
    """Plain-language reasons behind a waiting-time prediction."""
    out = []
    res = run.res
    i = res.vessel_index(vrow["vessel_id"])
    v = res.vessels[i]
    for b in res.berths:
        if b.berth_id in v.eligible and b.occupant:
            out.append(f"{b.berth_id} occupied by {b.occupant_name}; release expected in {np.median(b.free_at):.0f} h "
                       f"(P10–P90 {np.percentile(b.free_at, 10):.0f}–{np.percentile(b.free_at, 90):.0f} h)")
    ahead = 0
    for k, u in enumerate(res.vessels):
        if k != i and u.kind == "waiting" and set(u.eligible) & set(v.eligible):
            ahead += 1
    if ahead:
        out.append(f"{ahead} compatible vessel(s) already waiting")
    arr_i = np.nanmedian(v.arrival)
    near = [u.name for k, u in enumerate(res.vessels) if k != i and u.kind == "expected" and set(u.eligible) & set(v.eligible)
            and abs(np.nanmedian(u.arrival) - arr_i) <= 12]
    if near:
        out.append(f"{len(near)} other compatible arrival(s) expected within 12 h of this vessel")
    blocked = [b for b in terminal.berth_ids if b not in v.eligible]
    if blocked and v.meta:
        why = []
        for b in blocked:
            row = terminal.berths[terminal.berths.berth_id == b].iloc[0]
            why.append(f"{b} ({compat.check(v.meta, row, terminal.unknown_limit_policy)[1][0]})")
        out.append("cannot use " + ", ".join(why))
    for k, lab in COMPONENT_LABEL.items():
        x = float(np.nanmean(res.arrays[k][:, i]))
        if x >= 0.5:
            out.append(f"{lab}: {x:.1f} h on average")
    return out


# ===================================================================================== main render
def _jd_cfg_defaults(ctx) -> dict:
    return dict(mode="Synthetic demonstration", lead_h=48.0, seed=DEMO_SEED,
                wx_live=False, n={300: 300, 600: 500}.get(ctx["n"], 900))


def prepare(ctx: Dict, mode: str, as_of: datetime, seed: int, wx_live: bool, n: int, quiet: bool = False):
    """Everything up to and including the queue simulation, shared by this page and the voyage inputs.
    With quiet=True messages are collected instead of drawn (used from the sidebar)."""
    ss = st.session_state
    msgs = []

    def note(kind, text):
        msgs.append((kind, text))
        if not quiet:
            getattr(st, kind)(text)
    base_t = CFG.load_terminal()
    if "jd_berths" not in ss:
        ss["jd_berths"] = base_t.berths.copy()
    tkey = json.dumps(dict(berths=ss["jd_berths"].replace({np.nan: None}).to_dict("records"),
                           policy=ss.get("jd_policy", base_t.unknown_limit_policy),
                           use_priority=ss.get("jd_priority", True)), default=str)
    T = _terminal(tkey)

    world = _world(as_of.isoformat(), seed, tkey)
    hist = world.history
    hist_label = "SYNTHETIC history (2 years)"
    if ss.get("jd_hist_upload") is not None:
        try:
            hu = pd.read_csv(io.BytesIO(ss["jd_hist_upload"]), parse_dates=["arrival", "start", "all_fast", "hoses_off",
                                                                            "release", "ais_eta", "cargo_end"])
            hu["eligible"] = [compat.eligible_berths(r, T) for r in hu.to_dict("records")]
            hist, hist_label = hu, "uploaded port-call history"
        except Exception as e:
            note("warning", f"Uploaded history could not be used ({e}); synthetic history is used.")
    hist_key = f"{hist_label}:{len(hist)}:{hist['arrival'].min()}:{hist['arrival'].max()}:{tkey[:200]}:{seed}:{as_of}"
    M = _models(hist_key, hist)

    snap, data_pill, gs, ais_df = None, ("SYNTHETIC", "synthetic"), None, pd.DataFrame()
    if mode == "Synthetic demonstration":
        snap = EN.snapshot_from_world(world)
        gs, ais_df = GEO.schematic_demo(), world.ais
    elif mode == "Uploaded terminal state":
        if ss.get("jd_state_upload") is None:
            note("info", "No terminal state uploaded yet. Go to '⚙️ Data sources & setup' > Terminal state, download the "
                    "template, fill in the vessels alongside / waiting / expected and upload it. Showing nothing else "
                    "until then - no data is invented.")
        else:
            try:
                snap = EN.snapshot_from_table(pd.read_csv(io.BytesIO(ss["jd_state_upload"])), as_of, "uploaded terminal state")
                data_pill = ("USER INPUT", "input")
            except Exception as e:
                note("error", f"Terminal state file rejected: {e}")
        gs = ss.get("jd_geofences")
        ais_df = ss.get("jd_ais", pd.DataFrame())
    else:
        gs = ss.get("jd_geofences")
        ais_df = ss.get("jd_ais", pd.DataFrame())
        if gs is None or ais_df is None or ais_df.empty:
            note("info", "Live mode needs (1) an AIS provider key and a fetch, or an AIS file, and (2) verified geofences "
                    "(GeoJSON). Set both up in '⚙️ Data sources & setup'. No positions are shown until then.")
        else:
            stt, _ = TRK.classify_tracks(ais_df, gs)
            snap = _snapshot_from_status(stt, as_of)
            data_pill = ("LIVE / AIS-DERIVED", "actual")

    # weather
    wx, wx_msg = (world.weather if mode == "Synthetic demonstration" else None), "synthetic forecast"
    if wx_live:
        lat, lon = ss.get("jd_wx_lat", T.port["weather_point"]["lat"]), ss.get("jd_wx_lon", T.port["weather_point"]["lon"])
        live, wx_msg = _open_meteo(lat, lon)
        if len(live):
            wx = live
        else:
            note("caption", f"⚠️ {wx_msg}. " + ("Synthetic weather used." if wx is not None else "Weather closures from climatology only."))
    # tide (travels with the weather table so every simulation sees it)
    tc = getattr(T, "tide", None) or {}
    msl_cd = float(ss.get("jd_msl_cd", tc.get("msl_above_cd_m", 2.5)))
    tide_tbl = None
    if ss.get("jd_tide_upload") is not None:
        try:
            tide_tbl = pd.read_csv(io.BytesIO(ss["jd_tide_upload"]))
        except Exception as e:
            note("warning", f"Tide table could not be read ({e}).")
    ts = TIDE.build(as_of, 288, table=tide_tbl, wx=wx if (wx_live and wx is not None) else None, msl_above_cd_m=msl_cd,
                    synthetic=mode == "Synthetic demonstration")
    if wx is None:
        wx = pd.DataFrame(columns=["time"])
    wx = wx.copy()
    wx.attrs["tide"] = ts
    tide_key = "none" if ts is None else f"{ts.source}:{float(np.nansum(ts.hourly.tide_cd_m)):.3f}"
    # focus vessel
    focus = None
    if ctx.get("eta_dt") is not None:
        ov = ss.get("jd_focus_over", {})
        focus = EN.focus_vessel(ctx["vclass"], ctx["cargo"], ctx["eta_dt"], ov)
        if ss.get("jd_laycan"):
            focus["laycan_end"] = pd.Timestamp(ss["jd_laycan"])
    terms = dict(layer="CHARTER_PARTY" if ctx["basis"] == "FOB" else "SALE_CONTRACT", laytime_allowed_h=ctx["laytime"],
                 demurrage_rate_usd_day=float(ctx["rate"]), nor_tender_window=[6, 18] if ctx["window"] else None)
    if not ss.get("jd_tide_counts", tc.get("awaiting_tide_counts_as_laytime", True)):
        terms["vessel_fault_causes"] = ["VESSEL_PUMP", "VESSEL_OTHER", "AWAITING_TIDE"]   # excluded (weight 0) by rider
    terms_json = json.dumps(terms)
    focus_json = json.dumps(focus, default=str) if focus else None
    run, rkey, wx_key = None, None, None
    if snap is not None:
        wx_key = f"{wx_msg}:{len(wx)}:{tide_key}"
        rkey = f"{mode}|{as_of}|{seed}|{tkey}|{hist_key}|{wx_key}|{focus_json}|{n}"
        run = _run(rkey, snap, tkey, M, wx, focus_json, n, 11, "")
    return dict(base_t=base_t, tkey=tkey, T=T, world=world, hist=hist, hist_label=hist_label, hist_key=hist_key, M=M,
                snap=snap, data_pill=data_pill, gs=gs, ais_df=ais_df, wx=wx, wx_msg=wx_msg, ts=ts, focus=focus,
                terms_json=terms_json, focus_json=focus_json, rkey=rkey, run=run, msgs=msgs, mode=mode, as_of=as_of,
                seed=seed, n=n)


def congestion_feed(ctx: Dict):
    """Jawahar Dweep forecast for the sidebar ship, using the settings last used on the Jawahar Dweep page
    (or the defaults). Shares the page's caches, so opening the page afterwards costs nothing extra."""
    from src import live_feeds as LF
    ss = st.session_state
    cfg = {**_jd_cfg_defaults(ctx), **ss.get("jd_cfg", {})}
    try:
        as_of = ctx["eta_dt"] - timedelta(hours=float(cfg["lead_h"]))
        P = prepare(ctx, cfg["mode"], as_of, int(cfg["seed"]), bool(cfg["wx_live"]),
                    int(cfg["n"]), quiet=True)
    except Exception as e:
        return LF.CongestionFeed(False, message=f"Jawahar Dweep forecast failed: {e}"), cfg
    if P["run"] is None:
        why = "; ".join(t for _, t in P["msgs"]) or "no terminal state"
        return LF.CongestionFeed(False, message=f"Jawahar Dweep has no terminal state in '{cfg['mode']}' mode ({why})"), cfg
    f = LF.congestion_from_run(P["run"])
    f.source = cfg["mode"]
    return f, cfg


def render(ctx: Dict):
    _refresh_stale_modules()
    st.markdown(CSS, unsafe_allow_html=True)
    chart, table = ctx["chart"], ctx["table"]
    ss = st.session_state
    FX = ctx["FX"]
    ui.page("⚓", "Jawahar Dweep - congestion, berth prediction and demurrage avoidance",
            "If your vessel arrives at its planned ETA: how long will it wait, which berth, how likely is delay, "
            "how much demurrage comes from congestion, and what can be done now?",
            how=["Pick a sub-screen from the bar below. Only the open sub-screen is calculated.",
                 "Your vessel is the ship entered in the sidebar (class, cargo, ETA, contract).",
                 "Default data is a SYNTHETIC demonstration terminal. Real data: '⚙️ Data sources & setup' "
                 "(terminal state upload, AIS keys, verified geofences, berth master).",
                 "Every number comes from a Monte Carlo replay of the berth queue (many plausible futures), so ranges "
                 "P10–P90 are shown next to the most likely value (P50)."],
            pills=[("PREDICTION", "simulated")])
    # ------------------------------------------------------------------ data mode and as-of
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.5, 1.2, 1.0, 1.1])
        mode = c1.radio("Terminal state from", ["Synthetic demonstration", "Uploaded terminal state", "Live AIS + geofences"],
                        key="jd_mode", help="Synthetic: generated demo data (labelled). Uploaded: your CSV of berthed / "
                                           "waiting / expected vessels. Live AIS: positions from a configured provider "
                                           "classified with your verified geofences.")
        eta = ctx["eta_dt"]
        as_of = datetime.combine(c2.date_input("Forecast made at (date)", (eta - timedelta(hours=48)).date(), key="jd_asof_d"),
                                 c2.time_input("time", (eta - timedelta(hours=48)).time(), key="jd_asof_t"))
        seed = int(c3.number_input("Demo scenario no.", 1, 999, DEMO_SEED, key="jd_seed",
                                   help="Synthetic mode only: a different number gives a different synthetic terminal state."))
        n = {300: 300, 600: 500}.get(ctx["n"], 900)
        c3.caption(f"{n} replays")
        wx_live = c4.checkbox("Use live Open-Meteo forecast", value=mode != "Synthetic demonstration", key="jd_wxlive",
                              help="Keyless public forecast at the configured weather point (needs internet on the server).")
        c4.caption("Weather point is a Mumbai Port reference coordinate - not verified for the jetties.")

    ss["jd_cfg"] = dict(mode=mode, lead_h=(eta - as_of).total_seconds() / 3600, seed=seed, wx_live=wx_live, n=n)
    P = prepare(ctx, mode, as_of, seed, wx_live, n)
    base_t, tkey, T, world, hist, hist_label, hist_key, M = (P[k] for k in ("base_t", "tkey", "T", "world", "hist", "hist_label", "hist_key", "M"))
    snap, data_pill, gs, ais_df, wx, wx_msg, ts, focus, terms_json = (P[k] for k in ("snap", "data_pill", "gs", "ais_df", "wx", "wx_msg", "ts", "focus", "terms_json"))
    tc = getattr(T, "tide", None) or {}
    sub = st.radio("Sub-screen", list(SUBS.values()), horizontal=True, label_visibility="collapsed", key="jd_tab")
    key_sub = [k for k, v in SUBS.items() if v == sub][0]
    if key_sub == "setup":
        return render_setup(ctx, T, base_t, ss, world, hist, hist_label)
    if snap is None:
        if key_sub == "perf":
            return render_perf(ctx, T, ss, M, hist, hist_label, None, None, None, tkey, hist_key, gs, ais_df, world, mode,
                               None, as_of)
        return
    focus_json, rkey, run = P["focus_json"], P["rkey"], P["run"]
    hs, fw = _jci_fit(hist_key, hist, tkey)
    W = fw["data"] if fw.get("chosen") == "data" else fw["expert"]
    hist_wait = {b: float(hist[hist["berth_id"] == b]["wait_h"].mean()) for b in T.berth_ids}
    fc = JCI.forecast(run.res, W, hist_wait, T.jci["bands"], horizons=[0] + JCI.HORIZONS)
    vt = EN.vessel_table(run)
    status, events = (TRK.classify_tracks(ais_df, gs, known_demand=set(snap.vessels.get("mmsi", pd.Series()).dropna()), now=as_of)
                      if gs is not None and ais_df is not None and len(ais_df) else (pd.DataFrame(), pd.DataFrame()))
    shift_h = T.marine["shift_anchorage_to_berth_h"]
    ex_focus = _exposure(rkey + "|focus", run, "YOUR-VESSEL", terms_json, shift_h, FX) if focus else None
    skill = ss.get("jd_skill", 0.5)
    pills = [(data_pill[0], data_pill[1]), ("SIMULATED", "simulated"), (f"MODELS: {hist_label.upper()}", "assumption")]
    st.markdown(" ".join(ui.pill(t, k) for t, k in pills) + f' <span class="perf">as of {as_of:%d %b %Y %H:%M} · '
                f'weather: {wx_msg} · berth limits: UNVERIFIED secondary sources</span>', unsafe_allow_html=True)
    args = dict(ctx=ctx, T=T, run=run, fc=fc, vt=vt, status=status, events=events, gs=gs, ais=ais_df, as_of=as_of,
                ex_focus=ex_focus, M=M, hist=hist, terms_json=terms_json, FX=FX, n=n, focus=focus, wx=wx, snap=snap,
                tkey=tkey, hist_key=hist_key, rkey=rkey, W=W, fw=fw, hs=hs, world=world, mode=mode, skill=skill,
                focus_json=focus_json, hist_label=hist_label, hist_wait=hist_wait, wx_msg=wx_msg, ts=ts)
    if key_sub == "perf":
        return render_perf(ctx, T, ss, M, hist, hist_label, run, vt, fc, tkey, hist_key, gs, ais_df, world, mode, status, as_of)
    {"tower": render_tower, "track": render_track, "jetty": render_jetty, "fcst": render_forecast, "tide": render_tide,
     "wait": render_wait, "release": render_release, "dem": render_dem, "rec": render_rec,
     "whatif": render_whatif}[key_sub](**args)


def _snapshot_from_status(stt: pd.DataFrame, as_of) -> Optional[EN.Snapshot]:
    """Terminal state inferred purely from AIS: particulars unknown -> berth eligibility stays UNCERTAIN."""
    if stt is None or stt.empty:
        return None
    rows = []
    for r in stt.itertuples():
        if r.status in ("AT BERTH", "CARGO OPERATIONS (confirmed)"):
            rows.append(dict(vessel_id=str(r.mmsi), name=r.name, status="berthed", berth_id=r.berth_id,
                             all_fast=as_of - timedelta(hours=float(r.dwell_h)), mmsi=r.mmsi, cargo_category=None))
        elif r.status == "WAITING FOR BERTH":
            rows.append(dict(vessel_id=str(r.mmsi), name=r.name, status="waiting",
                             arrival=as_of - timedelta(hours=float(r.dwell_h)), mmsi=r.mmsi, cargo_category=None))
        elif r.status == "APPROACHING" and r.sog_kn and r.sog_kn > 3:
            rows.append(dict(vessel_id=str(r.mmsi), name=r.name, status="expected", mmsi=r.mmsi, cargo_category=None,
                             ais_eta=as_of + timedelta(hours=float(r.dist_port_km) / (1.852 * float(r.sog_kn)))))
    if not rows:
        return None
    return EN.snapshot_from_table(pd.DataFrame(rows), as_of, "AIS-derived state (particulars unknown)")


# ===================================================================================== 1 control tower
def render_tower(ctx, T, run, fc, vt, status, gs, ais, as_of, ex_focus, FX, focus, **k):
    chart, table = ctx["chart"], ctx["table"]
    now = fc[fc.horizon_h == 0].set_index("berth")
    term = now.loc["TERMINAL"]
    cols = st.columns(6)
    for c, b in zip(cols, ["TERMINAL"] + T.berth_ids):
        r = now.loc[b]
        tone = ui.TONE[BAND_TONE.get(r.band, "neutral")]
        c.markdown(f'<div class="jcicard" style="background:{tone}"><div class="b">{"JAWAHAR DWEEP" if b == "TERMINAL" else b}</div>'
                   f'<div class="v">{r.jci_p50:.0f}</div><div class="s">JCI · {r.band}</div></div>', unsafe_allow_html=True)
    waiting = vt[vt.status == "waiting"]
    expected24 = vt[(vt.status == "expected") & (vt.pred_arrival <= _h(as_of, 24))]
    berthed = [b for b in run.res.berths if b.occupant]
    nxt = min(berthed, key=lambda b: np.median(b.free_at)) if berthed else None
    fv = vt[vt.vessel_id == "YOUR-VESSEL"]
    cards = [ui.kpi("Waiting at anchorage", f"{len(waiting)}", "vessels with berth demand", "warn" if len(waiting) > 2 else "neutral"),
             ui.kpi("At berth", f"{len(berthed)} / {len(T.berth_ids)}", "berths occupied now", "neutral"),
             ui.kpi("Expected in 24 h", f"{len(expected24)}", "announced arrivals (P50 time)", "neutral"),
             ui.kpi("Next berth release", nxt.berth_id if nxt else "–",
                    f"in {np.median(nxt.free_at):.0f} h (P50)" if nxt else "no vessel alongside", "neutral")]
    if len(fv):
        f = fv.iloc[0]
        cards.append(ui.kpi("Your vessel: wait", f"{f.wait_p50:.0f} h", f"P10–P90 {f.wait_p10:.0f}–{f.wait_p90:.0f} h · "
                            f"likely {f.likely_berth}", "bad" if f.wait_p50 > 24 else "warn" if f.wait_p50 > 6 else "good"))
    if ex_focus and ex_focus.get("n"):
        cards.append(ui.kpi("Congestion demurrage", ui.lakh(ex_focus["e_cong_usd"] * FX),
                            f"USD {ex_focus['e_cong_usd']:,.0f} expected · contract-based", "bad" if ex_focus["e_cong_usd"] > 0 else "good"))
    ui.kpis(cards)
    c1, c2 = st.columns([1.5, 1])
    with c1:
        ui.section("Live map", "SYNTHETIC SCHEMATIC - not a chart; zones and positions are illustrative" if gs is not None and gs.crs == "local_km"
                   else "Verified geofences")
        if gs is not None and len(ais):
            fr = AIS.freshness(ais, as_of)
            last = fr.copy()
            st.altair_chart(map_chart(gs, status, last), width="stretch", theme=None)
            stale = (fr["freshness"] == "STALE").sum()
            st.caption(f"Last AIS report {fr['ts'].max():%d %b %H:%M} · {len(fr)} vessels · "
                       + (f"⚠️ {stale} STALE position(s) (older than 30 min) shown at their last known point, not as live"
                          if stale else "all positions fresh"))
        else:
            st.info("No AIS positions for this data mode. The berth schedule below still works from the terminal state.")
    with c2:
        ui.section("Early warnings", "Thresholds can be changed below")
        with st.expander("Alert thresholds"):
            thr_j = st.slider("JCI alert above", 20, 90, 60, key="jd_thr_j")
            thr_w = st.slider("Waiting-time alert above (h)", 6, 96, 24, key="jd_thr_w")
            thr_d = st.number_input("Demurrage alert above (USD)", 0, 500_000, 25_000, 5_000, key="jd_thr_d")
        alerts = alerts_list(T, run, fc, vt, as_of, ex_focus, k.get("wx"), thr_j, thr_w, thr_d)
        if not alerts:
            ui.insight("No alerts at the current thresholds.", "good")
        for tone, txt in alerts:
            ui.insight(txt, tone)
    ui.section("Berth schedule - most likely future", "One representative replay (the one closest to the median); "
               "the other screens use all replays.")
    r = representative_run(run.res, "YOUR-VESSEL" if focus else None)
    chart(gantt_chart(schedule_rows(run.res, as_of, r, "YOUR-VESSEL"), as_of))


def alerts_list(T, run, fc, vt, as_of, ex, wx, thr_j, thr_w, thr_d):
    out = []
    hi = fc[(fc.horizon_h.between(1, 72)) & (fc.jci_p50 > thr_j)]
    for b, g in hi.groupby("berth"):
        out.append(("bad", f"<b>{b}</b>: congestion index expected above {thr_j} within "
                           f"{int(g.horizon_h.min())} h (P50 {g.jci_p50.max():.0f}, {g.band.iloc[0]})"))
    long = vt[(vt.wait_p50 > thr_w) & (vt.status != "berthed")]
    for r in long.itertuples():
        so_far = f"; waited {r.waited_so_far_h:.0f} h so far, berthing in ~{r.remaining_p50:.0f} h" if r.waited_so_far_h > 0.5 else ""
        out.append(("warn" if r.vessel_id != "YOUR-VESSEL" else "bad",
                    f"<b>{r.name}</b>: predicted total wait {r.wait_p50:.0f} h (P90 {r.wait_p90:.0f} h){so_far}"))
    bun = REC.bunching(run)
    if len(bun):
        b12 = bun[bun.window_h == 12].iloc[0]
        if b12.max_arrivals >= 3:
            out.append(("warn", f"Arrival bunching: {int(b12.max_arrivals)} vessels expected within 12 h "
                                f"(from {_fmt_t(_h(as_of, b12.starting_h))})"))
    for b in run.res.berths:
        if b.occupant:
            p50, p90 = np.median(b.free_at), np.percentile(b.free_at, 90)
            if p90 - p50 > 12:
                out.append(("warn", f"<b>{b.berth_id}</b>: release may slip - P50 {p50:.0f} h, P90 {p90:.0f} h"))
    closed = 1 - run.res.allowed[:, :72].mean(0)
    if (closed > 0.5).any():
        h0 = int(np.argmax(closed > 0.5))
        out.append(("warn", f"Weather: berthing likely closed around {_fmt_t(_h(as_of, h0))} "
                            f"({int((closed > 0.5).sum())} h of the next 72 h above the configured limits - UNVERIFIED thresholds)"))
    if ex and ex.get("n") and ex.get("p_tide", 0) > 0.1:
        out.append(("warn", f"Your vessel: {ex['p_tide']:.0%} chance of waiting for tide (P90 {ex['tide_h'][2]:.1f} h, "
                            f"≈ USD {ex['e_tide_usd']:,.0f} of demurrage) - see 🌊 Tide & draft"))
    if ex and ex.get("n") and ex["e_total_usd"] > thr_d:
        out.append(("bad", f"Your vessel: expected demurrage USD {ex['e_total_usd']:,.0f} "
                           f"(congestion share USD {ex['e_cong_usd']:,.0f})"))
    return out


# ===================================================================================== 2 tracking
def render_track(ctx, gs, ais, status, events, as_of, run, M, **k):
    table = ctx["table"]
    if gs is None or ais is None or ais.empty:
        st.info("No AIS data in this mode. Configure a provider or upload an AIS file in '⚙️ Data sources & setup'.")
        return
    fr = AIS.freshness(ais, as_of)
    st_ = fr.merge(status[["mmsi", "status", "zone", "dwell_h", "basis", "reasoning"]], on="mmsi", how="left")
    pred = {}
    for v in run.res.vessels:
        mm = v.meta.get("mmsi") if v.meta else None
        if mm is not None and not pd.isna(mm) and v.kind == "expected":
            pred[int(mm)] = _h(as_of, float(np.nanmedian(v.arrival)))
    st_["predicted_eta"] = st_["mmsi"].map(lambda m: pred.get(int(m)) if pd.notna(m) else None)
    show = st_[["name", "mmsi", "imo", "status", "zone", "sog_kn", "cog_deg", "heading_deg", "draught_m", "destination",
                "ais_eta", "predicted_eta", "ts", "age_min", "freshness", "basis", "reasoning"]].rename(
        columns={"ts": "last_update", "age_min": "age (min)"})
    ui.section("Vessels in the area", "Status is AIS-inferred unless marked confirmed. A vessel is 'waiting for berth' "
               "only with anchorage + stationary + dwell + evidence of demand.")
    table(rnd(show, 2), height=360)
    ui.section("Trajectory replay")
    c1, c2 = st.columns([1, 2])
    pick = c1.selectbox("Vessel", sorted(ais["name"].dropna().unique()), key="jd_trk")
    tr = ais[ais["name"] == pick].sort_values("ts")
    tmin, tmax = tr["ts"].min().to_pydatetime(), tr["ts"].max().to_pydatetime()
    t_sel = c1.slider("Replay up to", tmin, tmax, tmax, format="DD MMM HH:mm", key="jd_trk_t") if tmax > tmin else tmax
    part = tr[tr["ts"] <= t_sel]
    sub_status, _ = TRK.classify_tracks(part, gs)
    with c2:
        st.altair_chart(map_chart(gs, sub_status, AIS.freshness(part, t_sel), height=330, track=part),
                        width="stretch", theme=None)
    if len(sub_status):
        c1.markdown(f"**Status at {t_sel:%d %b %H:%M}:** {sub_status.iloc[0]['status']}  \n"
                    f"<span class='perf'>{sub_status.iloc[0]['reasoning']}</span>", unsafe_allow_html=True)
    ui.section("Zone entry / exit events", "With hysteresis: a zone change needs 2 consecutive reports over at least 10 minutes.")
    if len(events):
        table(rnd(events[events["mmsi"] == tr["mmsi"].iloc[0]], 2))


# ===================================================================================== 3 jetty-wise
def render_jetty(ctx, T, run, fc, vt, as_of, hist, hist_wait, W, **k):
    chart, table = ctx["chart"], ctx["table"]
    b = st.radio("Berth", T.berth_ids, horizontal=True, key="jd_berth")
    row = T.berths.set_index("berth_id").loc[b]
    sb = [x for x in run.res.berths if x.berth_id == b][0]
    f0 = fc[(fc.berth == b) & (fc.horizon_h == 0)].iloc[0]
    f24 = fc[(fc.berth == b) & (fc.horizon_h == 24)].iloc[0]
    queue = vt[(vt.status == "waiting") & vt.eligible.str.contains(b)]
    exp24 = vt[(vt.status == "expected") & vt.eligible.str.contains(b) & (vt.pred_arrival <= _h(as_of, 24))]
    ui.kpis([ui.kpi("Congestion index", f"{f0.jci_p50:.0f}", f0.band, BAND_TONE.get(f0.band, "neutral")),
             ui.kpi("Alongside now", sb.occupant_name if sb.occupant else "free", f"release P50 in {np.median(sb.free_at):.0f} h" if sb.occupant else "",
                    "neutral"),
             ui.kpi("Compatible queue", f"{len(queue)}", "waiting vessels that can use this berth", "warn" if len(queue) else "good"),
             ui.kpi("Expected in 24 h", f"{len(exp24)}", "compatible arrivals", "neutral"),
             ui.kpi("Historical wait", f"{hist_wait.get(b, np.nan):.1f} h", "mean, history", "neutral"),
             ui.kpi("Predicted wait (24 h)", f"{f24.expected_wait_h:.0f} h" if pd.notna(f24.expected_wait_h) else "–",
                    "vessels arriving around +24 h", "neutral")])
    c1, c2 = st.columns([1, 1])
    with c1:
        ui.section("What makes up the index now", "Points per factor family (sum = index). Families group correlated indicators.")
        pts = pd.DataFrame([dict(factor=JCI.FAMILY_LABEL[f], points=f0[f"pts_{f}"]) for f in JCI.FAMILIES])
        chart(ui.hbar(pts.sort_values("points", ascending=False), "factor", "points", xtitle="index points", colour=ui.TEAL))
        st.caption("Weights: " + ", ".join(f"{JCI.FAMILY_LABEL[f]} {W.get(f, 0):.2f}" for f in JCI.FAMILIES))
    with c2:
        ui.section("Berth limits (configured)", row["verification"])
        lim = pd.DataFrame([dict(limit=k_, value=row[k_]) for k_ in ("cargo_categories", "max_loa_m", "max_beam_m",
                                                                      "max_draft_m", "max_dwt_t", "max_cargo_t")])
        lim["value"] = lim["value"].map(lambda x: "NOT CONFIGURED" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x))
        table(lim)
    ui.section("Queue and arrivals for this berth")
    show = vt[vt.eligible.str.contains(b) & (vt.status != "berthed")][
        ["name", "status", "category", "eligible", "pred_arrival", "likely_berth", "berth_share", "wait_p50", "wait_p90"]]
    table(rnd(show, 2))


# ===================================================================================== 4 forecast
def render_forecast(ctx, T, fc, **k):
    chart, table = ctx["chart"], ctx["table"]
    pick = st.multiselect("Show", ["TERMINAL"] + T.berth_ids, ["TERMINAL", "JD4", "JD5"], key="jd_fc_pick")
    d = fc[fc.berth.isin(pick)].copy()
    d["horizon"] = d["horizon_h"].map(lambda h: "now" if h == 0 else f"+{h} h" if h < 168 else "+7 days")
    order = ["now"] + [f"+{h} h" for h in JCI.HORIZONS[:-1]] + ["+7 days"]
    band = alt.Chart(d).mark_area(opacity=.15).encode(x=alt.X("horizon:N", sort=order, title=None), y=alt.Y("jci_p10:Q", title="Congestion index"),
                                                      y2="jci_p90:Q", color=alt.Color("berth:N", title=None))
    line = alt.Chart(d).mark_line(point=True).encode(x=alt.X("horizon:N", sort=order), y="jci_p50:Q",
                                                     color=alt.Color("berth:N", title=None),
                                                     tooltip=["berth", "horizon", alt.Tooltip("jci_p50:Q", format=".0f"),
                                                              alt.Tooltip("jci_p10:Q", format=".0f"), alt.Tooltip("jci_p90:Q", format=".0f"),
                                                              alt.Tooltip("p_very_high:Q", format=".0%")])
    rules = alt.Chart(pd.DataFrame({"y": [20, 40, 60, 80]})).mark_rule(color="#CBD2D9", strokeDash=[2, 3]).encode(y="y:Q")
    chart(ui._base(alt.layer(rules, band, line), 320))
    st.caption("Shaded band = P10–P90 across replays. The 7-day forecast is wider because more of its arrivals are not yet "
               "announced (drawn from recent arrival rates) and weather beyond the forecast is climatology.")
    d["main cause"] = d[[f"pts_{f}" for f in JCI.FAMILIES]].idxmax(axis=1).str.replace("pts_", "").map(JCI.FAMILY_LABEL)
    show = d[["berth", "horizon", "jci_p50", "jci_p10", "jci_p90", "band", "p_very_high", "waiting_vessels", "occupancy",
              "expected_wait_h", "main cause"]].rename(columns={"p_very_high": "P(index > 60)",
                                                               "waiting_vessels": "expected waiting vessels",
                                                               "occupancy": "expected occupancy"})
    table(rnd(show, 2))


# ===================================================================================== 4b tide & draft
def render_tide(ctx, T, run, ts, as_of, focus, focus_json, ex_focus, snap, M, wx, terms_json, FX, n, tkey, rkey, **k):
    chart, table = ctx["chart"], ctx["table"]
    ss = st.session_state
    tc = getattr(T, "tide", None) or {}
    if ts is None:
        st.info("No tide source for this data mode. Upload an official tide table (Survey of India / MbPA / INCOIS "
                "predictions, metres above Chart Datum) in '⚙️ Data sources & setup' > Weather, tide & secrets, or tick "
                "'Use live Open-Meteo forecast' to use its model sea level. Until then berthing is not tide-restricted "
                "in the simulation.")
        return
    kind = {"OFFICIAL": "actual", "MODEL": "assumption", "SYNTHETIC": "synthetic"}[ts.data_class]
    st.markdown(ui.pill(ts.data_class, kind) + f' <span class="perf">{ts.source}{" · " + ts.note if ts.note else ""}</span>',
                unsafe_allow_html=True)
    with st.expander("Tide settings (UNVERIFIED assumptions until MbPA / harbour master values are entered)"):
        c1, c2, c3, c4 = st.columns(4)
        c1.number_input("Your vessel's arrival draft (m)", 6.0, 22.0, float(json.loads(focus_json)["draft_m"]) if focus_json else 12.0,
                        0.1, key="jd_tide_draft", on_change=_set_draft)
        c2.number_input("Mean sea level above Chart Datum (m)", 0.0, 6.0, float(tc.get("msl_above_cd_m", 2.5)), 0.05,
                        key="jd_msl_cd", help="Used only to convert Open-Meteo's MSL-referenced sea level to Chart Datum.")
        c3.checkbox("Awaiting tide counts as laytime", value=tc.get("awaiting_tide_counts_as_laytime", True), key="jd_tide_counts",
                    help="Untick if the charter party rider excludes time awaiting tide / daylight.")
        c4.caption(f"UKC rule: max({tc.get('ukc_fraction_of_draft', 0.1):.0%} of draft, {tc.get('ukc_min_m', 1.0)} m). "
                   "Approach depths per berth are in the berth master (approach_depth_cd_m).")
        dep = T.berths[["berth_id", "approach_depth_cd_m", "max_draft_m"]].rename(columns={"approach_depth_cd_m": "approach depth (m below CD, ASSUMPTION)",
                                                                                         "max_draft_m": "max draft (m)"})
        table(dep)
    h = ts.hourly.iloc[:168].copy()
    h["lo"], h["hi"] = h.tide_cd_m - 1.28 * h.sd_m, h.tide_cd_m + 1.28 * h.sd_m
    fv = json.loads(focus_json) if focus_json else None
    need = {}
    if fv:
        need = EN.tide_needs(fv, compat.eligible_berths(fv, T), T)
    i = run.res.vessel_index("YOUR-VESSEL") if fv else None
    likely = None
    if i is not None:
        bb = run.res.arrays["berth"][:, i]
        bb = bb[np.isfinite(bb)]
        likely = run.res.berths[int(pd.Series(bb).mode().iloc[0])].berth_id if len(bb) else None
    req = need.get(likely, -np.inf) if likely else -np.inf
    hl = TIDE.high_low(h.time, h.tide_cd_m)
    nxt_hw = hl[(hl.type == "High water") & (hl.time >= pd.Timestamp(as_of))].head(1)
    e = ex_focus or {}
    cards = [ui.kpi("Next high water", _fmt_t(nxt_hw.time.iloc[0]) if len(nxt_hw) else "–",
                    f"{nxt_hw.height_cd_m.iloc[0]:.2f} m above CD" if len(nxt_hw) else "", "neutral"),
             ui.kpi("Your vessel: tide needed", f"{req:.2f} m" if np.isfinite(req) else "none",
                    f"at {likely} · draft {fv['draft_m']:.1f} m" if fv else "", "warn" if np.isfinite(req) else "good")]
    if e.get("n"):
        cards += [ui.kpi("Waiting for tide", f"{np.mean(run.res.arrays['tide_h'][:, i]):.1f} h",
                         f"mean · P90 {e['tide_h'][2]:.1f} h · chance {e['p_tide']:.0%}", "warn" if e["p_tide"] > 0.1 else "good"),
                  ui.kpi("Demurrage due to tide", f"USD {e['e_tide_usd']:,.0f}",
                         f"range {e['tide_range_mean'][0]:,.0f}–{e['tide_range_mean'][1]:,.0f} · {ui.lakh(e['e_tide_usd'] * FX)}",
                         "bad" if e["e_tide_usd"] > 0 else "good"),
                  ui.kpi("Share of your demurrage", f"{(e['e_tide_usd'] / e['e_total_usd']) if e['e_total_usd'] else 0:.0%}",
                         f"of USD {e['e_total_usd']:,.0f} expected in total", "neutral")]
    ui.kpis(cards)
    band = alt.Chart(h).mark_area(opacity=.18, color=ui.SKY).encode(x=alt.X("time:T", title=None, axis=alt.Axis(format="%d %b %Hh")),
                                                                  y=alt.Y("lo:Q", title="m above Chart Datum"), y2="hi:Q")
    line = alt.Chart(h).mark_line(color=ui.NAVY).encode(x="time:T", y="tide_cd_m:Q",
                                                       tooltip=[alt.Tooltip("time:T", format="%d %b %H:%M"),
                                                                alt.Tooltip("tide_cd_m:Q", format=".2f", title="tide m CD")])
    layers = [band, line]
    if np.isfinite(req):
        layers.append(alt.Chart(pd.DataFrame({"y": [req], "l": [f"needed {req:.2f} m"]})).mark_rule(color=ui.RED, strokeDash=[5, 3]).encode(y="y:Q"))
    if i is not None:
        ar = run.res.arrays["arrival"][:, i]
        ar = ar[np.isfinite(ar)]
        if len(ar):
            win = pd.DataFrame({"a": [_h(as_of, np.percentile(ar, 10))], "b": [_h(as_of, np.percentile(ar, 90))]})
            layers.insert(0, alt.Chart(win).mark_rect(color=ui.AMBER, opacity=.12).encode(x="a:T", x2="b:T"))
    chart(ui._base(alt.layer(*layers), 300))
    st.caption("Blue band = P10–P90 of the tide (prediction / surge uncertainty). Amber = your vessel's likely arrival "
               "window (P10–P90). Red line = tide needed at your most likely berth.")
    c1, c2 = st.columns(2)
    with c1:
        ui.section("Tidal windows for your vessel (next 7 days)")
        if np.isfinite(req):
            wdf = TIDE.windows(h.time, h.tide_cd_m, req)
            table(rnd(wdf) if len(wdf) else pd.DataFrame([{"note": "no window reaches the required tide"}]))
        else:
            st.caption("Not tide-restricted at the likely berth with this draft.")
    with c2:
        ui.section("High and low water")
        table(rnd(hl.head(14)))
    ui.section("Tide-restricted vessels in the plan", "Required tide per berth = draft + UKC - approach depth.")
    rows = []
    for k_, v in enumerate(run.res.vessels):
        if v.kind == "unannounced" or not v.min_tide:
            continue
        th = run.res.arrays["tide_h"][:, k_]
        rows.append(dict(vessel=v.name, draft_m=v.meta.get("draft_m") if v.meta else None,
                         needs=", ".join(f"{b}: {x:.2f} m" for b, x in v.min_tide.items()),
                         mean_tide_wait_h=float(np.nanmean(th)), p_tide_delay=float(np.nanmean(th > 0.05))))
    table(rnd(pd.DataFrame(rows)) if rows else pd.DataFrame([{"note": "no vessel is tide-restricted"}]))
    if fv:
        ui.section("Cost of the tidal restriction", "Same replays with the tide constraint removed (counterfactual).")
        sj = json.dumps(dict(name="no tide", ignore_tide=True))
        r0 = _run(rkey + "|notide", snap, tkey, M, wx, focus_json, n, 11, sj)
        ex0 = _exposure(rkey + "|notide|ex", r0, "YOUR-VESSEL", terms_json, T.marine["shift_anchorage_to_berth_h"], FX)
        if e.get("n") and ex0.get("n"):
            d = e["e_total_usd"] - ex0["e_total_usd"]
            direct = e.get("e_tide_usd", 0.0)
            if d >= 0:
                msg = (f"The tidal restriction adds <b>USD {d:,.0f} ({ui.lakh(d * FX)})</b> to your expected demurrage "
                       f"(USD {e['e_total_usd']:,.0f} with tide vs USD {ex0['e_total_usd']:,.0f} without): USD {direct:,.0f} "
                       "from your own wait for water, the rest from knock-on queueing behind tide-bound ships. Levers: time "
                       "the arrival for a tidal window, or arrive at a lighter draft (Avoidance actions / What-if).")
            else:
                msg = (f"Net effect of the tide on your vessel is <b>favourable by USD {-d:,.0f}</b> (USD {e['e_total_usd']:,.0f} "
                       f"with tide vs USD {ex0['e_total_usd']:,.0f} without): deeper-draught ships ahead of you have to wait "
                       f"for high water, so your vessel berths earlier. Your own wait for water costs USD {direct:,.0f}.")
            ui.insight(msg, "warn" if d > 0 else "good")
    st.caption("Tip: switch the sidebar to a Suezmax or raise the arrival draft in Tide settings to see a tide-bound case.")


def _set_draft():
    ss = st.session_state
    ov = dict(ss.get("jd_focus_over", {}))
    ov["draft_m"] = float(ss["jd_tide_draft"])
    ss["jd_focus_over"] = ov


# ===================================================================================== 5 waiting time
def render_wait(ctx, T, run, vt, as_of, skill, **k):
    chart, table = ctx["chart"], ctx["table"]
    d = vt[vt.status != "berthed"].copy()
    d["confidence"] = [JCI.confidence(1.0 if r.category else 0.5, skill, r.wait_p90 - r.wait_p10) for r in d.itertuples()]
    d["main reason"] = d["reasons"].map(lambda r: COMPONENT_LABEL.get(r[0][0], "") if r else "no significant wait")
    show = d[["name", "status", "owner", "ais_eta", "pred_arrival", "eligible", "queue_position", "pred_berthing",
              "waited_so_far_h", "wait_p10", "wait_p50", "wait_p90", "p_gt12", "p_gt24", "p_gt48", "confidence", "main reason"]]
    ui.section("Every incoming and waiting vessel", "Wait = arrival (or anchoring) to start of berthing. For vessels already "
               "waiting, 'waited so far' is included in the total.")
    table(rnd(show, 2), height=330)
    names = d["name"].tolist()
    default = names.index("Your vessel (sidebar)") if "Your vessel (sidebar)" in names else 0
    pick = st.selectbox("Explain one vessel", names, index=default, key="jd_wait_pick")
    r = d[d.name == pick].iloc[0]
    w = run.res.wait(r.vessel_id)
    if True:
        ui.kpis([ui.kpi("Most likely wait", f"{r.wait_p50:.0f} h", f"P10 {r.wait_p10:.0f} · P90 {r.wait_p90:.0f} h",
                        "bad" if r.wait_p50 > 24 else "warn" if r.wait_p50 > 6 else "good"),
                 ui.kpi("Wait > 24 h", f"{r.p_gt24:.0%}", f"> 12 h {r.p_gt12:.0%} · > 48 h {r.p_gt48:.0%}", "neutral"),
                 ui.kpi("Likely berth", f"{r.likely_berth}", f"{r.berth_share:.0%} of replays · berthing ~{_fmt_t(r.pred_berthing)}",
                        "neutral"),
                 ui.kpi("Confidence", r.confidence, "data completeness, back-test skill, spread", "neutral")])
    c1, c2 = st.columns([1.2, 1])
    with c1:
        chart(ui.histogram(pd.Series(w[np.isfinite(w)]), title="Waiting time across replays", xtitle="hours", marker=r.wait_p50))
    with c2:
        ui.section("Why")
        for line in explain(r.to_dict(), run, T):
            st.markdown(f"- {line}")
        i = run.res.vessel_index(r.vessel_id)
        comp = pd.DataFrame([dict(cause=COMPONENT_LABEL[c], hours=float(np.nanmean(run.res.arrays[c][:, i]))) for c in COMPONENTS])
        chart(ui.hbar(comp[comp.hours > 0.05].sort_values("hours", ascending=False), "cause", "hours",
                      xtitle="mean hours of wait", colour=ui.AMBER))


# ===================================================================================== 6 berth release
def render_release(ctx, T, run, vt, as_of, rkey, snap, M, wx, focus_json, n, tkey, **k):
    chart, table = ctx["chart"], ctx["table"]
    ss = st.session_state
    ui.section("Occupied berths", "Release = cargo completion + disconnection + unberthing. Cargo completion is not berth "
               "availability. Enter discharge progress to replace the history-based estimate.")
    rows = []
    for b in run.res.berths:
        if not b.occupant:
            continue
        meta = run.meta.set_index("vessel_id").loc[b.occupant]
        nxt = _next_at_berth(run.res, b.berth_id)
        rows.append(dict(berth=b.berth_id, vessel=meta["name"], all_fast=_h(as_of, -meta["elapsed_h"]),
                         alongside_h=meta["elapsed_h"], cargo_completion=_h(as_of, meta["cargo_end_p50"]),
                         hoses_off=_h(as_of, meta["hoses_off_p50"]), release_p10=_h(as_of, meta["release_p10"]),
                         release_p50=_h(as_of, meta["release_p50"]), release_p90=_h(as_of, meta["release_p90"]),
                         next_vessel=nxt[0], next_vessel_wait_p50=nxt[1], basis=meta["release_basis"]))
    if not rows:
        st.info("No vessel alongside in this state.")
        return
    df = pd.DataFrame(rows)
    table(rnd(df, 1))
    with st.expander("Enter discharge progress (terminal report) for an occupied berth"):
        prog = pd.DataFrame([dict(vessel_id=b.occupant, berth=b.berth_id, progress_pct=np.nan, current_rate_tph=np.nan)
                             for b in run.res.berths if b.occupant])
        ed = st.data_editor(prog, hide_index=True, key="jd_prog_ed", disabled=["vessel_id", "berth"])
        if st.button("Recalculate with these progress figures", key="jd_prog_go"):
            v2 = snap.vessels.copy()
            for r in ed.itertuples():
                if pd.notna(r.progress_pct) and pd.notna(r.current_rate_tph):
                    v2.loc[v2.vessel_id == r.vessel_id, ["progress", "rate_tph"]] = [r.progress_pct / 100, r.current_rate_tph]
            snap2 = EN.Snapshot(snap.as_of, v2, snap.source + " + progress", snap.truth)
            r2 = _run(rkey + "|prog" + ed.to_json(), snap2, tkey, M, wx, focus_json, n, 11, "")
            m2 = r2.meta[r2.meta.status == "berthed"][["vessel_id", "berth_id", "release_p50", "release_basis"]]
            m2["release_p50"] = m2["release_p50"].map(lambda h: _fmt_t(_h(as_of, h)))
            st.markdown("**Updated releases**")
            table(m2)
    ui.section("Expected berth occupancy - share of replays occupied, by hour")
    hrs = np.arange(0, 168, 3)
    occ = berth_timeline(run.res, hrs)
    d = pd.concat([pd.DataFrame(dict(berth=b, time=[_h(as_of, h) for h in hrs], occupied=o.mean(0))) for b, o in occ.items()])
    chart(ui._base(alt.Chart(d).mark_rect().encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%d %b")), y=alt.Y("berth:N", title=None),
        color=alt.Color("occupied:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]), title="P(occupied)"),
        tooltip=["berth", alt.Tooltip("time:T", format="%d %b %H:%M"), alt.Tooltip("occupied:Q", format=".0%")]), 220))


def _next_at_berth(res, berth_id):
    j = [k for k, b in enumerate(res.berths) if b.berth_id == berth_id][0]
    A = res.arrays
    first = []
    for r in range(res.n):
        m = np.where(A["berth"][r] == j)[0]
        if len(m):
            i = m[np.argmin(A["start"][r, m])]
            first.append(i)
    if not first:
        return ("none expected", np.nan)
    i = pd.Series(first).mode().iloc[0]
    v = res.vessels[i]
    return (v.name if v.kind != "unannounced" else "unannounced arrival", float(np.nanmedian(res.wait(v.vid))))


# ===================================================================================== 7 demurrage exposure
def render_dem(ctx, T, run, ex_focus, FX, terms_json, rkey, as_of, **k):
    chart, table = ctx["chart"], ctx["table"]
    t = json.loads(terms_json)
    if not ex_focus or not ex_focus.get("n"):
        st.info("Your vessel could not be scheduled (no compatible berth). Check its particulars and the berth master.")
        return
    e = ex_focus
    ui.insight(f"Contract-based: every replay is turned into a statement of facts and priced by the laytime engine "
               f"(rate USD {t['demurrage_rate_usd_day']:,.0f}/day, {t['laytime_allowed_h']:.0f} h laytime"
               f"{', NOR 06:00–18:00' if t.get('nor_tender_window') else ''}). This is <b>indicative exposure, not a claim</b>.", "info")
    ui.kpis([ui.kpi("Congestion waiting", f"{e['congestion_h'][1]:.0f} h", f"P10 {e['congestion_h'][0]:.0f} · P90 {e['congestion_h'][2]:.0f} h", "warn"),
             ui.kpi("Chargeable waiting", f"{e['chargeable'][1]:.0f} h", "counted by the contract before all fast (P50)", "neutral"),
             ui.kpi("Demurrage, all causes (expected)", f"USD {e['e_total_usd']:,.0f}",
                    f"chance {e['p_any']:.0%} · P50 {e['total_usd'][1]:,.0f} · P90 {e['total_usd'][2]:,.0f}",
                    "bad" if e["e_total_usd"] > 0 else "good"),
             ui.kpi("Due to congestion", f"USD {e['e_cong_usd']:,.0f}",
                    f"range USD {e['cong_range_mean'][0]:,.0f}–{e['cong_range_mean'][1]:,.0f} · {ui.lakh(e['e_cong_usd'] * FX)}", "bad"),
             ui.kpi("Due to tide", f"USD {e.get('e_tide_usd', 0):,.0f}",
                    f"range USD {e['tide_range_mean'][0]:,.0f}–{e['tide_range_mean'][1]:,.0f} · {ui.lakh(e.get('e_tide_usd', 0) * FX)}",
                    "warn" if e.get("e_tide_usd", 0) > 0 else "good"),
             ui.kpi("Indicative gross (simple)", f"USD {e['indicative_gross_usd']:,.0f}",
                    "congestion hours ÷ 24 × rate, ignores laytime", "neutral")])
    c1, c2 = st.columns(2)
    with c1:
        chart(ui.histogram(e["runs"]["demurrage_usd"] / 1000, title="Demurrage across replays (USD thousand)",
                           xtitle="USD thousand", marker=e["total_usd"][1] / 1000))
    with c2:
        comp = pd.DataFrame([dict(cause=COMPONENT_LABEL[c], hours=v) for c, v in e["components"].items() if v > 0.05])
        chart(ui.hbar(comp.sort_values("hours", ascending=False), "cause", "hours", title="Waiting by cause (mean hours)",
                      xtitle="hours", colour=ui.AMBER))
    st.caption("Congestion = berth occupied + no compatible berth free. The range comes from computing the congestion "
               "share with congestion removed first and removed last; it differs when causes interact with the free time. "
               "Overlapping periods are never double counted (each hour has one cause).")
    ui.section("HPCL vessels in the plan", "Same contract terms as the sidebar unless each vessel's own terms are uploaded.")
    rows = []
    shift_h = T.marine["shift_anchorage_to_berth_h"]
    for v in run.res.vessels:
        if v.hpcl and v.kind in ("waiting", "expected"):
            x = _exposure(rkey + "|" + v.vid, run, v.vid, terms_json, shift_h, FX)
            if x.get("n"):
                rows.append(dict(vessel=v.name, status=v.kind, wait_p50=x["wait"][1], congestion_h_p50=x["congestion_h"][1],
                                 e_demurrage_usd=x["e_total_usd"], e_congestion_usd=x["e_cong_usd"], e_tide_usd=x["e_tide_usd"],
                                 p90_usd=x["total_usd"][2], main_cause=COMPONENT_LABEL.get(x["main_cause"], x["main_cause"])))
    if rows:
        d = pd.DataFrame(rows)
        table(rnd(d, 0))
        st.markdown(f"**Total expected:** USD {d.e_demurrage_usd.sum():,.0f} ({ui.money(d.e_demurrage_usd.sum() * FX)}), "
                    f"of which congestion USD {d.e_congestion_usd.sum():,.0f} and awaiting tide USD {d.e_tide_usd.sum():,.0f} "
                    "(all causes - congestion, tide, weather, documents, pilot - are inside the total).")


# ===================================================================================== 8 recommendations
def render_rec(ctx, T, run, snap, M, wx, focus_json, terms_json, FX, n, tkey, rkey, as_of, focus, **k):
    chart, table = ctx["chart"], ctx["table"]
    ss = st.session_state
    if not focus:
        st.info("Enter your vessel in the sidebar.")
        return
    c1, c2 = st.columns(2)
    lay = c1.date_input("Laycan end (optional)", value=None, key="jd_laycan_d")
    latest = c2.date_input("Latest arrival the crude stock allows (optional)", value=None, key="jd_latest_d",
                           help="From the Tank plan screen / crude stock cover.")
    if lay:
        ss["jd_laycan"] = datetime.combine(lay, datetime.min.time()).isoformat()
    f = json.loads(focus_json)
    if lay:
        f["laycan_end"] = datetime.combine(lay, datetime.min.time()).replace(hour=23, minute=59).isoformat()
    fj = json.dumps(f, default=str)
    nn = min(n, 400)
    out = _recs(rkey + fj + str(latest), snap, tkey, M, wx, fj, terms_json, FX, nn, 11,
                datetime.combine(latest, datetime.max.time()).isoformat() if latest else "")
    recs = out["recs"]
    b = out["base_exposure"]
    ui.kpis([ui.kpi("As planned: expected demurrage", f"USD {b['e_total_usd']:,.0f}", ui.lakh(b["e_total_usd"] * FX), "bad" if b["e_total_usd"] > 0 else "good"),
             ui.kpi("Most likely wait", f"{out['base_summary']['p50']:.0f} h", f"P90 {out['base_summary']['p90']:.0f} h", "warn")])
    if len(recs):
        best = recs[recs.feasible & (recs.saving_usd > 0)]
        if len(best):
            r = best.iloc[0]
            ui.insight(f"<b>Best feasible option: {r.action}</b> - expected saving USD {r.saving_usd:,.0f} "
                       f"({ui.lakh(r.saving_inr)}), wait reduced by {r.wait_reduction_h:.0f} h. Approval: {r.approval}. "
                       f"Confidence: {r.confidence}.", "good")
        else:
            ui.insight("No tested option reduces the expected demurrage for this vessel - keep the plan.", "info")
        show = recs[["action", "reason", "wait_reduction_h", "saving_usd", "saving_inr", "feasible", "feasibility",
                     "approval", "confidence"]].copy()
        show["saving_inr"] = show["saving_inr"].map(lambda x: ui.lakh(x))
        table(rnd(show, 1))
        cmp_ = out["compare"].copy()
        cmp_["e_demurrage_usd"] = cmp_["e_demurrage_usd"] / 1000
        chart(ui.hbar(cmp_, "option", "e_demurrage_usd", title="Expected demurrage by option (USD thousand)",
                      xtitle="USD thousand", colour=ui.NAVY))
    st.caption("Options are recommendations only - the application never instructs a vessel to change course or speed. "
               "Each is tested on the same simulated futures as the plan, so the difference is due to the option.")
    ui.section("Arrival bunching")
    bun = REC.bunching(run)
    if len(bun):
        bun["from"] = bun["starting_h"].map(lambda h: _fmt_t(_h(as_of, h)) if pd.notna(h) else "–")
        table(bun[["window_h", "max_arrivals", "from"]])
    ui.section("Favourable berthing windows (next 7 days)", "From the weather forecast and the UNVERIFIED limits in the configuration.")
    if wx is not None and len(wx) and "wave_height_m" in wx:
        fl = WX.restrictions(wx, T.marine)
        win = WX.windows(fl["berthing_ok"], fl["time"], 6)
        table(win if len(win) else pd.DataFrame([{"note": "no 6-hour favourable window in the forecast"}]))
    else:
        st.caption("No weather forecast loaded.")


# ===================================================================================== 9 what-if
def render_whatif(ctx, T, run, snap, M, wx, focus_json, terms_json, FX, n, tkey, rkey, as_of, focus, **k):
    chart, table = ctx["chart"], ctx["table"]
    ui.section("Build a custom scenario", "Scenarios A-D are fixed comparisons; E uses the controls below. All are run "
               "on the same replays.")
    c1, c2, c3 = st.columns(3)
    shift = c1.slider("Your vessel ETA change (h)", -24, 48, 0, 6, key="jd_wi_shift")
    extra = c1.slider("Extra unplanned arrivals in next 48 h", 0, 6, 0, key="jd_wi_extra")
    ob = c2.selectbox("Berth outage", ["none"] + T.berth_ids, key="jd_wi_ob")
    o_s = c2.slider("Outage starts in (h)", 0, 120, 12, 6, key="jd_wi_os")
    o_d = c2.slider("Outage lasts (h)", 6, 120, 24, 6, key="jd_wi_od")
    rate_b = c3.selectbox("Change service rate at", ["none"] + T.berth_ids, key="jd_wi_rb")
    rate_p = c3.slider("Service time change (%)", -40, 60, -15, 5, key="jd_wi_rp")
    wxm = c3.selectbox("Weather", ["as forecast", "clear (no closures)", "closure 24 h from +12 h"], key="jd_wi_wx")
    notide = c3.checkbox("Remove tidal restriction", False, key="jd_wi_tide")
    elig = compat.eligible_berths(json.loads(focus_json), T) if focus_json else []
    fb = c1.selectbox("Force your vessel's berth", ["any compatible"] + elig, key="jd_wi_fb")
    pr = c1.checkbox("Apply priority classes (crude first)", True, key="jd_wi_pr")
    custom = dict(name="E Custom", eta_shift_h={"YOUR-VESSEL": shift} if shift else {}, extra_arrivals=extra,
                  outages=[(ob, o_s, o_s + o_d)] if ob != "none" else [],
                  service_factor={rate_b: 1 + rate_p / 100} if rate_b != "none" else {},
                  weather="forecast" if wxm.startswith("as") else "clear" if wxm.startswith("clear") else "closure",
                  closure=(12, 36), forced_berth={"YOUR-VESSEL": fb} if fb != "any compatible" else {}, ignore_tide=notide)
    scen = {"A Existing schedule": dict(name="A"), "B Your vessel 12 h later": dict(name="B", eta_shift_h={"YOUR-VESSEL": 12})}
    if len(elig) > 1:
        scen[f"C Your vessel to {elig[-1]}"] = dict(name="C", forced_berth={"YOUR-VESSEL": elig[-1]})
    occ = [b for b in run.res.berths if b.occupant and b.berth_id in elig]
    tgt = occ[0].berth_id if occ else (elig[0] if elig else T.berth_ids[-1])
    scen[f"D {tgt} 20% faster service"] = dict(name="D", service_factor={tgt: 0.8})
    scen["E Custom"] = custom
    tkey2 = tkey
    if not pr:
        d = json.loads(tkey); d["use_priority"] = False; tkey2 = json.dumps(d)
    rows = []
    shift_h = T.marine["shift_anchorage_to_berth_h"]
    nn = min(n, 400)
    base_usd = None
    for label, s in scen.items():
        sj = json.dumps(s)
        r = _run(rkey + "|wi|" + sj + tkey2, snap, tkey2 if label.startswith("E") else tkey, M, wx, focus_json, nn, 11, sj)
        fc = JCI.forecast(r.res, k["W"], k["hist_wait"], T.jci["bands"], horizons=[24])
        tj = fc[fc.berth == "TERMINAL"].iloc[0]
        wt = r.res.wait("YOUR-VESSEL") if focus_json else np.array([np.nan])
        qlen = np.mean([fc[fc.berth == b].waiting_vessels.iloc[0] for b in T.berth_ids])
        ex = _exposure(rkey + "|wiex|" + sj + tkey2, r, "YOUR-VESSEL", terms_json, shift_h, FX) if focus_json else {}
        usd = ex.get("e_total_usd", np.nan)
        base_usd = usd if base_usd is None else base_usd
        rows.append(dict(scenario=label, JCI_terminal_24h=tj.jci_p50, waiting_vessels_avg=qlen * len(T.berth_ids),
                         occupancy_24h=tj.occupancy, your_wait_p50=np.nanmedian(wt), your_wait_p90=np.nanpercentile(wt, 90),
                         your_demurrage_usd=usd, saving_vs_A_usd=base_usd - usd))
    d = pd.DataFrame(rows)
    table(rnd(d, 1))
    best = d.iloc[1:].sort_values("saving_vs_A_usd", ascending=False).iloc[0]
    ui.insight(f"Largest financial benefit: <b>{best.scenario}</b> - USD {best.saving_vs_A_usd:,.0f} "
               f"({ui.lakh(best.saving_vs_A_usd * FX)}) less expected demurrage than the existing schedule.",
               "good" if best.saving_vs_A_usd > 0 else "info")
    m = d.melt("scenario", ["your_wait_p50", "your_demurrage_usd"])
    c1, c2 = st.columns(2)
    with c1:
        chart(ui.hbar(d, "scenario", "your_wait_p50", title="Your vessel: most likely wait (h)", xtitle="hours", colour=ui.AMBER))
    with c2:
        chart(ui.hbar(d.assign(k=d.your_demurrage_usd / 1000), "scenario", "k", title="Your vessel: expected demurrage (USD thousand)",
                      xtitle="USD thousand", colour=ui.NAVY))


# ===================================================================================== 10 model performance
def render_perf(ctx, T, ss, M, hist, hist_label, run, vt, fc, tkey, hist_key, gs, ais, world, mode, status=None, as_of=None):
    chart, table = ctx["chart"], ctx["table"]
    ui.section("Data freshness and availability")
    rows = []
    for name, cls in AIS.PROVIDERS.items():
        ok, why = cls().available()
        rows.append(dict(source=name, status="ready" if ok else "unavailable", detail=why))
    rows.append(dict(source="Open-Meteo marine forecast", status="keyless", detail="public; reachability shown on the control tower"))
    rows.append(dict(source="PCS 1x", status="not connected", detail="authorised access required (connector schema in database)"))
    table(pd.DataFrame(rows))
    if ais is not None and len(ais):
        fr = AIS.freshness(ais, as_of or datetime.utcnow())
        ui.kpis([ui.kpi("AIS vessels", f"{len(fr)}", "latest report each", "neutral"),
                 ui.kpi("Stale positions", f"{(fr.freshness == 'STALE').sum()}", "older than 30 min", "warn" if (fr.freshness == 'STALE').any() else "good"),
                 ui.kpi("Missing SOG", f"{fr.sog_kn.isna().mean():.0%}", "share of vessels", "neutral"),
                 ui.kpi("Missing destination", f"{fr.destination.isna().mean():.0%}", "share of vessels", "neutral")])
    if run is not None:
        st_ = run.snapshot.vessels
        miss = st_[["cargo_category", "loa_m", "beam_m", "draft_m", "dwt_t", "cargo_t"]].isna().mean()
        ui.section("Missing data in the terminal state", "Share of vessels with the field missing - missing particulars make "
                   "berth eligibility UNCERTAIN instead of assumed.")
        table(miss.rename("missing share").reset_index().rename(columns={"index": "field"}).round(2))
    if mode == "Synthetic demonstration" and status is not None and len(status):
        truth = world.state.set_index("mmsi")
        a = world.as_of
        expect = {}
        for mm, v in truth.iterrows():
            expect[mm] = ("WAITING FOR BERTH" if v["arrival"] <= a < v["start"] else "AT BERTH" if v["start"] <= a < v["release"]
                          else "APPROACHING" if v["arrival"] > a else None)
        expect.update({999_900_001: "IN TRANSIT (not for this terminal)", 999_900_002: "STATIONARY OUTSIDE ZONES",
                       999_900_003: "OUTSIDE PORT", 999_900_004: "WAITING FOR BERTH (STALE)"})
        chk = status.assign(expected=status.mmsi.map(expect)).dropna(subset=["expected"])
        acc = (chk.status == chk.expected).mean() if len(chk) else np.nan
        ui.section("Geofence classification accuracy (synthetic ground truth)",
                   f"{acc:.0%} of {len(chk)} tracked vessels classified as their true state. On real data, upload labelled "
                   "port-call events to measure this.")
        table(chk[["name", "status", "expected", "reasoning"]])
    ui.section("Prediction models", f"Trained on {hist_label}; scored on later calls (chronological hold-out). "
               "ML is used only if it beats the simple model by 5%.")
    mm = []
    for nm, ch in (("Service duration (h)", M.service.choice), ("ETA error (h)", M.eta.choice)):
        for meth, sc in ch.scores.items():
            mm.append(dict(model=nm, method=meth, hold_out_MAE_h=sc, chosen=meth == ch.name, train=ch.n_train, test=ch.n_test))
    table(rnd(pd.DataFrame(mm), 2))
    hs, fw = _jci_fit(hist_key, hist, tkey)
    ui.section("Congestion index weights", fw.get("note", ""))
    if fw.get("brier"):
        table(pd.DataFrame([dict(model=k_, brier_score=v) for k_, v in fw["brier"].items()]).round(4))
    W = fw["data"] if fw.get("chosen") == "data" else fw["expert"]
    wt = pd.DataFrame([dict(family=JCI.FAMILY_LABEL[f], expert=fw["expert"].get(f, 0),
                            data_driven=(fw["data"] or {}).get(f, np.nan), used=W.get(f, 0)) for f in JCI.FAMILIES])
    table(rnd(wt, 3))
    c1, c2 = st.columns(2)
    with c1:
        ui.section("Calibration: index band vs what happened", "History; thresholds should be moved if bands do not separate outcomes.")
        table(rnd(JCI.calibration_table(hs, W, T.jci["bands"], T.jci["severe_wait_h"]), 2))
    with c2:
        ui.section("Correlation between factor families", "Pairs above 0.8 would be merged.")
        table(fw["corr"].reset_index())
    ui.section("Model drift", "Hold-out error by quarter for the ETA correction; a rising line means retrain.")
    h = hist.dropna(subset=["ais_eta"]).copy()
    if len(h):
        h["err"] = (h["arrival"] - h["ais_eta"]).dt.total_seconds() / 3600 - M.eta.correction(h)
        h["quarter"] = h["arrival"].dt.to_period("Q").astype(str)
        q = h.groupby("quarter")["err"].apply(lambda s: float(np.mean(np.abs(s)))).reset_index(name="MAE_h")
        chart(ui._base(alt.Chart(q).mark_line(point=True, color=ui.TEAL).encode(x=alt.X("quarter:N", title=None),
                                                                                  y=alt.Y("MAE_h:Q", title="ETA MAE (h)")), 200))
    ui.section("Back-test: waiting-time prediction on unseen later calls",
               "Five methods compared. Predictions are made 24 h before arrival from the state known then.")
    if st.button("Run the back-test (about a minute)", key="jd_bt"):
        ss["jd_bt_on"] = hist_key
    if ss.get("jd_bt_on") == hist_key:
        bt = _backtest(hist_key, hist, tkey)
        table(rnd(bt["table"], 3))
        same = pd.DataFrame([dict(method=k_, MAE_h=v) for k_, v in bt["same_calls_mae"].items()])
        chart(ui.hbar(same, "method", "MAE_h", title="Mean absolute error on the same test calls (h)", xtitle="hours", colour=ui.NAVY))
        base_mae = bt["same_calls_mae"][BT.METHODS[0]]
        ss["jd_skill"] = max(0.0, 1 - bt["same_calls_mae"][BT.METHODS[4]] / base_mae) if base_mae else 0.5
        ui.insight(f"Trained up to {bt['train_until']:%d %b %Y} ({bt['n_train']} calls), tested on {bt['n_test']} later calls. "
                   + ("On SYNTHETIC history the simulation shares the structure that generated the data, so its advantage "
                      "here is an upper bound - repeat on real port-call history before claiming accuracy."
                      if hist_label.startswith("SYNTHETIC") else ""), "warn" if hist_label.startswith("SYNTHETIC") else "info")
    ui.section("Forecast log (append-only)", "Predictions are stored when made and never overwritten; actuals are added beside them.")
    c1, c2 = st.columns(2)
    con = DB.connect()
    if run is not None and c1.button("Save current predictions to the log", key="jd_log"):
        made = datetime.utcnow().isoformat(timespec="seconds")
        w = vt.assign(made_at=made, vessel_key=vt.vessel_id, method="hybrid simulation",
                      likely_berth=vt.likely_berth, pred_arrival=vt.pred_arrival.astype(str))
        n1 = DB.log_frame(con, "waiting_time_predictions", w, mode)
        n2 = DB.log_frame(con, "congestion_forecasts", fc.rename(columns={"berth": "berth_id"}).assign(made_at=made), mode)
        st.success(f"Logged {n1} waiting-time and {n2} congestion predictions ({DB.default_path()}).")
    if mode == "Synthetic demonstration" and c2.button("Fill in actuals (synthetic truth)", key="jd_act"):
        truth = world.state.set_index("vessel_id")["wait_h"].to_dict()
        n_up = 0
        for vid, wv in truth.items():
            n_up += con.execute("UPDATE waiting_time_predictions SET actual_wait_h=? WHERE vessel_key=? AND actual_wait_h IS NULL",
                                (float(wv), vid)).rowcount
        con.commit()
        st.success(f"{n_up} logged predictions now have an actual waiting time.")
    lg = DB.read(con, "waiting_time_predictions")
    if len(lg):
        lg2 = lg.dropna(subset=["actual_wait_h"])
        if len(lg2):
            cov = ((lg2.actual_wait_h >= lg2.wait_p10) & (lg2.actual_wait_h <= lg2.wait_p90)).mean()
            ui.kpis([ui.kpi("Logged with actuals", f"{len(lg2)}", "", "neutral"),
                     ui.kpi("MAE of P50", f"{np.mean(np.abs(lg2.actual_wait_h - lg2.wait_p50)):.1f} h", "", "neutral"),
                     ui.kpi("P10–P90 coverage", f"{cov:.0%}", "should be close to 80%", "good" if 0.7 <= cov <= 0.9 else "warn"),
                     ui.kpi("Brier P(wait > 24 h)", f"{np.mean((lg2.p_gt24 - (lg2.actual_wait_h > 24)) ** 2):.3f}", "lower is better", "neutral")])
        table(lg[["made_at", "vessel_key", "pred_arrival", "wait_p10", "wait_p50", "wait_p90", "p_gt24", "likely_berth",
                  "actual_wait_h", "source"]].head(60))


# ===================================================================================== setup
def render_setup(ctx, T, base_t, ss, world, hist, hist_label):
    table = ctx["table"]
    ui.section("Data source registry", "Stage A public · B commercial AIS · C restricted port data · D refinery integration")
    reg = CFG.load_sources()
    stat = []
    for r in reg.itertuples():
        if isinstance(r.adapter, str) and r.adapter in [c.__name__ for c in AIS.PROVIDERS.values()]:
            cls = [c for c in AIS.PROVIDERS.values() if c.__name__ == r.adapter][0]
            ok, why = cls().available()
            stat.append("ready" if ok else why)
        else:
            stat.append("implemented" if r.implemented else "not integrated - see access")
    reg["status"] = stat
    table(reg[["stage", "kind", "name", "status", "access"]])
    t1, t2, t3, t4, t5, t6 = st.tabs(["Terminal state", "AIS", "Geofences", "Berth master", "Port documents", "Weather, tide & secrets"])
    with t1:
        st.markdown("Upload the current terminal state (one row per vessel). Required: `vessel_id, cargo_category "
                    "(CRUDE / POL_PRODUCT / OTHER_LIQUID), status (berthed / waiting / expected)`; berthed rows need "
                    "`berth_id, all_fast`; waiting rows `arrival`; expected rows `ais_eta`. Particulars (`loa_m, beam_m, "
                    "draft_m, dwt_t, cargo_t`) decide berth eligibility - missing values show as UNCERTAIN.")
        tmpl = pd.DataFrame(columns=EN.STATE_COLUMNS)
        st.download_button("Download template (CSV)", tmpl.to_csv(index=False), "jd_terminal_state_template.csv", key="jd_tmpl")
        ex = EN.snapshot_from_world(world).vessels
        st.download_button("Download the synthetic example (CSV)", ex.to_csv(index=False), "jd_terminal_state_SYNTHETIC_example.csv",
                           key="jd_tmpl2")
        up = st.file_uploader("Terminal state CSV", type="csv", key="jd_state_file")
        if up is not None:
            ss["jd_state_upload"] = up.getvalue()
            st.success("Stored. Switch 'Terminal state from' to 'Uploaded terminal state'.")
        hup = st.file_uploader("Port-call history CSV (optional, trains the models)", type="csv", key="jd_hist_file",
                               help="Columns as the synthetic history: arrival, start, all_fast, hoses_off, release, ais_eta, "
                                    "eta_lead_h, cargo_category, cargo_t, berth_id, wait_h, service_h, docs_h, pilot_h ...")
        if hup is not None:
            ss["jd_hist_upload"] = hup.getvalue()
        st.download_button("Download the synthetic history (CSV) to see the format", hist.drop(columns=["eligible"], errors="ignore").to_csv(index=False),
                           "jd_port_call_history_SYNTHETIC.csv", key="jd_hist_dl")
    with t2:
        st.markdown("API keys are read only from Streamlit secrets or environment variables - never typed into the app.")
        prov = st.selectbox("Provider", list(AIS.PROVIDERS), key="jd_prov")
        cls = AIS.PROVIDERS[prov]()
        ok, why = cls.available()
        st.caption(("✅ " if ok else "⛔ ") + why)
        if prov.startswith("AISStream"):
            bb = st.text_input("Bounding box lat_min, lon_min, lat_max, lon_max (verify on a chart)", "", key="jd_bbox",
                               help="No default is provided: enter a verified box around the anchorages and Jawahar Dweep.")
        if st.button("Fetch positions now", disabled=not ok, key="jd_fetch"):
            if prov.startswith("AISStream"):
                try:
                    box = tuple(float(x) for x in bb.split(","))
                    res = cls.fetch(box, 20)
                except ValueError:
                    res = AIS.FetchResult(False, pd.DataFrame(), "Enter four numbers for the bounding box", prov)
            else:
                res = cls.fetch()
            (st.success if res.ok else st.error)(res.message)
            if res.ok:
                ss["jd_ais"] = res.data
        fu = st.file_uploader("…or upload an AIS position file (CSV / Excel)", type=["csv", "xlsx"], key="jd_ais_file")
        if fu is not None:
            res = AIS.FileAdapter().fetch(fu.getvalue(), fu.name)
            (st.success if res.ok else st.error)(res.message)
            if res.ok:
                ss["jd_ais"] = res.data
        if ss.get("jd_ais") is not None and len(ss["jd_ais"]):
            table(ss["jd_ais"].head(50))
    with t3:
        st.markdown("Geofences must come from verified charts, port maps or terminal drawings. Upload GeoJSON "
                    "(WGS84 lon/lat): Polygon zones, Point + `radius_km` (circle), LineString + `radius_km` (corridor). "
                    f"Properties: `zone_id`, `zone_type` ({', '.join(GEO.ZONE_TYPES)}), `berth_id`, `verified` (true only "
                    "when checked), `source`. No coordinates are supplied with the application.")
        gu = st.file_uploader("Geofence GeoJSON", type=["geojson", "json"], key="jd_geo_file")
        if gu is not None:
            try:
                g = GEO.from_geojson(gu.getvalue())
                ss["jd_geofences"] = g
                st.success(f"{len(g.zones)} zones loaded · {'all marked verified' if g.verified else 'NOT all verified - shown as unverified'}")
            except Exception as e:
                st.error(f"Rejected: {e}")
        g = ss.get("jd_geofences")
        if g is not None:
            table(pd.DataFrame([dict(zone=z.zone_id, type=z.zone_type, shape=z.shape, berth=z.berth_id, verified=z.verified,
                                     source=z.source) for z in g.zones]))
            st.altair_chart(map_chart(g, pd.DataFrame(columns=["mmsi", "status", "symbol", "reasoning"]),
                                      pd.DataFrame(columns=["mmsi", "lon", "lat", "x_km", "y_km", "name", "sog_kn",
                                                            "destination", "ts", "freshness"])), width="stretch", theme=None)
        st.download_button("Download the synthetic schematic (format example only)",
                           json.dumps(GEO.schematic_demo().to_geojson(), indent=1), "jd_geofences_SYNTHETIC_schematic.json",
                           key="jd_geo_dl")
    with t4:
        st.markdown("Edit only from MbPA / HPCL information. Every change is used immediately by compatibility, the "
                    "simulator and the index.")
        ed = st.data_editor(ss["jd_berths"], hide_index=True, key="jd_berth_ed", num_rows="fixed")
        if st.button("Apply berth master changes", key="jd_berth_apply"):
            ss["jd_berths"] = ed
            st.rerun()
        pol = st.radio("Missing berth limit means", ["flag", "strict"], index=0 if ss.get("jd_policy", "flag") == "flag" else 1,
                       horizontal=True, key="jd_policy_r",
                       help="flag: vessel stays eligible, marked UNCERTAIN. strict: vessel is ineligible until the limit is configured.")
        ss["jd_policy"] = pol
        table(CFG.verification_report(T))
        st.download_button("Download berth master (CSV)", ss["jd_berths"].to_csv(index=False), "jd_berth_master.csv", key="jd_bm_dl")
        if T.pir_pau.get("enabled"):
            st.info("Pir Pau is enabled in the configuration.")
        else:
            st.caption("Pir Pau: separate optional facility, excluded from Jawahar Dweep congestion (config: pir_pau.enabled).")
    with t5:
        st.markdown("Mumbai Port 'Today at Port' / vessel position pages and the Indian Ports Association daily vessel "
                    "position PDF. The raw document is kept with its URL, retrieval time and checksum.")
        url = st.text_input("Document URL", "", key="jd_doc_url")
        doc = None
        if st.button("Retrieve", key="jd_doc_go", disabled=not url):
            try:
                doc = ING.fetch(url)
            except Exception as e:
                st.error(str(e))
        du = st.file_uploader("…or upload a report (PDF, CSV, Excel, HTML)", key="jd_doc_file")
        if du is not None:
            doc = ING.from_upload(du.name, du.getvalue())
        if doc is not None:
            exd = ING.extract(doc)
            st.caption(f"{doc.source_url} · retrieved {doc.retrieved_at:%Y-%m-%d %H:%M} UTC · sha256 {doc.sha256[:12]}… · {exd.message}")
            if exd.figures:
                st.json(exd.figures)
            for tb in exd.tables[:3]:
                table(tb.head(50))
            if exd.text:
                st.text_area("Extracted text", exd.text[:5000], height=200, key="jd_doc_txt")
    with t6:
        wp = T.port["weather_point"]
        c1, c2 = st.columns(2)
        ss["jd_wx_lat"] = c1.number_input("Weather point latitude", value=float(ss.get("jd_wx_lat", wp["lat"])), format="%.4f", key="jd_lat")
        ss["jd_wx_lon"] = c2.number_input("Weather point longitude", value=float(ss.get("jd_wx_lon", wp["lon"])), format="%.4f", key="jd_lon")
        st.caption(wp["label"])
        st.markdown("**Operating limits (UNVERIFIED assumptions until the terminal supplies them):** "
                    + ", ".join(f"{k} = {v}" for k, v in T.marine.items() if k != "verified" and not k.startswith("_")))
        st.markdown("**Official tide table** - Survey of India / MbPA / INCOIS predictions for the gauge nearest Jawahar Dweep, "
                    "heights in metres above Chart Datum. Columns `time, height_m` (hourly, or high / low water times).")
        tu = st.file_uploader("Tide table CSV", type="csv", key="jd_tide_file")
        if tu is not None:
            try:
                TIDE.hourly_from_table(pd.read_csv(io.BytesIO(tu.getvalue())))
                ss["jd_tide_upload"] = tu.getvalue()
                st.success("Tide table stored - it now takes priority over model and synthetic tides.")
            except Exception as e:
                st.error(f"Tide table rejected: {e}")
        st.download_button("Download tide table template", "time,height_m\n2026-12-13 03:10,4.1\n2026-12-13 09:25,0.9\n",
                           "tide_table_template.csv", key="jd_tide_tmpl")
        st.markdown("**Secrets template** - add in Streamlit Cloud > App settings > Secrets, or as environment variables:")
        st.code('AISSTREAM_API_KEY = "..."\nMARINETRAFFIC_API_KEY = "..."\nVESSELFINDER_API_KEY = "..."\n'
                '# optional: MARINE_DB_PATH = "/path/to/persistent/marine.sqlite"', language="toml")
