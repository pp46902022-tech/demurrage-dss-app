"""
Design system for the Crude Demurrage DSS (v2.0.0).
One palette, one set of components, used on every screen.

Colour meaning (used consistently):
  RED    adverse impact / significant concern
  AMBER  warning / attention
  GREEN  favourable outcome / saving
  NAVY / SLATE  neutral baseline information
"""
from __future__ import annotations

import html
from typing import Iterable, List, Optional

import altair as alt
import pandas as pd
import streamlit as st

NAVY, TEAL, SKY = "#0B2A4A", "#0E7C86", "#3B82C4"
RED, AMBER, GREEN, SLATE = "#B42318", "#C2700A", "#1E7B45", "#5B6B7F"
LIGHT, BORDER = "#F5F7FA", "#E3E8EF"
TONE = {"bad": RED, "warn": AMBER, "good": GREEN, "neutral": NAVY, "info": TEAL}
CATS = [NAVY, TEAL, SKY, AMBER, "#7C5CBF", "#9AA5B1", "#D4A017", "#4F7F6B"]
AVOID_COLOURS = {"Avoidable (refinery-controlled)": RED, "Partly avoidable (port / clearance)": AMBER,
                 "Non-controllable": "#9AA5B1", "Normal operations": "#CBD2D9"}

CSS = f"""
<style>
  .block-container {{padding-top: 3rem; padding-bottom: 2rem; max-width: 1400px;}}
  h1, h2, h3 {{color: {NAVY}; letter-spacing: -0.01em;}}
  h2 {{font-size: 1.35rem !important;}} h3 {{font-size: 1.1rem !important;}}
  section[data-testid="stSidebar"] {{background: {LIGHT}; border-right: 1px solid {BORDER};}}
  section[data-testid="stSidebar"] .stExpander {{background: white; border-radius: 10px;}}
  .dss-banner {{background: linear-gradient(100deg, {NAVY} 0%, #12406B 60%, {TEAL} 100%);
      color: white; border-radius: 14px; padding: 16px 22px; margin-bottom: 10px;
      display: flex; justify-content: space-between; align-items: center;}}
  .dss-banner .t {{font-size: 1.45rem; font-weight: 700; line-height: 1.2;}}
  .dss-banner .s {{font-size: 0.92rem; opacity: 0.85; margin-top: 2px;}}
  .dss-banner .v {{font-size: 0.78rem; text-align: right; opacity: 0.9;}}
  .dss-pill {{display: inline-block; font-size: 0.7rem; font-weight: 700; letter-spacing: .04em;
      padding: 2px 8px; border-radius: 999px; margin-right: 6px; vertical-align: middle;}}
  .p-synthetic {{background: #FDECEC; color: {RED}; border: 1px solid #F5C2C0;}}
  .p-input {{background: #E8F1FB; color: #1D5FA3; border: 1px solid #C3D9F2;}}
  .p-simulated {{background: #EAF6F6; color: {TEAL}; border: 1px solid #BFE3E5;}}
  .p-assumption {{background: #FFF4E5; color: {AMBER}; border: 1px solid #F6D9AE;}}
  .p-actual {{background: #E9F6EE; color: {GREEN}; border: 1px solid #BFE3CC;}}
  .p-calculated {{background: #EEF0F4; color: {SLATE}; border: 1px solid #D5DAE1;}}
  .dss-page {{border-bottom: 1px solid {BORDER}; padding-bottom: 6px; margin: 4px 0 12px 0;}}
  .dss-page .t {{font-size: 1.3rem; font-weight: 700; color: {NAVY};}}
  .dss-page .p {{font-size: 0.95rem; color: {SLATE}; margin-top: 2px;}}
  .kpi {{background: white; border: 1px solid {BORDER}; border-radius: 12px; padding: 12px 14px;
      border-left: 5px solid var(--tone); height: 100%; box-shadow: 0 1px 2px rgba(16,24,40,.04); margin-bottom: 14px;}}
  .kpi .l {{font-size: 0.78rem; color: {SLATE}; text-transform: uppercase; letter-spacing: .04em; font-weight: 600;}}
  .kpi .v {{font-size: 1.55rem; font-weight: 700; color: var(--tone); line-height: 1.25; margin-top: 2px;}}
  .kpi .s {{font-size: 0.8rem; color: {SLATE}; margin-top: 2px;}}
  .insight {{border-radius: 10px; padding: 10px 14px; margin: 6px 0 10px 0; font-size: 0.93rem;
      border: 1px solid var(--tone); background: color-mix(in srgb, var(--tone) 7%, white); color: #1F2937;}}
  .insight b {{color: var(--tone);}}
  .dss-sec {{font-size: 1.05rem; font-weight: 700; color: {NAVY}; margin: 14px 0 4px 0;}}
  .dss-sub {{font-size: 0.85rem; color: {SLATE}; margin: -2px 0 8px 0;}}
  .st-key-nav div[role="radiogroup"] {{gap: 6px; flex-wrap: wrap;}}
  .st-key-nav label[data-testid="stRadioOption"] {{background: white; border: 1px solid {BORDER}; border-radius: 999px;
      padding: 5px 14px !important; margin: 0 !important; transition: background .15s;}}
  .st-key-nav label[data-testid="stRadioOption"]:hover {{border-color: {TEAL};}}
  .st-key-nav label[data-testid="stRadioOption"] > div > div:first-child {{display: none !important;}}
  .st-key-nav label[data-testid="stRadioOption"]:has(input:checked) {{background: {NAVY}; border-color: {NAVY};}}
  .st-key-nav label[data-testid="stRadioOption"]:has(input:checked) p {{color: white !important; font-weight: 600;}}
  header[data-testid="stHeader"] {{background: transparent; height: 2.4rem;}}
  .perf {{font-size: 0.72rem; color: {SLATE}; line-height: 1.5;}}
  [data-testid="stMetricValue"] {{color: {NAVY};}}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def pill(text: str, kind: str = "calculated") -> str:
    return f'<span class="dss-pill p-{kind}">{html.escape(text)}</span>'


def banner(version: str, release: str, data_note: str):
    st.markdown(f"""<div class="dss-banner"><div><div class="t">⛽ Crude Demurrage Decision Support System</div>
      <div class="s">Predict, explain and prevent demurrage on crude tanker discharge · contract-accurate, simulation-based</div></div>
      <div class="v">Version {version}<br>Release {release}<br>{data_note}</div></div>""", unsafe_allow_html=True)


def page(icon: str, title: str, purpose: str, how: Iterable[str] = (), pills: Iterable[tuple] = ()):
    tags = "".join(pill(t, k) for t, k in pills)
    st.markdown(f'<div class="dss-page"><div class="t">{icon} {html.escape(title)}</div>'
                f'<div class="p">{html.escape(purpose)} {tags}</div></div>', unsafe_allow_html=True)
    how = list(how)
    if how:
        with st.expander("How to use this screen and read its results"):
            for h in how:
                st.markdown(f"- {h}")


def kpi(label: str, value: str, sub: str = "", tone: str = "neutral") -> str:
    return (f'<div class="kpi" style="--tone:{TONE.get(tone, NAVY)}"><div class="l">{html.escape(label)}</div>'
            f'<div class="v">{html.escape(value)}</div><div class="s">{html.escape(sub)}</div></div>')


def kpis(cards: List[str]):
    cols = st.columns(len(cards))
    for c, h in zip(cols, cards):
        c.markdown(h, unsafe_allow_html=True)


def insight(text_html: str, tone: str = "info"):
    st.markdown(f'<div class="insight" style="--tone:{TONE.get(tone, TEAL)}">{text_html}</div>', unsafe_allow_html=True)


def section(title: str, sub: str = ""):
    st.markdown(f'<div class="dss-sec">{html.escape(title)}</div>' +
                (f'<div class="dss-sub">{sub}</div>' if sub else ""), unsafe_allow_html=True)


def lakh(inr: float, d: int = 1) -> str:
    return f"₹{inr / 1e5:,.{d}f} lakh"


def crore(inr: float, d: int = 2) -> str:
    return f"₹{inr / 1e7:,.{d}f} crore"


def money(inr: float) -> str:
    return crore(inr) if abs(inr) >= 1e7 else lakh(inr)


# ------------------------------------------------------------------ charts (Altair)
def _base(ch: alt.Chart, height: int = 280) -> alt.Chart:
    return (ch.properties(height=height)
            .configure_axis(labelColor=SLATE, titleColor=SLATE, gridColor="#EEF1F5", domainColor="#CBD2D9",
                            labelFontSize=11, titleFontSize=11)
            .configure_legend(labelColor="#374151", titleColor=SLATE, labelFontSize=11, titleFontSize=11, orient="bottom",
                              columns=2, labelLimit=320, symbolSize=90)
            .configure(font="Source Sans Pro, Source Sans 3, Segoe UI, Arial, sans-serif")
            .configure_view(strokeWidth=0).configure_title(color=NAVY, fontSize=13, anchor="start"))


def donut(df: pd.DataFrame, cat: str, val: str, colours: dict = None, title: str = "", height: int = 260, fmt: str = ",.1f"):
    dom = list(df[cat])
    rng = [colours.get(x, SLATE) for x in dom] if colours else CATS[:len(dom)]
    ch = alt.Chart(df, title=title).mark_arc(innerRadius=62, stroke="white").encode(
        theta=alt.Theta(f"{val}:Q"), color=alt.Color(f"{cat}:N", scale=alt.Scale(domain=dom, range=rng), title=None),
        tooltip=[alt.Tooltip(f"{cat}:N"), alt.Tooltip(f"{val}:Q", format=fmt)])
    return _base(ch, height)


def hbar(df: pd.DataFrame, cat: str, val: str, title: str = "", xtitle: str = "", colour: str = NAVY,
         colour_field: str = None, colours: dict = None, height: int = None, fmt: str = ",.1f"):
    order = list(df.sort_values(val, ascending=False)[cat])
    enc = dict(y=alt.Y(f"{cat}:N", sort=order, title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
               x=alt.X(f"{val}:Q", title=xtitle), tooltip=[alt.Tooltip(f"{cat}:N"), alt.Tooltip(f"{val}:Q", format=fmt)])
    if colour_field:
        dom = list(colours) if colours else None
        enc["color"] = alt.Color(f"{colour_field}:N", title=None, legend=alt.Legend(orient="bottom", columns=2, labelLimit=320),
                                 scale=alt.Scale(domain=dom, range=[colours[k] for k in dom]) if colours else alt.Undefined)
        mark = alt.Chart(df, title=title).mark_bar(cornerRadiusEnd=3)
    else:
        mark = alt.Chart(df, title=title).mark_bar(cornerRadiusEnd=3, color=colour)
    bars = mark.encode(**enc)
    tdf = df.assign(_lx=df[val].clip(lower=0))
    text = alt.Chart(tdf).mark_text(align="left", dx=4, color=SLATE, fontSize=11).encode(
        y=alt.Y(f"{cat}:N", sort=order), x="_lx:Q", text=alt.Text(f"{val}:Q", format=fmt))
    return _base(alt.layer(bars, text), height or (34 * len(df) + (110 if colour_field else 60)))


def waterfall(steps: List[tuple], title: str = "", ytitle: str = "₹ lakh", height: int = 300):
    """steps: [(label, value, kind)] kind in start/delta/end. Deltas negative = saving (green)."""
    rows, run = [], 0.0
    for i, (lab, v, kind) in enumerate(steps):
        if kind in ("start", "end"):
            lo, hi, run = 0.0, v, v
            col = NAVY if kind == "start" else TEAL
        else:
            lo, hi = run, run + v
            run += v
            col = GREEN if v < 0 else RED
        rows.append(dict(order=i, step=lab, lo=min(lo, hi), hi=max(lo, hi), val=v, col=col))
    df = pd.DataFrame(rows)
    x = alt.X("step:N", sort=list(df.step), title=None,
              axis=alt.Axis(labelAngle=-25 if len(df) > 4 else 0, labelLimit=150, labelOverlap=False))
    bars = alt.Chart(df, title=title).mark_bar(cornerRadius=3, size=46).encode(
        x=x, y=alt.Y("lo:Q", title=ytitle), y2="hi:Q", color=alt.Color("col:N", scale=None),
        tooltip=[alt.Tooltip("step:N"), alt.Tooltip("val:Q", format=",.1f")])
    text = alt.Chart(df).mark_text(dy=-8, color="#374151", fontSize=11).encode(
        x=x, y="hi:Q", text=alt.Text("val:Q", format=",.1f"))
    return _base(alt.layer(bars, text), height)


def stacked(df: pd.DataFrame, x: str, y: str, c: str, title: str = "", ytitle: str = "", colours: dict = None,
            height: int = 280, xtitle: str = None):
    dom = list(colours) if colours else sorted(df[c].unique())
    rng = [colours[k] for k in dom] if colours else CATS[:len(dom)]
    ch = alt.Chart(df, title=title).mark_bar().encode(
        x=alt.X(f"{x}:N", title=xtitle, axis=alt.Axis(labelAngle=-30)), y=alt.Y(f"{y}:Q", title=ytitle),
        color=alt.Color(f"{c}:N", scale=alt.Scale(domain=dom, range=rng), title=None),
        tooltip=[alt.Tooltip(f"{x}:N"), alt.Tooltip(f"{c}:N"), alt.Tooltip(f"{y}:Q", format=",.1f")])
    return _base(ch, height)


def heat(df: pd.DataFrame, x: str, y: str, v: str, title: str = "", height: int = 260, xtitle: str = None):
    ch = alt.Chart(df, title=title).mark_rect(cornerRadius=2).encode(
        x=alt.X(f"{x}:O", title=xtitle), y=alt.Y(f"{y}:N", title=None, axis=alt.Axis(labelLimit=220)),
        color=alt.Color(f"{v}:Q", scale=alt.Scale(scheme="orangered"), title="₹ lakh"),
        tooltip=[alt.Tooltip(f"{x}:O"), alt.Tooltip(f"{y}:N"), alt.Tooltip(f"{v}:Q", format=",.1f")])
    return _base(ch, height)


def histogram(s: pd.Series, title: str = "", xtitle: str = "", height: int = 220, marker: float = None):
    df = pd.DataFrame({"x": s.values})
    bars = alt.Chart(df, title=title).mark_bar(color=SKY, opacity=0.85).encode(
        x=alt.X("x:Q", bin=alt.Bin(maxbins=30), title=xtitle), y=alt.Y("count():Q", title="replays"))
    layers = [bars]
    if marker is not None:
        layers.append(alt.Chart(pd.DataFrame({"m": [marker]})).mark_rule(color=RED, strokeDash=[4, 3], size=2)
                      .encode(x="m:Q"))
    return _base(alt.layer(*layers), height)


def grouped_compare(df: pd.DataFrame, cat: str, series: str, val: str, title: str = "", ytitle: str = "",
                    colours: dict = None, height: int = 260):
    dom = list(colours) if colours else sorted(df[series].unique())
    rng = [colours[k] for k in dom] if colours else CATS[:len(dom)]
    ch = alt.Chart(df, title=title).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y(f"{cat}:N", title=None, sort=None, axis=alt.Axis(labelLimit=240)),
        yOffset=alt.YOffset(f"{series}:N", sort=dom), x=alt.X(f"{val}:Q", title=ytitle),
        color=alt.Color(f"{series}:N", scale=alt.Scale(domain=dom, range=rng), title=None),
        tooltip=[alt.Tooltip(f"{cat}:N"), alt.Tooltip(f"{series}:N"), alt.Tooltip(f"{val}:Q", format=",.2f")])
    return _base(ch, height)


def gantt(df: pd.DataFrame, title: str = "", height: int = 260):
    """df: tank, start, end, label, kind (Receiving/Settling/Maintenance)."""
    dom = ["Receiving", "Maintenance"]
    rng = [TEAL, "#9AA5B1"]
    ch = alt.Chart(df, title=title).mark_bar(cornerRadius=3, height=16).encode(
        y=alt.Y("tank:N", title=None, sort=sorted(df.tank.unique())), x=alt.X("start:Q", title="Plan day"), x2="end:Q",
        color=alt.Color("kind:N", scale=alt.Scale(domain=dom, range=rng), title=None),
        tooltip=["tank:N", "label:N", "kind:N", alt.Tooltip("start:Q", title="from day"), alt.Tooltip("end:Q", title="to day")])
    text = alt.Chart(df[df.kind == "Receiving"]).mark_text(align="left", dx=3, color="white", fontSize=10).encode(
        y=alt.Y("tank:N", sort=sorted(df.tank.unique())), x="start:Q", text="label:N")
    return _base(alt.layer(ch, text), height)
