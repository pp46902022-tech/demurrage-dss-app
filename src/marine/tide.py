"""Tide prediction and tidal windows for deep-draft berthing at Jawahar Dweep.

Sources, best first (the app shows which one is in use):
  1. OFFICIAL tide table uploaded by the user (Survey of India / MbPA / INCOIS predictions, heights above Chart
     Datum). Interpolated to hourly.
  2. Open-Meteo marine 'sea_level_height_msl' (model; includes tides and surge; referenced to global mean sea level,
     ~8 km model resolution, NOT for navigation). Converted to Chart Datum with a configured MSL-above-CD offset.
  3. Harmonic extension: a least-squares fit of the main tidal constituents to whatever series is available, used to
     extend it past its end (e.g. beyond the 7-day forecast) with an uncertainty that grows with lead time.
  4. SYNTHETIC tide for the demonstration only.

Tidal requirement: a vessel can cross the approach / berth pocket only when
    charted depth (CD) + tide  >=  draft + under-keel clearance (UKC).
Required tide = draft + UKC - depth. Depths and UKC rules come from configuration and are UNVERIFIED assumptions
until replaced by MbPA charted depths and the harbour master's UKC policy.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, Optional

import numpy as np
import pandas as pd

# Main constituents (period in hours).
CONSTITUENTS = {"M2": 12.4206012, "S2": 12.0, "N2": 12.65834751, "K2": 11.96723606, "K1": 23.93447213,
                "O1": 25.81933871, "P1": 24.06588766, "M4": 6.210300601, "MS4": 6.103339275}


@dataclass
class TideModel:
    mean: float
    amp: Dict[str, float]
    phase: Dict[str, float]          # radians, relative to t0
    t0: datetime
    resid_sd: float
    n_obs: int
    span_days: float

    def predict(self, times) -> np.ndarray:
        h = (pd.to_datetime(pd.Series(times)) - pd.Timestamp(self.t0)).dt.total_seconds().to_numpy() / 3600
        y = np.full(len(h), self.mean)
        for k, T in CONSTITUENTS.items():
            if k in self.amp:
                y += self.amp[k] * np.cos(2 * np.pi * h / T - self.phase[k])
        return y


def fit_harmonics(times, heights) -> TideModel:
    """Least squares on cos/sin pairs. Constituents that cannot be separated over the record are dropped
    (Rayleigh criterion: record must span 1 / |f1 - f2|)."""
    t = pd.to_datetime(pd.Series(times))
    y = np.asarray(heights, float)
    ok = np.isfinite(y)
    t, y = t[ok], y[ok]
    t0 = t.iloc[0].to_pydatetime()
    h = (t - t.iloc[0]).dt.total_seconds().to_numpy() / 3600
    span = h.max() - h.min() if len(h) else 0
    use = []
    for k, T in sorted(CONSTITUENTS.items(), key=lambda kv: kv[0] != "M2"):
        f = 1 / T
        if all(abs(f - 1 / CONSTITUENTS[u]) * span >= 1.0 for u in use):
            use.append(k)
    X = [np.ones(len(h))]
    for k in use:
        w = 2 * np.pi / CONSTITUENTS[k]
        X += [np.cos(w * h), np.sin(w * h)]
    X = np.column_stack(X)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    amp, ph = {}, {}
    for i, k in enumerate(use):
        a, b = beta[1 + 2 * i], beta[2 + 2 * i]
        amp[k], ph[k] = float(np.hypot(a, b)), float(np.arctan2(b, a))
    res = y - X @ beta
    return TideModel(float(beta[0]), amp, ph, t0, float(res.std(ddof=1)) if len(res) > 2 else 0.3, len(y), span / 24)


def synthetic_model(t0: datetime) -> TideModel:
    """SYNTHETIC demonstration tide: semidiurnal, M2 amplitude of the order published for Apollo Bandar,
    other constituents illustrative. Not a prediction for any real date."""
    amp = {"M2": 1.23, "S2": 0.48, "N2": 0.27, "K1": 0.45, "O1": 0.22}
    rng = np.random.default_rng(42)
    ph = {k: float(rng.uniform(0, 2 * np.pi)) for k in amp}
    return TideModel(2.5, amp, ph, t0, 0.12, 0, 0)


def hourly_from_table(df: pd.DataFrame) -> pd.DataFrame:
    """Official tide table (time, height_m above CD; HW/LW points or hourly) -> hourly series.
    HW/LW-only tables are interpolated with a cosine (standard 'rule of the twelfths' shape)."""
    d = df.rename(columns={c: c.lower().strip() for c in df.columns}).copy()
    tcol = next(c for c in d.columns if c in ("time", "datetime", "timestamp", "date_time"))
    hcol = next(c for c in d.columns if c.startswith("height"))
    d = d[[tcol, hcol]].dropna().rename(columns={tcol: "time", hcol: "h"})
    d["time"] = pd.to_datetime(d["time"])
    d = d.sort_values("time")
    grid = pd.date_range(d["time"].min().ceil("h"), d["time"].max().floor("h"), freq="h")
    gaps = d["time"].diff().dt.total_seconds().median() / 3600
    if gaps and gaps > 2:      # HW / LW points: cosine interpolation between turning points
        tt = d["time"].astype("int64").to_numpy() / 3.6e12
        hh = d["h"].to_numpy()
        g = grid.astype("int64").to_numpy() / 3.6e12
        out = np.empty(len(g))
        for i, x in enumerate(g):
            j = np.clip(np.searchsorted(tt, x) - 1, 0, len(tt) - 2)
            f = (x - tt[j]) / (tt[j + 1] - tt[j])
            out[i] = hh[j] + (hh[j + 1] - hh[j]) * (1 - np.cos(np.pi * f)) / 2
    else:
        out = np.interp(grid.astype("int64"), d["time"].astype("int64"), d["h"])
    return pd.DataFrame(dict(time=grid, tide_cd_m=out))


@dataclass
class TideSeries:
    hourly: pd.DataFrame            # time, tide_cd_m (best estimate), sd_m
    source: str
    data_class: str                 # OFFICIAL | MODEL | SYNTHETIC
    model: Optional[TideModel]
    note: str = ""


def build(as_of: datetime, H: int, *, table: Optional[pd.DataFrame] = None, wx: Optional[pd.DataFrame] = None,
          msl_above_cd_m: float = 2.5, synthetic: bool = False) -> Optional[TideSeries]:
    """Hourly tide (m above CD) from as_of for H hours, with standard deviation by lead time."""
    times = pd.date_range(pd.Timestamp(as_of).floor("h"), periods=H, freq="h")
    base, sd, src, cls, model, note = None, None, None, None, None, ""
    if table is not None and len(table):
        hh = hourly_from_table(table)
        model = fit_harmonics(hh["time"], hh["tide_cd_m"])
        s = pd.Series(hh["tide_cd_m"].to_numpy(), index=hh["time"])
        base = s.reindex(times).to_numpy()
        src, cls = "Official tide table (uploaded)", "OFFICIAL"
        within = ~np.isnan(base)
        sd = np.where(within, 0.10, np.nan)
        note = f"table covers {within.mean():.0%} of the horizon"
    elif wx is not None and "model_sea_level_m" in wx and wx["model_sea_level_m"].notna().sum() > 48:
        w = wx.dropna(subset=["model_sea_level_m"])
        y = w["model_sea_level_m"].to_numpy() + msl_above_cd_m
        model = fit_harmonics(w["time"], y)
        s = pd.Series(y, index=pd.to_datetime(w["time"]))
        base = s.reindex(times).to_numpy()
        src, cls = "Open-Meteo sea level (model, MSL + configured CD offset)", "MODEL"
        within = ~np.isnan(base)
        sd = np.where(within, 0.25, np.nan)
        note = "model value near the weather point - not for navigation; datum offset is an assumption"
    elif synthetic:
        model = synthetic_model(as_of - timedelta(days=400))
        base = model.predict(times)
        sd = np.full(H, 0.10)
        src, cls = "SYNTHETIC demonstration tide", "SYNTHETIC"
    else:
        return None
    gap = np.isnan(base)
    if gap.any() and model is not None:             # harmonic extension beyond the source
        base = np.where(gap, model.predict(times), base)
        first = np.argmax(gap) if gap.any() else H
        lead = np.maximum(np.arange(H) - first, 0)
        sd = np.where(gap, np.sqrt(model.resid_sd ** 2 + (0.002 * lead) ** 2) + 0.05, sd)
        note += ("; " if note else "") + f"harmonic extension after {times[first]:%d %b %H:%M}"
    return TideSeries(pd.DataFrame(dict(time=times, tide_cd_m=base, sd_m=sd)), src, cls, model, note)


def matrix(ts: Optional[TideSeries], n: int, H: int, rng) -> Optional[np.ndarray]:
    """(n, H) tide per replay: best estimate + a slowly varying error (surge / prediction error)."""
    if ts is None:
        return None
    b = ts.hourly["tide_cd_m"].to_numpy()[:H]
    s = ts.hourly["sd_m"].to_numpy()[:H]
    if len(b) < H:
        b = np.pad(b, (0, H - len(b)), mode="edge"); s = np.pad(s, (0, H - len(s)), mode="edge")
    k = np.arange(0, H + 12, 12)
    knots = rng.normal(0, 1, (n, len(k)))
    z = np.array([np.interp(np.arange(H), k, kn) for kn in knots])
    return b[None, :] + z * s[None, :]


def required_tide(draft_m: float, depth_cd_m: Optional[float], ukc_frac: float, ukc_min_m: float) -> float:
    """Tide (m above CD) needed for this draft; -inf when the vessel is never tide-restricted."""
    if draft_m is None or depth_cd_m is None or pd.isna(draft_m) or pd.isna(depth_cd_m):
        return -np.inf
    need = float(draft_m) + max(ukc_frac * float(draft_m), ukc_min_m) - float(depth_cd_m)
    return need if need > 0 else -np.inf


def windows(times, tide, need: float, min_h: int = 1) -> pd.DataFrame:
    ok = np.asarray(tide) >= need
    out, s = [], None
    t = pd.to_datetime(pd.Series(times)).to_numpy()
    for i in range(len(ok) + 1):
        if i < len(ok) and ok[i]:
            s = i if s is None else s
        elif s is not None:
            if i - s >= min_h:
                out.append(dict(opens=pd.Timestamp(t[s]), closes=pd.Timestamp(t[i - 1]) + pd.Timedelta(hours=1), hours=i - s))
            s = None
    return pd.DataFrame(out)


def high_low(times, tide) -> pd.DataFrame:
    y = np.asarray(tide)
    t = pd.to_datetime(pd.Series(times)).to_numpy()
    rows = []
    for i in range(1, len(y) - 1):
        if y[i] >= y[i - 1] and y[i] > y[i + 1]:
            rows.append(dict(time=pd.Timestamp(t[i]), type="High water", height_cd_m=y[i]))
        elif y[i] <= y[i - 1] and y[i] < y[i + 1]:
            rows.append(dict(time=pd.Timestamp(t[i]), type="Low water", height_cd_m=y[i]))
    return pd.DataFrame(rows)
