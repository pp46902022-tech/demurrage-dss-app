"""Marine weather: Open-Meteo adapter (keyless), restriction indicators and favourable windows.

INCOIS / IMD bulletins have no documented machine API that was identified, so they are listed as upload sources, not
faked. Operating thresholds come from the configuration and are marked UNVERIFIED until the terminal supplies them.
Open-Meteo's marine model grid is about 25 km: the forecast point must be checked for relevance to the jetties and
any SPM area before it is relied upon.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from typing import Dict, Tuple

import numpy as np
import pandas as pd

MARINE = "https://marine-api.open-meteo.com/v1/marine"
FORECAST = "https://api.open-meteo.com/v1/forecast"


def _get(url, params, timeout=20):
    q = url + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(urllib.request.Request(q, headers={"User-Agent": "demurrage-dss/2"}), timeout=timeout) as r:
        return json.loads(r.read().decode())


def fetch_open_meteo(lat: float, lon: float, days: int = 7) -> Tuple[pd.DataFrame, str]:
    """Hourly marine + wind forecast in UTC. Returns (table, message); empty table if the service is unreachable."""
    try:
        m = _get(MARINE, dict(latitude=lat, longitude=lon, forecast_days=days, timezone="UTC",
                              hourly="wave_height,swell_wave_height,wave_period,swell_wave_period,"
                                     "ocean_current_velocity,ocean_current_direction,sea_level_height_msl"))
        f = _get(FORECAST, dict(latitude=lat, longitude=lon, forecast_days=days, timezone="UTC", wind_speed_unit="kn",
                                hourly="wind_speed_10m,wind_direction_10m,precipitation,visibility"))
    except Exception as e:
        return pd.DataFrame(), f"Open-Meteo not reachable: {e}"
    a, b = pd.DataFrame(m["hourly"]), pd.DataFrame(f["hourly"])
    df = a.merge(b, on="time", how="outer")
    df["time"] = pd.to_datetime(df["time"])
    df = df.rename(columns={"wave_height": "wave_height_m", "swell_wave_height": "swell_height_m",
                            "wave_period": "wave_period_s", "swell_wave_period": "swell_period_s",
                            "wind_speed_10m": "wind_speed_kn", "wind_direction_10m": "wind_dir_deg",
                            "precipitation": "precip_mm", "visibility": "visibility_m",
                            "sea_level_height_msl": "model_sea_level_m"})
        # Open-Meteo current velocity is km/h -> knots
    if "ocean_current_velocity" in df:
        df["current_kn"] = df.pop("ocean_current_velocity") / 1.852
    df["source"] = f"Open-Meteo (model grid point near {m.get('latitude')}, {m.get('longitude')})"
    return df, f"{len(df)} hourly rows from Open-Meteo, retrieved {datetime.utcnow():%Y-%m-%d %H:%M} UTC"


def restrictions(wx: pd.DataFrame, marine_cfg: Dict) -> pd.DataFrame:
    """Hourly flags: is berthing / cargo work inside the (configured, unverified) limits?"""
    w = wx.copy()
    hs = w.get("wave_height_m", pd.Series(np.nan, index=w.index))
    wind = w.get("wind_speed_kn", pd.Series(np.nan, index=w.index))
    w["berthing_ok"] = ~((hs > marine_cfg["berthing_max_hs_m"]) | (wind > marine_cfg["berthing_max_wind_kn"]))
    w["cargo_ok"] = ~(wind > marine_cfg["cargo_max_wind_kn"])
    w["data_missing"] = hs.isna() & wind.isna()
    w["reason"] = np.where(hs > marine_cfg["berthing_max_hs_m"], "wave height",
                           np.where(wind > marine_cfg["berthing_max_wind_kn"], "wind", ""))
    return w


def windows(flags: pd.Series, times: pd.Series, min_h: int = 6) -> pd.DataFrame:
    """Contiguous favourable windows (flag True) of at least min_h hours."""
    out, start = [], None
    f, t = flags.to_numpy(), pd.to_datetime(times).to_numpy()
    for k in range(len(f) + 1):
        if k < len(f) and f[k]:
            start = k if start is None else start
        elif start is not None:
            if k - start >= min_h:
                out.append(dict(start=pd.Timestamp(t[start]), end=pd.Timestamp(t[k - 1]) + pd.Timedelta(hours=1),
                                hours=k - start))
            start = None
    return pd.DataFrame(out)


def allowed_matrix(wx: pd.DataFrame, marine_cfg: Dict, as_of: datetime, H: int, n: int, rng,
                   monsoon_month: bool) -> np.ndarray:
    """(n, H) berthing-allowed matrix. Inside the forecast each replay perturbs wave height and wind with noise that
    grows with lead time (so a 7-day forecast is visibly less certain). Beyond the forecast, closures are drawn from a
    simple climatology (more in the monsoon)."""
    allowed = np.ones((n, H), bool)
    if wx is not None and len(wx):
        t = pd.to_datetime(wx["time"])
        lead = ((t - pd.Timestamp(as_of)).dt.total_seconds() / 3600).to_numpy()
        keep = (lead >= 0) & (lead < H)
        hrs = lead[keep].astype(int)
        hs = wx["wave_height_m"].to_numpy(float)[keep] if "wave_height_m" in wx else np.full(keep.sum(), np.nan)
        wind = wx["wind_speed_kn"].to_numpy(float)[keep] if "wind_speed_kn" in wx else np.full(keep.sum(), np.nan)
        sd = 0.06 + 0.004 * hrs
        hs_r = hs[None, :] * rng.lognormal(0, sd[None, :].repeat(n, 0))
        wd_r = wind[None, :] * rng.lognormal(0, sd[None, :].repeat(n, 0))
        bad = (np.nan_to_num(hs_r) > marine_cfg["berthing_max_hs_m"]) | (np.nan_to_num(wd_r) > marine_cfg["berthing_max_wind_kn"])
        allowed[:, hrs] = ~bad
        start_clim = int(hrs.max()) + 1 if len(hrs) else 0
    else:
        start_clim = 0
    p = 0.012 if monsoon_month else 0.0008
    for r in range(n):
        h = start_clim
        while h < H:
            if rng.random() < p:
                d = int(rng.integers(6, 30) if monsoon_month else rng.integers(3, 10))
                allowed[r, h:h + d] = False
                h += d
            h += 1
    return allowed
