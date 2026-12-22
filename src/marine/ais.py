"""AIS provider adapters and normalisation.

Every adapter returns the same normalised table (NORMALISED_COLUMNS). Adapters never fabricate positions: if a
provider has no credentials or does not answer, the adapter reports UNAVAILABLE with the reason and returns nothing.

Data classes carried on every row (section 14 of the specification):
LIVE (provider feed, fresh), PUBLIC (published reports), AIS_DERIVED (inferred from AIS), PREDICTION, MANUAL,
SYNTHETIC (demonstration only).
"""
from __future__ import annotations

import io
import json
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .config import secret

NORMALISED_COLUMNS = ["imo", "mmsi", "name", "vessel_type", "flag", "lat", "lon", "x_km", "y_km", "sog_kn", "cog_deg",
                      "heading_deg", "nav_status", "draught_m", "destination", "ais_eta", "ts", "source",
                      "retrieved_at", "data_class"]

# Column-name synonyms seen in provider exports (lower-case).
SYNONYMS = {
    "imo": ["imo", "imo_number", "imo no", "imonumber"],
    "mmsi": ["mmsi", "userid", "mmsi_number"],
    "name": ["name", "shipname", "vessel_name", "vessel", "ship_name"],
    "vessel_type": ["vessel_type", "type", "shiptype", "ship_type", "type_name"],
    "flag": ["flag", "country"],
    "lat": ["lat", "latitude"],
    "lon": ["lon", "lng", "long", "longitude"],
    "x_km": ["x_km"], "y_km": ["y_km"],
    "sog_kn": ["sog", "sog_kn", "speed", "speed_kn"],
    "cog_deg": ["cog", "course", "cog_deg"],
    "heading_deg": ["heading", "hdg", "true_heading", "heading_deg"],
    "nav_status": ["nav_status", "navstat", "status", "navigational_status"],
    "draught_m": ["draught", "draft", "draught_m", "current_draught"],
    "destination": ["destination", "dest"],
    "ais_eta": ["eta", "ais_eta", "reported_eta"],
    "ts": ["ts", "timestamp", "time", "datetime", "last_pos", "position_time", "time_utc"],
}
NAV_STATUS = {0: "Under way using engine", 1: "At anchor", 2: "Not under command", 3: "Restricted manoeuvrability",
              4: "Constrained by draught", 5: "Moored", 6: "Aground", 7: "Engaged in fishing", 8: "Under way sailing",
              15: "Not defined"}


def normalise(df: pd.DataFrame, source: str, data_class: str, retrieved_at: Optional[datetime] = None) -> pd.DataFrame:
    """Map any recognised column names onto the normalised schema; unknown columns are dropped."""
    low = {c.lower().strip(): c for c in df.columns}
    out = pd.DataFrame(index=df.index)
    for col, names in SYNONYMS.items():
        src = next((low[n] for n in names if n in low), None)
        out[col] = df[src] if src is not None else np.nan
    for c in ("lat", "lon", "x_km", "y_km", "sog_kn", "cog_deg", "heading_deg", "draught_m"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["ts"] = pd.to_datetime(out["ts"], errors="coerce", utc=True).dt.tz_convert(None)
    out["ais_eta"] = pd.to_datetime(out["ais_eta"], errors="coerce", utc=True).dt.tz_convert(None)
    ns = pd.to_numeric(out["nav_status"], errors="coerce")
    out["nav_status"] = np.where(ns.notna(), ns.map(NAV_STATUS), out["nav_status"])
    out["heading_deg"] = out["heading_deg"].where(out["heading_deg"] != 511)    # 511 = not available
    out["source"] = source
    out["retrieved_at"] = retrieved_at or datetime.utcnow()
    out["data_class"] = data_class
    return out[NORMALISED_COLUMNS]


def freshness(df: pd.DataFrame, now: datetime, stale_after_min: float = 30.0) -> pd.DataFrame:
    """Age of the latest report per vessel; a position older than the limit is labelled STALE, never LIVE."""
    if df.empty:
        return df.assign(age_min=[], freshness=[])
    last = df.sort_values("ts").groupby("mmsi", dropna=False).tail(1).copy()
    last["age_min"] = (now - last["ts"]).dt.total_seconds() / 60
    last["freshness"] = np.where(last["age_min"].isna(), "NO TIMESTAMP",
                                 np.where(last["age_min"] <= stale_after_min, "FRESH", "STALE"))
    return last


@dataclass
class FetchResult:
    ok: bool
    data: pd.DataFrame
    message: str
    source: str


def _empty():
    return pd.DataFrame(columns=NORMALISED_COLUMNS)


def _http_json(url: str, timeout: float = 20, retries: int = 2):
    last = None
    for k in range(retries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "demurrage-dss/2"}),
                                        timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:      # network, HTTP or JSON error: retry with back-off
            last = e
            time.sleep(1.5 * (k + 1))
    raise last


class FileAdapter:
    name = "AIS position file"

    def fetch(self, file_bytes: bytes, filename: str, data_class: str = "MANUAL") -> FetchResult:
        try:
            df = pd.read_excel(io.BytesIO(file_bytes)) if filename.lower().endswith((".xlsx", ".xls")) \
                else pd.read_csv(io.BytesIO(file_bytes))
        except Exception as e:
            return FetchResult(False, _empty(), f"File could not be read: {e}", self.name)
        n = normalise(df, f"file:{filename}", data_class)
        missing = [c for c in ("mmsi", "ts") if n[c].isna().all()]
        if missing:
            return FetchResult(False, n, f"File has no recognisable {' / '.join(missing)} column", self.name)
        return FetchResult(True, n, f"{len(n):,} positions read from {filename}", self.name)


class AISStreamAdapter:
    """aisstream.io WebSocket: subscribe to a bounding box and collect messages for a few seconds."""
    name = "AISStream.io"
    key_name = "AISSTREAM_API_KEY"
    URL = "wss://stream.aisstream.io/v0/stream"

    def available(self) -> Tuple[bool, str]:
        if not secret(self.key_name):
            return False, f"No API key: set {self.key_name} in Streamlit secrets or the environment"
        try:
            import websockets  # noqa: F401
        except ImportError:
            return False, "Python package 'websockets' is not installed"
        return True, "Key configured"

    def fetch_vessel(self, mmsi: str, seconds: float = 30) -> FetchResult:
        """Positions of one ship anywhere in the world (AISStream MMSI filter). AISStream is a terrestrial
        network: a ship far out at sea may send nothing in the time allowed - then nothing is returned."""
        return self.fetch((-90.0, -180.0, 90.0, 180.0), seconds, mmsi=[str(mmsi).strip()])

    def fetch(self, bbox: Tuple[float, float, float, float], seconds: float = 20, mmsi=None) -> FetchResult:
        ok, why = self.available()
        if not ok:
            return FetchResult(False, _empty(), why, self.name)
        import asyncio
        import websockets
        lat0, lon0, lat1, lon1 = bbox
        rows = []

        async def run():
            async with websockets.connect(self.URL, open_timeout=10) as ws:
                await ws.send(json.dumps({"APIKey": secret(self.key_name),
                                          "BoundingBoxes": [[[lat0, lon0], [lat1, lon1]]],
                                          "FilterMessageTypes": ["PositionReport", "ShipStaticData"],
                                          **({"FiltersShipMMSI": list(mmsi)} if mmsi else {})}))
                t_end = time.time() + seconds
                while time.time() < t_end:
                    try:
                        msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=max(0.1, t_end - time.time())))
                    except asyncio.TimeoutError:
                        break
                    md, body = msg.get("MetaData", {}), msg.get("Message", {})
                    pr = body.get("PositionReport")
                    sd = body.get("ShipStaticData")
                    r = dict(mmsi=md.get("MMSI"), name=(md.get("ShipName") or "").strip(),
                             lat=md.get("latitude"), lon=md.get("longitude"), ts=md.get("time_utc"))
                    if pr:
                        r.update(sog=pr.get("Sog"), cog=pr.get("Cog"), heading=pr.get("TrueHeading"),
                                 nav_status=pr.get("NavigationalStatus"))
                    if sd:
                        e = sd.get("Eta") or {}
                        r.update(imo=sd.get("ImoNumber"), destination=sd.get("Destination"),
                                 draught=sd.get("MaximumStaticDraught"), type=sd.get("Type"))
                        if e.get("Month"):
                            yr = datetime.utcnow().year
                            r["eta"] = f"{yr}-{e['Month']:02d}-{e.get('Day', 1):02d} {e.get('Hour', 0):02d}:{e.get('Minute', 0):02d}"
                    rows.append(r)
        try:
            asyncio.run(run())
        except Exception as e:
            return FetchResult(False, _empty(), f"AISStream connection failed: {e}", self.name)
        df = normalise(pd.DataFrame(rows), self.name, "LIVE") if rows else _empty()
        return FetchResult(bool(rows), df, f"{len(rows)} messages in {seconds:.0f} s", self.name)


class MarineTrafficAdapter:
    """MarineTraffic (Kpler) 'vessel positions in a predefined area of interest'. Response field names follow the
    v8 'jsono' format; check scaling (e.g. SPEED in tenths of a knot) against your subscription's definition."""
    name = "MarineTraffic / Kpler"
    key_name = "MARINETRAFFIC_API_KEY"
    URL = "https://services.marinetraffic.com/api/exportvessels/v:8/{key}/timespan:{timespan}/protocol:jsono"

    def available(self):
        return (True, "Key configured") if secret(self.key_name) else (
            False, f"No API key: set {self.key_name} (paid subscription required)")

    def fetch(self, timespan_min: int = 20, url_template: Optional[str] = None) -> FetchResult:
        ok, why = self.available()
        if not ok:
            return FetchResult(False, _empty(), why, self.name)
        url = (url_template or self.URL).format(key=secret(self.key_name), timespan=timespan_min)
        try:
            raw = _http_json(url)
        except Exception as e:
            return FetchResult(False, _empty(), f"Request failed: {e}", self.name)
        data = raw.get("DATA", raw) if isinstance(raw, dict) else raw
        df = pd.DataFrame(data)
        if "SPEED" in df:
            df["SPEED"] = pd.to_numeric(df["SPEED"], errors="coerce") / 10.0
        return FetchResult(True, normalise(df, self.name, "LIVE"), f"{len(df)} vessels", self.name)


class VesselFinderAdapter:
    """VesselFinder LiveData (vessels in the subscribed area) - JSON list of {"AIS": {...}} records."""
    name = "VesselFinder"
    key_name = "VESSELFINDER_API_KEY"
    URL = "https://api.vesselfinder.com/livedata?userkey={key}"

    def available(self):
        return (True, "Key configured") if secret(self.key_name) else (
            False, f"No API key: set {self.key_name} (LiveData area subscription required)")

    def fetch(self, url_template: Optional[str] = None) -> FetchResult:
        ok, why = self.available()
        if not ok:
            return FetchResult(False, _empty(), why, self.name)
        try:
            raw = _http_json((url_template or self.URL).format(key=secret(self.key_name)))
        except Exception as e:
            return FetchResult(False, _empty(), f"Request failed: {e}", self.name)
        if isinstance(raw, dict) and "error" in raw:
            return FetchResult(False, _empty(), f"Provider error: {raw['error']}", self.name)
        df = pd.DataFrame([r.get("AIS", r) for r in raw])
        return FetchResult(True, normalise(df, self.name, "LIVE"), f"{len(df)} vessels", self.name)


PROVIDERS = {"AISStream.io (free key)": AISStreamAdapter, "MarineTraffic / Kpler": MarineTrafficAdapter,
             "VesselFinder": VesselFinderAdapter}
