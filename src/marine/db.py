"""Persistence: SQLite by default (works anywhere, including Streamlit Community Cloud), with the same table design
as the PostgreSQL / PostGIS schema in config/marine/schema_postgis.sql for production.

Raw source records are kept separate from processed records. Every record carries source, event time, retrieval time,
data-quality indicator, confidence and validation status. Predictions are append-only: a forecast is never overwritten
when the actual outcome becomes known - the outcome is stored next to it.

Note: Streamlit Community Cloud storage is not permanent (it resets when the app restarts). For a permanent forecast
log, point MARINE_DB_URL / the path to persistent storage or use the PostgreSQL schema.
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from typing import Optional

import pandas as pd

from .config import CFG_DIR, ROOT

COMMON = ("source TEXT, event_time TEXT, retrieved_at TEXT, data_quality TEXT, confidence REAL, "
          "validation_status TEXT")
TABLES = {
    "port_master": "port_id TEXT PRIMARY KEY, name TEXT, authority TEXT, timezone TEXT, config_json TEXT",
    "berth_master": "berth_id TEXT PRIMARY KEY, port_id TEXT, config_json TEXT, verification TEXT",
    "geofence_master": "zone_id TEXT PRIMARY KEY, port_id TEXT, zone_type TEXT, berth_id TEXT, crs TEXT, "
                       "geometry_json TEXT, verified INTEGER",
    "vessel_master": "vessel_key TEXT PRIMARY KEY, imo TEXT, mmsi TEXT, name TEXT, vessel_type TEXT, loa_m REAL, "
                     "beam_m REAL, dwt_t REAL, gt REAL, max_draught_m REAL, flag TEXT",
    "ais_raw_data": "id INTEGER PRIMARY KEY AUTOINCREMENT, provider TEXT, payload TEXT",
    "ais_normalized_data": "id INTEGER PRIMARY KEY AUTOINCREMENT, mmsi TEXT, imo TEXT, name TEXT, lat REAL, lon REAL, "
                           "x_km REAL, y_km REAL, sog_kn REAL, cog_deg REAL, heading_deg REAL, nav_status TEXT, "
                           "draught_m REAL, destination TEXT, ais_eta TEXT, ts TEXT, data_class TEXT",
    "vessel_position_history": "id INTEGER PRIMARY KEY AUTOINCREMENT, mmsi TEXT, ts TEXT, lat REAL, lon REAL, "
                               "zone_type TEXT",
    "vessel_zone_events": "id INTEGER PRIMARY KEY AUTOINCREMENT, mmsi TEXT, zone_type TEXT, berth_id TEXT, "
                          "entry TEXT, exit TEXT, dwell_h REAL, basis TEXT",
    "vessel_port_calls": "call_id TEXT PRIMARY KEY, vessel_key TEXT, berth_id TEXT, arrival TEXT, nor TEXT, "
                         "all_fast TEXT, cargo_start TEXT, cargo_end TEXT, hoses_off TEXT, unberthed TEXT, "
                         "wait_h REAL, record_json TEXT",
    "berth_operations": "id INTEGER PRIMARY KEY AUTOINCREMENT, berth_id TEXT, call_id TEXT, progress REAL, "
                        "rate_tph REAL, status TEXT",
    "vessel_eta_predictions": "id INTEGER PRIMARY KEY AUTOINCREMENT, made_at TEXT, vessel_key TEXT, ais_eta TEXT, "
                              "pred_eta_p50 TEXT, pred_eta_p10 TEXT, pred_eta_p90 TEXT, method TEXT, actual TEXT",
    "berth_release_predictions": "id INTEGER PRIMARY KEY AUTOINCREMENT, made_at TEXT, berth_id TEXT, vessel_key TEXT, "
                                 "release_p10 TEXT, release_p50 TEXT, release_p90 TEXT, basis TEXT, actual TEXT",
    "congestion_forecasts": "id INTEGER PRIMARY KEY AUTOINCREMENT, made_at TEXT, berth_id TEXT, horizon_h REAL, "
                            "jci_p10 REAL, jci_p50 REAL, jci_p90 REAL, band TEXT, observed_jci REAL",
    "congestion_history": "id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, berth_id TEXT, jci REAL, "
                          "contributions_json TEXT",
    "weather_observations": "id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, wave_height_m REAL, wind_speed_kn REAL, "
                            "record_json TEXT",
    "weather_forecasts": "id INTEGER PRIMARY KEY AUTOINCREMENT, issued_at TEXT, valid_time TEXT, "
                         "wave_height_m REAL, wind_speed_kn REAL, record_json TEXT",
    "demurrage_predictions": "id INTEGER PRIMARY KEY AUTOINCREMENT, made_at TEXT, vessel_key TEXT, "
                             "wait_p50_h REAL, congestion_h_p50 REAL, chargeable_h_p50 REAL, e_demurrage_usd REAL, "
                             "e_congestion_usd REAL, actual_usd REAL",
    "scenario_simulations": "id INTEGER PRIMARY KEY AUTOINCREMENT, made_at TEXT, scenario TEXT, result_json TEXT",
    "recommendations": "id INTEGER PRIMARY KEY AUTOINCREMENT, made_at TEXT, vessel_key TEXT, action TEXT, "
                       "saving_usd REAL, rec_confidence TEXT, approval TEXT, decision TEXT",
    "model_performance": "id INTEGER PRIMARY KEY AUTOINCREMENT, evaluated_at TEXT, model TEXT, metric TEXT, "
                         "value REAL, n INTEGER",
    "data_source_registry": "source_id TEXT PRIMARY KEY, kind TEXT, name TEXT, stage TEXT, access TEXT, "
                            "implemented INTEGER",
    "api_configuration": "provider TEXT PRIMARY KEY, key_env_var TEXT, endpoint TEXT, poll_minutes REAL, "
                         "enabled INTEGER",
    "waiting_time_predictions": "id INTEGER PRIMARY KEY AUTOINCREMENT, made_at TEXT, vessel_key TEXT, "
                                "pred_arrival TEXT, wait_p10 REAL, wait_p50 REAL, wait_p90 REAL, p_gt24 REAL, "
                                "likely_berth TEXT, method TEXT, actual_wait_h REAL",
}


def default_path() -> str:
    return os.environ.get("MARINE_DB_PATH", os.path.join(ROOT, "outputs", "marine.sqlite"))


def connect(path: Optional[str] = None) -> sqlite3.Connection:
    p = path or default_path()
    if p != ":memory:":
        os.makedirs(os.path.dirname(p), exist_ok=True)
    con = sqlite3.connect(p, check_same_thread=False)
    init(con)
    return con


def init(con: sqlite3.Connection) -> None:
    for name, cols in TABLES.items():
        extra = "" if name in ("ais_raw_data",) else ", " + COMMON
        con.execute(f"CREATE TABLE IF NOT EXISTS {name} ({cols}{extra})")
    con.commit()


def log_frame(con: sqlite3.Connection, table: str, df: pd.DataFrame, source: str, quality: str = "model output",
              confidence: Optional[float] = None, validation: str = "unvalidated") -> int:
    if df is None or df.empty:
        return 0
    cols = [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
    d = df.copy()
    now = datetime.utcnow().isoformat(timespec="seconds")
    d["source"], d["retrieved_at"], d["data_quality"] = source, now, quality
    d["confidence"], d["validation_status"] = confidence, validation
    d = d[[c for c in d.columns if c in cols]]
    for c in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[c]):
            d[c] = d[c].astype(str)
        elif d[c].dtype == object:
            d[c] = d[c].map(lambda x: json.dumps(x, default=str) if isinstance(x, (dict, list, tuple)) else x)
    d.to_sql(table, con, if_exists="append", index=False)
    return len(d)


def read(con: sqlite3.Connection, table: str, limit: int = 500) -> pd.DataFrame:
    return pd.read_sql_query(f"SELECT * FROM {table} ORDER BY rowid DESC LIMIT {int(limit)}", con)


def postgis_ddl() -> str:
    with open(os.path.join(CFG_DIR, "schema_postgis.sql")) as f:
        return f.read()
