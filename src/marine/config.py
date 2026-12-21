"""Terminal, berth and data-source master configuration (loaded from config/marine/*.json).

Nothing here is hard-coded operational truth: every value comes from the JSON files, carries its source and a
verification status, and can be overridden from the application (berth master editor) or replaced by files.
"""
from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG_DIR = os.path.join(ROOT, "config", "marine")

BERTH_COLUMNS = ["berth_id", "active", "crude", "product", "cargo_categories", "max_loa_m", "max_beam_m",
                 "max_draft_m", "max_dwt_t", "max_cargo_t", "min_ukc_m", "approach_depth_cd_m", "operating_window", "restrictions",
                 "source", "verification"]


@dataclass
class Terminal:
    port: dict
    berths: pd.DataFrame
    rules: dict
    marine: dict
    jci: dict
    unknown_limit_policy: str = "flag"
    tide: dict = field(default_factory=dict)
    pir_pau: dict = field(default_factory=dict)
    maintenance: Dict[str, List[tuple]] = field(default_factory=dict)   # berth -> [(start_h, end_h)] relative to as-of

    @property
    def berth_ids(self) -> List[str]:
        return list(self.berths.loc[self.berths.active.astype(bool), "berth_id"])

    def copy(self) -> "Terminal":
        return copy.deepcopy(self)


def load_terminal(path: Optional[str] = None) -> Terminal:
    with open(path or os.path.join(CFG_DIR, "jawahar_dweep.json")) as f:
        raw = json.load(f)
    rows = []
    for b in raw["berths"]:
        r = {c: b.get(c) for c in BERTH_COLUMNS}
        r["cargo_categories"] = ", ".join(b.get("cargo_categories", []))
        rows.append(r)
    berths = pd.DataFrame(rows, columns=BERTH_COLUMNS)
    return Terminal(port=raw["port"], berths=berths, rules=raw["allocation_rules"], marine=raw["marine_operations"],
                    jci=raw["jci"], unknown_limit_policy=raw.get("unknown_limit_policy", "flag"), tide=raw.get("tide", {}),
                    pir_pau=raw.get("pir_pau", {}))


def load_sources() -> pd.DataFrame:
    with open(os.path.join(CFG_DIR, "data_sources.json")) as f:
        return pd.DataFrame(json.load(f))


def verification_report(t: Terminal) -> pd.DataFrame:
    """One row per berth: which limits are missing and how the values were sourced."""
    out = []
    for _, b in t.berths.iterrows():
        missing = [c for c in ("max_loa_m", "max_beam_m", "max_draft_m", "max_dwt_t") if pd.isna(b[c])]
        out.append(dict(berth=b.berth_id, missing_limits=", ".join(missing) or "none",
                        verification=b.verification, source=b.source))
    return pd.DataFrame(out)


def secret(name: str) -> Optional[str]:
    """Credentials come only from environment variables or Streamlit secrets - never from code."""
    v = os.environ.get(name)
    if v:
        return v
    try:
        import streamlit as st
        return st.secrets.get(name)          # raises if no secrets file
    except Exception:
        return None
