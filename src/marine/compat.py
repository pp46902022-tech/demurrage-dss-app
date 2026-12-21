"""Vessel-to-berth compatibility. Never guesses eligibility: unknown values give 'UNCERTAIN' with the reason."""
from __future__ import annotations

from typing import Dict, List

import pandas as pd

from .config import Terminal

ELIGIBLE, UNCERTAIN, INELIGIBLE = "ELIGIBLE", "UNCERTAIN", "INELIGIBLE"
CHECKS = [("loa_m", "max_loa_m", "LOA"), ("beam_m", "max_beam_m", "beam"), ("draft_m", "max_draft_m", "draft"),
          ("dwt_t", "max_dwt_t", "DWT"), ("cargo_t", "max_cargo_t", "cargo")]


def check(vessel: Dict, berth: pd.Series, policy: str = "flag") -> tuple:
    """Return (status, reasons) for one vessel at one berth."""
    if not bool(berth.get("active", True)):
        return INELIGIBLE, ["berth not active"]
    why_bad, why_unsure = [], []
    cat = vessel.get("cargo_category")
    cats = [c.strip() for c in str(berth.get("cargo_categories") or "").split(",") if c.strip()]
    if not cat or pd.isna(cat):
        why_unsure.append("cargo category unknown")
    elif cat not in cats:
        why_bad.append(f"{cat} not handled (berth handles {', '.join(cats) or 'nothing configured'})")
    for vk, bk, label in CHECKS:
        v, lim = vessel.get(vk), berth.get(bk)
        v_missing, lim_missing = v is None or pd.isna(v), lim is None or pd.isna(lim)
        if v_missing and lim_missing:
            continue
        if v_missing:
            why_unsure.append(f"vessel {label} unknown (berth limit {lim:g})")
            continue
        if lim_missing:
            msg = f"berth {label} limit not configured"
            (why_bad if policy == "strict" else why_unsure).append(msg)
            continue
        margin = berth.get("min_ukc_m") if vk == "draft_m" and pd.notna(berth.get("min_ukc_m")) else 0.0
        if float(v) > float(lim) - float(margin):
            why_bad.append(f"{label} {float(v):g} > limit {float(lim) - float(margin):g}")
    if why_bad:
        return INELIGIBLE, why_bad
    if why_unsure:
        return UNCERTAIN, why_unsure
    return ELIGIBLE, ["all configured limits met"]


def matrix(vessels: pd.DataFrame, t: Terminal) -> pd.DataFrame:
    """Long table: vessel x berth -> status, reasons."""
    rows: List[Dict] = []
    for _, v in vessels.iterrows():
        for _, b in t.berths.iterrows():
            s, r = check(v.to_dict(), b, t.unknown_limit_policy)
            rows.append(dict(vessel_id=v["vessel_id"], name=v.get("name"), berth_id=b.berth_id, status=s,
                             reasons="; ".join(r)))
    return pd.DataFrame(rows)


def eligible_berths(vessel: Dict, t: Terminal, include_uncertain: bool = True) -> List[str]:
    ok = []
    for _, b in t.berths.iterrows():
        s, _ = check(vessel, b, t.unknown_limit_policy)
        if s == ELIGIBLE or (include_uncertain and s == UNCERTAIN):
            ok.append(b.berth_id)
    return ok
