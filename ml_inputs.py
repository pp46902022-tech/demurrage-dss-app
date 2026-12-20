"""
ML DELAY-ODDS MODELS  (Enhancement 4)
=====================================
Machine learning is used at ONE station of the pipeline: predicting the odds of each
delay for THIS voyage. Monte Carlo still combines those odds over many replays, and the
contract engine still prices every replay. ML is never used for the contract rules or
for the decision rule.

    voyage history  ->  one small model per delay  ->  OpsParams for this voyage
                    ->  Monte Carlo (voyage_model)  ->  contract engine  ->  INR

Each model is tested on the LATEST voyages (chronological hold-out, no look-ahead) against
a simple baseline (the training average). A model is used only if it beats its baseline;
otherwise that delay keeps the fixed assumption from assumptions.py.

Features are restricted to what is known ~48 h before arrival (Stage A): congestion
forecast index, month / monsoon, vessel class, cargo, planner's ullage view, ETA revision.

IMPORTANT: on the bundled SYNTHETIC history the models can only rediscover the
generator's own rules. They demonstrate the pipeline; they are not evidence of accuracy.
Upload real voyage history (same columns) to train them on the refinery's own data.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import brier_score_loss, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import assumptions as A

FEATURES = ["queue_index", "monsoon", "month_sin", "month_cos", "is_suezmax", "cargo_kt",
            "ullage_tight_flag", "eta_deviation_h"]

# Columns a voyage history file must have (names as in data/synthetic_voyages.csv and the
# Data_Architecture_and_Collection_Template).
REQUIRED_COLUMNS = ["actual_arrival", "month", "queue_index", "vessel_type", "cargo_t",
                    "ullage_tight_flag", "eta_deviation_h", "wait_congestion_h",
                    "ullage_short_on_arrival", "wait_ullage_h", "wait_weather_h", "shore_cap_tph"]


@dataclass
class DelayModel:
    key: str
    label: str
    kind: str                     # "probability" | "hours" | "t/h"
    features: List[str]
    model: object = None
    baseline: float = 0.0         # training average
    metric_name: str = ""
    model_score: float = np.nan
    baseline_score: float = np.nan
    n_train: int = 0
    n_test: int = 0
    used: bool = False
    note: str = ""

    def predict(self, X: pd.DataFrame) -> float:
        if not self.used or self.model is None:
            return self.baseline
        cols = X[self.features]
        if self.kind == "probability":
            return float(self.model.predict_proba(cols)[:, 1][0])
        return float(self.model.predict(cols)[0])


def _prep(v: pd.DataFrame) -> pd.DataFrame:
    X = v.copy()
    X["monsoon"] = X["month"].astype(int).isin(A.MONSOON_MONTHS).astype(int)
    X["month_sin"] = np.sin(2 * np.pi * X["month"].astype(float) / 12)
    X["month_cos"] = np.cos(2 * np.pi * X["month"].astype(float) / 12)
    X["is_suezmax"] = (X["vessel_type"].astype(str) == "Suezmax").astype(int)
    X["cargo_kt"] = X["cargo_t"].astype(float) / 1000
    X["ullage_tight_flag"] = X["ullage_tight_flag"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    X["ullage_short_on_arrival"] = X["ullage_short_on_arrival"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    X["eta_deviation_h"] = X["eta_deviation_h"].astype(float).fillna(0.0)
    X["berth_busy"] = (X["wait_congestion_h"].astype(float) > 0.25).astype(int)
    X["weather_berthing"] = (X["wait_weather_h"].astype(float) > 0).astype(int)
    return X.sort_values("actual_arrival").reset_index(drop=True)


def _fit_classifier(m: DelayModel, tr, te, target):
    m.baseline = float(tr[target].mean())
    m.metric_name = "Brier score (lower = better)"
    m.n_train, m.n_test = len(tr), len(te)
    if tr[target].nunique() < 2 or len(te) < 5:
        m.note = "Not enough variety in history - fixed assumption kept"
        return m
    m.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5))
    m.model.fit(tr[m.features], tr[target])
    p = m.model.predict_proba(te[m.features])[:, 1]
    m.model_score = brier_score_loss(te[target], p)
    m.baseline_score = brier_score_loss(te[target], np.full(len(te), m.baseline))
    m.used = m.model_score < m.baseline_score
    m.model.fit(pd.concat([tr, te])[m.features], pd.concat([tr, te])[target])  # refit on all history
    m.baseline = float(pd.concat([tr, te])[target].mean())
    m.note = "Beats baseline - used" if m.used else "Does not beat baseline - fixed assumption kept"
    return m


def _fit_regressor(m: DelayModel, tr, te, target):
    m.baseline = float(tr[target].mean()) if len(tr) else 0.0
    m.metric_name = "Mean absolute error (lower = better)"
    m.n_train, m.n_test = len(tr), len(te)
    if len(tr) < 10 or len(te) < 5:
        m.note = "Too few cases in history - fixed assumption kept"
        return m
    m.model = LinearRegression()
    m.model.fit(tr[m.features], tr[target])
    pred = m.model.predict(te[m.features])
    m.model_score = mean_absolute_error(te[target], pred)
    m.baseline_score = mean_absolute_error(te[target], np.full(len(te), m.baseline))
    m.used = m.model_score < m.baseline_score
    allv = pd.concat([tr, te])
    m.model.fit(allv[m.features], allv[target])
    m.baseline = float(allv[target].mean())
    m.note = "Beats baseline - used" if m.used else "Does not beat baseline - fixed assumption kept"
    return m


def train(voyages: pd.DataFrame, test_share: float = 1 / 3) -> Dict[str, DelayModel]:
    """Train one model per delay with a chronological hold-out (latest voyages = test)."""
    missing = [c for c in REQUIRED_COLUMNS if c not in voyages.columns]
    if missing:
        raise ValueError(f"Voyage history is missing columns: {', '.join(missing)}")
    X = _prep(voyages)
    n_test = max(5, int(round(len(X) * test_share)))
    tr, te = X.iloc[:-n_test], X.iloc[-n_test:]
    busy_tr, busy_te = tr[tr.berth_busy == 1], te[te.berth_busy == 1]
    ull_tr, ull_te = tr[tr.ullage_short_on_arrival == 1], te[te.ullage_short_on_arrival == 1]
    models = {
        "berth_busy": _fit_classifier(DelayModel(
            "berth_busy", "Chance the berth is busy on arrival", "probability",
            ["queue_index", "monsoon", "month_sin", "month_cos", "is_suezmax"]), tr, te, "berth_busy"),
        "congestion_wait": _fit_regressor(DelayModel(
            "congestion_wait", "Average berth wait when busy (h)", "hours",
            ["queue_index", "monsoon", "is_suezmax", "cargo_kt"]), busy_tr, busy_te, "wait_congestion_h"),
        "ullage_short": _fit_classifier(DelayModel(
            "ullage_short", "Chance of no tank space on arrival", "probability",
            ["ullage_tight_flag", "monsoon", "cargo_kt", "is_suezmax"]), tr, te, "ullage_short_on_arrival"),
        "ullage_wait": _fit_regressor(DelayModel(
            "ullage_wait", "Average wait for tank space when short (h)", "hours",
            ["ullage_tight_flag", "cargo_kt"]), ull_tr, ull_te, "wait_ullage_h"),
        "weather_berthing": _fit_classifier(DelayModel(
            "weather_berthing", "Chance weather stops berthing", "probability",
            ["monsoon", "month_sin", "month_cos"]), tr, te, "weather_berthing"),
        "shore_speed": _fit_regressor(DelayModel(
            "shore_speed", "Shore receiving speed (t/h)", "t/h",
            ["cargo_kt", "is_suezmax", "monsoon"]), tr, te, "shore_cap_tph"),
    }
    return models


def voyage_features(plan) -> pd.DataFrame:
    """Stage A features of the voyage entered in the sidebar."""
    m = plan.eta.month
    return pd.DataFrame([dict(
        queue_index=plan.queue_index, monsoon=int(m in A.MONSOON_MONTHS),
        month_sin=np.sin(2 * np.pi * m / 12), month_cos=np.cos(2 * np.pi * m / 12),
        is_suezmax=int(plan.vessel_class == "Suezmax"), cargo_kt=plan.cargo_t / 1000,
        ullage_tight_flag=int(plan.ullage_tight_flag), eta_deviation_h=plan.eta_deviation_h)])


def fixed_assumptions(plan, p: A.OpsParams) -> Dict[str, float]:
    """What the fixed-assumption model implies for this voyage (for side-by-side display)."""
    q = plan.queue_index
    p_ull = min(1.0, p.p_ullage_not_ready * 1.9) if plan.ullage_tight_flag else p.p_ullage_not_ready * 0.5
    return {
        "berth_busy": min(0.95, p.p_berth_occupied * q),
        "congestion_wait": p.mean_congestion_wait_h * q * p.congestion_coordination_factor,
        "ullage_short": p_ull,
        "ullage_wait": sum(p.ullage_wait_h) / 2,
        "weather_berthing": p.p_weather_berthing_monsoon if plan.monsoon else p.p_weather_berthing_other,
        "shore_speed": p.shore_cap_mean_tph,
    }


def ml_predictions(models: Dict[str, DelayModel], plan) -> Dict[str, float]:
    X = voyage_features(plan)
    out = {}
    for k, m in models.items():
        v = m.predict(X)
        if m.kind == "probability":
            v = float(np.clip(v, 0.0, 0.95))
        elif m.kind == "hours":
            v = float(max(0.5, v))
        else:
            v = float(max(1_000.0, v))
        out[k] = v
    return out


def apply_to_params(models: Dict[str, DelayModel], plan, p: A.OpsParams) -> A.OpsParams:
    """Replace the fixed odds in OpsParams with ML predictions, for models that beat
    their baseline. The simulator's formulas are inverted so that it reproduces exactly
    the predicted chance and average wait for this voyage."""
    pr = ml_predictions(models, plan)
    q = p
    if models["berth_busy"].used or models["congestion_wait"].used:
        fixed = fixed_assumptions(plan, p)
        p_busy = pr["berth_busy"] if models["berth_busy"].used else fixed["berth_busy"]
        w = pr["congestion_wait"] if models["congestion_wait"].used else fixed["congestion_wait"] / max(p.congestion_coordination_factor, 1e-9)
        # berth_queue_override=1 makes the simulator use p_busy and w directly
        q = replace(q, berth_occupied_override=p_busy, berth_queue_override=1.0, mean_congestion_wait_h=w)
    if models["ullage_short"].used:
        target = pr["ullage_short"]
        # simulator: P = min(1, p*1.9) if tight else p*0.5  ->  invert
        q = replace(q, p_ullage_not_ready=(target / 1.9) if plan.ullage_tight_flag else (target / 0.5))
    if models["ullage_wait"].used:
        w = pr["ullage_wait"]
        q = replace(q, ullage_wait_h=(max(1.0, w - 12.0), max(2.0, w + 12.0)))
    if models["weather_berthing"].used:
        q = replace(q, p_weather_berthing_monsoon=pr["weather_berthing"], p_weather_berthing_other=pr["weather_berthing"])
    if models["shore_speed"].used:
        q = replace(q, shore_cap_mean_tph=pr["shore_speed"])
    return q


def summary_table(models: Dict[str, DelayModel], plan, p: A.OpsParams) -> pd.DataFrame:
    fixed, pred = fixed_assumptions(plan, p), ml_predictions(models, plan)

    def fmt(kind, v):
        return f"{v:.0%}" if kind == "probability" else (f"{v:,.1f} h" if kind == "hours" else f"{v:,.0f} t/h")
    rows = []
    for k, m in models.items():
        rows.append({
            "Delay": m.label,
            "Fixed assumption (this ship)": fmt(m.kind, fixed[k]),
            "ML prediction (this ship)": fmt(m.kind, pred[k]) if m.used else "-",
            "Used in simulation": fmt(m.kind, pred[k] if m.used else fixed[k]),
            "Source": "ML model" if m.used else "Fixed assumption",
        })
    return pd.DataFrame(rows)


def test_table(models: Dict[str, DelayModel]) -> pd.DataFrame:
    return pd.DataFrame([{
        "Delay": m.label, "Model": "Logistic regression" if m.kind == "probability" else "Linear regression",
        "Inputs": ", ".join(m.features), "Train / test voyages": f"{m.n_train} / {m.n_test}",
        "Test metric": m.metric_name, "Model score": round(m.model_score, 3) if m.model_score == m.model_score else None,
        "Baseline score": round(m.baseline_score, 3) if m.baseline_score == m.baseline_score else None,
        "Verdict": m.note} for m in models.values()])
