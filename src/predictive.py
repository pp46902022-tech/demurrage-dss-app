"""
PREDICTIVE ANALYTICS PIPELINE (Workstream 5) - demonstrated on SYNTHETIC data.

IMPORTANT: on synthetic data the models can only rediscover the generator's own rules,
so the metrics below demonstrate that the PIPELINE works (leakage control, chronological
validation, baselines, calibration) - they are NOT evidence of real predictive accuracy.

Leakage control - features are restricted to the information set at the prediction point:
  Stage A (pre-arrival, ~ETA-48h): contract terms, cargo, vessel class, month/monsoon,
           congestion forecast, planner's ullage view, ETA revision, vessel pump capability.
  Stage B (at all fast): Stage A + actual NOR/commencement, anchorage hours already
           countable, whether ullage was short, shore receiving capacity confirmed.
Never used as features: discharge times, interruptions, demurrage, claim fields.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, \
    RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (brier_score_loss, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

STAGE_A = ["is_fob", "laytime_allowed_h", "cargo_t", "is_suezmax", "monsoon", "queue_index",
           "ullage_tight_flag", "eta_deviation_h", "vessel_pump_rate_tph"]
STAGE_B = STAGE_A + ["countable_at_allfast_h", "ullage_short_on_arrival", "shore_cap_tph",
                     "laytime_remaining_at_allfast_h"]


def features(v: pd.DataFrame) -> pd.DataFrame:
    X = v.copy()
    X["is_fob"] = (X.purchase_basis == "FOB").astype(int)
    X["is_suezmax"] = (X.vessel_type == "Suezmax").astype(int)
    X["monsoon"] = X.monsoon.astype(int)
    X["ullage_tight_flag"] = X.ullage_tight_flag.astype(int)
    X["ullage_short_on_arrival"] = X.ullage_short_on_arrival.astype(int)
    hrs = (pd.to_datetime(X.all_fast) - pd.to_datetime(X.laytime_commenced)).dt.total_seconds() / 3600
    # shifting is excluded - remove it from the countable clock (approximation at all fast)
    X["countable_at_allfast_h"] = (hrs - X.shifting_h).clip(lower=0)
    X["laytime_remaining_at_allfast_h"] = X.laytime_allowed_h - X.countable_at_allfast_h
    return X


def _split(X: pd.DataFrame, n_train: int = 100):
    X = X.sort_values("actual_arrival")
    return X.iloc[:n_train], X.iloc[n_train:]


def classify(v: pd.DataFrame, stage_cols, target="overrun_flag", seed=0) -> pd.DataFrame:
    X = features(v)
    tr, te = _split(X)
    ytr, yte = tr[target].values, te[target].values
    models = {
        "Baseline (train rate by purchase basis)": None,
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5)),
        "Decision tree (depth 3)": DecisionTreeClassifier(max_depth=3, random_state=seed),
        "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=seed),
        "Gradient boosting": GradientBoostingClassifier(n_estimators=150, max_depth=2,
                                                        learning_rate=0.05, random_state=seed),
    }
    rows = []
    for name, m in models.items():
        if m is None:
            rate = tr.groupby("is_fob")[target].mean()
            p = te.is_fob.map(rate).values
        else:
            m.fit(tr[stage_cols], ytr)
            p = m.predict_proba(te[stage_cols])[:, 1]
        yhat = (p >= 0.5).astype(int)
        rows.append(dict(model=name, ROC_AUC=roc_auc_score(yte, p), Brier=brier_score_loss(yte, p),
                         Precision=precision_score(yte, yhat, zero_division=0),
                         Recall=recall_score(yte, yhat, zero_division=0),
                         F1=f1_score(yte, yhat, zero_division=0)))
    return pd.DataFrame(rows).round(3)


def regress(v: pd.DataFrame, stage_cols, target: str, seed=0) -> pd.DataFrame:
    X = features(v)
    tr, te = _split(X)
    models = {
        "Baseline (train mean)": None,
        "Linear regression": LinearRegression(),
        "Decision tree (depth 3)": DecisionTreeRegressor(max_depth=3, random_state=seed),
        "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=seed),
        "Gradient boosting": GradientBoostingRegressor(n_estimators=150, max_depth=2,
                                                       learning_rate=0.05, random_state=seed),
    }
    rows = []
    for name, m in models.items():
        if m is None:
            pred = np.full(len(te), tr[target].mean())
        else:
            m.fit(tr[stage_cols], tr[target])
            pred = m.predict(te[stage_cols])
        rows.append(dict(model=name, target=target, MAE=mean_absolute_error(te[target], pred),
                         RMSE=mean_squared_error(te[target], pred) ** 0.5,
                         R2=r2_score(te[target], pred)))
    return pd.DataFrame(rows).round(3)


def risk_band(p: float) -> str:
    return "Low" if p < 0.30 else ("Medium" if p < 0.60 else "High")


def run(v: pd.DataFrame) -> dict:
    return {
        "A_overrun": classify(v, STAGE_A),
        "B_overrun": classify(v, STAGE_B),
        "A_wait": regress(v, STAGE_A, "anchorage_wait_h"),
        "A_discharge": regress(v, STAGE_A, "discharge_duration_h"),
        "A_demurrage_usd": regress(v, STAGE_A, "demurrage_validated_usd"),
        "B_demurrage_usd": regress(v, STAGE_B, "demurrage_validated_usd"),
    }
