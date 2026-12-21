"""Prediction models: vessel service duration, berth release (time-to-event), and ETA correction.

Rule used throughout: a simple benchmark is always fitted alongside the machine-learning model, both are scored on a
chronologically later hold-out (no leakage), and the ML model is used only if it beats the benchmark by a clear margin.
Uncertainty comes from the empirical residuals of the chosen model, so ranges are as wide as the history says.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

MONSOON = (6, 7, 8, 9)
CATS = ["CRUDE", "POL_PRODUCT", "OTHER_LIQUID"]
ML_MARGIN = 0.05            # ML must cut hold-out MAE by >= 5% versus the best simple model


def time_split(df: pd.DataFrame, col: str, frac: float = 0.75):
    df = df.sort_values(col)
    k = int(len(df) * frac)
    return df.iloc[:k], df.iloc[k:]


def _X(df: pd.DataFrame, time_col: str) -> np.ndarray:
    m = pd.to_datetime(df[time_col]).dt.month
    cols = [df["cargo_category"].eq(c).astype(float) for c in CATS]
    cols += [np.log1p(df["cargo_t"].fillna(df["cargo_t"].median()).astype(float)), m.isin(MONSOON).astype(float),
             df.get("dwt_t", pd.Series(np.nan, index=df.index)).fillna(50_000).astype(float) / 1e5]
    return np.column_stack(cols)


@dataclass
class Choice:
    name: str
    scores: Dict[str, float]          # hold-out MAE by method
    n_train: int
    n_test: int
    note: str = ""


# ---------------------------------------------------------------------------------------------- service
@dataclass
class ServiceModel:
    method: str = "group median"
    group_median: Dict[str, float] = field(default_factory=dict)
    loglin: Optional[np.ndarray] = None
    gbm: Optional[GradientBoostingRegressor] = None
    ratios: Dict[str, np.ndarray] = field(default_factory=dict)   # actual / predicted, by category
    post_overhead: np.ndarray = field(default_factory=lambda: np.array([2.0]))  # cargo end -> hoses off
    choice: Optional[Choice] = None

    def _pred(self, df: pd.DataFrame, method: Optional[str] = None) -> np.ndarray:
        method = method or self.method
        if method == "group median":
            return df["cargo_category"].map(self.group_median).fillna(np.median(list(self.group_median.values()))).to_numpy()
        X = _X(df, "arrival")
        if method == "log-linear":
            return np.exp(np.column_stack([np.ones(len(X)), X]) @ self.loglin)
        return np.exp(self.gbm.predict(X))

    @classmethod
    def fit(cls, hist: pd.DataFrame) -> "ServiceModel":
        h = hist.dropna(subset=["service_h"]).copy()
        h = h[h["service_h"] > 0]
        tr, te = time_split(h, "arrival")
        m = cls()
        m.group_median = tr.groupby("cargo_category")["service_h"].median().to_dict()
        X = _X(tr, "arrival")
        y = np.log(tr["service_h"].to_numpy())
        m.loglin = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), y, rcond=None)[0]
        m.gbm = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
                                          random_state=0).fit(X, y)
        scores = {k: float(np.mean(np.abs(m._pred(te, k) - te["service_h"]))) for k in ("group median", "log-linear", "ML (gradient boosting)")}
        simple = min(scores["group median"], scores["log-linear"])
        best_simple = "group median" if scores["group median"] <= scores["log-linear"] else "log-linear"
        m.method = "ML (gradient boosting)" if scores["ML (gradient boosting)"] < simple * (1 - ML_MARGIN) else best_simple
        m.choice = Choice(m.method, scores, len(tr), len(te),
                          "ML kept" if m.method.startswith("ML") else "ML did not beat the simple model by 5% - not used")
        pred = m._pred(h)
        r = h["service_h"].to_numpy() / pred
        m.ratios = {c: r[(h["cargo_category"] == c).to_numpy()] for c in h["cargo_category"].unique()}
        if {"cargo_end", "hoses_off"} <= set(h.columns):
            po = (pd.to_datetime(h["hoses_off"]) - pd.to_datetime(h["cargo_end"])).dt.total_seconds() / 3600
            m.post_overhead = po[po >= 0].to_numpy() if (po >= 0).sum() > 10 else m.post_overhead
        return m

    def median(self, vessel: dict, when=None) -> float:
        df = pd.DataFrame([{**vessel, "arrival": when or pd.Timestamp("2026-01-01")}])
        return float(self._pred(df)[0])

    def sample(self, vessel: dict, n: int, rng, when=None) -> np.ndarray:
        r = self.ratios.get(vessel.get("cargo_category"))
        if r is None or len(r) < 10:
            r = np.concatenate(list(self.ratios.values()))
        return self.median(vessel, when) * rng.choice(r, n)

    def quantiles(self, vessel: dict, when=None) -> tuple:
        s = self.sample(vessel, 4000, np.random.default_rng(1), when)
        return tuple(float(np.percentile(s, q)) for q in (10, 50, 90))


def remaining_occupancy(model: ServiceModel, vessel: dict, elapsed_h: float, n: int, rng, *,
                        progress: Optional[float] = None, rate_tph: Optional[float] = None,
                        unberth_h: float = 1.5) -> Dict[str, np.ndarray]:
    """Time-to-event: remaining hours until cargo completion, hoses off and berth release for a vessel that has
    been alongside `elapsed_h`. Conditioning on survival (service > elapsed) is the empirical survival approach.
    If discharge progress and current rate are reported, the pumping remainder is computed from them instead."""
    post = rng.choice(model.post_overhead, n)
    if progress is not None and rate_tph and vessel.get("cargo_t"):
        pump_left = (1 - progress) * float(vessel["cargo_t"]) / rate_tph
        noise = rng.lognormal(0, 0.05 + 0.20 * (1 - progress), n)
        cargo_left = pump_left * noise
        basis = "discharge progress report"
    else:
        draws = model.sample(vessel, max(4 * n, 4000), rng)
        alive = draws[draws > elapsed_h]
        if len(alive) >= 50:
            tot = rng.choice(alive, n)
        else:                                  # beyond almost all history: exponential tail
            tail = max(2.0, 0.15 * float(np.median(draws)))
            tot = elapsed_h + rng.exponential(tail, n)
        cargo_left = np.maximum(tot - elapsed_h - post, 0)
        basis = "comparable past calls, conditioned on time already alongside"
    hoses_left = cargo_left + post
    return dict(cargo_end=cargo_left, hoses_off=hoses_left, release=hoses_left + unberth_h, basis=basis)


# ---------------------------------------------------------------------------------------------- ETA
@dataclass
class ETAModel:
    method: str = "AIS-reported ETA"
    lead_bins: np.ndarray = field(default_factory=lambda: np.array([0, 36, 60, 1e9]))
    bias_by_bin: Dict[int, float] = field(default_factory=dict)
    gbm: Optional[GradientBoostingRegressor] = None
    resid: Dict[int, np.ndarray] = field(default_factory=dict)       # residuals of chosen method by lead bin
    choice: Optional[Choice] = None

    def _feat(self, df):
        return np.column_stack([df["eta_lead_h"].astype(float)] + [df["cargo_category"].eq(c).astype(float) for c in CATS]
                               + [pd.to_datetime(df["ais_eta"]).dt.month.isin(MONSOON).astype(float)])

    def _bin(self, lead):
        return np.clip(np.digitize(lead, self.lead_bins) - 1, 0, len(self.lead_bins) - 2)

    def correction(self, df: pd.DataFrame, method: Optional[str] = None) -> np.ndarray:
        method = method or self.method
        if method == "AIS-reported ETA":
            return np.zeros(len(df))
        if method == "Bias-corrected by lead time":
            return np.array([self.bias_by_bin.get(int(b), 0.0) for b in self._bin(df["eta_lead_h"].to_numpy())])
        return self.gbm.predict(self._feat(df))

    @classmethod
    def fit(cls, hist: pd.DataFrame) -> "ETAModel":
        h = hist.dropna(subset=["ais_eta", "arrival", "eta_lead_h"]).copy()
        h["err_h"] = (pd.to_datetime(h["arrival"]) - pd.to_datetime(h["ais_eta"])).dt.total_seconds() / 3600
        tr, te = time_split(h, "arrival")
        m = cls()
        b = m._bin(tr["eta_lead_h"].to_numpy())
        m.bias_by_bin = {int(k): float(np.median(tr["err_h"].to_numpy()[b == k])) for k in np.unique(b)}
        m.gbm = GradientBoostingRegressor(n_estimators=120, max_depth=2, learning_rate=0.05, random_state=0,
                                          loss="absolute_error").fit(m._feat(tr), tr["err_h"])
        names = ("AIS-reported ETA", "Bias-corrected by lead time", "ML (gradient boosting)")
        scores = {k: float(np.mean(np.abs(te["err_h"] - m.correction(te, k)))) for k in names}
        simple = min(scores[names[0]], scores[names[1]])
        best_simple = names[0] if scores[names[0]] <= scores[names[1]] else names[1]
        m.method = names[2] if scores[names[2]] < simple * (1 - ML_MARGIN) else best_simple
        m.choice = Choice(m.method, scores, len(tr), len(te),
                          "ML kept" if m.method.startswith("ML") else "ML did not beat the simple correction by 5% - not used")
        res = te["err_h"].to_numpy() - m.correction(te)
        bt = m._bin(te["eta_lead_h"].to_numpy())
        allres = res
        m.resid = {int(k): (res[bt == k] if (bt == k).sum() >= 15 else allres) for k in range(len(m.lead_bins) - 1)}
        return m

    def sample_arrival_offsets(self, lead_h: float, category: str, eta_month: int, n: int, rng) -> np.ndarray:
        """Hours to add to the AIS-reported ETA (correction + residual)."""
        df = pd.DataFrame(dict(eta_lead_h=[lead_h], cargo_category=[category],
                               ais_eta=[pd.Timestamp(2026, eta_month, 15)]))
        c = float(self.correction(df)[0])
        return c + rng.choice(self.resid[int(self._bin(np.array([lead_h]))[0])], n)

    def windows(self, offsets: np.ndarray) -> Dict[str, float]:
        med = np.median(offsets)
        dev = offsets - med
        return {"within ±3 h of predicted": float((np.abs(dev) <= 3).mean()),
                "within ±6 h": float((np.abs(dev) <= 6).mean()), "within ±12 h": float((np.abs(dev) <= 12).mean()),
                "later than AIS ETA": float((offsets > 0).mean())}
