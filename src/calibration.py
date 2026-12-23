"""
CALIBRATED PROBABILITIES AND RELIABLE PREDICTION RANGES  (v2.4.0)
================================================================
The Monte Carlo gives a MODEL probability of demurrage and model P10/P50/P90 ranges. They are not
proven real-world probabilities until compared with settled voyages. This module does that comparison
using the Forecast log (forecasts with validated actuals) and, where it is good enough, corrects them.

1. Probability calibration (chance of any demurrage)
   * Methods: isotonic regression and Platt scaling (logistic regression on the logit of the model
     probability). Chosen by 5-fold cross-validated Brier score and used ONLY if it beats the raw model
     probability on held-out folds. Otherwise the raw probability is shown, labelled uncalibrated.
   * Needs at least MIN_CALIB settled voyages with both outcomes present; separate calibrators per
     category (vessel class) only where that category alone has MIN_CALIB.
   * Reported: Brier score, expected calibration error (ECE, 10 equal-width bins), reliability table.

2. Prediction ranges (P10-P90) - split conformal prediction
   For each quantity with a logged model range and an actual (demurrage, waiting, discharge duration,
   total delay): conformity score s = max(P10 - y, y - P90). The adjustment a is the
   ceil((n+1)(1-alpha))/n quantile of s (alpha = 0.2 for an 80% P10-P90 band); the calibrated band is
   [P10 - a, P90 + a] (a can be negative: bands that were too wide shrink). Needs MIN_CONFORMAL rows.
   Coverage before and after is reported.

3. Quantile regression cross-check
   Gradient-boosting quantile regression (P10 / P50 / P90) of waiting, discharge duration, total delay
   and demurrage on the pre-arrival features, trained on the voyage history (synthetic unless real
   history is uploaded). Shown beside the simulation ranges as an independent check.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

MIN_CALIB = 30
MIN_CONFORMAL = 20
EPS = 1e-4

CONFORMAL_QTY = {
    "demurrage": ("p10_inr_lakh", "p90_inr_lakh", "actual_inr_lakh", "Demurrage (₹ lakh)"),
    "wait": ("wait_h_p10", "wait_h_p90", "actual_wait_h", "Waiting before berthing (h)"),
    "discharge": ("discharge_h_p10", "discharge_h_p90", "actual_discharge_h", "Discharge duration (h)"),
    "delay": ("delay_h_p10", "delay_h_p90", "actual_delay_h", "Total voyage-related delay (h)"),
}


def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def ece(p, y, bins: int = 10) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def reliability(p, y, bins: int = 10) -> pd.DataFrame:
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append(dict(bin=f"{b / bins:.0%}–{(b + 1) / bins:.0%}", n=int(m.sum()),
                             forecast=float(p[m].mean()), actual=float(y[m].mean())))
    return pd.DataFrame(rows)


class _Platt:
    def fit(self, p, y):
        self.m = LogisticRegression(C=1e6).fit(_logit(p), y)
        return self

    def predict(self, p):
        return self.m.predict_proba(_logit(p))[:, 1]


class _Iso:
    def fit(self, p, y):
        self.m = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        return self

    def predict(self, p):
        return self.m.predict(np.asarray(p, float))


METHODS = {"Isotonic regression": _Iso, "Platt scaling": _Platt}


@dataclass
class Calibrator:
    ok: bool
    message: str
    method: str = "none (raw model probability)"
    n: int = 0
    brier_raw: float = float("nan")
    brier_cal: float = float("nan")
    ece_raw: float = float("nan")
    ece_cal: float = float("nan")
    cv_scores: Dict[str, float] = field(default_factory=dict)
    model: object = None
    by_category: Dict[str, "Calibrator"] = field(default_factory=dict)
    reliability_raw: pd.DataFrame = field(default_factory=pd.DataFrame)
    reliability_cal: pd.DataFrame = field(default_factory=pd.DataFrame)

    def apply(self, p: float, category: Optional[str] = None) -> Optional[float]:
        """Calibrated probability, or None when no calibrator beat the raw model."""
        c = self.by_category.get(category) if category else None
        c = c if (c is not None and c.ok) else self
        if not c.ok or c.model is None:
            return None
        return float(np.clip(c.model.predict([p])[0], 0.0, 1.0))


def fit_probability(p, y, min_n: int = MIN_CALIB) -> Calibrator:
    p, y = np.asarray(p, float), np.asarray(y, int)
    n = len(p)
    if n < min_n:
        return Calibrator(False, f"{n} settled voyages; calibration needs at least {min_n}.", n=n)
    if y.min() == y.max():
        return Calibrator(False, "All settled voyages have the same outcome; calibration is not possible yet.", n=n)
    k = min(5, int(min(np.bincount(y))) if min(np.bincount(y)) >= 2 else 2)
    folds = KFold(n_splits=max(2, k), shuffle=True, random_state=0)
    oof = {m: np.zeros(n) for m in METHODS}
    for tr, te in folds.split(p):
        for name, cls in METHODS.items():
            if len(set(y[tr])) < 2:
                oof[name][te] = p[te]
            else:
                oof[name][te] = cls().fit(p[tr], y[tr]).predict(p[te])
    scores = {"Raw model": brier(p, y), **{k_: brier(v, y) for k_, v in oof.items()}}
    best = min(METHODS, key=lambda k_: scores[k_])
    out = Calibrator(False, "", n=n, brier_raw=scores["Raw model"], ece_raw=ece(p, y), cv_scores=scores,
                     reliability_raw=reliability(p, y))
    if scores[best] < scores["Raw model"] - 1e-6:
        out.ok, out.method, out.model = True, best, METHODS[best]().fit(p, y)
        out.brier_cal, out.ece_cal = scores[best], ece(oof[best], y)
        out.reliability_cal = reliability(oof[best], y)
        out.message = (f"{best} improves the held-out Brier score from {scores['Raw model']:.3f} to "
                       f"{scores[best]:.3f} on {n} settled voyages.")
    else:
        out.message = (f"Neither method beat the raw model probability on held-out voyages "
                       f"(raw Brier {scores['Raw model']:.3f}); the raw probability is kept.")
    return out


def fit_from_log(closed: pd.DataFrame, category_col: str = "vessel_class", min_n: int = MIN_CALIB) -> Calibrator:
    d = closed.dropna(subset=["p_demurrage", "actual_paid"])
    cal = fit_probability(d["p_demurrage"], d["actual_paid"].astype(int), min_n)
    if category_col in d:
        for cat, g in d.groupby(category_col):
            if len(g) >= min_n:
                cal.by_category[str(cat)] = fit_probability(g["p_demurrage"], g["actual_paid"].astype(int), min_n)
    return cal


# --------------------------------------------------------------------------- conformal ranges
@dataclass
class Conformal:
    key: str
    label: str
    ok: bool
    n: int
    adjust: float = 0.0
    coverage_raw: float = float("nan")
    coverage_cal: float = float("nan")
    message: str = ""

    def band(self, p10: float, p90: float):
        if not self.ok:
            return p10, p90
        return max(0.0, p10 - self.adjust), max(0.0, p90 + self.adjust)


def fit_conformal(closed: pd.DataFrame, alpha: float = 0.2, min_n: int = MIN_CONFORMAL) -> Dict[str, Conformal]:
    out = {}
    for key, (lo, hi, act, label) in CONFORMAL_QTY.items():
        if not {lo, hi, act} <= set(closed.columns):
            out[key] = Conformal(key, label, False, 0, message="not logged")
            continue
        d = closed.dropna(subset=[lo, hi, act])
        n = len(d)
        if n < min_n:
            out[key] = Conformal(key, label, False, n, message=f"{n} settled; needs {min_n}")
            continue
        y, a, b = d[act].to_numpy(float), d[lo].to_numpy(float), d[hi].to_numpy(float)
        s = np.maximum(a - y, y - b)
        level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        adj = float(np.quantile(s, level, method="higher"))
        cov_raw = float(np.mean((y >= a) & (y <= b)))
        cov_cal = float(np.mean((y >= np.maximum(0, a - adj)) & (y <= b + adj)))
        out[key] = Conformal(key, label, True, n, adj, cov_raw, cov_cal,
                             f"bands {'widened' if adj > 0 else 'narrowed'} by {abs(adj):.2f}")
    return out


# --------------------------------------------------------------------------- quantile regression
QR_TARGETS = {"anchorage_wait_h": "Waiting before berthing (h)", "discharge_duration_h": "Discharge duration (h)",
              "total_delay_h": "Total voyage-related delay (h)", "demurrage_validated_usd": "Demurrage (USD)"}


@dataclass
class QuantileModels:
    models: Dict[str, Dict[float, GradientBoostingRegressor]]
    coverage: Dict[str, float]
    n_train: int
    n_test: int
    features: list


def fit_quantile(voyages: pd.DataFrame, test_share: float = 1 / 3) -> QuantileModels:
    from .ml_inputs import FEATURES, _prep
    v = _prep(voyages.copy())
    v["total_delay_h"] = (v["anchorage_wait_h"].fillna(0) + v["shore_interruptions_h"].fillna(0)
                          + v["vessel_interruptions_h"].fillna(0) + v["weather_stoppage_h"].fillna(0))
    v = v.sort_values("actual_arrival").reset_index(drop=True)
    cut = int(len(v) * (1 - test_share))
    tr, te = v.iloc[:cut], v.iloc[cut:]
    models, cov = {}, {}
    for t in QR_TARGETS:
        if t not in v:
            continue
        models[t] = {q: GradientBoostingRegressor(loss="quantile", alpha=q, n_estimators=150, max_depth=2,
                                                  learning_rate=0.05, min_samples_leaf=8, random_state=0)
                     .fit(tr[FEATURES], tr[t]) for q in (0.1, 0.5, 0.9)}
        lo, hi = models[t][0.1].predict(te[FEATURES]), models[t][0.9].predict(te[FEATURES])
        cov[t] = float(np.mean((te[t] >= lo) & (te[t] <= hi)))
    return QuantileModels(models, cov, len(tr), len(te), FEATURES)


def predict_quantile(qm: QuantileModels, X: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t, ms in qm.models.items():
        q = sorted(float(max(0.0, ms[a].predict(X[qm.features])[0])) for a in (0.1, 0.5, 0.9))
        rows.append(dict(quantity=QR_TARGETS[t], p10=q[0], p50=q[1], p90=q[2],
                         held_out_coverage=qm.coverage.get(t, np.nan)))
    return pd.DataFrame(rows)
