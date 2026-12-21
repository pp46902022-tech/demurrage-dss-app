"""Historical back-test of waiting-time prediction on genuinely later calls (chronological split, no leakage).

Each test call is predicted from the terminal state 24 h before its arrival, using only what was known then
(vessels alongside and for how long, vessels waiting, announced ETAs). Five methods are compared:
  1 historical average      - mean wait for the cargo category (training period)
  2 rule-based queue        - vessels ahead x typical service time / compatible berths
  3 statistical             - linear regression on the congestion-index family scores
  4 machine learning        - gradient boosting on the same features + category + season
  5 hybrid simulation       - the Monte Carlo berth scheduler started from the reconstructed state, with the
                              service-time and ETA models fitted on the training period only
"""
from __future__ import annotations

from datetime import timedelta
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from . import engine
from .config import Terminal
from .jci import FAMILIES, history_scores

ORIGIN_H = 24.0
METHODS = ["1 Historical average", "2 Rule-based queue", "3 Statistical (regression)", "4 ML (gradient boosting)",
           "5 Hybrid simulation"]


def _feats(d: pd.DataFrame) -> np.ndarray:
    cats = ["CRUDE", "POL_PRODUCT", "OTHER_LIQUID"]
    return np.column_stack([d[FAMILIES].to_numpy(), d["q_raw"], d["n_berths"]] +
                           [d["category"].eq(c).astype(float) for c in cats] +
                           [d["arrival"].dt.month.isin((6, 7, 8, 9)).astype(float)])


def _metrics(y, pred, p_gt12, lo, hi) -> Dict[str, float]:
    return dict(MAE_h=float(np.mean(np.abs(pred - y))), RMSE_h=float(np.sqrt(np.mean((pred - y) ** 2))),
                Brier_wait_gt12h=float(np.mean((p_gt12 - (y > 12)) ** 2)),
                coverage_P10_P90=float(np.mean((y >= lo) & (y <= hi))), n=int(len(y)))


def run(hist: pd.DataFrame, terminal: Terminal, n_hybrid: int = 120, runs: int = 60, seed: int = 3) -> Dict:
    h = hist.sort_values("arrival").reset_index(drop=True)
    hs = history_scores(h, terminal.berth_ids, origin_lead_h=ORIGIN_H,
                        hs_limit_m=terminal.marine["berthing_max_hs_m"])
    hs = hs.sort_values("arrival").reset_index(drop=True)
    k = int(len(hs) * 0.75)
    tr, te = hs.iloc[:k], hs.iloc[k:].copy()
    cut = tr["arrival"].max()
    y_tr, y = tr["wait_h"].to_numpy(), te["wait_h"].to_numpy()
    out, preds = {}, {}

    def resid_band(res_tr, pred):
        q10, q90 = np.percentile(res_tr, [10, 90])
        return np.maximum(pred + q10, 0), pred + q90

    def prob_gt12(res_tr, pred):
        return np.array([np.mean(p + res_tr > 12) for p in pred])

    # 1 historical average
    avg = tr.groupby("category")["wait_h"].mean()
    p1_tr, p1 = tr["category"].map(avg).to_numpy(), te["category"].map(avg).fillna(y_tr.mean()).to_numpy()
    # 2 rule-based queue
    svc = h[h["arrival"] <= cut].groupby("cargo_category")["service_h"].median()

    def rule(d):
        s = d["category"].map(svc).fillna(svc.median()).to_numpy()
        return d["q_raw"].to_numpy() * s / d["n_berths"].to_numpy() + d["occ_raw"].to_numpy() * 0.5 * s
    p2_tr, p2 = rule(tr), rule(te)
    # 3 statistical
    lr = LinearRegression().fit(_feats(tr), y_tr)
    p3_tr, p3 = np.maximum(lr.predict(_feats(tr)), 0), np.maximum(lr.predict(_feats(te)), 0)
    # 4 ML
    gb = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                   random_state=0, loss="absolute_error").fit(_feats(tr), y_tr)
    p4_tr, p4 = np.maximum(gb.predict(_feats(tr)), 0), np.maximum(gb.predict(_feats(te)), 0)
    for name, ptr, pte in zip(METHODS[:4], (p1_tr, p2_tr, p3_tr, p4_tr), (p1, p2, p3, p4)):
        r = y_tr - ptr
        lo, hi = resid_band(r, pte)
        out[name] = _metrics(y, pte, prob_gt12(r, pte), lo, hi)
        preds[name] = pte
    # 5 hybrid simulation on a subsample of the test period (it is the slowest method)
    models = engine.fit_models(h[h["release"] <= cut])
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(len(te), min(n_hybrid, len(te)), replace=False))
    ys, med, pg, lo5, hi5 = [], [], [], [], []
    for j in pick:
        row = te.iloc[j]
        i = int(row["idx"])
        t = h.loc[i, "arrival"] - timedelta(hours=ORIGIN_H)
        snap = _reconstruct(h, t, i)
        r = engine.build_and_run(snap, terminal, models, None, None, n=runs, seed=seed, H=240)
        w = r.res.wait(str(h.loc[i, "vessel_id"]))
        w = w[np.isfinite(w)]
        if not len(w):
            continue
        ys.append(row["wait_h"]); med.append(np.median(w)); pg.append(np.mean(w > 12))
        lo5.append(np.percentile(w, 10)); hi5.append(np.percentile(w, 90))
    ys = np.array(ys)
    out[METHODS[4]] = _metrics(ys, np.array(med), np.array(pg), np.array(lo5), np.array(hi5))
    sub = te.iloc[pick]
    for name, p in preds.items():                     # same subsample for a like-for-like comparison
        out[name + " (same calls as 5)"] = dict(MAE_h=float(np.mean(np.abs(p[pick] - sub["wait_h"].to_numpy()))))
    table = pd.DataFrame([dict(method=k, **v) for k, v in out.items() if "same calls" not in k])
    same = {k.replace(" (same calls as 5)", ""): v["MAE_h"] for k, v in out.items() if "same calls" in k}
    same[METHODS[4]] = out[METHODS[4]]["MAE_h"]
    return dict(table=table, same_calls_mae=same, train_until=cut, n_train=len(tr), n_test=len(te),
                corr=hs[FAMILIES].corr().round(2))


def _reconstruct(h: pd.DataFrame, t, i: int) -> engine.Snapshot:
    """Terminal state at time t from history: alongside, waiting, and ETAs announced for the next 72 h."""
    rows = []
    for k, v in h.iterrows():
        if v["start"] <= t < v["release"]:
            st, extra = "berthed", dict(berth_id=v["berth_id"], all_fast=v["all_fast"])
        elif v["arrival"] <= t < v["start"]:
            st, extra = "waiting", dict(arrival=v["arrival"])
        elif t < v["arrival"] and (v["ais_eta"] <= t + timedelta(hours=72) or k == i):
            st, extra = "expected", dict(ais_eta=v["ais_eta"])
        else:
            continue
        rows.append(dict(vessel_id=str(v["vessel_id"]), name=v["name"], cargo_category=v["cargo_category"],
                         vessel_class=v["vessel_class"], loa_m=v["loa_m"], beam_m=v["beam_m"], draft_m=v["draft_m"],
                         dwt_t=v["dwt_t"], cargo_t=v["cargo_t"], owner=v["owner"], status=st, **extra))
    return engine.snapshot_from_table(pd.DataFrame(rows), t, "history reconstruction")
