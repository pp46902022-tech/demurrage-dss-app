"""Jetty Congestion Index (JCI, 0-100) per berth and for the terminal, its forecast, and its calibration.

Construction (transparent, no arbitrary adding of correlated indicators):
* Raw indicators are normalised to 0-1 with saturating transforms x / (x + k), k = the level at which the
  indicator is 'half-way to severe'.
* Indicators that measure the same thing are first averaged inside a FAMILY, so correlated variables are not
  counted several times:
    queue_pressure      - compatible vessels waiting (weighted 1 / number of berths each can use)
    berth_pressure      - share of the next 24 h the berth is occupied
    inflow_pressure     - compatible arrivals in the next 24 h, and arrival bunching (max arrivals in 6 h)
    release_risk        - chance the berth is still occupied 12 h later
    marine_restrictions - share of the next 24 h with berthing closed (weather)
    historical_pattern  - historical mean wait for this berth's cargo in this month
* JCI = 100 x sum(weight_f x score_f). Each family's contribution in points is shown.
* Weights: expert weights from the configuration, replaced by data-driven weights (logistic regression of
  'wait > severe_wait_h' on the family scores, chronological hold-out) only if they predict better.
"""
from __future__ import annotations

from typing import Dict, List

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .queue_sim import SimResult, berth_timeline, waiting_timeline

FAMILIES = ["queue_pressure", "berth_pressure", "inflow_pressure", "release_risk", "marine_restrictions",
            "historical_pattern"]
FAMILY_LABEL = {"queue_pressure": "Existing queue", "berth_pressure": "Berth occupancy",
                "inflow_pressure": "Expected arrivals / bunching", "release_risk": "Delayed berth release",
                "marine_restrictions": "Weather restrictions", "historical_pattern": "Historical pattern"}
HORIZONS = [6, 12, 24, 48, 72, 168]


def sat(x, k):
    x = np.asarray(x, float)
    return x / (x + k)


def band(score: float, bands) -> str:
    for lo, hi, name in bands:
        if lo <= round(score) <= hi:
            return name
    return bands[-1][2]


def default_weights(cfg: Dict) -> Dict[str, float]:
    w = dict(cfg["family_weights"])
    w.setdefault("historical_pattern", 0.0)
    tot = sum(w.values())
    return {k: w.get(k, 0.0) / tot for k in FAMILIES}


# ------------------------------------------------------------------------------------- from a simulation
def family_scores_sim(res: SimResult, t_h: float, hist_wait: Dict[str, float]) -> Dict[str, Dict[str, np.ndarray]]:
    """Family scores (per replay) for each berth at hour t_h after the as-of time."""
    hours = np.arange(t_h, t_h + 24)
    occ = berth_timeline(res, np.append(hours, t_h + 12))
    wait_now = waiting_timeline(res, np.array([t_h]))[:, :, 0]                       # (n, V)
    arr = res.arrays["arrival"]
    allowed = res.allowed
    out = {}
    for b in res.berths:
        share = np.array([(1 / len(v.eligible)) if b.berth_id in v.eligible else 0.0 for v in res.vessels])
        q = (wait_now * share[None, :]).sum(1)
        o = occ[b.berth_id]
        occ24 = o[:, :24].mean(1)
        incoming = ((arr >= t_h) & (arr < t_h + 24)) * share[None, :]
        inflow24 = incoming.sum(1)
        bunch = np.zeros(res.n)
        for s0 in range(0, 24, 3):
            w6 = (((arr >= t_h + s0) & (arr < t_h + s0 + 6)) * share[None, :]).sum(1)
            bunch = np.maximum(bunch, w6)
        busy_now = o[:, 0]
        still = o[:, -1]
        p_still = (still & busy_now).sum() / max(busy_now.sum(), 1)
        lo, hi = int(t_h), int(min(t_h + 24, allowed.shape[1]))
        closed = 1 - allowed[:, lo:hi].mean(1) if hi > lo else np.zeros(res.n)
        out[b.berth_id] = dict(queue_pressure=sat(q, 1.5), berth_pressure=occ24,
                               inflow_pressure=(sat(inflow24, 2.0) + sat(bunch, 1.0)) / 2,
                               release_risk=np.full(res.n, p_still * busy_now.mean()),
                               marine_restrictions=closed,
                               historical_pattern=np.full(res.n, float(sat(hist_wait.get(b.berth_id, 0.0), 24.0))),
                               _raw=dict(queue=q, occupancy=occ24, arrivals24=inflow24, bunching6h=bunch,
                                         closed_share=closed))
    return out


def jci_from_scores(scores: Dict[str, np.ndarray], w: Dict[str, float]):
    total = np.zeros_like(next(iter(scores.values())), dtype=float)
    contrib = {}
    for f in FAMILIES:
        c = 100 * w.get(f, 0.0) * np.asarray(scores[f], float)
        contrib[f] = c
        total = total + c
    return total, contrib


def terminal_scores(per_berth: Dict[str, dict]) -> Dict[str, np.ndarray]:
    return {f: np.mean([s[f] for s in per_berth.values()], axis=0) for f in FAMILIES}


def forecast(res: SimResult, w: Dict[str, float], hist_wait: Dict[str, float], bands, horizons=HORIZONS) -> pd.DataFrame:
    """JCI per berth and terminal at each horizon: median, P10, P90, probability of Very High or worse."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return _forecast(res, w, hist_wait, bands, horizons)


def _forecast(res, w, hist_wait, bands, horizons):
    rows = []
    starts = res.arrays["start"]
    arr = res.arrays["arrival"]
    for h in horizons:
        fam = family_scores_sim(res, h, hist_wait)
        fam["TERMINAL"] = terminal_scores(fam)
        win = (arr >= h - 6) & (arr < h + 6)
        wt = np.where(win, starts - arr, np.nan)
        for b, sc in fam.items():
            j, con = jci_from_scores(sc, w)
            if b == "TERMINAL":
                wq = np.nanmean(wt, axis=1) if np.isfinite(wt).any() else np.full(res.n, np.nan)
                q = np.mean([fam[k]["_raw"]["queue"] for k in fam if k != "TERMINAL"], axis=0) * len(res.berths)
                occ = np.mean([fam[k]["_raw"]["occupancy"] for k in fam if k != "TERMINAL"], axis=0)
            else:
                bi = [k for k, bb in enumerate(res.berths) if bb.berth_id == b][0]
                mask = win & (res.arrays["berth"] == bi)
                wq = np.array([np.nanmean(np.where(mask[r], starts[r] - arr[r], np.nan)) if mask[r].any() else np.nan
                               for r in range(res.n)])
                q, occ = sc["_raw"]["queue"], sc["_raw"]["occupancy"]
            rows.append(dict(horizon_h=h, berth=b, jci_p50=float(np.percentile(j, 50)),
                             jci_p10=float(np.percentile(j, 10)), jci_p90=float(np.percentile(j, 90)),
                             p_very_high=float((j > 60).mean()), band=band(float(np.percentile(j, 50)), bands),
                             waiting_vessels=float(np.mean(q)), occupancy=float(np.mean(occ)),
                             expected_wait_h=float(np.nanmean(wq)) if np.isfinite(wq).any() else np.nan,
                             **{f"pts_{f}": float(np.mean(con[f])) for f in FAMILIES}))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------- from history
def history_scores(hist: pd.DataFrame, terminal_berths: List[str], origin_lead_h: float = 0.0,
                   hs_limit_m: float = 2.0) -> pd.DataFrame:
    """Family scores for each historical call, computed from the terminal state at its arrival
    (only information available at that time: who was alongside, who was waiting, announced ETAs, weather)."""
    h = hist.sort_values("arrival").reset_index(drop=True)
    arr = h["arrival"].values.astype("datetime64[s]").astype(float) / 3600
    st = h["start"].values.astype("datetime64[s]").astype(float) / 3600
    rl = h["release"].values.astype("datetime64[s]").astype(float) / 3600
    eta = h["ais_eta"].values.astype("datetime64[s]").astype(float) / 3600
    elig = h["eligible"].tolist()
    nel = np.array([max(len(e), 1) for e in elig])
    bmat = {b: np.array([b in e for e in elig]) for b in terminal_berths}
    berth = h["berth_id"].to_numpy()
    month = h["arrival"].dt.month.to_numpy()
    hw = h.assign(m=month).groupby(["cargo_category", "m"])["wait_h"].mean()
    rows = []
    for i in range(len(h)):
        t = arr[i] - origin_lead_h
        my = [b for b in terminal_berths if bmat[b][i]]
        if not my:
            continue
        waiting = (arr < t) & (st > t)
        waiting[i] = False
        q, occ, inflow, still = [], [], [], []
        for b in my:
            sh = bmat[b] / nel
            q.append((waiting * sh).sum())
            on = (berth == b) & (st <= t) & (rl > t)
            occ.append(float(on.any()))
            known = (eta > t) & (eta <= t + 24)
            known[i] = False
            inflow.append((known * sh).sum())
            still.append(float(((berth == b) & (st <= t) & (rl > t + 12)).any()))
        rows.append(dict(idx=i, arrival=h["arrival"].iloc[i], category=h["cargo_category"].iloc[i],
                         wait_h=h["wait_h"].iloc[i], queue_pressure=float(sat(np.mean(q), 1.5)),
                         berth_pressure=float(np.mean(occ)), inflow_pressure=float(sat(np.mean(inflow), 2.0)),
                         release_risk=float(np.mean(still)),
                         marine_restrictions=float(h["hs_at_arrival_m"].iloc[i] > hs_limit_m) if "hs_at_arrival_m" in h else 0.0,
                         historical_pattern=float(sat(hw.get((h["cargo_category"].iloc[i], month[i]), 0.0), 24.0)),
                         q_raw=float(np.sum(q)), occ_raw=float(np.mean(occ)), n_berths=len(my)))
    return pd.DataFrame(rows)


def fit_weights(hs: pd.DataFrame, expert: Dict[str, float], severe_h: float) -> Dict:
    """Data-driven weights vs expert weights on a chronological hold-out (Brier score of P(wait > severe_h))."""
    d = hs.sort_values("arrival").reset_index(drop=True)
    y = (d["wait_h"] > severe_h).astype(int).to_numpy()
    X = d[FAMILIES].to_numpy()
    k = int(len(d) * 0.75)
    out = dict(expert=expert, data=None, chosen="expert", brier={}, n=len(d), positives=int(y.sum()),
               corr=d[FAMILIES].corr().round(2))
    if y[:k].sum() < 15 or y[:k].sum() > k - 15:
        out["note"] = "Too few severe-wait cases to estimate weights from data; expert weights kept."
        return out
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(X[:k], y[:k])
    coef = np.clip(lr.coef_[0], 0, None)
    data_w = {f: float(c) for f, c in zip(FAMILIES, coef / coef.sum())} if coef.sum() > 0 else expert

    def brier(w):
        j = X @ np.array([w.get(f, 0) for f in FAMILIES])
        cal = LogisticRegression().fit(j[:k, None], y[:k])
        p = cal.predict_proba(j[k:, None])[:, 1]
        return float(np.mean((p - y[k:]) ** 2)), cal
    be, cal_e = brier(expert)
    bd, cal_d = brier(data_w)
    base = float(np.mean((y[:k].mean() - y[k:]) ** 2))
    out.update(data=data_w, brier={"climatology (no index)": base, "expert weights": be, "data-driven weights": bd},
               chosen="data" if bd < be * 0.98 else "expert",
               note="Data-driven weights used: they predict severe waits better on later calls."
               if bd < be * 0.98 else "Expert weights kept: data-driven weights were not clearly better on later calls.")
    out["calibrator"] = cal_d if out["chosen"] == "data" else cal_e
    return out


def calibration_table(hs: pd.DataFrame, w: Dict[str, float], bands, severe_h: float) -> pd.DataFrame:
    j = hs[FAMILIES].to_numpy() @ np.array([w.get(f, 0) for f in FAMILIES]) * 100
    d = hs.assign(jci=j, band=[band(x, bands) for x in j])
    order = [b[2] for b in bands]
    g = d.groupby("band").agg(calls=("wait_h", "size"), mean_wait_h=("wait_h", "mean"),
                              median_wait_h=("wait_h", "median"),
                              p_severe=("wait_h", lambda s: float((s > severe_h).mean())))
    return g.reindex([o for o in order if o in g.index]).reset_index()


def confidence(data_completeness: float, skill: float, spread_h: float) -> str:
    """High / Medium / Low from data completeness (0-1), back-test skill (0-1, share of MAE removed vs the
    historical-average benchmark) and the forecast spread (P90 - P10 hours)."""
    s = 0.4 * data_completeness + 0.4 * max(0.0, min(skill, 1.0)) + 0.2 * (1 - min(spread_h, 72) / 72)
    return "High" if s >= 0.7 else "Medium" if s >= 0.45 else "Low"
