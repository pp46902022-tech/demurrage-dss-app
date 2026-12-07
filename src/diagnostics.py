"""
DIAGNOSTIC ANALYTICS & DEMURRAGE ATTRIBUTION (Workstream 4)

Attribution separates four things for every interval:
  operational cause  -> what physically happened (SOF cause code)
  controllability    -> Controlled / Influenced / External / Vessel / Contractual / Baseline
  countability       -> weight under the contract (1, 0.5, 0) from the engine
  financial liability-> demurrage USD it generated

Two allocation methods are reported (an explicit methodological choice):
  CHRONOLOGICAL : demurrage hours are charged to whatever cause occupied the clock
                  after laytime expired. Simple and mirrors the laytime statement, but
                  penalises late events.
  PROPORTIONAL  : the overrun is shared across all *delay* causes in proportion to their
                  countable hours over the whole call (baseline activities excluded). Any
                  overrun exceeding total countable delay is "STRUCTURAL" (laytime too
                  short for normal operations).
Controllable Countable Hours (CCH) = countable hours of Controlled-category causes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .laytime_engine import CAUSES, BASELINE_CAUSES
from . import assumptions as A

CAUSE_GROUP = {
    "PORT_CONGESTION": "Port congestion",
    "WAITING_OTHER": "Port congestion",
    "ULLAGE_NOT_READY": "Tank ullage",
    "TANK_CHANGEOVER": "Pump/line/tank readiness",
    "SHORE_BREAKDOWN": "Pump/line/tank readiness",
    "SLOW_RECEIPT_SHORE": "Slow receipt (shore)",
    "CUSTOMS_DOCS": "Customs & documentation",
    "WEATHER_BERTHING": "Weather",
    "WEATHER_STORM": "Weather",
    "STRIKE": "Other interruptions",
    "VESSEL_PUMP": "Vessel-related",
    "VESSEL_OTHER": "Vessel-related",
    "SHIFTING_ANCH_TO_BERTH": "Shifting (contractual)",
    "STRUCTURAL": "Structural (laytime < normal ops)",
}


def attribute(voyages: pd.DataFrame, segs: pd.DataFrame) -> pd.DataFrame:
    """Return long table voyage x cause with countable hours and both allocations (USD)."""
    out = []
    for vid, s in segs.groupby("voyage_id"):
        rate = s.demurrage_rate_usd_day.iloc[0] / 24.0
        dem = s[s.phase == "DEMURRAGE"]
        dem_h_engine = voyages.loc[voyages.voyage_id == vid, "demurrage_h"].iloc[0]
        dem_h_raw = dem.counted_h.sum()
        scale = dem_h_engine / dem_h_raw if dem_h_raw > 0 else 0.0   # warranty deduction pro rata
        chrono = dem.groupby("cause").counted_h.sum() * scale
        delays = s[~s.cause.isin(BASELINE_CAUSES)].groupby("cause").counted_h.sum()
        delays = delays[delays > 0]
        prop = pd.Series(dtype=float)
        if dem_h_engine > 0:
            tot = delays.sum()
            alloc = min(dem_h_engine, tot)
            if tot > 0:
                prop = delays / tot * alloc
            if dem_h_engine - alloc > 1e-6:
                prop.loc["STRUCTURAL"] = dem_h_engine - alloc
            # chronological: baseline activity on demurrage -> structural/residual
            chrono = chrono.rename(index={c: "STRUCTURAL" for c in BASELINE_CAUSES})
            chrono = chrono.groupby(level=0).sum()
        causes = set(chrono.index) | set(prop.index) | set(s.groupby("cause").hours.sum().index)
        gross = s.groupby("cause").hours.sum()
        cnt = s.groupby("cause").counted_h.sum()
        for c in causes:
            out.append(dict(voyage_id=vid, cause=c, group=CAUSE_GROUP.get(c, "Baseline operations"),
                            controllability=CAUSES.get(c, ("", "Structural"))[1],
                            side=CAUSES.get(c, ("STRUCTURAL",))[0],
                            gross_h=gross.get(c, 0.0), countable_h=cnt.get(c, 0.0),
                            dem_h_chrono=chrono.get(c, 0.0), dem_h_prop=prop.get(c, 0.0),
                            dem_usd_chrono=chrono.get(c, 0.0) * rate,
                            dem_usd_prop=prop.get(c, 0.0) * rate))
    return pd.DataFrame(out)


def kpis(v: pd.DataFrame) -> pd.DataFrame:
    years = v.fiscal_year.nunique()
    k = {
        "Voyages (3 FYs)": len(v),
        "Annual demurrage (USD, avg)": v.demurrage_validated_usd.sum() / years,
        "Annual demurrage (INR crore, avg)": v.demurrage_validated_inr.sum() / years / 1e7,
        "Average demurrage per voyage (USD)": v.demurrage_validated_usd.mean(),
        "% voyages exceeding laytime": 100 * v.overrun_flag.mean(),
        "Average laytime utilisation (%)": 100 * ((v.laytime_used_h + v.demurrage_h) / v.laytime_allowed_h).mean(),
        "Average anchorage wait (h)": v.anchorage_wait_h.mean(),
        "Average discharge duration (h)": v.discharge_duration_h.mean(),
        "Average discharge rate (t/h)": v.actual_rate_tph.mean(),
        "Demurrage per tonne (INR/t)": v.demurrage_validated_inr.sum() / v.cargo_t.sum(),
        "Average turnaround (h)": v.turnaround_h.mean(),
        "Claimed minus validated (USD, 3 FYs)": (v.demurrage_claimed_usd - v.demurrage_validated_usd).sum(),
        "Claims outside time bar (count)": int(v.time_barred.sum()),
        "Voyages with ambiguity flags (%)": 100 * (v.n_ambiguity_flags > 0).mean(),
    }
    return pd.DataFrame({"KPI": list(k), "Value": [round(x, 2) for x in k.values()],
                         "Label": A.DATA_LABEL})


def stats_tests(v: pd.DataFrame) -> dict:
    res = {}
    m, nm = v[v.monsoon].demurrage_validated_usd, v[~v.monsoon].demurrage_validated_usd
    res["monsoon_vs_other_mannwhitney"] = dict(median_monsoon=m.median(), median_other=nm.median(),
                                               p_value=stats.mannwhitneyu(m, nm).pvalue)
    f, c = v[v.purchase_basis == "FOB"].demurrage_validated_usd, v[v.purchase_basis == "CFR"].demurrage_validated_usd
    res["fob_vs_cfr_mannwhitney"] = dict(median_fob=f.median(), median_cfr=c.median(),
                                         p_value=stats.mannwhitneyu(f, c).pvalue)
    ct = pd.crosstab(v.ullage_tight_flag, v.overrun_flag)
    res["ullage_flag_vs_overrun_chi2"] = dict(table=ct.to_dict(), p_value=stats.chi2_contingency(ct)[1])
    # OLS: demurrage hours on delay components (with intercept), p-values via t-stat
    X = v[["wait_congestion_h", "wait_ullage_h", "wait_customs_h", "wait_weather_h",
           "slow_receipt_h", "shore_interruptions_h", "laytime_allowed_h"]].astype(float)
    X.insert(0, "const", 1.0)
    y = v.demurrage_h.values
    beta, *_ = np.linalg.lstsq(X.values, y, rcond=None)
    resid = y - X.values @ beta
    dof = len(y) - X.shape[1]
    s2 = resid @ resid / dof
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.values.T @ X.values)))
    t = beta / se
    p = 2 * (1 - stats.t.cdf(np.abs(t), dof))
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    res["ols_demurrage_hours"] = dict(r2=r2, table=pd.DataFrame(
        dict(coef=beta, se=se, t=t, p=p), index=X.columns).round(4))
    res["correlation"] = v[["anchorage_wait_h", "wait_congestion_h", "wait_ullage_h", "queue_index",
                            "discharge_duration_h", "actual_rate_tph", "laytime_allowed_h",
                            "demurrage_h"]].corr().round(2)
    return res
