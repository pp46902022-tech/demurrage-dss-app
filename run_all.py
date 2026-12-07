"""
Reproduce every table and chart in the report:   python3 run_all.py
Outputs -> data/ (synthetic dataset), outputs/tables/, outputs/charts/, outputs/results.json
"""
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import assumptions as A
from src.dataset import build
from src.diagnostics import attribute, kpis, stats_tests
from src.predictive import run as run_predictive
from src.prescriptive import scenario_table, milp_programme, programme_plans, voyage_decision
from src.financial import claim_validation_stream, business_case, tornado
from src.worked_examples import run_all as run_examples
from src.laytime_engine import laytime_statement

ROOT = os.path.dirname(os.path.abspath(__file__))
T, C, D = (os.path.join(ROOT, p) for p in ("outputs/tables", "outputs/charts", "data"))
for p in (T, C, D):
    os.makedirs(p, exist_ok=True)

# ---- chart style (validated reference palette; recessive grid; thin marks) -------
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": TXT,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.axisbelow": True, "axes.spines.right": False, "figure.dpi": 150})


def stamp(fig):
    fig.text(0.99, 0.01, "SYNTHETIC DATA - ILLUSTRATIVE ONLY", ha="right", va="bottom",
             fontsize=7.5, color="#b3261e", alpha=0.9)


def save(fig, name):
    stamp(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(C, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(n_mc=4000, n_tornado=1500):
    t0 = time.time()
    R = {"label": A.DATA_LABEL}

    # ---------------- Phase 3: worked examples ----------------
    ex = run_examples()
    with open(os.path.join(T, "worked_examples.txt"), "w") as f:
        for k, r in ex.items():
            f.write(laytime_statement(r) + "\n\n")
            f.write(r.segments.drop(columns=["basis"]).to_string() + "\n\n" + "=" * 110 + "\n")
            r.segments.to_csv(os.path.join(T, f"example_{k}_segments.csv"), index=False)
    R["examples"] = {k: r.summary() for k, r in ex.items()}

    # Gantt of example C
    seg = ex["C"].segments
    fig, ax = plt.subplots(figsize=(11, 3.6))
    col = {"FULL": PAL[0], "HALF": PAL[3], "EXCLUDED": "#bdbdbd", "FULL (on demurrage)": PAL[0]}
    t_start = seg.start.min()
    for _, s in seg.iterrows():
        x0 = (s.start - t_start).total_seconds() / 3600
        y = 1 if s.phase == "LAYTIME" else 0
        ax.barh(y, s.hours, left=x0, color=col[s.treatment], edgecolor="white", linewidth=2, height=0.55)
        short = {"ULLAGE_NOT_READY": "Ullage wait", "SHIFTING_ANCH_TO_BERTH": "Shift", "BERTH_PREP": "Prep",
                 "DISCHARGE_NORMAL": "Pump", "TANK_CHANGEOVER": "Tank chg", "SHORE_BREAKDOWN": "Shore b/d",
                 "VESSEL_PUMP": "Vsl pump", "WEATHER_STORM": "Storm", "SLOW_RECEIPT_SHORE": "Slow receipt",
                 "POST_DISCHARGE": "Hoses off"}.get(s.cause, s.cause)
        if s.hours >= 1.9:
            ax.text(x0 + s.hours / 2, y, short, ha="center", va="center", fontsize=7,
                    rotation=0 if s.hours >= 3.5 else 90,
                    color="white" if s.treatment not in ("HALF", "EXCLUDED") else TXT)
    ax.set_yticks([0, 1], ["Demurrage", "Laytime"])
    ax.set_xlabel("Hours from laytime commencement (15-Jul 12:00)")
    ax.set_title("Example C - each interval classified by contractual treatment")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=PAL[0], label="Counts in full"), Patch(color=PAL[3], label="Counts at half rate"),
                       Patch(color="#bdbdbd", label="Excluded")], loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, ncol=3, fontsize=8)
    ax.set_ylim(-0.6, 1.6)
    ax.grid(axis="y", visible=False)
    save(fig, "01_example_C_timeline.png")

    # ---------------- Phase 2: dataset ----------------
    v, ev, segs = build()
    v.to_csv(os.path.join(D, "synthetic_voyages.csv"), index=False)
    ev.to_csv(os.path.join(D, "synthetic_sof_events.csv"), index=False)
    segs.to_csv(os.path.join(D, "synthetic_laytime_segments.csv"), index=False)

    # ---------------- Phase 4a: diagnostics ----------------
    k = kpis(v); k.to_csv(os.path.join(T, "kpis.csv"), index=False)
    R["kpis"] = dict(zip(k.KPI, k.Value))
    att = attribute(v, segs); att.to_csv(os.path.join(T, "attribution_long.csv"), index=False)
    years = v.fiscal_year.nunique()
    grp = att.groupby("group")[["dem_usd_prop", "dem_usd_chrono", "countable_h", "gross_h"]].sum() / years
    grp = grp[grp.index != "Baseline operations"].sort_values("dem_usd_prop", ascending=False)
    grp["share_prop_%"] = 100 * grp.dem_usd_prop / grp.dem_usd_prop.sum()
    grp["cum_%"] = grp["share_prop_%"].cumsum()
    grp["dem_inr_cr_prop"] = grp.dem_usd_prop * A.INR_PER_USD / 1e7
    grp.round(2).to_csv(os.path.join(T, "pareto_by_cause.csv"))
    R["pareto"] = grp.round(3).reset_index().to_dict("records")
    ctrl = att.groupby("controllability")[["dem_usd_prop", "countable_h"]].sum() / years
    ctrl["share_%"] = 100 * ctrl.dem_usd_prop / ctrl.dem_usd_prop.sum()
    ctrl.round(2).to_csv(os.path.join(T, "attribution_by_controllability.csv"))
    R["controllability"] = ctrl.round(3).reset_index().to_dict("records")
    cch = att[att.controllability == "Controlled"].groupby("voyage_id").countable_h.sum()
    R["CCH_mean_h_per_voyage"] = float(cch.reindex(v.voyage_id).fillna(0).mean())

    # Pareto chart (single axis; cumulative % as labels - no dual axis)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    g = grp.iloc[::-1]
    ax.barh(g.index, g.dem_inr_cr_prop, color=PAL[0], height=0.6)
    for i, (val, cum) in enumerate(zip(g.dem_inr_cr_prop, g["cum_%"])):
        ax.text(val + 0.05, i, f"₹{val:.2f} cr  (cum. {cum:.0f}%)", va="center", fontsize=8, color=TXT)
    ax.set_xlabel("Average annual demurrage attributed (INR crore, proportional method)")
    ax.set_title("Pareto of demurrage drivers")
    ax.set_xlim(0, g.dem_inr_cr_prop.max() * 1.45)
    ax.grid(axis="y", visible=False)
    save(fig, "02_pareto.png")

    # Chronological vs proportional
    fig, ax = plt.subplots(figsize=(9, 4.4))
    idx = np.arange(len(grp)); w = 0.38
    ax.bar(idx - w / 2, grp.dem_usd_prop * A.INR_PER_USD / 1e7, w, color=PAL[0], label="Proportional", edgecolor="white", linewidth=1.5)
    ax.bar(idx + w / 2, grp.dem_usd_chrono * A.INR_PER_USD / 1e7, w, color=PAL[1], label="Chronological", edgecolor="white", linewidth=1.5)
    lab = {"Structural (laytime < normal ops)": "Structural /\nnormal ops on\ndemurrage clock",
           "Customs & documentation": "Customs &\ndocs", "Pump/line/tank readiness": "Pump/line/\ntank readiness",
           "Shifting (contractual)": "Shifting\n(contractual)", "Slow receipt (shore)": "Slow receipt\n(shore)",
           "Port congestion": "Port\ncongestion"}
    ax.set_xticks(idx, [lab.get(x, x) for x in grp.index], fontsize=7.5)
    ax.set_ylabel("INR crore per year")
    ax.set_title("Attribution depends on method - report both")
    ax.legend(frameon=False)
    save(fig, "03_attribution_methods.png")

    # Monthly seasonality
    mon = v.groupby("month").agg(dem=("demurrage_validated_usd", "mean"), n=("voyage_id", "size"))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(mon.index, mon.dem * A.INR_PER_USD / 1e5, color=[PAL[1] if m in A.MONSOON_MONTHS else PAL[0] for m in mon.index], width=0.65)
    ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("Avg demurrage per voyage (INR lakh)")
    ax.set_title("Average demurrage per voyage by arrival month (orange = monsoon)")
    ax.grid(axis="x", visible=False)
    save(fig, "04_monthly.png")

    st = stats_tests(v)
    st["ols_demurrage_hours"]["table"].to_csv(os.path.join(T, "ols_demurrage_hours.csv"))
    st["correlation"].to_csv(os.path.join(T, "correlation.csv"))
    R["stats"] = {"monsoon": st["monsoon_vs_other_mannwhitney"], "fob_cfr": st["fob_vs_cfr_mannwhitney"],
                  "ullage_chi2_p": st["ullage_flag_vs_overrun_chi2"]["p_value"],
                  "ols_r2": st["ols_demurrage_hours"]["r2"]}

    # ---------------- Phase 4b: predictive ----------------
    P = run_predictive(v)
    for name, df in P.items():
        df.to_csv(os.path.join(T, f"pred_{name}.csv"), index=False)
    R["predictive"] = {k_: df.to_dict("records") for k_, df in P.items()}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, met in zip(axs, ["ROC_AUC", "Brier"]):
        a, b = P["A_overrun"].set_index("model")[met], P["B_overrun"].set_index("model")[met]
        idx = np.arange(len(a))
        ax.barh(idx + 0.2, a.values, 0.38, color=PAL[0], label="Stage A (pre-arrival)")
        ax.barh(idx - 0.2, b.values, 0.38, color=PAL[2], label="Stage B (at all fast)")
        ax.set_yticks(idx, [m.replace(" (train rate by purchase basis)", "") for m in a.index], fontsize=8)
        ax.set_title(f"{met.replace('_', '-')} ({'higher' if met == 'ROC_AUC' else 'lower'} is better)")
        ax.grid(axis="y", visible=False)
    axs[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Overrun classification - chronological hold-out (last 50 voyages)", fontweight="bold", color=TXT)
    save(fig, "05_predictive.png")

    # ---------------- Phase 5: simulation & optimisation ----------------
    sc = scenario_table(n_mc)
    sc.to_csv(os.path.join(T, "scenarios.csv"), index=False)
    R["scenarios"] = sc.round(4).to_dict("records")
    s = sc[sc.scenario != "S1 Baseline"]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    idx = np.arange(len(s)); w = 0.26
    for j, (col_, lab) in enumerate([("gross_time_saved_h", "Gross time saved"),
                                     ("countable_time_saved_h", "Contractually countable time saved"),
                                     ("demurrage_h_saved", "Demurrage hours avoided")]):
        ax.bar(idx + (j - 1) * w, s[col_], w, color=PAL[j], label=lab, edgecolor="white", linewidth=1.5)
    ax.set_xticks(idx, [x.replace(" ", "\n", 1) for x in s.scenario], fontsize=8)
    ax.set_ylabel("Hours per voyage (mean)")
    ax.set_title("Not every hour saved is an hour of demurrage avoided")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="x", visible=False)
    save(fig, "06_time_conversion.png")

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.bar(idx - 0.2, s["annual avoided INR cr"], 0.38, color=PAL[0], label="Demurrage avoided", edgecolor="white")
    ax.bar(idx + 0.2, s["annual opex INR cr"], 0.38, color=PAL[1], label="Additional opex", edgecolor="white")
    for i, nb in enumerate(s["annual net benefit INR cr"]):
        ax.text(i, max(s["annual avoided INR cr"].iloc[i], s["annual opex INR cr"].iloc[i]) + 0.2,
                f"Net ₹{nb:.2f} cr", ha="center", fontsize=8.5, color=TXT, fontweight="bold")
    ax.set_xticks(idx, [x.replace(" ", "\n", 1) for x in s.scenario], fontsize=8)
    ax.set_ylabel("INR crore per year (50 voyages)")
    ax.set_title("Scenario economics - avoided demurrage vs additional opex")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "07_scenario_economics.png")

    # MILP programme
    plans = programme_plans()
    incompatible = {plans[2].voyage_id, plans[7].voyage_id}
    prog, summ = milp_programme(plans, incompatible=incompatible)
    prog.to_csv(os.path.join(T, "milp_programme.csv"), index=False)
    R["milp"] = {**{k_: (float(v_) if not isinstance(v_, str) else v_) for k_, v_ in summ.items()},
                 "choices": prog.chosen.value_counts().to_dict()}

    # Single-voyage decision example (used in report / prototype screenshot)
    dec = voyage_decision(plans[0], n=600)
    dec.to_csv(os.path.join(T, "decision_example.csv"), index=False)
    R["decision_example"] = {"plan": dict(voyage=plans[0].voyage_id, cls=plans[0].vessel_class,
                                          cargo=plans[0].cargo_t, layer=plans[0].contract.layer,
                                          laytime=plans[0].contract.laytime_allowed_h,
                                          ullage_tight=plans[0].ullage_tight_flag),
                             "table": dec.round(3).to_dict("records")}

    # ---------------- Phase 6: financial ----------------
    cv = claim_validation_stream(v)
    R["claim_validation"] = cv
    bc = business_case(sc, cv)
    bc.to_csv(os.path.join(T, "business_case.csv"), index=False)
    R["business_case"] = bc.round(3).to_dict("records")
    tor = tornado(n_tornado)
    tor.to_csv(os.path.join(T, "tornado.csv"), index=False)
    R["tornado"] = tor.round(3).to_dict("records")

    fig, ax = plt.subplots(figsize=(9, 4.2))
    tt = tor.iloc[::-1]
    base = tt.base.iloc[0]
    ax.barh(tt.driver, tt.high_case - base, left=base, color=PAL[0], height=0.55, label="Favourable")
    ax.barh(tt.driver, tt.low_case - base, left=base, color=PAL[1], height=0.55, label="Adverse")
    ax.axvline(base, color=TXT, linewidth=1)
    for i, (lo, hi) in enumerate(zip(tt.low_case, tt.high_case)):
        ax.text(lo - 0.08, i, f"{lo:.1f}", ha="right", va="center", fontsize=8, color=TXT)
        ax.text(hi + 0.08, i, f"{hi:.1f}", ha="left", va="center", fontsize=8, color=TXT)
    ax.set_xlabel(f"S5 annual net prevention benefit (INR crore); base = {base:.2f}")
    ax.set_title("Sensitivity (one-at-a-time)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(tt.low_case.min() - 1.2, tt.high_case.max() + 1.2)
    save(fig, "08_tornado.png")

    fig, ax = plt.subplots(figsize=(9, 4))
    idx = np.arange(len(bc)); w = 0.26
    ax.bar(idx - w, bc["Prevention savings (INR cr/yr)"], w, color=PAL[0], label="Prevention savings", edgecolor="white")
    ax.bar(idx, bc["Claim-validation savings (INR cr/yr)"], w, color=PAL[2], label="Claim-validation savings", edgecolor="white")
    ax.bar(idx + w, bc["Additional opex (INR cr/yr)"], w, color=PAL[1], label="Additional opex", edgecolor="white")
    for i, r in bc.iterrows():
        ax.text(i, max(r["Prevention savings (INR cr/yr)"], r["Additional opex (INR cr/yr)"]) + 0.35,
                (f"Net ₹{r['Net annual benefit (INR cr)']:.1f} cr/yr\npayback {r['Payback (years)']:.1f} y"
                 if r['Net annual benefit (INR cr)'] > 0 else f"Net −₹{abs(r['Net annual benefit (INR cr)']):.1f} cr/yr\nno payback"),
                ha="center", fontsize=8.5, color=TXT)
    ax.set_xticks(idx, bc.Case)
    ax.set_ylabel("INR crore per year")
    ax.set_title("Business case - three cases (S5 integrated + decision-support system)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_ylim(0, bc["Prevention savings (INR cr/yr)"].max() * 1.45)
    ax.grid(axis="x", visible=False)
    save(fig, "09_business_case.png")

    with open(os.path.join(ROOT, "outputs/results.json"), "w") as f:
        json.dump(R, f, indent=1, default=str)
    print(f"Done in {time.time() - t0:.0f}s")
    return R


if __name__ == "__main__":
    main()
