"""Reproduce the three enhancement analyses:  python3 run_enhancements.py
(ullage optimiser, discharge-rate calculator + pre-arrival screen, demurrage avoidance simulator)"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_all import PAL, TXT, TXT2, GRID, save, C, T  # shared chart style and folders
from src import assumptions as A
from src.ullage_optimizer import demo_case, optimise, greedy_baseline, GRADE_NAME
from src.discharge_rate import calculate, RateInputs, Pipeline, Crude, screen_dataset, pipeline_capacity_tph
from src.avoidance import voyage_simulator, fleet_levers, marginal_curves
from app.app_core import make_plan

ROOT = os.path.dirname(os.path.abspath(__file__))


def main(n_fleet=3000, n_curve=2000):
    R = {"label": A.DATA_LABEL}

    # ---------------- 1. Ullage optimiser ----------------
    case = demo_case()
    g, o = greedy_baseline(case), optimise(case)
    o["alloc"].to_csv(os.path.join(T, "ullage_milp_allocation.csv"), index=False)
    g["alloc"].to_csv(os.path.join(T, "ullage_greedy_allocation.csv"), index=False)
    cmp = pd.DataFrame([{"Plan": "Greedy (FIFO, most-ullage first)", **g["summary"]},
                        {"Plan": "Ullage MILP", **o["summary"]}])
    cmp.to_csv(os.path.join(T, "ullage_comparison.csv"), index=False)
    R["ullage"] = dict(status=o["status"], comparison=cmp.to_dict("records"),
                       designation=o["designation"], milp_alloc=o["alloc"].to_dict("records"),
                       greedy_alloc=g["alloc"].astype(object).where(g["alloc"].notna(), None).to_dict("records"))

    fig, axs = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True, sharey=True)
    days = np.arange(case.days)
    for ax, tk in zip(axs.ravel(), case.tanks):
        ax.axhline(tk.cap_t / 1000, color=TXT2, linewidth=0.8, linestyle="--")
        ax.plot(days, g["inventory"][tk.id] / 1000, color=PAL[1], linewidth=2, label="Greedy")
        ax.plot(days, o["inventory"][tk.id] / 1000, color=PAL[0], linewidth=2, label="Ullage MILP")
        if tk.maint_days:
            ax.axvspan(min(tk.maint_days) - 0.5, max(tk.maint_days) + 0.5, color=GRID, alpha=0.9)
        des = o["designation"][tk.id]
        ax.set_title(f"{tk.id} · {des}", fontsize=10)
        for pc in case.parcels:
            ax.axvline(pc.arrival_day, color=PAL[3], linewidth=0.8, alpha=0.6)
    for ax in axs[:, 0]:
        ax.set_ylabel("Inventory (kt)")
    for ax in axs[1, :]:
        ax.set_xlabel("Day")
    axs[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Tank inventory: MILP keeps the cleaned tank (T8) for the heavy-sour parcel; greedy fills it with light sweet",
                 fontweight="bold", color=TXT, fontsize=11)
    fig.text(0.01, 0.01, "Dashed = capacity · yellow lines = vessel arrivals · grey band = cleaning", fontsize=8, color=TXT2)
    save(fig, "10_ullage_inventory.png")

    # ---------------- 2. Discharge-rate calculator ----------------
    ex = calculate(RateInputs())
    ex["chain"].to_csv(os.path.join(T, "discharge_rate_example.csv"), index=False)
    R["rate_example"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                         for k, v in ex.items() if k not in ("chain", "pipeline")}
    R["rate_example"]["pipeline"] = {k: float(v) for k, v in ex["pipeline"].items()}
    # sensitivity of pipeline capacity to manifold pressure and viscosity
    sens = []
    for bar in [5, 6, 7, 8, 10]:
        for cst in [5, 12, 30]:
            sens.append(dict(max_manifold_bar=bar, viscosity_cst=cst,
                             tph=pipeline_capacity_tph(Pipeline(max_manifold_pressure_bar=bar), Crude(viscosity_cst=cst))["tph"]))
    pd.DataFrame(sens).to_csv(os.path.join(T, "pipeline_capacity_sensitivity.csv"), index=False)
    R["pipeline_sens"] = sens

    v = pd.read_csv(os.path.join(ROOT, "data/synthetic_voyages.csv"))
    scr = screen_dataset(v)
    scr["ratio"] = (scr.required_tph / scr.achievable_tph).clip(upper=5.0)  # inf = laytime gone before berthing
    scr.to_csv(os.path.join(T, "discharge_rate_screen.csv"), index=False)
    te = scr[scr.test_set]
    flag = te.status.ne("FEASIBLE")
    R["screen"] = dict(
        share_flagged_all=float(scr.status.ne("FEASIBLE").mean()),
        share_not_achievable_all=float(scr.status.eq("NOT ACHIEVABLE").mean()),
        test_n=int(len(te)), test_auc_ratio=float(roc_auc_score(te.actual_overrun, te.ratio)),
        test_auc_pred_hours=float(roc_auc_score(te.actual_overrun, te.predicted_overrun_h)),
        test_precision=float((flag & te.actual_overrun.eq(1)).sum() / flag.sum()),
        test_recall=float((flag & te.actual_overrun.eq(1)).sum() / te.actual_overrun.sum()),
        corr_pred_actual_h=float(np.corrcoef(te.predicted_overrun_h, te.actual_demurrage_h)[0, 1]),
        bottleneck_counts=scr.bottleneck.value_counts().to_dict())

    ch = ex["chain"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    cols = [PAL[1] if b else "#b8b8b8" for b in ch.Bottleneck]
    ax.barh(ch.Link, ch["Capacity (t/h)"], color=cols, height=0.5)
    ax.axvline(ex["required_tph"], color=PAL[0], linewidth=2)
    ax.text(ex["required_tph"] + 40, 2.35, f"Required {ex['required_tph']:,.0f} t/h", color=PAL[0], fontsize=9, va="center")
    for i, val in enumerate(ch["Capacity (t/h)"]):
        ax.text(val - 60, i, f"{val:,.0f}", ha="right", va="center", fontsize=9, color="white")
    ax.set_xlabel("t/h")
    ax.set_title(f"95 kt Aframax, 36 h laytime: required rate exceeds the vessel's pumps by {ex['extra_capacity_needed_tph']:,.0f} t/h")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(ch["Capacity (t/h)"].max(), ex["required_tph"]) * 1.25)
    save(fig, "11_discharge_rate_chain.png")

    # ---------------- 3. Demurrage avoidance simulator ----------------
    plan = make_plan(ullage_tight=True)
    vs = voyage_simulator(plan, n=1000)
    vs.to_csv(os.path.join(T, "avoidance_voyage.csv"), index=False)
    R["avoid_voyage"] = dict(table=vs.round(3).to_dict("records"), interaction_inr=float(vs.attrs["interaction_inr"]))
    fl = fleet_levers(n=n_fleet)
    fl.to_csv(os.path.join(T, "avoidance_fleet.csv"), index=False)
    R["avoid_fleet"] = dict(table=fl.round(4).to_dict("records"), baseline_p=float(fl.attrs["baseline_p"]),
                            baseline_e_dem_usd=float(fl.attrs["baseline_e_dem_usd"]))
    mc = marginal_curves(n=n_curve)
    for k, d in mc.items():
        d.to_csv(os.path.join(T, f"marginal_{k}.csv"), index=False)
    R["marginal"] = {k: d.round(3).to_dict("records") for k, d in mc.items()}

    fig, ax = plt.subplots(figsize=(9, 3.8))
    f2 = fl.iloc[::-1]
    colors = [PAL[0] if "All" not in w else PAL[2] for w in f2["What if"]]
    ax.barh(f2["What if"], f2["Net ₹ crore / year"], color=colors, height=0.55)
    for i, (val, pv) in enumerate(zip(f2["Net ₹ crore / year"], f2["P(demurrage)"])):
        ax.text(val + 0.1, i, f"₹{val:.2f} cr/yr · P(dem) {pv:.0%}", va="center", fontsize=8.5, color=TXT)
    ax.set_xlabel("Net demurrage avoided after lever cost (INR crore per year, 50 calls)")
    ax.set_title(f"What-if levers vs baseline P(demurrage) {fl.attrs['baseline_p']:.0%} · berth window is an upper bound")
    ax.set_xlim(0, f2["Net ₹ crore / year"].max() * 1.45)
    ax.grid(axis="y", visible=False)
    save(fig, "12_avoidance_fleet.png")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    u, s = mc["ullage"], mc["shore"]
    axs[0].plot(u.hours, u.avoided_lakh_per_voyage, color=PAL[0], marker="o", linewidth=2)
    axs[0].plot(u.hours, u.hours * 0.15, color=TXT2, linestyle="--", linewidth=1)
    axs[0].text(u.hours.iloc[-1], u.hours.iloc[-1] * 0.15 + 0.3, "cost ₹0.15 lakh/h", ha="right", fontsize=8, color=TXT2)
    axs[0].set_xlabel("Hours earlier that ullage is ready")
    axs[0].set_ylabel("Avoided demurrage (₹ lakh / voyage)")
    axs[0].set_title("Ullage readiness")
    axs[1].plot(s.tph, s.avoided_lakh_per_voyage, color=PAL[0], marker="o", linewidth=2)
    axs[1].plot(s.tph, s.tph / 100 * 0.25, color=TXT2, linestyle="--", linewidth=1)
    axs[1].text(s.tph.iloc[-1], s.tph.iloc[-1] / 100 * 0.25 - 0.6, "cost ₹0.25 lakh per 100 t/h", ha="right", fontsize=8, color=TXT2)
    axs[1].set_xlabel("Extra shore receipt (t/h)")
    axs[1].set_title("Shore receiving rate")
    fig.suptitle("Diminishing returns: each extra hour / t/h is worth less", fontweight="bold", color=TXT)
    save(fig, "13_marginal_value.png")

    with open(os.path.join(ROOT, "outputs/enhancements.json"), "w") as f:
        json.dump(R, f, indent=1, default=str)
    return R


if __name__ == "__main__":
    R = main()
    print(json.dumps({k: R[k] for k in ("screen",)}, indent=1, default=str))
    print(pd.DataFrame(R["ullage"]["comparison"]))
