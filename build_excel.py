"""Build the Excel deliverables: data architecture template and auditable financial model.
Run after run_all.py:   python3 build_excel.py"""
import json
import os
import sys

import pandas as pd
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import assumptions as A
from src.laytime_engine import CAUSES

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "outputs")
F = "Arial"
HDR = PatternFill("solid", fgColor="1F3864")
YEL = PatternFill("solid", fgColor="FFFF00")
EX = PatternFill("solid", fgColor="E2EFDA")
RED = PatternFill("solid", fgColor="FCE4E4")
thin = Side(style="thin", color="BFBFBF")
BOX = Border(left=thin, right=thin, top=thin, bottom=thin)


def header(ws, row, cols, widths=None):
    for j, c in enumerate(cols, 1):
        cell = ws.cell(row=row, column=j, value=c)
        cell.font = Font(name=F, bold=True, color="FFFFFF", size=10)
        cell.fill = HDR
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        cell.border = BOX
    if widths:
        for j, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(j)].width = w


def body(ws, r0, rows, wrap=True):
    for i, row in enumerate(rows):
        for j, v in enumerate(row, 1):
            c = ws.cell(row=r0 + i, column=j, value=v)
            c.font = Font(name=F, size=9)
            c.alignment = Alignment(wrap_text=wrap, vertical="top")
            c.border = BOX


def banner(ws, text, cols=8):
    ws.cell(row=1, column=1, value=text).font = Font(name=F, bold=True, size=13, color="1F3864")
    ws.cell(row=2, column=1, value=A.DATA_LABEL + " - template structure is real; all example values are synthetic."
            ).font = Font(name=F, bold=True, size=9, color="C00000")


# ------------------------------------------------------------------------------------
# DATA DICTIONARY (field, section, description, type, unit, source, priority, validation, missing)
# ------------------------------------------------------------------------------------
DD = [
 ("voyage_id","A Vessel","Unique voyage key (refinery receipt no.)","Text","-","Marine dept register","Essential","Unique, non-blank","Reject row"),
 ("vessel_id / IMO","A Vessel","IMO number (anonymise in report)","Text","-","Q88 / agent","Essential","7-digit IMO","Reject row"),
 ("vessel_type","A Vessel","Aframax / Suezmax / LR2 etc.","List","-","Q88","Essential","In list","Derive from DWT"),
 ("dwt_t","A Vessel","Summer deadweight","Number","t","Q88","Desirable","40,000-200,000","Leave blank; not used in engine"),
 ("cargo_t","A Vessel","Bill of lading quantity","Number","t","B/L, receipt docs","Essential","> 0 and ≤ DWT","Reject row"),
 ("load_port","A Vessel","Loading port","Text","-","B/L","Desirable","Non-blank","'Unknown'"),
 ("purchase_basis","A Vessel","FOB (refinery charters) or CFR/DES","List","-","Crude procurement","Essential","FOB/CFR/DES","Must be filled - decides contract layer"),
 ("contract_layer","C Contract","CHARTER_PARTY or SALE_CONTRACT","List","-","Derived from basis","Essential","Consistent with basis","Derive"),
 ("contract_discharge_rate_tph","A Vessel","Pumping warranty / rate obligation","Number","t/h","CP / GT&C","Essential","> 0","Use clause default (24 h)"),
 ("demurrage_rate_usd_day","A Vessel","Demurrage rate per day pro rata","Number","USD/day","CP / GT&C","Essential","> 0","Reject row"),
 ("original_eta / revised_eta","B Voyage","ETA at nomination and latest revision","Datetime","local","Agent ETA notices","Desirable","Revised ≥ original - 10 d","Leave blank; exclude from Stage A model"),
 ("actual_arrival","B Voyage","Arrived customary anchorage","Datetime","local","SOF","Essential","≤ NOR tendered (else flag)","Reject row"),
 ("weather / sea state","B Voyage","Berthing or discharge suspended for weather","Interval","h","SOF, port log","Essential","Within call window","Record as WAITING_OTHER + flag"),
 ("queue_position / berth_occupied","B Voyage","Vessels ahead / berth occupied on arrival","Number/Bool","-","Port / agent line-up","Desirable","≥ 0","Infer from SOF waiting remarks"),
 ("nor_tendered","C Contract","NOR tendered (time on NOR document)","Datetime","local","NOR, SOF","Essential","≥ arrival","Reject row"),
 ("nor_accepted","C Contract","NOR accepted / acknowledged","Datetime","local","NOR copy","Desirable","≥ tendered","Leave blank"),
 ("free_pratique","C Contract","Free pratique granted","Datetime","local","SOF / port health","Essential","-","Flag ambiguity"),
 ("nor_tender_window","C Contract","Office-hours restriction for NOR tender","Text","hh-hh","CP rider / GT&C","Essential","-","Assume any time + flag"),
 ("laytime_allowed_h","C Contract","Laytime at discharge (for reversible CP: 72 h less load-port use)","Number","h","CP, load-port laytime stmt","Essential","0-120","Reject row"),
 ("notice_period_h","C Contract","Notice time after NOR","Number","h","CP / GT&C","Essential","0-24","Clause default 6 h"),
 ("exception clauses","C Contract","Half-rate, excluded causes, shifting, WIBON/WIPON etc.","Config","-","Executed CP + riders","Essential","Mapped to engine config","Legal review"),
 ("all_fast","D Berthing","All fast at berth","Datetime","local","SOF","Essential","> arrival","Reject row"),
 ("shifting interval","D Berthing","Anchor aweigh → all fast","Interval","h","SOF","Essential","0-8 h","Estimate 2-4 h + flag"),
 ("port_restrictions","D Berthing","Tidal / daylight / draft windows","Text","-","Port notices","Desirable","-","Blank"),
 ("ullage_available_t","E Refinery","Ullage in compatible tanks at NOR","Number","t","Tank farm / OM&S logs","Difficult","≥ 0","Flag; use 'ullage wait' interval only"),
 ("tank_readiness / receiving tanks","E Refinery","Tanks lined up, number of tanks used","Number","-","OM&S logs","Difficult","1-8","Estimate from cargo/tank size"),
 ("pipeline availability","E Refinery","Line clear / pressure limit","Bool/Text","-","Operations log","Desirable","-","Blank"),
 ("shore_boosters_deployed","E Refinery","Number of shore booster pumps run","Number","-","Operations log","Desirable","0-n","Blank"),
 ("shore_pressure_restricted","E Refinery","Shore imposed rate/pressure limit","Bool","-","SOF remarks, pumping log","Essential","Y/N","Assume N + flag"),
 ("manifold_pressure_log","E Refinery","Vessel manifold pressure hourly","File/Bool","psi","Vessel pumping log","Essential (claims)","Present Y/N","Warranty deduction not applied"),
 ("planned_rate_tph / actual_rate_tph","E Refinery","Planned vs achieved discharge rate","Number","t/h","Plan, SOF","Essential","500-10,000","Compute from times"),
 ("discharge_commenced / completed","F Discharge","Start and end of pumping","Datetime","local","SOF","Essential","Commenced < completed","Reject row"),
 ("hoses_disconnected","F Discharge","Laytime end (typical clause)","Datetime","local","SOF","Essential","≥ completed","Reject row"),
 ("SOF interval: cause,start,end","F Discharge","Every stoppage / waiting period with cause code","Interval","h","SOF, port log, ops log","Essential","Within call; cause in code list","Code WAITING_OTHER + flag"),
 ("demurrage_claimed_usd","G Financial","Amount claimed by owner/seller","Number","USD","Claim file","Essential","≥ 0","Blank (no comparison)"),
 ("claim_submitted","G Financial","Date full claim + documents received","Date","-","Claim file","Essential","-","Time-bar check not run"),
 ("demurrage_settled_usd","G Financial","Amount finally paid","Number","USD","Finance / SAP","Essential","≥ 0","Blank"),
 ("settlement_basis","G Financial","Agreed / compromise / disputed","List","-","Claim file","Desirable","In list","Blank"),
 ("cost data (power, manpower, inventory carrying)","G Financial","Unit costs of interventions","Number","INR","Operations, finance","Essential (business case)","> 0","Use assumption register + sensitivity"),
]

VAL_RULES = [
 ("R1", "Chronology", "arrival ≤ NOR ≤ all fast ≤ discharge commenced < completed ≤ hoses disconnected", "Error - reject or correct"),
 ("R2", "NOR before arrival", "nor_tendered < actual_arrival", "AMBIGUITY flag (invalid NOR)"),
 ("R3", "Interval inside call", "every SOF interval within [arrival, hoses disconnected]", "Clip + warning"),
 ("R4", "Overlaps", "overlapping intervals allowed; engine applies precedence; shore/vessel overlap flagged", "Flag for review"),
 ("R5", "Quantity", "0 < cargo_t ≤ DWT", "Error"),
 ("R6", "Rate plausibility", "actual_rate = cargo / pumping hours between 500 and 10,000 t/h", "Warning"),
 ("R7", "Laytime", "0 < laytime_allowed_h ≤ 120; reversible CP: load + discharge ≤ total", "Error"),
 ("R8", "Contract layer", "FOB → CHARTER_PARTY; CFR/DES → SALE_CONTRACT", "Error"),
 ("R9", "Cause codes", "cause in controlled code list (sheet Cause_Codes)", "Error"),
 ("R10", "Unexplained time", "gross elapsed − sum of coded intervals − baseline phases > 2 h", "Warning: code as WAITING_OTHER"),
 ("R11", "Claim reconciliation", "|claimed − engine| > 5% → review list", "Review"),
 ("R12", "Time bar", "claim_submitted > completion + time-bar days", "Flag"),
 ("R13", "Data label", "every row labelled ACTUAL / ESTIMATED / SYNTHETIC", "Error if blank"),
]

PROCESS = [
 ("1", "Agree data-sharing & anonymisation", "Marine mgr + capstone guide", "NDA / anonymised vessel and supplier names"),
 ("2", "Extract voyage register (36 months)", "Marine dept", "Voyage list, B/L qty, basis FOB/CFR"),
 ("3", "Collect SOF + NOR + laytime statements", "Marine dept / shipping agent", "PDF SOFs → key timestamps + coded intervals"),
 ("4", "Collect contract clauses", "Crude procurement / chartering", "CP + riders (FOB); GT&C laytime/demurrage clauses (CFR)"),
 ("5", "Collect claims & settlements", "Finance / procurement", "Claimed, settled, dates, dispute notes"),
 ("6", "Collect operations data", "OM&S / tank farm / control room", "Ullage at NOR, tanks used, boosters, shore restrictions"),
 ("7", "Code intervals & validate", "Analyst", "Apply cause codes, run validation rules R1-R13"),
 ("8", "Run engine & reconcile vs settled", "Analyst + chartering reviewer", "Variance list; resolve ambiguity flags"),
 ("9", "Fit simulator parameters", "Analyst", "Replace assumptions.py with fitted distributions"),
 ("10", "Re-run diagnostics, prediction, scenarios", "Analyst", "run_all.py on real data"),
]


def build_template(v: pd.DataFrame):
    wb = Workbook()
    ws = wb.active; ws.title = "README"
    banner(ws, "Crude Receipt Demurrage - Data Collection Template & Data Dictionary")
    lines = [
        "PURPOSE: standard structure for collecting voyage, SOF, contract, operations and claim data so that the",
        "laytime engine and simulator can be re-run on ACTUAL refinery data.",
        "",
        "HOW TO USE",
        "1. Voyage_Template: one row per discharge call. Fill YELLOW cells. Row 5 (green) is a worked example - overwrite or delete.",
        "2. SOF_Intervals: one row per waiting period / stoppage with a cause code from Cause_Codes.",
        "3. Contract_Config: one row per voyage - the clause settings the engine needs.",
        "4. Run Validation_Rules before analysis. Label every row ACTUAL / ESTIMATED / SYNTHETIC.",
        "5. Export sheets to CSV and replace data/synthetic_*.csv; re-run run_all.py.",
        "",
        "PRIORITY KEY (Data_Dictionary): Essential = engine cannot run without it; Desirable = improves models;",
        "Difficult = valuable but usually not recorded digitally - start capturing prospectively.",
        "",
        "Synthetic_Sample holds the 150-voyage SYNTHETIC dataset used in the capstone. It is NOT refinery data.",
    ]
    for i, t in enumerate(lines, 4):
        ws.cell(row=i, column=1, value=t).font = Font(name=F, size=10, bold=t.isupper() and len(t) < 30)
    ws.column_dimensions["A"].width = 120

    ws = wb.create_sheet("Data_Dictionary")
    banner(ws, "Data dictionary")
    header(ws, 4, ["Field", "Section", "Description", "Type", "Unit", "Source document", "Priority",
                   "Validation", "Missing-data treatment"], [30, 13, 46, 10, 9, 26, 14, 26, 32])
    body(ws, 5, DD)
    for i, r in enumerate(DD, 5):
        ws.cell(row=i, column=7).fill = {"Essential": PatternFill("solid", fgColor="DDEBF7"),
                                         "Difficult": RED}.get(r[6].split(" ")[0], PatternFill())
    ws.freeze_panes = "A5"

    ws = wb.create_sheet("Voyage_Template")
    banner(ws, "Voyage template - one row per discharge call")
    cols = ["data_label", "voyage_id", "vessel_imo", "vessel_type", "cargo_t", "purchase_basis",
            "demurrage_rate_usd_day", "laytime_allowed_h", "actual_arrival", "nor_tendered",
            "free_pratique", "all_fast", "discharge_commenced", "discharge_completed",
            "hoses_disconnected", "shore_pressure_restricted", "manifold_pressure_log",
            "ullage_available_t_at_NOR", "receiving_tanks", "boosters_deployed",
            "demurrage_claimed_usd", "claim_submitted", "demurrage_settled_usd",
            "anchorage_wait_h (calc)", "pumping_h (calc)", "turnaround_h (calc)", "actual_rate_tph (calc)"]
    header(ws, 4, cols, [12] + [15] * (len(cols) - 1))
    ex = ["SYNTHETIC", "EX-C", "9xxxxxx", "Aframax", 95000, "FOB", 48000, 36,
          pd.Timestamp("2025-07-14 19:00"), pd.Timestamp("2025-07-14 20:00"), pd.Timestamp("2025-07-14 21:00"),
          pd.Timestamp("2025-07-16 00:30"), pd.Timestamp("2025-07-16 03:30"), pd.Timestamp("2025-07-17 17:30"),
          pd.Timestamp("2025-07-17 19:30"), "Y", "N", 60000, 3, 1, 35000, pd.Timestamp("2025-08-20"), None]
    for r in range(5, 206):
        for j in range(1, 24):
            c = ws.cell(row=r, column=j)
            c.font = Font(name=F, size=9, color="0000FF")
            c.fill = EX if r == 5 else YEL
            c.border = BOX
            if j in (9, 10, 11, 12, 13, 14, 15, 22):
                c.number_format = "dd-mmm-yyyy hh:mm"
        if r == 5:
            for j, val in enumerate(ex, 1):
                ws.cell(row=r, column=j, value=val)
        for j, f in zip(range(24, 28), [f'=IF(OR(I{r}="",L{r}=""),"",(L{r}-I{r})*24)',
                                        f'=IF(OR(M{r}="",N{r}=""),"",(N{r}-M{r})*24)',
                                        f'=IF(OR(I{r}="",O{r}=""),"",(O{r}-I{r})*24)',
                                        f'=IF(OR(E{r}="",Y{r}="",Y{r}=0),"",E{r}/Y{r})']):
            c = ws.cell(row=r, column=j, value=f)
            c.font = Font(name=F, size=9); c.number_format = "0.0"; c.border = BOX
    for rng, opts in [("A5:A205", "ACTUAL,ESTIMATED,SYNTHETIC"), ("D5:D205", "Aframax,Suezmax,LR2,VLCC,Other"),
                      ("F5:F205", "FOB,CFR,DES"), ("P5:Q205", "Y,N")]:
        dv = DataValidation(type="list", formula1=f'"{opts}"', allow_blank=True); ws.add_data_validation(dv); dv.add(rng)
    ws.freeze_panes = "C5"
    ws.cell(row=3, column=1, value="Yellow = enter data (blue text). Green row 5 = example. Grey-header columns X:AA calculate automatically."
            ).font = Font(name=F, size=9, italic=True)

    ws = wb.create_sheet("SOF_Intervals")
    banner(ws, "SOF intervals - one row per waiting period or stoppage")
    header(ws, 4, ["data_label", "voyage_id", "cause_code", "start", "end", "hours (calc)", "remark (SOF wording)", "source doc"],
           [12, 12, 26, 18, 18, 11, 40, 18])
    exrows = [("SYNTHETIC", "EX-C", "ULLAGE_NOT_READY", pd.Timestamp("2025-07-15 06:00"), pd.Timestamp("2025-07-15 22:00"), "Vessel held at anchorage - shore tanks not ready", "SOF p.1"),
              ("SYNTHETIC", "EX-C", "SHORE_BREAKDOWN", pd.Timestamp("2025-07-16 14:00"), pd.Timestamp("2025-07-16 18:00"), "Stopped - shore booster trip", "SOF p.2")]
    for r in range(5, 1006):
        for j in range(1, 9):
            c = ws.cell(row=r, column=j); c.border = BOX
            c.font = Font(name=F, size=9, color="0000FF" if j != 6 else "000000")
            if j != 6:
                c.fill = EX if r in (5, 6) else YEL
            if j in (4, 5):
                c.number_format = "dd-mmm-yyyy hh:mm"
        if r in (5, 6):
            row = exrows[r - 5]
            for j, val in zip([1, 2, 3, 4, 5, 7, 8], row):
                ws.cell(row=r, column=j, value=val)
        ws.cell(row=r, column=6, value=f'=IF(OR(D{r}="",E{r}=""),"",(E{r}-D{r})*24)').number_format = "0.00"
    dv = DataValidation(type="list", formula1="=Cause_Codes!$A$5:$A$20", allow_blank=True)
    ws.add_data_validation(dv); dv.add("C5:C1005")
    ws.freeze_panes = "A5"

    ws = wb.create_sheet("Cause_Codes")
    banner(ws, "Controlled cause-code list")
    header(ws, 4, ["cause_code", "side", "controllability", "description"], [26, 12, 14, 60])
    body(ws, 5, [(k, *v) for k, v in CAUSES.items()])

    ws = wb.create_sheet("Contract_Config")
    banner(ws, "Contract configuration per voyage (maps executed clause wording to engine settings)")
    cc = ["voyage_id", "layer", "form / clause ref", "laytime_allowed_h", "notice_period_h", "commence_rule",
          "nor_tender_window", "nor_requires_free_pratique", "half_rate_causes", "vessel_fault_causes",
          "exclude_shifting", "shifting_on_demurrage", "pumping_warranty_h", "time_bar_days", "despatch_rate_usd_day",
          "reviewer / date"]
    header(ws, 4, cc, [12, 16, 26, 10, 10, 26, 12, 12, 34, 24, 10, 12, 10, 10, 10, 16])
    body(ws, 5, [["EX-C", "CHARTER_PARTY", "ASBATANKVOY Pt II cl.7-9 + rider 12", 36, 6, "EARLIER_OF_NOTICE_OR_ALLFAST",
                  "06-18", "N", "WEATHER_STORM,STRIKE,SHORE_BREAKDOWN", "VESSEL_PUMP,VESSEL_OTHER", "Y", "COUNT", 24, 90, 0,
                  "(pending legal review)"],
                 ["EX-B", "SALE_CONTRACT", "Seller GT&C laytime section", 36, 6, "EARLIER_OF_NOTICE_OR_ALLFAST",
                  "any", "N", "WEATHER_STORM,STRIKE,SHORE_BREAKDOWN", "VESSEL_PUMP,VESSEL_OTHER", "Y", "COUNT", 24, 90, 0,
                  "(pending legal review)"]])
    for r in (5, 6):
        for j in range(1, 17):
            ws.cell(row=r, column=j).fill = EX

    ws = wb.create_sheet("Validation_Rules")
    banner(ws, "Data-quality validation rules")
    header(ws, 4, ["Rule", "Check", "Logic", "Action"], [6, 22, 80, 30]); body(ws, 5, VAL_RULES)

    ws = wb.create_sheet("Collection_Process")
    banner(ws, "Data-collection process (to replace synthetic data)")
    header(ws, 4, ["Step", "Activity", "Owner", "Output"], [6, 40, 30, 60]); body(ws, 5, PROCESS)

    ws = wb.create_sheet("Synthetic_Sample")
    ws.cell(row=1, column=1, value=A.DATA_LABEL).font = Font(name=F, bold=True, color="C00000", size=12)
    vv = v.copy()
    for c in vv.columns:
        if pd.api.types.is_datetime64_any_dtype(vv[c]):
            vv[c] = vv[c].dt.strftime("%Y-%m-%d %H:%M")
    header(ws, 3, list(vv.columns), [14] * len(vv.columns))
    for i, row in enumerate(vv.itertuples(index=False), 4):
        for j, val in enumerate(row, 1):
            c = ws.cell(row=i, column=j, value=(None if pd.isna(val) else (val.item() if hasattr(val, "item") else val)))
            c.font = Font(name=F, size=8)
    ws.freeze_panes = "C4"
    path = os.path.join(OUT, "Data_Architecture_and_Collection_Template.xlsx")
    wb.save(path)
    return path


# ------------------------------------------------------------------------------------
# FINANCIAL MODEL (formula-driven)
# ------------------------------------------------------------------------------------
def build_financial(R):
    wb = Workbook()
    ws = wb.active; ws.title = "Inputs"
    banner(ws, "Financial model - inputs (blue = hardcoded input; yellow = key assumption)")
    sc = {s["scenario"]: s for s in R["scenarios"]}
    cv = R["claim_validation"]
    years = 3
    inputs = [
        ("FX", "INR per USD", A.INR_PER_USD, "Assumption - planning rate", "0.00"),
        ("VOY", "Voyages per year (base)", A.VOYAGES_PER_YEAR_BASE, "Assumption - jetty receipts", "0"),
        ("E1", "S1 baseline expected demurrage (USD/voyage)", sc["S1 Baseline"]["E[demurrage] USD/voyage"], "Monte Carlo output, run_all.py (n=4000)", "#,##0"),
        ("E5", "S5 integrated expected demurrage (USD/voyage)", sc["S5 Integrated"]["E[demurrage] USD/voyage"], "Monte Carlo output, run_all.py (n=4000)", "#,##0"),
        ("OVC", "Over-claim identified (INR/yr, synthetic)", cv["overclaim_inr_pa"], "Engine vs synthetic claims, 3-yr avg", "#,##0"),
        ("TBR", "Claims outside time bar (INR/yr, synthetic)", cv["timebar_inr_pa"], "Engine time-bar check, 3-yr avg", "#,##0"),
        ("CPV", "Intervention cost per voyage (INR)", A.INTERVENTION_COSTS["S5 Integrated"]["per_voyage"], "Assumption: ullage 3.5 lakh + booster 1.5 lakh", "#,##0"),
        ("CFX", "Intervention fixed cost (INR/yr)", A.INTERVENTION_COSTS["S5 Integrated"]["annual_fixed"], "Assumption: coordination cell 60 lakh + booster O&M 15 lakh", "#,##0"),
        ("CCX", "Intervention capex (INR)", A.INTERVENTION_COSTS["S5 Integrated"]["capex"], "Assumption: booster/line modification", "#,##0"),
        ("DCX", "DSS capex (INR)", A.DSS_CAPEX_INR, "Assumption: build + integration + digitisation", "#,##0"),
        ("DOX", "DSS opex (INR/yr)", A.DSS_ANNUAL_OPEX_INR, "Assumption", "#,##0"),
        ("DR", "Discount rate", A.DISCOUNT_RATE, "Assumption", "0.0%"),
    ]
    header(ws, 4, ["Key", "Input", "Value", "Basis / source"], [8, 48, 18, 58])
    ref = {}
    for i, (k, lab, val, src, fmt) in enumerate(inputs, 5):
        ws.cell(row=i, column=1, value=k).font = Font(name=F, size=9)
        ws.cell(row=i, column=2, value=lab).font = Font(name=F, size=9)
        c = ws.cell(row=i, column=3, value=float(val)); c.font = Font(name=F, size=9, color="0000FF"); c.number_format = fmt
        c.fill = YEL
        ws.cell(row=i, column=4, value=src).font = Font(name=F, size=9, italic=True)
        ref[k] = f"Inputs!$C${i}"

    ws2 = wb.create_sheet("Cases")
    banner(ws2, "Business case - three cases (all values are formulas on Inputs)")
    cases = [("Conservative", 0.5, 1.3, 0.5, 0.0, 40), ("Base", 1.0, 1.0, A.CLAIM_VALIDATION_CAPTURE, 0.5, 50),
             ("Optimistic", 1.0, 0.8, 0.85, 0.8, 60)]
    ws2.cell(row=4, column=1, value="Case levers (blue = input)").font = Font(name=F, bold=True)
    header(ws2, 5, ["Lever", "Conservative", "Base", "Optimistic", "Meaning"], [44, 16, 16, 16, 60])
    levers = [("Prevention effectiveness (x simulated)", 1, "Share of simulated avoided demurrage realised"),
              ("Cost multiplier", 2, "Applied to all intervention and DSS costs"),
              ("Claim-validation capture", 3, "Share of identified over-claim actually recovered"),
              ("Time-bar recovery", 4, "Share of out-of-time claims successfully rejected"),
              ("Voyages per year", 5, "Annual receipts")]
    for i, (lab, idx, mean) in enumerate(levers, 6):
        ws2.cell(row=i, column=1, value=lab).font = Font(name=F, size=9)
        for j, cs in enumerate(cases, 2):
            c = ws2.cell(row=i, column=j, value=cs[idx]); c.font = Font(name=F, size=9, color="0000FF")
            c.number_format = "0" if idx == 5 else "0.00"
        ws2.cell(row=i, column=5, value=mean).font = Font(name=F, size=9, italic=True)
    r0 = 13
    header(ws2, r0 - 1, ["Output (INR crore unless stated)", "Conservative", "Base", "Optimistic", "Formula logic"])
    rows = [
        ("Avoided demurrage per voyage (INR)", lambda c: f"=({ref['E1']}-{ref['E5']})*{ref['FX']}", "(E[S1]-E[S5]) x FX", "#,##0"),
        ("Prevention savings", lambda c: f"={c}{r0}*{c}10*{c}6/1E7", "per-voyage x voyages x effectiveness", "0.00"),
        ("Claim-validation savings", lambda c: f"=({ref['OVC']}*{c}8+{ref['TBR']}*{c}9)*({c}10/{ref['VOY']})/1E7", "(over-claim x capture + time-bar x recovery) x voyage scale", "0.00"),
        ("Gross savings", lambda c: f"={c}{r0+1}+{c}{r0+2}", "sum", "0.00"),
        ("Additional opex", lambda c: f"={c}7*({ref['CPV']}*{c}10+{ref['CFX']}+{ref['DOX']})/1E7", "cost mult x (per-voyage x voyages + fixed + DSS opex)", "0.00"),
        ("Net annual benefit", lambda c: f"={c}{r0+3}-{c}{r0+4}", "gross - opex", "0.00"),
        ("Capex", lambda c: f"={c}7*({ref['CCX']}+{ref['DCX']})/1E7", "cost mult x (intervention + DSS capex)", "0.00"),
        ("Simple ROI (net / capex)", lambda c: f"=IF({c}{r0+6}=0,0,{c}{r0+5}/{c}{r0+6})", "net / capex", "0.0%"),
        ("Payback (years)", lambda c: f'=IF({c}{r0+5}<=0,"No payback",{c}{r0+6}/{c}{r0+5})', "capex / net", "0.00"),
        ("NPV 5 years (INR crore)", lambda c: f"=-{c}{r0+6}+{c}{r0+5}*(1-(1+{ref['DR']})^-5)/{ref['DR']}", "-capex + net x annuity factor", "0.00"),
    ]
    for i, (lab, fn, logic, fmt) in enumerate(rows, r0):
        ws2.cell(row=i, column=1, value=lab).font = Font(name=F, size=9, bold=lab.startswith("Net"))
        for col in "BCD":
            c = ws2[f"{col}{i}"]; c.value = fn(col); c.number_format = fmt
            c.font = Font(name=F, size=9, color="008000" if "Inputs!" in c.value and i == r0 else "000000",
                          bold=lab.startswith("Net"))
        ws2.cell(row=i, column=5, value=logic).font = Font(name=F, size=9, italic=True)

    ws3 = wb.create_sheet("Scenarios")
    banner(ws3, "Monte Carlo scenario outputs (values from run_all.py; per voyage unless stated)")
    cols = ["scenario", "P(demurrage)", "turnaround_h", "countable_h", "demurrage_h", "E[demurrage] USD/voyage",
            "gross_time_saved_h", "countable_time_saved_h", "demurrage_h_saved", "avoided USD/voyage",
            "annual avoided INR cr", "annual opex INR cr", "capex INR cr", "annual net benefit INR cr"]
    header(ws3, 4, cols, [32] + [14] * (len(cols) - 1))
    for i, s in enumerate(R["scenarios"], 5):
        for j, k in enumerate(cols, 1):
            c = ws3.cell(row=i, column=j, value=s[k]); c.font = Font(name=F, size=9, color="0000FF" if j > 1 else "000000")
            c.number_format = "0.0%" if k == "P(demurrage)" else "#,##0.00"
    n = 5 + len(R["scenarios"])
    ws3.cell(row=n + 1, column=1, value="Check: annual net benefit recomputed").font = Font(name=F, size=9, italic=True)
    for i in range(5, n):
        c = ws3.cell(row=i, column=15, value=f"=K{i}-L{i}"); c.number_format = "0.00"; c.font = Font(name=F, size=9)
    ws3.cell(row=4, column=15, value="check (=K-L)").font = Font(name=F, bold=True, size=9)

    ws4 = wb.create_sheet("Sensitivity")
    banner(ws4, "Two-way sensitivity - base-case net annual benefit (INR crore) vs demurrage-rate multiplier and voyages")
    ws4.cell(row=4, column=1, value="Rate mult ↓ / Voyages →").font = Font(name=F, bold=True, size=9)
    voys = [30, 40, 50, 60, 70]; mults = [0.6, 0.8, 1.0, 1.2, 1.4]
    for j, vv in enumerate(voys, 2):
        c = ws4.cell(row=4, column=j, value=vv); c.font = Font(name=F, bold=True, size=9, color="0000FF")
    for i, m in enumerate(mults, 5):
        c = ws4.cell(row=i, column=1, value=m); c.font = Font(name=F, bold=True, size=9, color="0000FF"); c.number_format = "0.0x"
        for j in range(2, 7):
            col = get_column_letter(j)
            f = (f"=(({ref['E1']}-{ref['E5']})*{ref['FX']}*$A{i}*{col}$4"
                 f"+({ref['OVC']}*Cases!$C$8+{ref['TBR']}*Cases!$C$9)*$A{i}*{col}$4/{ref['VOY']}"
                 f"-({ref['CPV']}*{col}$4+{ref['CFX']}+{ref['DOX']}))/1E7")
            c = ws4.cell(row=i, column=j, value=f); c.number_format = "0.00;(0.00);-"; c.font = Font(name=F, size=9)
    ws4.cell(row=11, column=1, value="Note: demurrage-rate multiplier scales avoided demurrage linearly (valid because payable demurrage is linear in the rate for a given timeline).").font = Font(name=F, size=8, italic=True)
    path = os.path.join(OUT, "Financial_Model.xlsx")
    wb.save(path)
    return path


if __name__ == "__main__":
    v = pd.read_csv(os.path.join(ROOT, "data/synthetic_voyages.csv"))
    R = json.load(open(os.path.join(OUT, "results.json")))
    print(build_template(v)); print(build_financial(R))
