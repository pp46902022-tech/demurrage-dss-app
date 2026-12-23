"""
SAP INTEGRATION READINESS  (v2.4.0)
==================================
There is NO live SAP connection in this application. This module produces records in a stable,
documented layout that HPCL's SAP team can map to a posting interface (see docs/SAP_INTEGRATION.md):

  * DEMURRAGE_PROVISION  - forecast exposure for a voyage (accrual / provision proposal)
  * DEMURRAGE_LIABILITY  - contract-verified demurrage for a settled voyage (vendor invoice check)
  * CLAIM_VARIANCE       - owner's claim minus verified amount (dispute / short-payment proposal)

SAP master-data values (company code, G/L accounts, cost centre, vendor) are NOT known to the app: they
come from SAP_COMPANY_CODE, SAP_GL_DEMURRAGE, SAP_GL_PROVISION, SAP_COST_CENTER, SAP_PLANT in secrets, or
are left blank for the SAP team to fill. Amounts are in document currency (USD) with the INR equivalent
at the app's exchange rate, which must be replaced by the SAP posting-date rate.
"""
from __future__ import annotations

import json
from datetime import date, datetime
from typing import Dict, List, Optional

import pandas as pd

from .marine.config import secret

FIELDS = ["record_type", "company_code", "plant", "document_date", "posting_date", "reference", "vessel", "imo",
          "voyage_id", "contract_ref", "vendor_account", "vendor_name", "gl_account", "cost_center", "currency",
          "amount_doc_ccy", "amount_inr", "fx_rate_used", "quantity_t", "laytime_allowed_h", "laytime_used_h",
          "demurrage_h", "rate_usd_day", "basis", "status", "source_app", "notes"]


def _base(record_type: str, **kw) -> Dict:
    r = {f: "" for f in FIELDS}
    r.update(record_type=record_type, company_code=secret("SAP_COMPANY_CODE") or "", plant=secret("SAP_PLANT") or "",
             document_date=date.today().isoformat(), posting_date="", cost_center=secret("SAP_COST_CENTER") or "",
             currency="USD", source_app="Crude Demurrage DSS")
    r.update({k: v for k, v in kw.items() if k in r})
    return r


def provision(vessel: str, imo: str, voyage_id: str, contract_ref: str, eta: datetime, expected_usd: float,
              p90_usd: float, p_dem: float, fx: float, cargo_t: float, laytime_h: float, rate_usd_day: float) -> Dict:
    return _base("DEMURRAGE_PROVISION", reference=f"FCST-{voyage_id or vessel}-{eta:%Y%m%d}", vessel=vessel, imo=imo,
                 voyage_id=voyage_id, contract_ref=contract_ref, gl_account=secret("SAP_GL_PROVISION") or "",
                 amount_doc_ccy=round(expected_usd, 2), amount_inr=round(expected_usd * fx, 0), fx_rate_used=fx,
                 quantity_t=cargo_t, laytime_allowed_h=laytime_h, rate_usd_day=rate_usd_day, basis="Expected value (forecast)",
                 status="PROPOSAL - not posted",
                 notes=f"Chance of demurrage {p_dem:.0%}; P90 USD {p90_usd:,.0f}. Forecast, not a liability.")


def liability(vessel: str, voyage_id: str, contract_ref: str, verified_usd: float, claimed_usd: Optional[float],
              fx: float, laytime_h: float, used_h: float, dem_h: float, rate_usd_day: float, vendor_name: str = "",
              time_barred: bool = False, flags: str = "") -> List[Dict]:
    out = [_base("DEMURRAGE_LIABILITY", reference=f"DEM-{voyage_id}", vessel=vessel, voyage_id=voyage_id,
                 contract_ref=contract_ref, vendor_name=vendor_name, gl_account=secret("SAP_GL_DEMURRAGE") or "",
                 amount_doc_ccy=round(verified_usd, 2), amount_inr=round(verified_usd * fx, 0), fx_rate_used=fx,
                 laytime_allowed_h=laytime_h, laytime_used_h=round(used_h, 2), demurrage_h=round(dem_h, 2),
                 rate_usd_day=rate_usd_day, basis="Contract engine (verified)",
                 status="TIME-BARRED - do not pay without legal review" if time_barred else "VERIFIED - for approval",
                 notes=flags[:500])]
    if claimed_usd:
        out.append(_base("CLAIM_VARIANCE", reference=f"VAR-{voyage_id}", vessel=vessel, voyage_id=voyage_id,
                         contract_ref=contract_ref, vendor_name=vendor_name,
                         amount_doc_ccy=round(claimed_usd - verified_usd, 2),
                         amount_inr=round((claimed_usd - verified_usd) * fx, 0), fx_rate_used=fx,
                         basis="Owner's claim minus verified amount", status="FOR DISPUTE REVIEW" if claimed_usd > verified_usd + 1 else "NO VARIANCE"))
    return out


def to_csv(rows: List[Dict]) -> str:
    return pd.DataFrame(rows, columns=FIELDS).to_csv(index=False)


def to_json(rows: List[Dict]) -> str:
    return json.dumps({"schema": "demurrage-dss/sap-export/1", "generated": datetime.now().isoformat(timespec="seconds"),
                       "records": rows}, indent=2, default=str)
