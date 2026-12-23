# SAP integration readiness (v2.4.0)

**Status: no live SAP connection exists.** The app produces SAP-ready records in a fixed layout. HPCL's SAP
team decides the posting interface and supplies the master data. Nothing is posted automatically.

## Records produced

| Record type | Produced on | Meaning |
|---|---|---|
| `DEMURRAGE_PROVISION` | Forecast log ("SAP-ready provision proposal") | Expected demurrage for an incoming voyage: a provision / accrual proposal, not a liability |
| `DEMURRAGE_LIABILITY` | Laytime & bill check ("SAP-ready record") | Demurrage verified by the contract engine for a settled voyage |
| `CLAIM_VARIANCE` | Laytime & bill check | Owner's claim minus the verified amount, for dispute or short payment |

Columns (CSV, fixed order): `record_type, company_code, plant, document_date, posting_date, reference, vessel,
imo, voyage_id, contract_ref, vendor_account, vendor_name, gl_account, cost_center, currency, amount_doc_ccy,
amount_inr, fx_rate_used, quantity_t, laytime_allowed_h, laytime_used_h, demurrage_h, rate_usd_day, basis,
status, source_app, notes`.

## Master data the app does not know

The following come from secrets (`SAP_COMPANY_CODE`, `SAP_PLANT`, `SAP_GL_DEMURRAGE`, `SAP_GL_PROVISION`,
`SAP_COST_CENTER`) or are left blank:

- company code and plant
- G/L accounts
- cost centre
- vendor account (the ship owner or seller)

**Exchange rate:** the INR amount uses the app's assumption rate, which must be replaced by the SAP rate for
the posting date.

## Interface options for the SAP team to choose (to be confirmed with HPCL SAP)

1. **File-based.** The CSV is dropped to a folder and picked up by SAP middleware (PI/PO or Integration Suite), which maps
   it to a financial posting or a parked document for approval. This is the lowest effort and keeps a human
   approval step.
2. **Standard accounting posting interfaces** called by middleware, e.g. the accounting-document BAPI or IDoc, or
   the S/4HANA journal-entry APIs. Records should be **parked**, not posted, so finance approves them.
3. **Vendor invoice verification.** The `DEMURRAGE_LIABILITY` amount is compared with the owner's invoice in the
   invoice workflow, and `CLAIM_VARIANCE` drives the dispute.

## Controls to keep

- Only verified amounts (`VERIFIED - for approval`) become liabilities. Forecasts stay proposals.
- Time-barred claims are marked `TIME-BARRED - do not pay without legal review`.
- The laytime statement and audit JSON from the bill check go with each record as supporting evidence.
