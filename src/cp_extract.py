"""
CHARTER-PARTY DOCUMENT INTELLIGENCE - EXTRACTION LAYER  (v2.4.0)
===============================================================
Reads charter parties, fixture recaps, amendments and NOR documents (PDF) and proposes the clauses that
drive laytime and demurrage. Nothing extracted is treated as verified: every clause goes to the Contract
Review & Approval screen, and only approved values feed the calculation engines.

Extractors (pluggable - same output for all):
  * "Local rules" (default)      - text from the PDF (pypdf) + clause patterns written for tanker charter
                                    terms (ASBATANKVOY / BPVOY / Shellvoy wording, recap abbreviations
                                    such as SHINC / SHEX / WWD / WIBON / WIFPON). Runs inside the app;
                                    no document leaves the server.
  * "Enterprise LLM"             - an OpenAI-compatible chat-completions endpoint, e.g. a model hosted on
                                    HPCL's own infrastructure: CP_LLM_ENDPOINT, CP_LLM_MODEL, CP_LLM_API_KEY.
  * "Anthropic API (external)"   - ANTHROPIC_API_KEY (+ CP_LLM_MODEL). Sends document text OUTSIDE HPCL:
                                    only with explicit authorisation recorded in the audit trail.
Scanned PDFs: pages without a text layer are reported; OCR runs only if pytesseract + Tesseract are
installed on the server (not on Streamlit Community Cloud) - otherwise those pages are flagged for manual
review or for the enterprise model.
"""
from __future__ import annotations

import io
import json
import re
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

from .marine.config import secret

# key -> (label, engine field, value type)
CLAUSES: Dict[str, Tuple[str, str, str]] = {
    "laytime_allowed_h": ("Laytime allowed (hours)", "laytime_allowed_h", "hours"),
    "demurrage_rate_usd_day": ("Demurrage rate (USD per day)", "demurrage_rate_usd_day", "usd"),
    "despatch_rate_usd_day": ("Despatch rate (USD per day)", "despatch_rate_usd_day", "usd"),
    "nor_tender_window": ("NOR tendering window (hours of day)", "nor_tender_window", "window"),
    "nor_requires_free_pratique": ("NOR valid only after free pratique", "nor_requires_free_pratique", "bool"),
    "nor_acceptance": ("NOR tendering / acceptance rules", "", "text"),
    "commence_rule": ("Laytime commencement rule", "commence_rule", "choice"),
    "notice_period_h": ("Notice period / turn time (hours)", "notice_period_h", "hours"),
    "excepted_weekdays": ("SHINC / SHEX (excepted weekdays)", "excepted_weekdays", "weekdays"),
    "weather_working_days": ("Weather working days (weather time excluded)", "excluded_causes", "bool"),
    "half_rate_causes": ("Causes counted at half rate", "half_rate_causes", "causes"),
    "exclude_shifting": ("Shifting anchorage to berth excluded", "exclude_shifting", "bool"),
    "vessel_fault_excluded": ("Vessel's own breakdown / fault excluded", "vessel_fault_causes", "bool"),
    "pumping_warranty_h": ("Pumping warranty (hours / pressure)", "pumping_warranty_h", "hours"),
    "once_on_demurrage": ("Once on demurrage, always on demurrage", "exceptions_apply_on_demurrage", "bool"),
    "time_bar_days": ("Claim time bar (days)", "time_bar_days", "days"),
}
COMMENCE = ["EARLIER_OF_NOTICE_OR_ALLFAST", "NOTICE_ONLY", "ALLFAST_ONLY"]


@dataclass
class Extraction:
    key: str
    label: str
    value: object
    clause_text: str
    page: Optional[int]
    confidence: float
    method: str


@dataclass
class DocText:
    pages: List[str]
    scanned_pages: List[int] = field(default_factory=list)
    ocr_used: bool = False
    note: str = ""


def read_pdf(data: bytes) -> DocText:
    from pypdf import PdfReader
    rd = PdfReader(io.BytesIO(data))
    pages, scanned = [], []
    for i, p in enumerate(rd.pages):
        try:
            t = p.extract_text() or ""
        except Exception:
            t = ""
        pages.append(t)
        if len(t.strip()) < 30:
            scanned.append(i + 1)
    out = DocText(pages, scanned)
    if scanned:
        try:                                    # optional OCR, only if installed on the server
            import pytesseract                  # noqa: F401
            import pypdfium2 as pdfium
            doc = pdfium.PdfDocument(data)
            for n in scanned:
                img = doc[n - 1].render(scale=2).to_pil()
                out.pages[n - 1] = pytesseract.image_to_string(img)
            out.ocr_used, out.note = True, f"OCR applied to {len(scanned)} page(s)"
        except Exception:
            out.note = (f"{len(scanned)} page(s) have no text layer (scanned). OCR is not installed on this server: "
                        "review those pages manually or use the enterprise model.")
    return out


def read_text(raw: str) -> DocText:
    parts = re.split(r"\f|\n-{3,}\s*page\s*\d+\s*-{3,}\n", raw, flags=re.I)
    return DocText([p for p in parts if p.strip()] or [raw])


# ----------------------------------------------------------------------------- local rules
_NUM = r"(\d{1,3}(?:[,\s]\d{3})+|\d+(?:\.\d+)?)"


def _n(s: str) -> float:
    return float(re.sub(r"[,\s]", "", s))


def _sentences(pages: List[str]):
    for pi, t in enumerate(pages):
        t = re.sub(r"[ \t]+", " ", t)
        for s in re.split(r"(?<=[.;])\s+|\n{2,}|\n(?=\s*(?:\d+\.|\(\w\)|[A-Z][A-Z ]{3,}:))", t):
            s = " ".join(s.split())
            if len(s) > 8:
                yield pi + 1, s


def _first(pages, pattern, flags=re.I):
    for pg, s in _sentences(pages):
        m = re.search(pattern, s, flags)
        if m:
            return pg, s, m
    return None


def extract_rules(doc: DocText) -> List[Extraction]:
    P = doc.pages
    out: List[Extraction] = []

    def add(key, value, hit, conf):
        pg, s, _ = hit
        out.append(Extraction(key, CLAUSES[key][0], value, s[:600], pg, conf, "Local rules"))

    h = _first(P, rf"laytime[^.;]{{0,120}}?{_NUM}\s*(running\s+)?hours") or _first(P, rf"{_NUM}\s*(running\s+)?hours[^.;]{{0,40}}(SHINC|SHEX|laytime)")
    if h:
        add("laytime_allowed_h", _n(h[2].group(1)), h, 0.85)
    else:
        h = _first(P, rf"laytime[^.;]{{0,120}}?{_NUM}\s*(running\s+|weather working\s+)?days")
        if h:
            add("laytime_allowed_h", _n(h[2].group(1)) * 24, h, 0.75)
    h = _first(P, rf"demurrage[^.;]{{0,80}}?(?:USD|US\$|\$|U\.S\. dollars)\s*{_NUM}") or \
        _first(P, rf"(?:USD|US\$|\$)\s*{_NUM}[^.;]{{0,30}}(?:per day|pdpr|/day|daily)[^.;]{{0,40}}demurrage")
    if h:
        add("demurrage_rate_usd_day", _n(h[2].group(1)), h, 0.85)
    h = _first(P, rf"despatch[^.;]{{0,80}}?(?:USD|US\$|\$)\s*{_NUM}")
    if h:
        add("despatch_rate_usd_day", _n(h[2].group(1)), h, 0.8)
    else:
        h = _first(P, r"despatch[^.;]{0,60}half (?:the )?demurrage")
        if h:
            add("despatch_rate_usd_day", "half the demurrage rate", h, 0.6)
    h = _first(P, r"(?:notice of readiness|NOR)[^.;]{0,160}?(?:between|from)\s*(\d{1,2})[:.]?(\d{2})?\s*(?:hrs|hours|h)?\s*(?:and|to|-)\s*(\d{1,2})[:.]?(\d{2})?")
    if h:
        add("nor_tender_window", (int(h[2].group(1)), int(h[2].group(3))), h, 0.8)
    elif (h := _first(P, r"(?:notice of readiness|NOR)[^.;]{0,120}office hours")):
        add("nor_tender_window", (6, 18), h, 0.5)
    elif (h := _first(P, r"(?:NOR|notice of readiness)[^.;]{0,80}(?:any time|ATDNSHINC|day or night)")):
        add("nor_tender_window", None, h, 0.7)
    h = _first(P, r"WIFPON|whether in free pratique or not")
    if h:
        add("nor_requires_free_pratique", False, h, 0.8)
    elif (h := _first(P, r"(?:NOR|notice of readiness)[^.;]{0,120}(?:after|upon|once)[^.;]{0,30}free pratique")):
        add("nor_requires_free_pratique", True, h, 0.7)
    h = _first(P, r"(?:notice of readiness|NOR)[^.;]{0,200}(?:tender|accept)[^.;]{0,200}")
    if h:
        add("nor_acceptance", h[1][:300], h, 0.5)
    h = _first(P, r"(?:laytime|time)[^.;]{0,200}(?:whichever (?:first )?(?:occurs|happens|is) first|whichever first)")
    if h:
        add("commence_rule", "EARLIER_OF_NOTICE_OR_ALLFAST", h, 0.8)
    elif (h := _first(P, r"(?:laytime|time)[^.;]{0,80}(?:commence|count|start)[^.;]{0,80}(?:all fast|vessel is all fast|berthed)")):
        add("commence_rule", "ALLFAST_ONLY", h, 0.6)
    elif (h := _first(P, r"(?:laytime|time)[^.;]{0,80}(?:commence|count|start)[^.;]{0,80}(?:after|upon)[^.;]{0,40}(?:notice|NOR)")):
        add("commence_rule", "NOTICE_ONLY", h, 0.6)
    h = _first(P, rf"{_NUM}\s*(?:running\s+)?hours?[^.;]{{0,40}}after[^.;]{{0,40}}(?:notice of readiness|NOR)") or \
        _first(P, rf"turn ?time[^.;]{{0,30}}?{_NUM}\s*hours?")
    if h:
        add("notice_period_h", _n(h[2].group(1)), h, 0.8)
    if (h := _first(P, r"\bSSHEX\b|saturdays?,? sundays? and holidays excepted")):
        add("excepted_weekdays", (5, 6), h, 0.75)
    elif (h := _first(P, r"\bFHEX\b|fridays? and holidays excepted")):
        add("excepted_weekdays", (4,), h, 0.75)
    elif (h := _first(P, r"\bSHEX\b|sundays? and holidays excepted")):
        add("excepted_weekdays", (6,), h, 0.75)
    elif (h := _first(P, r"\bSHINC\b|sundays? and holidays included")):
        add("excepted_weekdays", (), h, 0.8)
    if (h := _first(P, r"weather working days?|\bWWDs?\b|weather permitting")):
        add("weather_working_days", True, h, 0.7)
    h = None
    for pg, sent in _sentences(P):
        if re.search(r"one[- ]half|half[- ](?:rate|time|laytime)|half (?:of )?(?:the )?(?:laytime|time|demurrage)", sent, re.I) \
                and re.search(r"storm|weather|fire|explosion|strike|breakdown|plant", sent, re.I) \
                and not re.search(r"despatch", sent, re.I):
            h = (pg, sent, None)
            break
    if h:
        s = h[1].lower()
        causes = []
        if re.search(r"storm|weather|fire|explosion", s):
            causes.append("WEATHER_STORM")
        if "strike" in s or "lockout" in s:
            causes.append("STRIKE")
        if re.search(r"breakdown|plant|machinery|terminal|shore", s):
            causes.append("SHORE_BREAKDOWN")
        if causes:
            add("half_rate_causes", tuple(causes), h, 0.65)
    if (h := _first(P, r"shifting[^.;]{0,120}(?:shall not|not to|does not|will not) count")):
        add("exclude_shifting", True, h, 0.75)
    elif (h := _first(P, r"shifting[^.;]{0,120}(?:shall|to) count")):
        add("exclude_shifting", False, h, 0.6)
    if (h := _first(P, r"(?:breakdown|inefficiency|fault)[^.;]{0,60}(?:vessel|ship|owners)[^.;]{0,100}(?:not count|shall not|excluded)")):
        add("vessel_fault_excluded", True, h, 0.7)
    h = _first(P, rf"(?:discharge|pump)[^.;]{{0,80}}within\s*{_NUM}\s*hours") or \
        _first(P, rf"{_NUM}\s*hours[^.;]{{0,80}}(?:pumping|discharg)")
    if h:
        add("pumping_warranty_h", _n(h[2].group(1)), h, 0.75)
    if (h := _first(P, r"once on demurrage,? always on demurrage")):
        add("once_on_demurrage", False, h, 0.8)
    elif (h := _first(P, r"(?:exceptions|half)[^.;]{0,100}(?:shall )?(?:also )?apply[^.;]{0,40}demurrage")):
        add("once_on_demurrage", True, h, 0.55)
    h = _first(P, rf"(?:claim|demurrage)[^.;]{{0,200}}within\s*{_NUM}\s*(?:calendar\s+)?days") or \
        _first(P, rf"time[- ]?barred[^.;]{{0,120}}{_NUM}\s*days")
    if h:
        add("time_bar_days", int(_n(h[2].group(1))), h, 0.75)
    return out


# ----------------------------------------------------------------------------- LLM extractors
PROMPT = ("You extract laytime and demurrage terms from a tanker charter party, recap or amendment. Return ONLY a JSON "
          "array. Each item: {\"key\": one of %s, \"value\": number|string|boolean|array|null, \"clause_text\": exact "
          "sentence copied from the document, \"page\": page number, \"confidence\": 0-1}. Units: hours for durations, "
          "USD per day for rates, days for time bars; nor_tender_window as [start_hour, end_hour] or null; "
          "excepted_weekdays as weekday numbers (0=Monday, 6=Sunday), [] for SHINC; half_rate_causes from "
          "[WEATHER_STORM, STRIKE, SHORE_BREAKDOWN]; commence_rule one of %s. Omit terms not present. Later "
          "amendments override earlier text: use the amended value.")


def llm_available() -> Dict[str, bool]:
    return {"Enterprise LLM": bool(secret("CP_LLM_ENDPOINT")), "Anthropic API (external)": bool(secret("ANTHROPIC_API_KEY"))}


def llm_host(kind: str) -> str:
    if kind == "Enterprise LLM":
        u = secret("CP_LLM_ENDPOINT") or ""
        return re.sub(r"^https?://([^/]+).*$", r"\1", u)
    return "api.anthropic.com"


def _doc_payload(doc: DocText, limit: int = 120_000) -> str:
    s = "".join(f"\n--- page {i + 1} ---\n{t}" for i, t in enumerate(doc.pages))
    return s[:limit]


def extract_llm(doc: DocText, kind: str) -> List[Extraction]:
    sys_p = PROMPT % (list(CLAUSES), COMMENCE)
    if kind == "Enterprise LLM":
        body = {"model": secret("CP_LLM_MODEL") or "default", "temperature": 0,
                "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": _doc_payload(doc)}]}
        req = urllib.request.Request(secret("CP_LLM_ENDPOINT"), json.dumps(body).encode(), {"Content-Type": "application/json"})
        if secret("CP_LLM_API_KEY"):
            req.add_header("Authorization", f"Bearer {secret('CP_LLM_API_KEY')}")
        with urllib.request.urlopen(req, timeout=180) as r:
            txt = json.loads(r.read())["choices"][0]["message"]["content"]
    else:
        body = {"model": secret("CP_LLM_MODEL") or "claude-sonnet-5-5", "max_tokens": 4000, "temperature": 0,
                "system": sys_p, "messages": [{"role": "user", "content": _doc_payload(doc)}]}
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "x-api-key": secret("ANTHROPIC_API_KEY"),
                                      "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=180) as r:
            txt = "".join(c.get("text", "") for c in json.loads(r.read())["content"])
    m = re.search(r"\[.*\]", txt, re.S)
    items = json.loads(m.group(0)) if m else []
    out = []
    for it in items:
        k = it.get("key")
        if k in CLAUSES:
            v = it.get("value")
            if CLAUSES[k][2] in ("window", "weekdays", "causes") and isinstance(v, list):
                v = tuple(v)
            out.append(Extraction(k, CLAUSES[k][0], v, str(it.get("clause_text", ""))[:600],
                                  it.get("page"), float(it.get("confidence", 0.5)), kind))
    return out


def merge(*lists: List[Extraction]) -> List[Extraction]:
    """One proposal per clause: the highest-confidence extraction; others kept as alternatives in the text."""
    best: Dict[str, Extraction] = {}
    for lst in lists:
        for e in lst:
            if e.key not in best or e.confidence > best[e.key].confidence:
                best[e.key] = e
    return [best[k] for k in CLAUSES if k in best]


def to_terms(approved: Dict[str, object]) -> Dict[str, object]:
    """Approved clause values -> ContractTerms keyword arguments (only engine-relevant clauses)."""
    t: Dict[str, object] = {}
    for k, v in approved.items():
        if k not in CLAUSES or v is None or v == "":
            continue
        fld = CLAUSES[k][1]
        if not fld:
            continue
        try:
            if k == "weather_working_days":
                if v in (True, "True", "true", "yes", 1):
                    t["excluded_causes"] = ("WEATHER_STORM", "WEATHER_BERTHING")
            elif k == "vessel_fault_excluded":
                if v in (False, "False", "false", "no", 0):
                    t["vessel_fault_causes"] = ()
            elif k == "once_on_demurrage":
                t["exceptions_apply_on_demurrage"] = v in (True, "True", "true", 1)
                t["half_rate_applies_on_demurrage"] = v in (True, "True", "true", 1)
            elif k == "nor_tender_window":
                t[fld] = tuple(int(x) for x in v) if v not in (None, "None", "none", "any time") else None
            elif k in ("excepted_weekdays", "half_rate_causes"):
                t[fld] = tuple(v) if not isinstance(v, str) else tuple(x.strip() for x in v.strip("()[]").split(",") if x.strip())
                if k == "excepted_weekdays":
                    t[fld] = tuple(int(x) for x in t[fld])
            elif k in ("nor_requires_free_pratique", "exclude_shifting"):
                t[fld] = v in (True, "True", "true", 1, "yes")
            elif k == "time_bar_days":
                t[fld] = int(float(v))
            elif k == "commence_rule":
                if v in COMMENCE:
                    t[fld] = v
            elif k == "despatch_rate_usd_day" and isinstance(v, str):
                continue                       # 'half demurrage' resolved when the demurrage rate is known
            else:
                t[fld] = float(v)
        except (TypeError, ValueError):
            continue
    if approved.get("despatch_rate_usd_day") == "half the demurrage rate" and "demurrage_rate_usd_day" in t:
        t["despatch_rate_usd_day"] = t["demurrage_rate_usd_day"] / 2
    return t


SAMPLE_RECAP = """FIXTURE RECAP - SYNTHETIC SAMPLE FOR DEMONSTRATION (NOT A REAL FIXTURE)
CP form: ASBATANKVOY with riders as agreed.
Vessel: M.T. SAMPLE SPIRIT, IMO 9999999, Aframax, 105,000 MT crude oil +/- 5% MOLOO.
Discharge: Jawahar Dweep, Mumbai, 1 safe berth.
Laytime: 72 running hours SHINC, total for loading and discharging, reversible.
Demurrage: USD 48,500 per day pro rata.
Despatch: half the demurrage rate on laytime saved at discharge port.
Notice of readiness may be tendered between 0600 hours and 1800 hours local time, whether in free pratique or not (WIFPON).
Laytime shall commence upon the expiry of 6 hours after tender of NOR or upon the vessel being all fast, whichever first occurs.
Time spent shifting from anchorage to berth shall not count as laytime even if the vessel is on demurrage.
Delay due to storm, fire, explosion, strike or breakdown of the terminal's plant shall count as one-half laytime or one-half demurrage.
Time lost due to breakdown or inefficiency of the vessel's pumps shall not count.
Owners warrant to discharge the entire cargo within 24 hours or maintain 100 psi at the vessel's manifold, provided shore facilities permit.
Charterers shall be discharged from all liability for demurrage unless a claim with supporting documents is presented within 90 days of completion of discharge.
"""
