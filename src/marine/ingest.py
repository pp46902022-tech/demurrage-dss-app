"""Public-document ingestion: fetch (or upload) port reports, keep the raw record with its provenance, and extract
tables / known figures. Supported: CSV, Excel, HTML tables, text PDFs (Indian Ports Association daily vessel
position report: the Mumbai row). Scanned PDFs (images) are reported as not extractable, never guessed.
"""
from __future__ import annotations

import hashlib
import io
import re
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional

import pandas as pd


@dataclass
class RawDocument:
    source_url: str
    retrieved_at: datetime
    content_type: str
    sha256: str
    content: bytes = field(repr=False)
    publication_hint: Optional[str] = None


@dataclass
class Extracted:
    tables: List[pd.DataFrame]
    text: str
    figures: dict
    message: str


def fetch(url: str, timeout: float = 25, retries: int = 2) -> RawDocument:
    last = None
    for k in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (demurrage-dss document ingestion)"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read()
                return RawDocument(url, datetime.utcnow(), r.headers.get("Content-Type", ""),
                                   hashlib.sha256(body).hexdigest(), body,
                                   r.headers.get("Last-Modified"))
        except Exception as e:
            last = e
            time.sleep(1.5 * (k + 1))
    raise RuntimeError(f"Could not retrieve {url}: {last}")


def from_upload(name: str, data: bytes) -> RawDocument:
    ct = "application/pdf" if name.lower().endswith(".pdf") else "text/csv" if name.lower().endswith(".csv") else \
        "application/vnd.ms-excel" if name.lower().endswith((".xls", ".xlsx")) else "text/html"
    return RawDocument(f"upload:{name}", datetime.utcnow(), ct, hashlib.sha256(data).hexdigest(), data)


IPA_ROW = re.compile(r"\bMumbai\b(?![^\n]*Port Authority)[^\n0-9]*?(\d+)\s+(\d+)", re.I)


def parse_ipa_mumbai(text: str) -> dict:
    """IPA 'Daily vessels position - All Ports': Mumbai row = vessels at berth, at anchorage (waiting)."""
    m = IPA_ROW.search(text)
    if not m:
        if re.search(r"\bMumbai\b[^\n]*NOT RECEIVED|\bMumbai\b[^\n]*N\s*FORMATION", text, re.I):
            return dict(status="Mumbai figures not reported in this issue")
        return dict(status="Mumbai row not found")
    asof = re.search(r"As on\s+([0-9]{1,2}\s+\w+\s+[0-9]{4})(?:\s+at\s+([0-9]{4})\s*Hrs)?", text, re.I)
    return dict(status="ok", at_berth=int(m.group(1)), at_anchorage=int(m.group(2)),
                as_on=" ".join(g for g in (asof.groups() if asof else ()) if g) or None)


def extract(doc: RawDocument) -> Extracted:
    ct, data = doc.content_type.lower(), doc.content
    name = doc.source_url.lower()
    try:
        if "pdf" in ct or name.endswith(".pdf"):
            try:
                from pypdf import PdfReader
            except ImportError:
                return Extracted([], "", {}, "PDF support needs the 'pypdf' package")
            text = "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
            if len(text.strip()) < 20:
                return Extracted([], text, {}, "PDF has no text layer (scanned image) - not extracted")
            figs = parse_ipa_mumbai(text) if re.search(r"Indian Port|Daily Vessels Position", text, re.I) else {}
            return Extracted([], text, figs, f"{len(text):,} characters of text extracted")
        if "csv" in ct or name.endswith(".csv"):
            return Extracted([pd.read_csv(io.BytesIO(data))], "", {}, "1 table read")
        if "excel" in ct or "spreadsheet" in ct or name.endswith((".xls", ".xlsx")):
            sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
            return Extracted(list(sheets.values()), "", {}, f"{len(sheets)} sheet(s) read")
        try:
            tables = pd.read_html(io.BytesIO(data))
        except Exception:
            tables = []
        text = re.sub(r"<[^>]+>", " ", data.decode("utf-8", "ignore"))
        text = re.sub(r"\s+", " ", text)
        return Extracted(tables, text[:20000], {}, f"{len(tables)} HTML table(s) found")
    except Exception as e:
        return Extracted([], "", {}, f"Extraction failed: {e}")
