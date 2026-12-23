"""
CONTRACT REVIEW & APPROVAL STORE  (v2.4.0)
=========================================
Document versions, extracted clauses, reviewer decisions, approved contract terms and an append-only
audit trail (SQLite: CONTRACT_DB_PATH, default outputs/contracts.sqlite).

Security settings (secrets / environment, never typed in the app):
  DOC_ENCRYPTION_KEY   Fernet key. When set, uploaded PDFs are stored encrypted (outputs/documents/).
                       When NOT set, the PDF itself is not stored at all - only its SHA-256 fingerprint,
                       page count and the clause sentences needed for review.
  DOC_RETENTION_DAYS   default 365. Stored PDFs and extracted text older than this are purged on open
                       (the audit trail and approved terms are kept).
  APP_ROLES            JSON {"user@hpcl.in": "Chartering", ...}. With Streamlit sign-in (st.user) enabled,
                       only Chartering / Admin can approve. Without sign-in the screen runs in
                       DEMO MODE: anyone can approve, and the name typed is recorded in the audit trail.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import pandas as pd

from .marine.config import secret

APPROVER_ROLES = {"Chartering", "Admin"}
STATUSES = ["PENDING", "APPROVED", "MODIFIED", "REJECTED"]


def default_path(root: str) -> str:
    return secret("CONTRACT_DB_PATH") or os.path.join(root, "outputs", "contracts.sqlite")


def _con(path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS documents (doc_id TEXT PRIMARY KEY, contract_ref TEXT, doc_type TEXT, filename TEXT,
        sha256 TEXT, version INTEGER, pages INTEGER, uploaded_by TEXT, uploaded_at TEXT, stored_path TEXT,
        encrypted INTEGER, extractor TEXT, note TEXT, purged_at TEXT);
    CREATE TABLE IF NOT EXISTS clauses (doc_id TEXT, key TEXT, label TEXT, extracted_value TEXT, value TEXT,
        clause_text TEXT, page INTEGER, confidence REAL, method TEXT, status TEXT, reviewer TEXT, reviewed_at TEXT,
        comment TEXT, PRIMARY KEY (doc_id, key));
    CREATE TABLE IF NOT EXISTS contracts (contract_ref TEXT PRIMARY KEY, doc_id TEXT, version INTEGER, terms TEXT,
        approved_by TEXT, approved_at TEXT, active INTEGER);
    CREATE TABLE IF NOT EXISTS audit (ts TEXT, user TEXT, role TEXT, action TEXT, contract_ref TEXT, doc_id TEXT, detail TEXT);
    """)
    return con


def audit(path: str, user: str, role: str, action: str, ref: str = "", doc_id: str = "", detail: str = ""):
    with _con(path) as con:
        con.execute("INSERT INTO audit VALUES (?, ?, ?, ?, ?, ?, ?)", (datetime.now().isoformat(timespec="seconds"),
                                                                        user, role, action, ref, doc_id, detail))


def _fernet():
    k = secret("DOC_ENCRYPTION_KEY")
    if not k:
        return None
    from cryptography.fernet import Fernet
    return Fernet(k.encode() if isinstance(k, str) else k)


def storage_mode() -> str:
    return "encrypted" if secret("DOC_ENCRYPTION_KEY") else "not stored (fingerprint and clause text only)"


def add_document(path: str, root: str, ref: str, doc_type: str, filename: str, data: Optional[bytes], pages: int,
                 user: str, role: str, extractor: str, extractions: List, note: str = "") -> str:
    sha = hashlib.sha256(data or filename.encode()).hexdigest()
    with _con(path) as con:
        v = con.execute("SELECT COALESCE(MAX(version), 0) FROM documents WHERE contract_ref = ?", (ref,)).fetchone()[0] + 1
    doc_id = f"{ref}-v{v}-{sha[:8]}"
    stored, enc = "", 0
    f = _fernet()
    if f is not None and data:
        d = os.path.join(root, "outputs", "documents")
        os.makedirs(d, exist_ok=True)
        stored = os.path.join(d, doc_id + ".pdf.enc")
        with open(stored, "wb") as fh:
            fh.write(f.encrypt(data))
        enc = 1
    with _con(path) as con:
        con.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (doc_id, ref, doc_type, filename, sha, v, pages, user, datetime.now().isoformat(timespec="seconds"),
                     stored, enc, extractor, note, None))
        for e in extractions:
            val = json.dumps(e.value)
            con.execute("INSERT OR REPLACE INTO clauses VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (doc_id, e.key, e.label, val, val, e.clause_text, e.page, e.confidence, e.method, "PENDING",
                         None, None, ""))
    audit(path, user, role, "UPLOAD", ref, doc_id, f"{filename} v{v}, {len(extractions)} clauses proposed by {extractor}; "
                                                   f"storage: {'encrypted' if enc else 'not stored'}")
    return doc_id


def documents(path: str) -> pd.DataFrame:
    with _con(path) as con:
        return pd.read_sql("SELECT * FROM documents ORDER BY uploaded_at DESC", con)


def clauses(path: str, doc_id: str) -> pd.DataFrame:
    with _con(path) as con:
        return pd.read_sql("SELECT * FROM clauses WHERE doc_id = ?", con, params=(doc_id,))


def review(path: str, doc_id: str, edits: pd.DataFrame, user: str, role: str):
    """Save reviewer decisions. edits: key, value, status, comment."""
    cur = clauses(path, doc_id).set_index("key")
    now = datetime.now().isoformat(timespec="seconds")
    with _con(path) as con:
        for r in edits.itertuples():
            if r.key not in cur.index:
                continue
            old = cur.loc[r.key]
            val = r.value if isinstance(r.value, str) else json.dumps(r.value)
            status = r.status
            if status == "APPROVED" and val != old.extracted_value:
                status = "MODIFIED"
            if (val, status, r.comment or "") != (old.value, old.status, old.comment or ""):
                con.execute("UPDATE clauses SET value=?, status=?, comment=?, reviewer=?, reviewed_at=? WHERE doc_id=? AND key=?",
                            (val, status, r.comment or "", user, now, doc_id, r.key))
                con.execute("INSERT INTO audit VALUES (?,?,?,?,?,?,?)",
                            (now, user, role, f"CLAUSE {status}", doc_id.split("-v")[0], doc_id,
                             f"{r.key}: {old.value} -> {val}" + (f" ({r.comment})" if r.comment else "")))


def approve_contract(path: str, doc_id: str, terms: Dict, user: str, role: str) -> str:
    ref = doc_id.split("-v")[0]
    v = int(doc_id.split("-v")[1].split("-")[0])
    with _con(path) as con:
        con.execute("UPDATE contracts SET active = 0 WHERE contract_ref = ?", (ref,))
        con.execute("INSERT OR REPLACE INTO contracts VALUES (?,?,?,?,?,?,?)",
                    (ref, doc_id, v, json.dumps(terms), user, datetime.now().isoformat(timespec="seconds"), 1))
    audit(path, user, role, "CONTRACT ACTIVATED", ref, doc_id, json.dumps(terms))
    return ref


def deactivate(path: str, ref: str, user: str, role: str):
    with _con(path) as con:
        con.execute("UPDATE contracts SET active = 0 WHERE contract_ref = ?", (ref,))
    audit(path, user, role, "CONTRACT DEACTIVATED", ref)


def contracts(path: str) -> pd.DataFrame:
    with _con(path) as con:
        return pd.read_sql("SELECT * FROM contracts ORDER BY approved_at DESC", con)


def active_contracts(path: str) -> pd.DataFrame:
    c = contracts(path)
    return c[c.active == 1] if len(c) else c


def audit_log(path: str) -> pd.DataFrame:
    with _con(path) as con:
        return pd.read_sql("SELECT * FROM audit ORDER BY ts DESC", con)


def purge_expired(path: str, user: str = "system") -> int:
    days = int(float(secret("DOC_RETENTION_DAYS") or 365))
    cut = (datetime.now() - timedelta(days=days)).isoformat()
    n = 0
    with _con(path) as con:
        rows = con.execute("SELECT doc_id, stored_path FROM documents WHERE uploaded_at < ? AND purged_at IS NULL",
                           (cut,)).fetchall()
        for doc_id, sp in rows:
            if sp and os.path.exists(sp):
                os.remove(sp)
            con.execute("UPDATE clauses SET clause_text = '(purged after retention period)' WHERE doc_id = ?", (doc_id,))
            con.execute("UPDATE documents SET stored_path = '', purged_at = ? WHERE doc_id = ?",
                        (datetime.now().isoformat(timespec="seconds"), doc_id))
            n += 1
    if n:
        audit(path, user, "system", "RETENTION PURGE", detail=f"{n} document(s) older than {days} days")
    return n


def current_user():
    """(name, role, signed_in). Uses Streamlit sign-in when configured; otherwise demo mode."""
    try:
        import streamlit as st
        u = getattr(st, "user", None)
        if u is not None and getattr(u, "is_logged_in", False):
            email = getattr(u, "email", "") or getattr(u, "name", "")
            roles = json.loads(secret("APP_ROLES") or "{}")
            return email, roles.get(email, "Viewer"), True
    except Exception:
        pass
    return None, "Demo (no sign-in)", False


def can_approve(role: str, signed_in: bool) -> bool:
    return (not signed_in) or role in APPROVER_ROLES
