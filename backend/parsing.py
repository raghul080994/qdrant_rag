# backend/parsing.py

from __future__ import annotations
import re
from typing import List, Dict, Any, Tuple
from langdetect import detect
from io import BytesIO

# Try Docling, fallback to pypdf
# try:
#     from docling.document import Document
#     HAVE_DOCLING = True
# except Exception:
#     from pypdf import PdfReader
#     HAVE_DOCLING = False

try:
    from docling.document import Document  # adjust if your installed version differs
    HAVE_DOCLING = True
except Exception:
    HAVE_DOCLING = False
    from pypdf import PdfReader


# HEADER_RE = re.compile(r"SEBI/[A-Z0-9\-/]+/\d{4}/\d+", re.IGNORECASE)
HEADER_RE = re.compile(r"^SEBI/[A-Z0-9\-/]+/\d{4}/\d+", re.IGNORECASE | re.MULTILINE)

DATE_RE = re.compile(r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}|\b\w+\s+\d{1,2},\s*\d{4}|\b\w+\s+\d{4}")
DEPT_RE = re.compile(r"\b(MIRSD|MRD|IMD|ITD|CFD|DDHS|OIAE|DEPA|TPD|POD|PoD|POD-III|PODFATF)\b", re.IGNORECASE)


def _detect_lang(text: str) -> str:
    try:
        return detect(text)
    except Exception:
        return "unknown"


def _chunk_text(text: str, max_len: int = 1200, overlap: int = 80) -> List[str]:
    # Split on headings/sections first to keep semantic blocks small
    parts = re.split(r"\n\s*\n+|\f|Page\s+\d+\s+of\s+\d+", text)
    chunks: List[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) <= max_len:
            chunks.append(part)
        else:
            # sliding window
            start = 0
            while start < len(part):
                end = min(len(part), start + max_len)
                chunks.append(part[start:end])
                if end == len(part):
                    break
                start = end - overlap
    return chunks


def extract_metadata(text: str, filename: str) -> Dict[str, Any]:
    # best-effort extraction
    m_circ = HEADER_RE.search(text)
    circular_no = m_circ.group(0).strip() if m_circ else None
    m_date = DATE_RE.search(text)
    date = m_date.group(0).strip() if m_date else None
    # subject line after 'Sub:' or 'Subject:'
    subj = None
    m_sub = re.search(r"(?:Sub|Subject)\s*:\s*(.+)", text, re.IGNORECASE)
    if m_sub:
        subj = m_sub.group(1).strip().split("\n")[0]
    m_dept = DEPT_RE.search(text)
    dept = m_dept.group(0).upper() if m_dept else None
    return {
        "circular_no": circular_no,
        "date": date,
        "subject": subj,
        "dept": dept,
        "filename": filename,
    }


def parse_pdf_bytes(pdf_bytes: bytes, filename: str) -> Tuple[List[Dict[str, Any]], str]:
    """Return list[chunk_payload], full_text."""
    if HAVE_DOCLING:
        # Minimal docling usage — adjust if your version differs
        doc = Document.from_bytes(pdf_bytes)
        text = doc.text
        full_text = text
    else:
        # reader = PdfReader(stream=pdf_bytes)
        # pages = [p.extract_text() or "" for p in reader.pages]
        # full_text = "\n\n".join(pages)
        reader = PdfReader(BytesIO(pdf_bytes))  # <-- fix
        pages = [p.extract_text() or "" for p in reader.pages]
        full_text = "\n\n".join(pages)
    meta = extract_metadata(full_text, filename)
    lang = _detect_lang(full_text)
    chunks = _chunk_text(full_text)
    payloads: List[Dict[str, Any]] = []
    for i, ch in enumerate(chunks, start=1):
        payload = {
            **meta,
            "section": None,
            "page_ref": None,
            "lang": lang,
            "chunk_id": f"{filename}::chunk_{i}",
            "text": ch,
        }
        payloads.append(payload)
    return payloads, full_text