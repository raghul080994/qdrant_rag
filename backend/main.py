# backend/main.py
from __future__ import annotations

import os
from typing import List, Dict, Any
from uuid import uuid4

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from qdrant_client.models import PointStruct

from .models import UploadResponse, StatSummary, QueryRequest, QueryAnswer, Reference
from .parsing import parse_pdf_bytes
from .embeddings import embed_texts, embed_text
from .reranker import rerank
from .storage import (
    upsert_points,
    search,
    count_points,
    count_by_field,
    ensure_collection,
    QDRANT_URL,
    COLLECTION,
)
from .llm import get_llm_answer  # now uses OpenAI under the hood
from .utils import month_bucket
from .storage import get_collection_info, get_storage_bytes
from qdrant_client import QdrantClient
# ---------------------------------------------------------------------
# App bootstrap
# ---------------------------------------------------------------------

load_dotenv()
app = FastAPI(title="SEBI-RAG-API", version="0.1.0")

# CORS (open for localhost/dev; tighten for prod)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ensure_collection()

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _format_context(contexts: List[Dict[str, Any]], max_chars_per_chunk: int = 1600) -> str:
    lines: List[str] = []
    for i, c in enumerate(contexts, start=1):
        head_parts = [
            c.get("circular_no") or "Unknown",
            c.get("date") or "?",
            (c.get("subject") or "").strip(),
            c.get("dept") or "",
            c.get("filename") or "",
        ]
        header = " | ".join([p for p in head_parts if p])
        text = (c.get("text") or "").strip().replace("\u0000", "")
        snippet = text[:max_chars_per_chunk]
        lines.append(f"[CTX {i}] {header}\n{snippet}")
    return "\n\n".join(lines)

# ---------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------

@app.post("/upload", response_model=UploadResponse)
async def upload(files: List[UploadFile] = File(...)):
    """
    Ingest PDFs: parse -> chunk -> embed -> upsert to Qdrant.
    """
    all_chunks: List[Dict[str, Any]] = []
    for f in files:
        pdf_bytes = await f.read()
        chunks, _ = parse_pdf_bytes(pdf_bytes, f.filename)
        all_chunks.extend(chunks)

    texts = [c["text"] for c in all_chunks]
    vectors = embed_texts(texts)

    points: List[PointStruct] = []
    for c, v in zip(all_chunks, vectors):
        pid = str(uuid4())
        payload = {
            "circular_no": c.get("circular_no"),
            "date": c.get("date"),
            "subject": c.get("subject"),
            "dept": c.get("dept"),
            "section": c.get("section"),
            "filename": c.get("filename"),
            "page_ref": c.get("page_ref"),
            "lang": c.get("lang"),
            "chunk_id": c.get("chunk_id"),
            "text": c.get("text"),
        }
        points.append(PointStruct(id=pid, vector=v, payload=payload))

    upsert_points(points)
    return UploadResponse(documents_ingested=len(files), chunks_created=len(points))

# @app.get("/stats", response_model=StatSummary)
# async def stats():
#     """
#     Return document/chunk counts and simple metadata aggregations.
#     """
#     total_chunks = count_points()
#     by_department = count_by_field("dept")

#     from qdrant_client import QdrantClient
#     qc = QdrantClient(url=QDRANT_URL)

#     # Month buckets
#     month_map: Dict[str, int] = {}
#     offset = None
#     while True:
#         pts, off = qc.scroll(collection_name=COLLECTION, limit=1000, offset=offset)
#         for p in pts:
#             m = month_bucket(p.payload.get("date"))
#             month_map[m] = month_map.get(m, 0) + 1
#         if off is None:
#             break
#         offset = off

#     # Unique filenames ~ total docs
#     files = set()
#     offset = None
#     while True:
#         pts, off = qc.scroll(collection_name=COLLECTION, limit=1000, offset=offset)
#         for p in pts:
#             fn = p.payload.get("filename")
#             if fn:
#                 files.add(fn)
#         if off is None:
#             break
#         offset = off

#     return StatSummary(
#         total_documents=len(files),
#         total_chunks=total_chunks,
#         by_department=by_department,
#         by_month=month_map,
#     )

@app.post("/query", response_model=QueryAnswer)
async def query(req: QueryRequest):
    """
    Query flow: embed -> retrieve -> (optional) rerank -> call OpenAI -> return answer + refs.
    """
    # 1) embed + retrieve
    qvec = embed_text(req.query)
    results = search(qvec, top_k=max(req.top_k, 4))

    contexts: List[Dict[str, Any]] = []
    passages: List[str] = []
    for r in results:
        ctx = {
            "text": r.payload.get("text", ""),
            "circular_no": r.payload.get("circular_no"),
            "date": r.payload.get("date"),
            "subject": r.payload.get("subject"),
            "dept": r.payload.get("dept"),
            "section": r.payload.get("section"),
            "filename": r.payload.get("filename"),
            "page_ref": r.payload.get("page_ref"),
            "score": float(r.score),
        }
        contexts.append(ctx)
        passages.append(ctx["text"])

    # 2) optional rerank
    if req.do_rerank and passages:
        order = rerank(req.query, passages)
        contexts = [contexts[i] for i in order[: min(5, len(order))]]

    # 3) compact context string
    ctx_blob = _format_context(contexts)

    # 4) call OpenAI
    try:
        answer_text = get_llm_answer(req.query, ctx_blob)
    except Exception as e:
        answer_text = f"LLM call failed: {e}"

    # 5) references
    refs = [
        Reference(
            circular_no=c.get("circular_no"),
            date=c.get("date"),
            subject=c.get("subject"),
            dept=c.get("dept"),
            section=c.get("section"),
            filename=c.get("filename"),
            page_ref=c.get("page_ref"),
            score=c.get("score"),
        )
        for c in contexts
    ]

    return QueryAnswer(answer=answer_text, references=refs)

# def _human_size(n: int | None) -> str:
#     if not n:
#         return "0 B"
#     units = ["B", "KB", "MB", "GB", "TB"]
#     i, f = 0, float(n)
#     while f >= 1024 and i < len(units) - 1:
#         f /= 1024.0
#         i += 1
#     return f"{f:.2f} {units[i]}"
def _human_size(n: int | None) -> str:
    if not n or n < 0:
        return "0 B"
    units = ["B", "KB", "MB", "GB", "TB"]
    i, f = 0, float(n)
    while f >= 1024 and i < len(units) - 1:
        f /= 1024.0
        i += 1
    return f"{f:.2f} {units[i]}"

@app.get("/stats", response_model=StatSummary)
async def stats():
    total_chunks = count_points()
    by_department = count_by_field("dept")

    qc = QdrantClient(url=QDRANT_URL)

    # Build month buckets + unique files (demo-scale scroll)
    month_map: Dict[str, int] = {}
    files = set()
    offset = None
    while True:
        pts, off = qc.scroll(collection_name=COLLECTION, limit=1000, offset=offset)
        for p in pts:
            m = month_bucket(p.payload.get("date"))
            month_map[m] = month_map.get(m, 0) + 1
            fn = p.payload.get("filename")
            if fn:
                files.add(fn)
        if off is None:
            break
        offset = off

    # --- Collection info (robust to client versions)
    ci = get_collection_info() if "get_collection_info" in globals() else qc.get_collection(COLLECTION)
    def _get(field, default=None):
        # handle pydantic object or plain dict
        if hasattr(ci, field):
            return getattr(ci, field, default)
        if isinstance(ci, dict):
            res = ci.get("result", ci)
            return res.get(field, default)
        return default

    points_count = _get("points_count", 0)
    vectors_count = _get("vectors_count", None)
    segments_count = _get("segments_count", None)

    # Extract vector dimension (works for qdrant-client pydantic objects)
    try:
        vec_dim = getattr(ci.config.params.vectors, "size", None)
    except Exception:
        vec_dim = None
    # Fallback if dict
    if vec_dim is None and isinstance(ci, dict):
        res = ci.get("result", ci)
        vec_dim = (
            (((res.get("config") or {}).get("params") or {}).get("vectors") or {}).get("size")
        )

    # --- Approx storage based on vectors (float32 = 4 bytes)
    approx_bytes = None
    if points_count and vec_dim:
        approx_bytes = int(points_count) * int(vec_dim) * 4
    approx_human = _human_size(approx_bytes)

    # (optional) if you also compute real disk usage elsewhere:
    # storage_b = get_storage_bytes()
    # storage_h = _human_size(storage_b)

    return StatSummary(
        total_documents=len(files),
        total_chunks=total_chunks,
        by_department=by_department,
        by_month=month_map,
        qdrant_points=points_count,
        qdrant_vectors=vectors_count,
        qdrant_segments=segments_count,
        # storage_bytes=storage_b,          # keep if you use disk-walk
        # storage_human=storage_h,          # keep if you use disk-walk
        storage_approx_bytes=approx_bytes,   # ✅ new
        storage_approx_human=approx_human,   # ✅ new
    )