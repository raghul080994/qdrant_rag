# backend/models.py

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class UploadResponse(BaseModel):
    documents_ingested: int
    chunks_created: int

class StatSummary(BaseModel):
    total_documents: int
    total_chunks: int
    by_department: Dict[str, int]
    by_month: Dict[str, int]
    # NEW
    qdrant_points: int | None = None
    qdrant_vectors: int | None = None
    qdrant_segments: int | None = None
    storage_bytes: int | None = None          # optional if you later add disk-walk/snapshot
    storage_human: str | None = None          # optional human-readable
    storage_approx_bytes: int | None = None   # ✅ new (vector-size estimate)
    storage_approx_human: str | None = None   # ✅ new

class QueryRequest(BaseModel):
    query: str
    top_k: int = 8
    do_rerank: bool = True

class Reference(BaseModel):
    circular_no: Optional[str] = None
    date: Optional[str] = None
    subject: Optional[str] = None
    dept: Optional[str] = None
    section: Optional[str] = None
    filename: Optional[str] = None
    page_ref: Optional[str] = None
    score: Optional[float] = None

class QueryAnswer(BaseModel):
    answer: str
    references: List[Reference] = Field(default_factory=list)

class Chunk(BaseModel):
    id: str
    text: str
    metadata: Dict[str, Any]


  