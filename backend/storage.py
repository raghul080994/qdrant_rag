# backend/storage.py

import os
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
import os
from qdrant_client.models import CollectionInfo

COLLECTION = os.getenv("QDRANT_COLLECTION", "sebi_circulars")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

client = QdrantClient(url=QDRANT_URL)

VECTOR_SIZE = 384  # all-MiniLM-L6-v2 output

SCHEMA_PAYLOAD = {
    "circular_no": str,
    "date": str,
    "subject": str,
    "dept": str,
    "section": str,
    "filename": str,
    "page_ref": str,
    "lang": str,
}

def ensure_collection():
    exists = client.collection_exists(collection_name=COLLECTION)
    if not exists:
        client.recreate_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


def upsert_points(points: List[PointStruct]):
    ensure_collection()
    client.upsert(collection_name=COLLECTION, points=points)


def count_points() -> int:
    ensure_collection()
    info = client.get_collection(COLLECTION)
    return info.points_count or 0


def count_by_field(field: str) -> Dict[str, int]:
    # lightweight aggregation by pulling distinct values (approx by filtering common cats)
    # for demo-scale we can sample via scroll; production: use snapshots/export
    ensure_collection()
    buckets: Dict[str, int] = {}
    offset = None
    while True:
        res = client.scroll(collection_name=COLLECTION, limit=1000, offset=offset)
        points, next_off = res[0], res[1]
        for p in points:
            val = p.payload.get(field, "Unknown")
            buckets[val] = buckets.get(val, 0) + 1
        if next_off is None:
            break
        offset = next_off
    return buckets


def search(vector: List[float], top_k: int = 8, filters: Dict[str, str] | None = None):
    ensure_collection()
    f = None
    if filters:
        conditions = [FieldCondition(key=k, match=MatchValue(value=v)) for k, v in filters.items()]
        f = Filter(must=conditions)
    return client.search(collection_name=COLLECTION, query_vector=vector, limit=top_k, query_filter=f)




QDRANT_STORAGE_DIR = os.getenv("QDRANT_STORAGE_DIR", "/qdrant/storage")  # docker volume path

def get_collection_info() -> CollectionInfo:
    ensure_collection()
    return client.get_collection(COLLECTION)

def get_storage_bytes(path: str | None = None) -> int:
    """Return total bytes used by the Qdrant storage directory (host path if mounted into the container)."""
    root = path or QDRANT_STORAGE_DIR
    total = 0
    if not os.path.exists(root):
        return 0
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            fpath = os.path.join(dirpath, fname)
            try:
                total += os.path.getsize(fpath)
            except OSError:
                pass
    return total