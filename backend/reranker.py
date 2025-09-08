# backend/reranker.py

import os
from sentence_transformers import CrossEncoder
from functools import lru_cache

RERANKER_NAME = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

@lru_cache(maxsize=1)
def get_reranker():
    return CrossEncoder(RERANKER_NAME)


def rerank(query: str, passages: list[str]) -> list[int]:
    """Return indices of passages sorted by relevance (desc)."""
    if not passages:
        return []
    model = get_reranker()
    pairs = [(query, p) for p in passages]
    scores = model.predict(pairs)
    order = sorted(range(len(passages)), key=lambda i: float(scores[i]), reverse=True)
    return order