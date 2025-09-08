# backend/llm.py
from __future__ import annotations

import os
from typing import List, Dict, Any
from functools import lru_cache

from dotenv import load_dotenv
from openai import OpenAI

SYSTEM_PROMPT = (
    "You are a precise assistant answering questions about SEBI circulars. "
    "Answer concisely in English and include bullet-point references with circular number, date, "
    "and section hints if available. If the answer depends on multiple circulars, list them all. "
    "If unsure, say so."
)

@lru_cache(maxsize=1)
def _get_client() -> OpenAI:
    load_dotenv()  # ensure .env is read
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY in environment/.env")
    return OpenAI(api_key=api_key)

def _get_model_name() -> str:
    # Default to a lightweight, cost-effective model; change to "gpt-4o" if you have access
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini")

def build_prompt(query: str, contexts: List[Dict[str, Any]]) -> list[dict]:
    ref_lines = []
    for c in contexts:
        ref_lines.append(
            f"- {c.get('circular_no') or 'Unknown'} | {c.get('date') or '?'} | "
            f"{(c.get('subject') or '').strip()} | from {c.get('filename')}"
        )

    context_blob = "\n".join(
        f"[CTX {i+1}] {c.get('text','')}" for i, c in enumerate(contexts)
    )

    user = (
        f"Query: {query}\n\n"
        f"Relevant Contexts (top {len(contexts)}):\n{context_blob}\n\n"
        "Provide the answer. Then show 'References:' as bullet points.\n"
        "Known refs:\n" + "\n".join(ref_lines)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]

def chat_complete(messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 700) -> str:
    """
    Call OpenAI Chat Completions API and return the assistant text.
    """
    try:
        client = _get_client()
        model = _get_model_name()
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=float(temperature),
            max_tokens=int(max_tokens),
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"LLM call failed: {e}"

# Convenience used by main.py (question + single context string path)
def get_llm_answer(question: str, context: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Question: {question}\n\nContext:\n{context}\n\nAnswer clearly with references.",
        },
    ]
    return chat_complete(messages)
