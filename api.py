from __future__ import annotations

import json
import time
import traceback
from typing import Any, Dict, List, Optional, Union

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag import answer

app = FastAPI(title="Kenya Legal RAG API", version="1.0.0")


# -----------------------------
# Schemas
# -----------------------------
class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=5000)


class Citation(BaseModel):
    source: str
    section: Optional[str] = None
    quote: Optional[str] = None
    score: Optional[float] = None
    chunk_id: Optional[str] = None
    page: Optional[Union[int, str]] = None
    url: Optional[str] = None


class AskResponse(BaseModel):
    language: Optional[str] = None
    answer: str
    citations: List[Citation] = []
    meta: Dict[str, Any] = {}


# -----------------------------
# Helpers
# -----------------------------
def _coerce_citations(raw: Any) -> List[Dict[str, Any]]:
    """
    Accepts:
      - list[dict] (preferred)
      - dict
      - JSON string representing list/dict
      - plain string (wrap as a single citation)
      - None/empty => []
    Returns: list[dict]
    """
    if raw is None:
        return []

    # Already structured
    if isinstance(raw, list):
        return [c for c in raw if isinstance(c, dict)]
    if isinstance(raw, dict):
        return [raw]

    # String -> try JSON, else wrap
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        try:
            obj = json.loads(s)
            if isinstance(obj, list):
                return [c for c in obj if isinstance(c, dict)]
            if isinstance(obj, dict):
                return [obj]
        except Exception:
            # raw text citations
            return [{"source": "Citations", "quote": s}]

    # Fallback
    return [{"source": "Citations", "quote": str(raw)}]


def _basic_meta(result: Dict[str, Any], latency_ms: int, question: str) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "latency_ms": latency_ms,
        "question_chars": len(question),
    }

    # If your rag.answer already returns these, we forward them
    # (safe no-ops if missing)
    for k in [
        "retrieved_k",
        "sources_count",
        "model",
        "collection",
        "top_k",
        "debug",
    ]:
        if k in result:
            meta[k] = result.get(k)

    return meta


# -----------------------------
# Routes
# -----------------------------
@app.get("/health")
def health():
    # You can enhance this to check Chroma exists, collection count, model reachable, etc.
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    t0 = time.time()
    try:
        result = answer(req.question) or {}

        # Normalize citations
        citations_raw = result.get("citations", [])
        citations_list = _coerce_citations(citations_raw)

        latency_ms = int((time.time() - t0) * 1000)

        payload = {
            "language": result.get("language"),
            "answer": result.get("answer", ""),
            "citations": citations_list,
            "meta": _basic_meta(result, latency_ms, req.question),
        }

        # Guard: never return empty answer
        if not payload["answer"]:
            payload["answer"] = "No answer was generated. Please try rephrasing your question."

        return payload

    except HTTPException:
        raise
    except Exception as e:
        # Full trace in server logs
        print("ERROR in /ask:\n", traceback.format_exc())

        # User-safe error (don’t leak internals in detail for a public demo)
        raise HTTPException(
            status_code=500,
            detail="Internal error while answering the question. Check server logs.",
        )
