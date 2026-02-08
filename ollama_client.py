from __future__ import annotations
from typing import Any, Dict, List, Optional
import requests

from config import OLLAMA_HOST, OLLAMA_CHAT_MODEL, OLLAMA_EMBED_MODEL


class OllamaError(RuntimeError):
    pass


def _post(path: str, payload: Dict[str, Any], timeout: int = 600) -> Dict[str, Any]:
    url = f"{OLLAMA_HOST}{path}"
    try:
        r = requests.post(url, json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.RequestException as e:
        raise OllamaError(f"{e} (url={url})") from e


def ollama_embed(texts: List[str], model: str = OLLAMA_EMBED_MODEL) -> List[List[float]]:
    """Embeddings using Ollama native endpoint /api/embeddings.

    Returns a list of vectors (same length as texts).
    """
    if not texts:
        return []
    vecs: List[List[float]] = []
    # Ollama endpoint accepts one input per request; keep it simple and reliable.
    for t in texts:
        data = _post("/api/embeddings", {"model": model, "prompt": t}, timeout=600)
        emb = data.get("embedding")
        if not isinstance(emb, list):
            raise OllamaError("Unexpected embeddings response (no 'embedding' list).")
        vecs.append(emb)
    return vecs


def ollama_chat(system: str, user: str, model: str = OLLAMA_CHAT_MODEL, temperature: float = 0.0) -> str:
    """Chat using Ollama native endpoint /api/chat."""
    data = _post(
        "/api/chat",
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {"temperature": temperature},
            "stream": False,
        },
        timeout=600,
    )
    msg = (data.get("message") or {}).get("content")
    if not isinstance(msg, str):
        raise OllamaError("Unexpected chat response (no message.content).")
    return msg
