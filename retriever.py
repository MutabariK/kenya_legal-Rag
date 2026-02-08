# retriever.py (optimized for latency: embed once per request)
from __future__ import annotations

from typing import List, Dict, Any, Optional, Tuple
import re

import chromadb
from chromadb.config import Settings

from config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    TOP_K,
    DEBUG_RETRIEVAL,
    FAQ_BOOST,
    MAX_SOURCE_CHARS,
    MAX_SOURCES_TOTAL_CHARS,
)
from ollama_client import ollama_embed, OllamaError


# -----------------------------
# Light heuristics
# -----------------------------
def detect_lang(text: str) -> str:
    tl = (text or "").lower()
    sw_markers = [
        "tafadhali", "naomba", "eleza", "ueleze", "katiba", "sheria", "haki",
        "ibara", "kifungu", "mahakama", "serikali", "kwa kiswahili", "kiswahili",
        "ina maana gani", "ni nini"
    ]
    if any(w in tl for w in sw_markers) or re.search(r"\b(sw|kiswahili|swahili)\b", tl):
        return "sw"
    return "en"


def detect_topic(q: str) -> str:
    ql = (q or "").lower()

    if any(t in ql for t in [
        "cyber", "cybercrime", "cybercrimes", "computer misuse", "mtandao", "uhalifu wa mtandao",
        "nc4", "incident", "incidents", "report", "reporting", "phishing", "ransomware",
        "unauthorized access", "critical information infrastructure", "cii"
    ]):
        return "cyber"

    if any(t in ql for t in [
        "privacy", "data protection", "personal data", "faragha", "ulinzi wa data",
        "article 31", "ibara 31",
        "odpc", "data commissioner",
        "register", "registration", "mandatory registration", "registration certificate",
        "certificate", "renewal", "valid", "validity", "timeline", "how long",
        "data controller", "data processor", "established in kenya"
    ]):
        return "privacy"

    if any(t in ql for t in [
        "judiciary", "court", "courts", "judicial", "article 159", "article 160", "article 161",
        "mahakama", "jsc", "judicial service commission",
        "e-filing", "efiling", "case status", "file a case", "mandate"
    ]):
        return "judiciary"

    if any(t in ql for t in [
        "bill of rights", "human rights", "haki za binadamu",
        "fundamental freedoms", "uhuru",
        "article 19", "article 20", "article 21", "article 22",
        "ibara 19", "ibara 20", "ibara 21", "ibara 22"
    ]):
        return "human_rights"

    return "general"


# -----------------------------
# Chroma access
# -----------------------------
def get_collection():
    client = chromadb.PersistentClient(
        path=CHROMA_DIR,
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(COLLECTION_NAME)


def _expand_query(query: str, topic: str) -> str:
    base = (query or "").strip()
    if not base:
        return ""

    if topic == "cyber":
        extra = (
            " cybercrime offences unauthorized access incident reporting NC4 "
            "critical information infrastructure CII regulations"
        )
    elif topic == "privacy":
        extra = (
            " data protection ODPC data commissioner data controller data processor "
            "registration process registration certificate renewal validity timeline "
            "exemptions established in Kenya scope"
        )
    elif topic == "judiciary":
        extra = (
            " Judiciary mandate judicial authority courts e-filing filing case "
            "Article 159 Article 160 Article 161 Judicial Service Commission"
        )
    elif topic == "human_rights":
        extra = " Bill of Rights human rights fundamental freedoms Article 19 Article 20 Article 21 Article 22"
    else:
        extra = ""

    return f"{base}{extra}".strip()


def _debug_print(hits: List[Dict[str, Any]], title: str):
    if not DEBUG_RETRIEVAL:
        return
    print(f"\n=== RETRIEVAL DEBUG: {title} ===")
    for i, h in enumerate(hits[:10], 1):
        m = h.get("meta") or {}
        print(
            f"[{i}] id={h.get('id')} src={m.get('source_file') or m.get('doc_title')} "
            f"org={m.get('source_org')} kind={m.get('doc_kind')} law_type={m.get('law_type')} "
            f"doc_id={m.get('doc_id')} page={m.get('page')} article={m.get('article')} chunk={m.get('chunk')} "
            f"dist={h.get('distance')}"
        )
        print((h.get("text") or "")[:240])
        print("------")


def _dedupe(hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for h in hits:
        m = h.get("meta") or {}
        key = (
            h.get("id"),
            m.get("source_file"),
            m.get("page"),
            m.get("chunk"),
            m.get("article"),
            m.get("doc_id"),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
    return out


def _faq_boost(hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not hits:
        return hits

    boosted = []
    for h in hits:
        m = h.get("meta") or {}
        doc_kind = (m.get("doc_kind") or "").lower()
        src = (m.get("source_file") or m.get("doc_title") or "").lower()

        b = 0.0
        if doc_kind == "faq" or "faq" in src or "faqs" in src:
            b = float(FAQ_BOOST)

        nh = dict(h)
        try:
            nh["distance"] = max(0.0, float(h.get("distance") or 0.0) - b)
        except Exception:
            pass
        boosted.append(nh)

    return sorted(boosted, key=lambda x: x.get("distance", 1e9))


def _merge_and_rank(*groups: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    for g in groups:
        merged.extend(g)
    merged = _dedupe(merged)
    merged = _faq_boost(merged)
    return merged[:k]


def _query_chroma_with_emb(
    q_emb: List[float],
    *,
    k: int,
    where: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    col = get_collection()
    try:
        if hasattr(col, "count") and col.count() == 0:
            return []
    except Exception:
        pass

    kwargs = dict(
        query_embeddings=[q_emb],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    if where:
        kwargs["where"] = where

    res = col.query(**kwargs)

    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]
    ids = (res.get("ids") or [[]])[0]

    out: List[Dict[str, Any]] = []
    for d, m, dist, _id in zip(docs, metas, dists, ids):
        out.append({"id": _id, "text": d, "meta": (m or {}), "distance": dist})
    return out


def _safe_query_with_emb(
    q_emb: List[float],
    *,
    k: int,
    wheres: List[Optional[Dict[str, Any]]],
    title: str
) -> List[Dict[str, Any]]:
    for idx, w in enumerate(wheres, 1):
        hits = _query_chroma_with_emb(q_emb, k=k, where=w)
        if hits:
            _debug_print(hits, f"{title} (where #{idx}: {w})")
            return hits
        if DEBUG_RETRIEVAL:
            print(f"\n=== RETRIEVAL DEBUG: {title} (where #{idx} returned 0) ===\nwhere={w}")
    return []


# -----------------------------
# Main retrieval entrypoint
# -----------------------------
def retrieve_hits(query: str, *, topic: Optional[str] = None, k: int = TOP_K) -> List[Dict[str, Any]]:
    topic = topic or detect_topic(query)
    q2 = _expand_query(query, topic)

    # 🔥 One embedding per user question
    try:
        q_emb = ollama_embed([q2])[0]
    except OllamaError:
        return []

    k_internal = max(k, 10)

    if topic == "human_rights":
        hits = _safe_query_with_emb(
            q_emb, k=k_internal,
            wheres=[{"law_type": "constitution"}, None],
            title="human_rights"
        )
        hits = _faq_boost(hits)
        return hits[:k]

    if topic == "judiciary":
        constitution = _safe_query_with_emb(
            q_emb, k=k_internal,
            wheres=[{"law_type": "constitution"}, None],
            title="judiciary constitution"
        )
        judiciary_faq = _safe_query_with_emb(
            q_emb, k=k_internal,
            wheres=[{"doc_id": "judiciary_faq"}, {"doc_kind": "faq", "source_org": "judiciary"}, None],
            title="judiciary faq"
        )
        merged = _merge_and_rank(constitution, judiciary_faq, k=k)
        _debug_print(merged, "judiciary merged")
        return merged

    if topic == "cyber":
        acts = _safe_query_with_emb(
            q_emb, k=k_internal,
            wheres=[{"doc_id": {"$in": ["cybercrimes_act_cap_79c", "cybercrimes_amendment_2025"]}}, None],
            title="cyber acts"
        )
        nc4_faq = _safe_query_with_emb(
            q_emb, k=k_internal,
            wheres=[{"doc_id": "nc4_faq"}, {"doc_kind": "faq", "source_org": "nc4"}, None],
            title="cyber nc4 faq"
        )
        merged = _merge_and_rank(acts, nc4_faq, k=k)
        _debug_print(merged, "cyber merged")
        return merged

    if topic == "privacy":
        constitution = _safe_query_with_emb(
            q_emb, k=k_internal,
            wheres=[{"law_type": "constitution"}, None],
            title="privacy constitution"
        )
        dpa = _safe_query_with_emb(
            q_emb, k=k_internal,
            wheres=[{"doc_id": "data_protection_act_2019"}, None],
            title="privacy DPA"
        )
        odpc_faq = _safe_query_with_emb(
            q_emb, k=k_internal,
            wheres=[{"doc_id": "odpc_faq"}, {"doc_kind": "faq", "source_org": "odpc"}, None],
            title="privacy ODPC faq"
        )
        merged = _merge_and_rank(constitution, dpa, odpc_faq, k=k)
        _debug_print(merged, "privacy merged")
        return merged

    hits = _query_chroma_with_emb(q_emb, k=k_internal, where=None)
    hits = _faq_boost(hits)
    _debug_print(hits, "general")
    return hits[:k]


# -----------------------------
# Prompt / citations helpers
# -----------------------------
def build_sources_block(
    hits: List[Dict[str, Any]],
    max_sources: int = 6,
    *,
    max_chars_per_source: int = MAX_SOURCE_CHARS,
    max_total_chars: int = MAX_SOURCES_TOTAL_CHARS,
) -> str:
    blocks: List[str] = []
    total = 0

    for i, h in enumerate(hits[:max_sources], 1):
        m = h.get("meta") or {}
        title = m.get("doc_title") or m.get("source_file") or "Unknown"
        doc_kind = (m.get("doc_kind") or "").lower()
        source_org = (m.get("source_org") or "").strip().lower()
        law_type = (m.get("law_type") or "").lower()
        article = (m.get("article") or "").strip()
        section = (m.get("section") or "").strip()
        sp = m.get("start_page") or m.get("page")
        ep = m.get("end_page") or m.get("page")

        ref_bits = [title]
        if doc_kind == "faq" and source_org:
            ref_bits.append(f"{source_org.upper()} FAQ")
        if law_type == "constitution" and article:
            ref_bits.append(f"Art. {article}")
        elif section:
            ref_bits.append(f"s. {section}")
        if sp is not None and ep is not None:
            ref_bits.append(f"pp. {sp}–{ep}" if sp != ep else f"p. {sp}")

        ref = ", ".join(ref_bits)

        txt = (h.get("text") or "").strip()
        if len(txt) > max_chars_per_source:
            txt = txt[:max_chars_per_source].rstrip() + " …"

        block = f"[{i}] SOURCE: {ref}\n{txt}"
        if total + len(block) > max_total_chars:
            break

        blocks.append(block)
        total += len(block)

    return "\n\n".join(blocks)


def format_citations(hits_used: List[Dict[str, Any]]) -> str:
    lines = []
    for i, h in enumerate(hits_used, 1):
        m = h.get("meta") or {}
        src = m.get("source_file") or m.get("doc_title") or "unknown"
        doc_kind = (m.get("doc_kind") or "").lower()
        source_org = (m.get("source_org") or "").strip().lower()
        law_type = (m.get("law_type") or "").lower()
        article = (m.get("article") or "").strip()
        page = m.get("page")
        chunk = m.get("chunk")

        extra = ""
        if doc_kind == "faq" and source_org:
            extra = f" ({source_org.upper()} FAQ)"

        if law_type == "constitution" and article:
            sp = m.get("start_page")
            ep = m.get("end_page")
            if sp is not None and ep is not None:
                lines.append(f"[{i}] {src} (Art. {article}, pp. {sp}–{ep}){extra}")
            else:
                lines.append(f"[{i}] {src} (Art. {article}){extra}")
        elif page is not None:
            if chunk is not None:
                lines.append(f"[{i}] {src} (page {page}, chunk {chunk}){extra}")
            else:
                lines.append(f"[{i}] {src} (page {page}){extra}")
        else:
            lines.append(f"[{i}] {src}{extra}")

    return "\n".join(lines)


# NOTE:
# build_chat_messages remains in your existing file if you have it elsewhere.
# If it was also inside your old retriever.py, keep it or copy it unchanged.
