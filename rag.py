# rag.py  (DROP-IN FIX: legal-hierarchy safe + prevents the flagged DPA/ODPC mixing error)
from __future__ import annotations

from typing import Dict
import re

from safety import safety_check, disclaimer
from ollama_client import ollama_chat, OllamaError

from retriever import (
    detect_lang,
    detect_topic,
    retrieve_hits,
    build_sources_block,
    format_citations,
)

NOT_FOUND_EN = "Not found in the provided documents."
NOT_FOUND_SW = "Haikupatikana kwenye nyaraka zilizotolewa."
SCOPE_GATE_EN = "This assistant is configured to answer Kenya legal questions based on your uploaded legal documents."
SCOPE_GATE_SW = "Msaidizi huyu umeundwa kujibu maswali ya kisheria ya Kenya kwa kutumia nyaraka ulizopakia."


def is_probably_in_scope(q: str) -> bool:
    """
    Soft scope check: allow legal + procedural regulatory FAQ questions.
    This prevents incorrectly gating ODPC/NC4/Judiciary procedural queries.
    """
    ql = (q or "").lower()
    keys = [
        # core legal
        "act", "constitution", "law", "court", "article", "section", "kenya",
        "katiba", "sheria", "mahakama", "haki",
        # privacy / ODPC
        "data protection", "privacy", "personal data", "odpc", "data commissioner",
        "data controller", "data processor", "register", "registration", "certificate", "renewal",
        # cyber / NC4
        "cybercrime", "cybercrimes", "computer misuse", "nc4", "incident", "report", "reporting",
        "cii", "critical information infrastructure",
        # judiciary service procedures
        "e-filing", "efiling", "file a case", "case status", "judiciary",
        # sw
        "mtandao", "faragha", "ulinzi wa data", "usajili", "cheti", "upyaishaji", "tukio",
    ]
    return any(k in ql for k in keys)


def normalize_model_output(text: str, lang: str) -> str:
    """Clean minor artifacts without deleting legitimate 'Not found...' answers."""
    t = (text or "").strip()
    if not t:
        return ""
    t = "\n".join([ln.rstrip() for ln in t.splitlines()]).strip()

    nf = NOT_FOUND_SW if lang == "sw" else NOT_FOUND_EN
    lines = [ln for ln in t.splitlines() if ln.strip()]
    collapsed = []
    seen_nf = False
    for ln in lines:
        if ln.strip() == nf:
            if seen_nf:
                continue
            seen_nf = True
        collapsed.append(ln)
    return "\n".join(collapsed).strip()


def _has_constitution(hits) -> bool:
    for h in hits:
        m = h.get("meta") or {}
        if (m.get("law_type") or "").lower() == "constitution":
            return True
        sf = (m.get("source_file") or "").lower()
        if "constitution" in sf:
            return True
    return False


# -------------------------------------------------------------------
# Focused guardrail to fix the flagged error:
# If turnover/employee thresholds appear, they MUST be labeled as ODPC FAQ
# (and explicitly NOT presented as Act text), otherwise we soften/qualify it.
# -------------------------------------------------------------------
_THRESHOLD_PAT = re.compile(r"(five\s+million|5\s*million|ten\s+employees|10\s*employees)", re.I)


def _fix_privacy_threshold_attribution(answer_text: str, lang: str) -> str:
    """
    Very narrow, targeted correction for the flagged issue:
    - If the model mentions the common ODPC threshold numbers but doesn't clearly
      attribute them to ODPC FAQs/guidance, we inject a short qualifier line.
    """
    t = answer_text or ""
    if not _THRESHOLD_PAT.search(t):
        return t

    t_low = t.lower()
    has_odpc = "odpc" in t_low
    has_faq = "faq" in t_low

    if has_odpc and has_faq:
        # Already attributed; still ensure it is not phrased as "Act provides..."
        # (We won't over-edit; keep minimal.)
        return t

    # Insert a one-line qualifier near the top without changing structure too much.
    qualifier_en = (
        "Note: Any turnover/employee thresholds mentioned are from ODPC guidance/FAQs (or related subsidiary rules), "
        "and are not stated in the Act text unless explicitly shown in the provided sources."
    )
    qualifier_sw = (
        "Kumbuka: Viwango vya mapato/idadi ya wafanyakazi (kama vimetajwa) vinatokana na mwongozo/FAQs za ODPC "
        "(au kanuni zinazohusiana), si lazima viwe kwenye maandishi ya Act isipokuwa vimeonyeshwa wazi kwenye vyanzo vilivyotolewa."
    )

    qualifier = qualifier_sw if lang == "sw" else qualifier_en

    # If answer begins with a bullet list, place qualifier before the list.
    return qualifier + "\n\n" + t


def _system_prompt(lang: str) -> str:
    if lang == "sw":
        return (
            "Wewe ni msaidizi wa maelezo ya kisheria nchini Kenya.\n\n"
            "KANUNI MUHIMU (lazima uzifuate):\n"
            "1) Tumia TU vyanzo (SOURCES) vilivyotolewa. Usibuni.\n"
            "2) Usichanganye Sheria (Act), Kanuni/Regulations, na FAQs kana kwamba ni kitu kimoja.\n"
            "3) USIandike viwango vya namba (mapato, idadi ya wafanyakazi, ada, muda, misamaha) kama ni vya Act\n"
            "   isipokuwa vimeandikwa wazi ndani ya Act kwenye SOURCES.\n"
            "4) Ukiitumia FAQ, itaje wazi kama mwongozo: “Kulingana na ODPC FAQs...”\n"
            "5) Usitoe sehemu ya 'References:' au kuiga mistari ya 'SOURCE:' kutoka kwenye SOURCES.\n"
            "   Badala yake, tumia alama za [n] ndani ya majibu tu.\n"
            "6) Kila madai mahsusi ya kweli yaishie na angalau rejea moja [n].\n"
            "7) Kuwa mfupi (CPU mode): tumia nukta.\n\n"
            f'Kama jibu halipo kwenye SOURCES, sema: "{NOT_FOUND_SW}"'
        )
    return (
        "You are a Kenya legal information assistant.\n\n"
        "CRITICAL RULES (must follow):\n"
        "1) Use ONLY the provided SOURCES. Do not guess.\n"
        "2) Do NOT mix Acts, subsidiary Regulations, and institutional FAQs as if they are the same law.\n"
        "3) DO NOT present numeric thresholds (turnover, staff count), fees, timelines, exemptions, or registration criteria as being in an Act\n"
        "   unless the Act text in SOURCES explicitly states them.\n"
        "4) If info comes from an FAQ, label it clearly as guidance: “According to ODPC FAQs...”\n"
        "5) Do NOT output a 'References:' section and do NOT copy lines that begin with 'SOURCE:' from the SOURCES.\n"
        "   Instead, use citation markers [n] inline only.\n"
        "6) Every concrete factual claim must end with at least one citation marker [n].\n"
        "7) Be concise (CPU mode): prefer bullet points; avoid long quotes.\n\n"
        f'If the answer is not in SOURCES, say: "{NOT_FOUND_EN}"'
    )


def _user_prompt(question: str, sources_block: str, lang: str, max_citations: int) -> str:
    if lang == "sw":
        return (
            "SWALI:\n"
            f"{question}\n\n"
            "SOURCES (rejea kwa alama [n]):\n"
            f"{sources_block}\n\n"
            "MAJIBU:\n"
            "- Jibu kwa Kiswahili.\n"
            f"- Tumia alama za rejea [1]..[{max_citations}] kulingana na SOURCES.\n"
            f"- Kama halipo, andika sentensi hii pekee: {NOT_FOUND_SW}\n"
        )
    return (
        "QUESTION:\n"
        f"{question}\n\n"
        "SOURCES (cite using [n]):\n"
        f"{sources_block}\n\n"
        "ANSWER:\n"
        "- Answer in English.\n"
        f"- Use citation markers [1]..[{max_citations}] that correspond to the SOURCES.\n"
        f'- If not present, output exactly: "{NOT_FOUND_EN}".\n'
    )


def answer(question: str) -> Dict[str, str]:
    lang = detect_lang(question)

    s = safety_check(question)
    if not s.allow:
        msg = s.escalation_message or "Cannot comply."
        return {"language": lang, "answer": msg + "\n\n" + disclaimer(lang), "citations": ""}

    # Soft scope gate only for clearly unrelated questions
    if not is_probably_in_scope(question):
        gate = SCOPE_GATE_SW if lang == "sw" else SCOPE_GATE_EN
        return {"language": lang, "answer": gate + "\n\n" + disclaimer(lang), "citations": ""}

    topic = detect_topic(question)
    hits = retrieve_hits(question, topic=topic)

    # HARD STOP: only for human_rights require constitution presence.
    if topic == "human_rights" and (not hits or not _has_constitution(hits)):
        nf = NOT_FOUND_SW if lang == "sw" else NOT_FOUND_EN
        return {"language": lang, "answer": nf + "\n\n" + disclaimer(lang), "citations": ""}

    if not hits:
        nf = NOT_FOUND_SW if lang == "sw" else NOT_FOUND_EN
        return {"language": lang, "answer": nf + "\n\n" + disclaimer(lang), "citations": ""}

    # CPU tuning + less source mixing risk
    max_sources = 5
    sources_block = build_sources_block(hits, max_sources=max_sources)

    system = _system_prompt(lang)
    user = _user_prompt(question, sources_block, lang, max_sources)

    try:
        generated = ollama_chat(system=system, user=user, temperature=0.1)
        if not generated or not generated.strip():
            raise OllamaError("Empty response from model.")

        cleaned = normalize_model_output(generated, lang)
        if not cleaned:
            cleaned = NOT_FOUND_SW if lang == "sw" else NOT_FOUND_EN

        # Targeted fix for the flagged issue (privacy thresholds attribution)
        if topic == "privacy":
            cleaned = _fix_privacy_threshold_attribution(cleaned, lang)

        nf = NOT_FOUND_SW if lang == "sw" else NOT_FOUND_EN
        if cleaned.strip() == nf:
            return {"language": lang, "answer": cleaned + "\n\n" + disclaimer(lang), "citations": ""}

        final_text = cleaned + "\n\n" + disclaimer(lang)
        return {"language": lang, "answer": final_text, "citations": format_citations(hits[:max_sources])}

    except Exception:
        nf = NOT_FOUND_SW if lang == "sw" else NOT_FOUND_EN
        return {"language": lang, "answer": nf + "\n\n" + disclaimer(lang), "citations": ""}
