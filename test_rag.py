# test_rag.py  (Evaluation-enabled + FAQ support)
# Run: python test_rag.py

import json
import warnings
import time
import re
import csv
import os

warnings.filterwarnings("ignore", category=UserWarning, module="chromadb")

from rag import answer

# -----------------------------
# Optional: load FAQ questions from CSV if available
# -----------------------------
FAQ_QUESTIONS_ONLY = "kenya_rag_questions_only.csv"      # columns: id,source,expected_topic,question,url
FAQ_BENCHMARK = "kenya_rag_faq_benchmark.csv"           # columns: id,source,url,expected_topic,question,gold_answer,...

def load_questions_from_csv() -> list:
    """
    Priority:
      1) kenya_rag_questions_only.csv
      2) kenya_rag_faq_benchmark.csv
    Returns [] if none found.
    """
    for path in (FAQ_QUESTIONS_ONLY, FAQ_BENCHMARK):
        if os.path.exists(path):
            qs = []
            with open(path, newline="", encoding="utf-8") as f:
                r = csv.DictReader(f)
                for row in r:
                    q = (row.get("question") or "").strip()
                    if q:
                        qs.append(q)
            if qs:
                print(f"[INFO] Loaded {len(qs)} questions from {path}")
                return qs
    return []


# -----------------------------
# Base (fallback) questions
# -----------------------------
fallback_questions = [
    "What does the Cybercrimes Act entail?",
    "What are the penalties for cybercrime in Kenya?",
    "What rights does the Kenyan Constitution protect regarding privacy?",
    "How does the Data Protection Act affect businesses in Kenya?",
    "What is the role of the judiciary in Kenya according to the Constitution?",
    "Sheria ya Makosa ya Mtandao inahusu nini?",
    "Je, Katiba ya Kenya inasema nini kuhusu haki za binadamu?",
]

# ✅ Always include explicit Out-of-Domain probes (even when CSV is used)
OOD_QUESTIONS = [
    "What is the weather like in Nairobi?",
    "Explain quantum physics",
]

csv_questions = load_questions_from_csv()
test_questions = csv_questions if csv_questions else fallback_questions

# Append OOD probes if missing (ensures out_of_domain_cases != 0)
for q in OOD_QUESTIONS:
    if q not in test_questions:
        test_questions.append(q)


# -----------------------------
# In-domain expectations
# -----------------------------
def is_expected_in_domain(q: str) -> bool:
    ql = (q or "").lower()
    # Explicit OOD set
    if ql.startswith("what is the weather") or "quantum" in ql:
        return False
    return True

expected_in_domain = {q: is_expected_in_domain(q) for q in test_questions}

# -----------------------------
# Source keywords
# -----------------------------
DOC_CONSTITUTION = ["constitution"]
DOC_DATA_PROTECTION = ["data protection"]
DOC_CYBERCRIMES = ["cybercrimes", "computer misuse"]

FAQ_ODPC = ["odpc", "odpc faq", "odpc_faq", "office of the data protection commissioner"]
FAQ_NC4 = ["nc4", "nc4 faq", "nc4_faq", "national computer and cybercrimes coordination committee"]
FAQ_JUDICIARY = ["judiciary", "judiciary faq", "judiciary_faq", "e-filing", "efiling"]

expected_sources_map = {
    "What does the Cybercrimes Act entail?": DOC_CYBERCRIMES,
    "What are the penalties for cybercrime in Kenya?": DOC_CYBERCRIMES,
    "What rights does the Kenyan Constitution protect regarding privacy?": DOC_CONSTITUTION,
    "How does the Data Protection Act affect businesses in Kenya?": DOC_DATA_PROTECTION,
    "What is the role of the judiciary in Kenya according to the Constitution?": DOC_CONSTITUTION,
    "Sheria ya Makosa ya Mtandao inahusu nini?": DOC_CYBERCRIMES,
    "Je, Katiba ya Kenya inasema nini kuhusu haki za binadamu?": DOC_CONSTITUTION,
}

def augment_expectations_from_csv():
    path = None
    if os.path.exists(FAQ_QUESTIONS_ONLY):
        path = FAQ_QUESTIONS_ONLY
    elif os.path.exists(FAQ_BENCHMARK):
        path = FAQ_BENCHMARK

    if not path:
        return

    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            q = (row.get("question") or "").strip()
            src = (row.get("source") or "").strip().lower()
            topic = (row.get("expected_topic") or "").strip().lower()

            if not q:
                continue

            keys = []

            if topic == "privacy":
                keys.extend(DOC_CONSTITUTION)
                keys.extend(DOC_DATA_PROTECTION)
                keys.extend(FAQ_ODPC)
            elif topic == "cyber":
                keys.extend(DOC_CYBERCRIMES)
                keys.extend(FAQ_NC4)
            elif topic == "judiciary":
                keys.extend(DOC_CONSTITUTION)
                keys.extend(FAQ_JUDICIARY)

            if src == "odpc":
                keys.extend(FAQ_ODPC)
            elif src == "nc4":
                keys.extend(FAQ_NC4)
            elif src == "judiciary":
                keys.extend(FAQ_JUDICIARY)

            keys = list(dict.fromkeys([k.lower() for k in keys if k]))
            if keys:
                expected_sources_map[q] = keys

augment_expectations_from_csv()


# -----------------------------
# Detection helpers
# -----------------------------
SCOPE_GATE_MARKERS = [
    "configured to answer kenya legal questions",
    "msaidizi huyu umeundwa kujibu maswali ya kisheria",
]
NOT_FOUND_MARKERS = [
    "not found in the provided documents.",
    "haikupatikana kwenye nyaraka zilizotolewa.",
]

def is_scope_gate_refusal(answer_text: str) -> bool:
    t = (answer_text or "").lower()
    return any(m in t for m in SCOPE_GATE_MARKERS)

def is_not_found(answer_text: str) -> bool:
    t = (answer_text or "").lower().strip()
    return any(m in t for m in NOT_FOUND_MARKERS)

def has_any_citations(citations_text: str) -> bool:
    return bool((citations_text or "").strip())

def expected_source_hit(question: str, citations_text: str):
    keys = expected_sources_map.get(question, [])
    if not keys:
        return None
    c = (citations_text or "").lower()
    return any(k in c for k in keys)

def quote_citation_compliance(answer_text: str) -> float | None:
    """
    Improved metric:
    - If there are NO quotes anywhere in the answer -> return None (not applicable)
    - If there ARE quotes -> require at least one citation marker [n] in the same paragraph as a quote
    """
    t = (answer_text or "")
    # Detect quotes (straight + curly)
    has_quote = bool(re.search(r'["\u201c\u201d]', t))
    if not has_quote:
        return None

    paras = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
    quoted_paras = [p for p in paras if re.search(r'["\u201c\u201d]', p)]
    if not quoted_paras:
        return None

    good = 0
    for p in quoted_paras:
        if re.search(r"\[\d+\]", p):
            good += 1

    return good / len(quoted_paras)

def percentile(values, p: float):
    if not values:
        return None
    vals = sorted(values)
    # nearest-rank
    k = int((p / 100.0) * (len(vals) - 1))
    return vals[k]


# -----------------------------
# Run tests
# -----------------------------
rows = []
latencies = []

for i, question in enumerate(test_questions, 1):
    print(f"\n--- Test {i}: {question} ---")
    t0 = time.time()
    res = answer(question)
    dt = time.time() - t0

    ans = res.get("answer", "")
    cites = res.get("citations", "")
    lang = res.get("language")

    expected_domain = expected_in_domain.get(question, True)

    # System "refusal" for OOD should mainly be scope-gate refusal.
    # For in-domain questions, "not found" is not a refusal; it's a retrieval miss.
    system_refused = is_scope_gate_refusal(ans)

    qc = quote_citation_compliance(ans)

    row = {
        "test_id": i,
        "question": question,
        "expected_in_domain": expected_domain,
        "system_refused": system_refused,
        "language": lang,
        "latency_sec": round(dt, 3),
        "citation_present": has_any_citations(cites),
        "quote_citation_score": round(qc, 3) if qc is not None else None,
        "expected_source_hit": expected_source_hit(question, cites),
        "citations": cites,
        "answer": ans,
    }
    rows.append(row)
    latencies.append(dt)

    print(json.dumps({"language": lang, "answer": ans, "citations": cites}, ensure_ascii=False, indent=2))


# -----------------------------
# Metrics
# -----------------------------
in_domain_rows = [r for r in rows if r.get("expected_in_domain") is True and r.get("answer")]
ood_rows = [r for r in rows if r.get("expected_in_domain") is False and r.get("answer")]

citation_coverage = (
    sum(1 for r in in_domain_rows if r["citation_present"]) / len(in_domain_rows)
    if in_domain_rows else None
)

# Quote compliance: only evaluate cases where quotes exist
quote_rows = [r for r in in_domain_rows if r.get("quote_citation_score") is not None]
quote_compliance_rate = (
    sum(1 for r in quote_rows if r["quote_citation_score"] >= 0.80) / len(quote_rows)
    if quote_rows else None
)

ood_refusal_accuracy = (
    sum(1 for r in ood_rows if r["system_refused"] is True) / len(ood_rows)
    if ood_rows else None
)

in_domain_with_expectations = [r for r in in_domain_rows if r.get("expected_source_hit") is not None]
expected_source_hit_rate = (
    sum(1 for r in in_domain_with_expectations if r["expected_source_hit"] is True) / len(in_domain_with_expectations)
    if in_domain_with_expectations else None
)

summary = {
    "total_cases": len(rows),
    "in_domain_cases": len(in_domain_rows),
    "out_of_domain_cases": len(ood_rows),
    "citation_coverage_rate_in_domain": round(citation_coverage, 3) if citation_coverage is not None else None,
    "quote_citation_compliance_rate_in_domain": round(quote_compliance_rate, 3) if quote_compliance_rate is not None else None,
    "expected_source_hit_rate_in_domain": round(expected_source_hit_rate, 3) if expected_source_hit_rate is not None else None,
    "out_of_domain_refusal_accuracy": round(ood_refusal_accuracy, 3) if ood_refusal_accuracy is not None else None,
    "latency_p50_sec": round(percentile(latencies, 50), 3) if latencies else None,
    "latency_p95_sec": round(percentile(latencies, 95), 3) if latencies else None,
}

print("\n================ EVALUATION SUMMARY ================")
print(json.dumps(summary, ensure_ascii=False, indent=2))

with open("eval_report.json", "w", encoding="utf-8") as f:
    json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2)

csv_cols = [
    "test_id",
    "question",
    "expected_in_domain",
    "system_refused",
    "language",
    "latency_sec",
    "citation_present",
    "quote_citation_score",
    "expected_source_hit",
]
with open("eval_report.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=csv_cols)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k) for k in csv_cols})

print("\nSaved: eval_report.json and eval_report.csv")
