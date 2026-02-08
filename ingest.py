# ingest.py
# Kenya-law RAG ingestion with:
# - Better PDF extraction (PyMuPDF)
# - Header/footer stripping
# - Constitution Article-level chunking
# - Sentence chunking for other docs
# - Ollama embeddings + Chroma upsert
#
# Improved FAQ support:
# - Cleaner HTML extraction (removes scripts/styles/nav noise)
# - FAQ chunking by Question/Answer blocks (better retrieval)
# - Robust FAQ classification (filename + path hints)

import os
import glob
import re
from typing import List, Dict, Tuple
from collections import Counter

import chromadb
from chromadb.config import Settings
import fitz  # PyMuPDF
from bs4 import BeautifulSoup

from config import DOCS_DIR, CHROMA_DIR, COLLECTION_NAME, CHUNK_SIZE, CHUNK_OVERLAP
from ollama_client import ollama_embed, OllamaError


# -----------------------------
# Cleaning utilities
# -----------------------------
def _clean_text(t: str) -> str:
    t = (t or "").replace("\x00", " ").replace("\u00a0", " ")
    t = re.sub(r"-\s*\n\s*", "", t)               # hyphenated line wrap
    t = re.sub(r"[ \t]+", " ", t)                 # collapse spaces
    t = re.sub(r"\n{3,}", "\n\n", t)              # collapse big gaps
    t = re.sub(r"(?<!\n)\n(?!\n)", " ", t)        # single newline -> space
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


# -----------------------------
# PDF extraction (PyMuPDF)
# -----------------------------
def read_pdf_pages(path: str) -> List[Tuple[int, str]]:
    doc = fitz.open(path)
    pages: List[Tuple[int, str]] = []
    for idx in range(len(doc)):
        txt = doc[idx].get_text("text") or ""
        pages.append((idx + 1, _clean_text(txt)))
    return pages


def _learn_repeated_lines(
    pages: List[Tuple[int, str]],
    min_len: int = 12,
    min_ratio: float = 0.25,
    top_k: int = 30
) -> set:
    candidates: List[str] = []
    for _, text in pages:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        head = lines[:5]
        tail = lines[-5:] if len(lines) >= 5 else []
        for ln in head + tail:
            if len(ln) >= min_len:
                candidates.append(ln)

    freq = Counter(candidates)
    threshold = max(2, int(len(pages) * min_ratio))
    repeated = {ln for ln, c in freq.items() if c >= threshold}
    most_common = {ln for ln, _ in freq.most_common(top_k)}
    return repeated.intersection(most_common)


def strip_headers_footers(pages: List[Tuple[int, str]]) -> List[Tuple[int, str]]:
    repeated = _learn_repeated_lines(pages)
    cleaned: List[Tuple[int, str]] = []
    for page_no, text in pages:
        out_lines: List[str] = []
        for ln in text.splitlines():
            s = ln.strip()
            if s in repeated:
                continue
            if re.fullmatch(r"\d{1,4}", s):  # standalone page numbers
                continue
            out_lines.append(ln)
        cleaned.append((page_no, _clean_text("\n".join(out_lines))))
    return cleaned


# -----------------------------
# HTML/TXT readers
# -----------------------------
def read_html(path: str) -> str:
    """
    Cleaner HTML extraction:
    - Remove script/style/noscript
    - Prefer main/article if present
    - Return visible text with line breaks
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f.read(), "html.parser")

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    # Prefer main content if available
    main = soup.find("main") or soup.find("article") or soup.body or soup
    text = main.get_text("\n")

    return text


def read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


# -----------------------------
# Chunking
# -----------------------------
_SENT_SPLIT = re.compile(r"(?<=[\.!?;:])\s+")

def sentence_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []

    sents = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    chunks: List[str] = []
    buf: List[str] = []
    buf_len = 0

    def flush():
        nonlocal buf, buf_len
        if buf:
            chunks.append(" ".join(buf).strip())
        buf = []
        buf_len = 0

    for s in sents:
        if buf_len + len(s) + 1 <= chunk_size:
            buf.append(s)
            buf_len += len(s) + 1
        else:
            flush()
            buf.append(s)
            buf_len = len(s) + 1

    flush()

    if overlap <= 0 or len(chunks) <= 1:
        return chunks

    overlapped: List[str] = []
    for i, ch in enumerate(chunks):
        if i == 0:
            overlapped.append(ch)
            continue
        prev = overlapped[-1]
        tail = prev[-overlap:]
        tail = tail[tail.find(" ") + 1:] if " " in tail else tail
        overlapped.append((tail + " " + ch).strip())

    return overlapped


_Q_LINE = re.compile(r"\?\s*$")

def faq_qa_chunks(text: str, chunk_size: int = CHUNK_SIZE) -> List[str]:
    """
    Build FAQ chunks as Q/A blocks.
    Heuristic: a line ending with '?' is treated as a new question.
    """
    text = (text or "").strip()
    if not text:
        return []

    # Keep line structure for Q/A detection
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]

    # Drop obvious boilerplate fragments
    boiler = {
        "home", "about", "contact", "privacy policy", "terms", "cookie policy",
        "skip to content", "search", "menu"
    }

    blocks: List[str] = []
    cur_q = None  # type: ignore[assignment]
    cur_a: List[str] = []

    def flush():
        nonlocal cur_q, cur_a
        if cur_q:
            qa = cur_q
            if cur_a:
                qa += "\n" + " ".join(cur_a).strip()
            qa = qa.strip()
            if qa:
                blocks.append(qa)
        cur_q = None
        cur_a = []

    for ln in lines:
        low = ln.lower()
        if low in boiler:
            continue

        if _Q_LINE.search(ln) and len(ln) >= 6:
            flush()
            cur_q = ln
        else:
            if len(ln) <= 2:
                continue
            cur_a.append(ln)

    flush()

    if not blocks:
        return sentence_chunks(text, chunk_size=chunk_size, overlap=120)

    out: List[str] = []
    for b in blocks:
        if len(b) <= chunk_size:
            out.append(b)
        else:
            out.extend(sentence_chunks(b, chunk_size=chunk_size, overlap=120))

    return out


# -----------------------------
# Constitution Article parser
# -----------------------------
ARTICLE_HEADING_RE = re.compile(r"(?m)^\s*(?:Article\s+)?(\d{1,3})\.\s*(.+?)\s*$")
ARTICLE_FALLBACK_RE = re.compile(r"(?m)^\s*(\d{1,3})\.\s*\(\d+\)\s+")

def parse_constitution_articles(pages: List[Tuple[int, str]]) -> List[Dict[str, object]]:
    full_parts: List[str] = []
    for page_no, text in pages:
        full_parts.append(f"\n\n[[PAGE {page_no}]]\n\n{text}")
    full_text = "".join(full_parts)

    matches = list(ARTICLE_HEADING_RE.finditer(full_text))
    if not matches:
        matches = list(ARTICLE_FALLBACK_RE.finditer(full_text))

    articles: List[Dict[str, object]] = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        block = full_text[start:end].strip()

        art_no = str(m.group(1))
        heading = ""
        if m.re is ARTICLE_HEADING_RE and len(m.groups()) >= 2:
            heading = (m.group(2) or "").strip()

        page_nums = [int(x) for x in re.findall(r"\[\[PAGE (\d+)\]\]", block)]
        start_page = min(page_nums) if page_nums else None
        end_page = max(page_nums) if page_nums else None

        clean_block = re.sub(r"\[\[PAGE \d+\]\]", "", block).strip()
        clean_block = re.sub(r"\n{3,}", "\n\n", clean_block)

        articles.append({
            "article": art_no,
            "heading": heading,
            "text": clean_block,
            "start_page": start_page,
            "end_page": end_page,
        })

    return articles


# -----------------------------
# Document loading and classification
# -----------------------------
def load_documents() -> List[Tuple[str, str]]:
    docs: List[Tuple[str, str]] = []
    for ext in ("pdf", "txt", "html", "htm"):
        docs.extend([(p, ext) for p in glob.glob(os.path.join(DOCS_DIR, f"**/*.{ext}"), recursive=True)])
    return docs


def classify_doc(base: str, full_path: str) -> Dict[str, object]:
    """
    Keys:
      - doc_kind: 'law' | 'faq' | 'unknown'
      - source_org: 'judiciary' | 'odpc' | 'nc4' | ''
    """
    name = (base or "").lower()
    path_l = (full_path or "").lower()

    if ("odpc" in name or "odpc" in path_l) and ("faq" in name or "faqs" in name or "faq" in path_l or "faqs" in path_l):
        return {"doc_id": "odpc_faq", "law_type": "guidance", "doc_title": "ODPC FAQs", "doc_kind": "faq", "source_org": "odpc"}

    if ("nc4" in name or "nc4" in path_l) and ("faq" in name or "faqs" in name or "faq" in path_l or "faqs" in path_l):
        return {"doc_id": "nc4_faq", "law_type": "guidance", "doc_title": "NC4 FAQs", "doc_kind": "faq", "source_org": "nc4"}

    if ("judiciary" in name or "judiciary" in path_l) and (
        "faq" in name or "faqs" in name or "e-filing" in name or "efiling" in name or
        "faq" in path_l or "faqs" in path_l or "e-filing" in path_l or "efiling" in path_l
    ):
        return {"doc_id": "judiciary_faq", "law_type": "guidance", "doc_title": "Judiciary FAQs / E-filing FAQs", "doc_kind": "faq", "source_org": "judiciary"}

    if "constitution" in name and "kenya" in name:
        return {"doc_id": "constitution_ke_2010", "law_type": "constitution", "doc_title": "The Constitution of Kenya, 2010", "doc_kind": "law", "source_org": ""}

    if "data protection" in name:
        return {"doc_id": "data_protection_act_2019", "law_type": "act", "doc_title": "The Data Protection Act, 2019", "doc_kind": "law", "source_org": ""}

    if "amendment" in name and "cybercrimes" in name:
        return {"doc_id": "cybercrimes_amendment_2025", "law_type": "act", "doc_title": "Computer Misuse and Cybercrimes (Amendment) Act, 2025", "doc_kind": "law", "source_org": ""}

    if "computer misuse" in name and "cybercrimes" in name:
        return {"doc_id": "cybercrimes_act_cap_79c", "law_type": "act", "doc_title": "Computer Misuse and Cybercrimes Act (Cap. 79C)", "doc_kind": "law", "source_org": ""}

    return {"doc_id": base, "law_type": "unknown", "doc_title": base, "doc_kind": "unknown", "source_org": ""}


# -----------------------------
# Main ingestion
# -----------------------------
def main() -> None:
    os.makedirs(CHROMA_DIR, exist_ok=True)

    client = chromadb.PersistentClient(
        path=CHROMA_DIR,
        settings=Settings(anonymized_telemetry=False),
    )
    col = client.get_or_create_collection(COLLECTION_NAME)

    documents = load_documents()
    if not documents:
        print(f"No docs found in {DOCS_DIR}. Put PDFs/txt/html there and rerun.")
        return

    ids: List[str] = []
    texts: List[str] = []
    metadatas: List[Dict[str, object]] = []

    total = 0
    skipped_empty = 0

    for path, ext in documents:
        base = os.path.basename(path)
        meta_base = classify_doc(base, path)

        if ext == "pdf":
            pages = strip_headers_footers(read_pdf_pages(path))

            # Constitution: Article-level chunks WITH sub-chunking ✅
            if (meta_base.get("law_type") or "").lower() == "constitution":
                articles = parse_constitution_articles(pages)

                for a in articles:
                    article_text = (a.get("text") or "").strip()
                    if not article_text:
                        continue

                    # Split long Articles into smaller semantic chunks
                    article_chunks = sentence_chunks(
                        article_text,
                        chunk_size=CHUNK_SIZE,
                        overlap=CHUNK_OVERLAP
                    )

                    for j, ch in enumerate(article_chunks):
                        if not ch.strip():
                            continue

                        doc_id = f"{base}::article{a['article']}::c{j}"
                        ids.append(doc_id)
                        texts.append(ch)

                        metadatas.append({
                            **meta_base,
                            "source_file": base,
                            "source_path": path,
                            "page": None,
                            "chunk": j,
                            "article": a.get("article", ""),
                            "section": "",
                            "heading": a.get("heading", ""),
                            "start_page": a.get("start_page"),
                            "end_page": a.get("end_page"),
                        })
                        total += 1

            else:
                # Other PDFs: sentence chunks per page (Acts and some FAQ PDFs)
                for page_no, page_text in pages:
                    if not page_text.strip():
                        continue

                    if (meta_base.get("doc_kind") or "").lower() == "faq":
                        chunks = faq_qa_chunks(page_text, chunk_size=CHUNK_SIZE)
                    else:
                        chunks = sentence_chunks(page_text)

                    for j, ch in enumerate(chunks):
                        if not ch.strip():
                            continue
                        doc_id = f"{base}::p{page_no}::c{j}"
                        ids.append(doc_id)
                        texts.append(ch)
                        metadatas.append({
                            **meta_base,
                            "source_file": base,
                            "source_path": path,
                            "page": page_no,
                            "chunk": j,
                            "article": "",
                            "section": "",
                            "heading": "",
                            "start_page": page_no,
                            "end_page": page_no,
                        })
                        total += 1

        else:
            raw = read_html(path) if ext in ("html", "htm") else read_txt(path)
            raw = _clean_text(raw)
            if not raw.strip():
                skipped_empty += 1
                continue

            is_faq = (meta_base.get("doc_kind") or "").lower() == "faq"
            chunks = faq_qa_chunks(raw, chunk_size=CHUNK_SIZE) if is_faq else sentence_chunks(raw)

            for j, ch in enumerate(chunks):
                if not ch.strip():
                    continue
                doc_id = f"{base}::c{j}"
                ids.append(doc_id)
                texts.append(ch)
                metadatas.append({
                    **meta_base,
                    "source_file": base,
                    "source_path": path,
                    "page": None,
                    "chunk": j,
                    "article": "",
                    "section": "",
                    "heading": "",
                    "start_page": None,
                    "end_page": None,
                })
                total += 1

    if total == 0:
        print("Found documents, but extracted 0 text chunks.")
        if skipped_empty:
            print(f"Skipped {skipped_empty} empty files. If PDFs are scanned, you need OCR.")
        return

    try:
        embeddings = ollama_embed(texts)
    except OllamaError as e:
        print("Embedding failed:", e)
        print("Fix:")
        print("  1) Start Ollama:  ollama serve")
        print("  2) Pull embed model:  ollama pull nomic-embed-text")
        print("  3) Verify OLLAMA_HOST in .env (default http://127.0.0.1:11434)")
        return

    col.upsert(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)
    print(f"Indexed {total} chunks into collection '{COLLECTION_NAME}' at {CHROMA_DIR}")
    if skipped_empty:
        print(f"Skipped {skipped_empty} empty files.")
    print("Tip: If results look wrong after changing chunking, delete CHROMA_DIR and re-run ingest.py.")


if __name__ == "__main__":
    main()
