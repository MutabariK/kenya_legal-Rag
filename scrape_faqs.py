#!/usr/bin/env python3
"""
scrape_faqs.py
- Scrapes FAQ Q/A pairs from:
  * Judiciary of Kenya (downloads/FAQ pages)
  * ODPC (Office of the Data Protection Commissioner)
  * NC4 (National Computer & Cybercrimes Coordination Committee)

Outputs:
  - kenya_faq_questions.csv (questions-only for load/perf testing)
  - kenya_faq_benchmark.csv (includes gold answers, when extractable)
  - raw_html/ (saved pages for traceability)

Install:
  

pip install requests beautifulsoup4 pandas lxmlpip install requests beautifulsoup4 pandas lxml
Run:
  python scrape_faqs.py
"""

from __future__ import annotations

import re
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
from urllib.parse import urljoin

import requests
import pandas as pd
from bs4 import BeautifulSoup


DEFAULT_SITES = {
    "odpc": "https://www.odpc.go.ke/faqs/",
    "nc4": "https://nc4.go.ke/faqs/",
    # Judiciary download-manager pages sometimes hide the direct file URL;
    # we still scrape the visible text + attempt to collect any download links.
    "judiciary": "https://judiciary.go.ke/download/judiciary-e-filing-faqs/",
}

UA = "Mozilla/5.0 (compatible; KenyaRAGFAQScraper/1.0; +https://example.invalid)"


@dataclass
class QA:
    source: str
    url: str
    question: str
    answer: str
    section: str = ""


def fetch(url: str, *, timeout: int = 30) -> str:
    r = requests.get(url, headers={"User-Agent": UA}, timeout=timeout)
    r.raise_for_status()
    return r.text


def save_raw(source: str, url: str, html: str) -> str:
    os.makedirs("raw_html", exist_ok=True)
    safe = re.sub(r"[^a-zA-Z0-9]+", "_", source + "_" + url)[:140]
    path = os.path.join("raw_html", f"{safe}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


def normalize_ws(s: str) -> str:
    s = re.sub(r"\s+", " ", (s or "")).strip()
    return s


def is_question_line(s: str) -> bool:
    s = s.strip()
    return bool(re.match(r"^\d+\.\s+\S", s)) or s.endswith("?") or s.lower().startswith(("how ", "what ", "when ", "where ", "who ", "why "))


def parse_numbered_faq_blocks(text: str) -> List[Tuple[str, str]]:
    """
    Very robust fallback:
    - Convert all text to lines
    - Start a new Q when line looks like "12. Something?"
    - Answer = lines until next Q
    """
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    out: List[Tuple[str, str]] = []

    cur_q: Optional[str] = None
    cur_a: List[str] = []

    q_re = re.compile(r"^(\d+)\.\s+(.*)$")
    for ln in lines:
        m = q_re.match(ln)
        if m:
            # flush previous
            if cur_q and cur_a:
                out.append((normalize_ws(cur_q), normalize_ws(" ".join(cur_a))))
            cur_q = m.group(2).strip()
            cur_a = []
        else:
            if cur_q:
                cur_a.append(ln)

    if cur_q and cur_a:
        out.append((normalize_ws(cur_q), normalize_ws(" ".join(cur_a))))
    return out


def scrape_odpc(url: str) -> List[QA]:
    html = fetch(url)
    save_raw("odpc", url, html)
    soup = BeautifulSoup(html, "lxml")

    # ODPC page renders as headings + paragraphs; easiest is to use the numbered fallback
    main_text = soup.get_text("\n")
    pairs = parse_numbered_faq_blocks(main_text)

    qas = []
    for q, a in pairs:
        # keep only real answers (avoid nav/footer)
        if len(a) < 40:
            continue
        qas.append(QA(source="odpc", url=url, question=q, answer=a, section="faqs"))
    return qas


def scrape_nc4(url: str) -> List[QA]:
    html = fetch(url)
    save_raw("nc4", url, html)
    soup = BeautifulSoup(html, "lxml")
    main_text = soup.get_text("\n")
    pairs = parse_numbered_faq_blocks(main_text)

    qas = []
    for q, a in pairs:
        if len(a) < 30:
            continue
        qas.append(QA(source="nc4", url=url, question=q, answer=a, section="faqs"))
    return qas


def scrape_judiciary(url: str) -> List[QA]:
    """
    Judiciary uses a download-manager layout; Q/A content may be in an attached PDF.
    We extract any visible descriptive text and capture download URLs if present.
    """
    html = fetch(url)
    save_raw("judiciary", url, html)
    soup = BeautifulSoup(html, "lxml")

    # Try to capture any visible text blocks (often includes a short description/mandate).
    text = normalize_ws(soup.get_text(" "))
    qas: List[QA] = []
    if text:
        qas.append(QA(
            source="judiciary",
            url=url,
            question="What is described on the Judiciary e-filing FAQs page?",
            answer=text,
            section="download-page"
        ))

    # Attempt: collect any download links so you can fetch PDFs separately.
    downloads = []
    for a in soup.select("a"):
        t = normalize_ws(a.get_text(" "))
        href = a.get("href") or ""
        if "download" in t.lower() or "dlm_uploads" in href or "wp-content" in href:
            if href:
                downloads.append(urljoin(url, href))
    if downloads:
        qas.append(QA(
            source="judiciary",
            url=url,
            question="What download links are referenced on the Judiciary e-filing FAQs page?",
            answer="; ".join(sorted(set(downloads))),
            section="download-links"
        ))
    return qas


def run(sites: Dict[str, str] = DEFAULT_SITES) -> pd.DataFrame:
    all_qas: List[QA] = []

    all_qas.extend(scrape_odpc(sites["odpc"]))
    time.sleep(0.5)
    all_qas.extend(scrape_nc4(sites["nc4"]))
    time.sleep(0.5)
    all_qas.extend(scrape_judiciary(sites["judiciary"]))

    df = pd.DataFrame([qa.__dict__ for qa in all_qas])
    df.insert(0, "id", range(1, len(df) + 1))
    return df


def main():
    df = run()

    # Questions-only (for perf/load testing)
    q_only = df[["id", "source", "question", "url", "section"]].copy()
    q_only.to_csv("kenya_faq_questions.csv", index=False)

    # "Benchmark" (includes gold answers = scraped answer text)
    bench = df[["id", "source", "question", "answer", "url", "section"]].copy()
    bench.rename(columns={"answer": "gold_answer"}, inplace=True)
    bench.to_csv("kenya_faq_benchmark.csv", index=False)

    print("Wrote:")
    print(" - kenya_faq_questions.csv")
    print(" - kenya_faq_benchmark.csv")
    print(" - raw_html/ (saved pages)")


if __name__ == "__main__":
    main()
