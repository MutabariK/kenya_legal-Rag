import json
import time
from datetime import datetime
import requests
import streamlit as st

API_URL = "http://localhost:8000/ask"
HEALTH_URL = "http://localhost:8000/health"  # implement in API if not present

st.set_page_config(
    page_title="Kenya Legal Info Assistant",
    page_icon="⚖️",
    layout="centered",
)

# -----------------------------
# Styling (light touch)
# -----------------------------
st.markdown(
    """
    <style>
      .small-muted { color: rgba(49,51,63,0.7); font-size: 0.9rem; }
      .badge { display:inline-block; padding: 0.2rem 0.5rem; border-radius: 999px; font-size: 0.8rem; }
      .badge-green { background: rgba(0, 200, 0, 0.12); }
      .badge-red { background: rgba(255, 0, 0, 0.10); }
      .source-box { border: 1px solid rgba(49,51,63,0.2); border-radius: 12px; padding: 0.75rem; margin-bottom: 0.5rem; }
      .source-title { font-weight: 600; margin-bottom: 0.25rem; }
      .source-meta { color: rgba(49,51,63,0.7); font-size: 0.85rem; margin-bottom: 0.35rem; }
      .source-quote { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace; font-size: 0.9rem; white-space: pre-wrap; }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.header("⚖️ Kenya Legal Info Assistant")
    st.write(
        "Retrieval-Augmented Generation (RAG) over Kenyan legal sources."
    )
    st.markdown(
        "<div class='small-muted'>General legal information with citations. Not legal advice.</div>",
        unsafe_allow_html=True,
    )

    # API status
    api_ok = False
    try:
        r = requests.get(HEALTH_URL, timeout=3)
        api_ok = (r.status_code == 200)
    except Exception:
        api_ok = False

    if api_ok:
        st.markdown("<span class='badge badge-green'>API: Online</span>", unsafe_allow_html=True)
    else:
        st.markdown("<span class='badge badge-red'>API: Offline</span>", unsafe_allow_html=True)
        st.caption("Start your backend: `uvicorn api:app --reload --port 8000`")

    st.divider()

    st.subheader("Quick examples")
    examples = [
        "What does the Data Protection Act cover in Kenya?",
        "Are there exemptions from mandatory registration of data controllers and processors?",
        "Explain the Bill of Rights in the Constitution of Kenya.",
        "Nipe muhtasari wa sheria ya uhalifu mtandaoni (Cybercrimes Act).",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending_prompt = ex

    st.divider()
    st.subheader("Session")
    if st.button("🧹 New chat (clear history)", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = ""
        st.toast("Chat cleared.", icon="✅")

    st.divider()
    st.subheader("Safety & limits")
    st.caption(
        "This tool provides general legal information. For legal advice, consult a qualified advocate. "
        "If you are at risk or facing an emergency, contact relevant authorities."
    )

# -----------------------------
# Main UI
# -----------------------------
st.title("Kenya Legal Information Assistant")
st.caption("RAG + locally hosted LLM • Citations included • English/Kiswahili")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = ""

# Show chat history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# Input (allow sidebar example injection)
default_prompt = st.session_state.pending_prompt or ""
prompt = st.chat_input("Ask a legal question (English/Kiswahili)...")
if default_prompt and not prompt:
    prompt = default_prompt
    st.session_state.pending_prompt = ""  # consume it

def parse_citations(raw):
    """
    Supports either:
      - a JSON string/list from API, OR
      - plain text.
    Recommended API return shape:
      citations: [
        {"source":"Constitution of Kenya 2010", "section":"Art. 19", "quote":"...", "score":0.82}
      ]
    """
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        return [raw]
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        try:
            obj = json.loads(s)
            if isinstance(obj, list):
                return obj
            if isinstance(obj, dict):
                return [obj]
        except Exception:
            return [{"source": "Citations", "quote": s}]
    return [{"source": "Citations", "quote": str(raw)}]

def log_feedback(question, answer, vote, notes=""):
    row = {
        "timestamp": datetime.utcnow().isoformat(),
        "question": question,
        "answer": answer,
        "vote": vote,
        "notes": notes,
    }
    # simple local logging; for multi-user, use sqlite/postgres
    with open("feedback_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching sources and drafting response..."):
            try:
                t0 = time.time()
                r = requests.post(API_URL, json={"question": prompt}, timeout=600)
                latency = time.time() - t0

                if r.status_code != 200:
                    st.error(f"API error {r.status_code}")
                    st.code(r.text)
                    st.stop()

                data = r.json()
            except requests.exceptions.Timeout:
                st.error("The API timed out. Try again, or reduce TOP_K / model size.")
                st.stop()
            except Exception as e:
                st.error("Could not reach the API. Is the backend running?")
                st.exception(e)
                st.stop()

            answer = data.get("answer", "")
            raw_citations = data.get("citations", "")
            citations = parse_citations(raw_citations)

            st.markdown(answer)

            cols = st.columns([1, 1, 2])
            with cols[0]:
                if st.button("📋 Copy answer"):
                    st.toast("Copy the answer from the chat bubble (Streamlit limitation).", icon="ℹ️")
            with cols[1]:
                st.caption(f"Latency: {latency:.1f}s")

            with st.expander(f"Citations (retrieved sources) • {len(citations)}"):
                if not citations:
                    st.caption("No citations returned.")
                else:
                    for i, c in enumerate(citations, start=1):
                        src = c.get("source", f"Source {i}")
                        section = c.get("section", "")
                        score = c.get("score", None)
                        quote = c.get("quote", c.get("text", ""))

                        meta_parts = []
                        if section:
                            meta_parts.append(section)
                        if score is not None:
                            try:
                                meta_parts.append(f"score={float(score):.3f}")
                            except Exception:
                                meta_parts.append(f"score={score}")

                        meta = " • ".join(meta_parts)

                        st.markdown(
                            f"""
                            <div class="source-box">
                              <div class="source-title">{src}</div>
                              <div class="source-meta">{meta}</div>
                              <div class="source-quote">{quote}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

            # Feedback
            st.divider()
            st.markdown("**Was this answer helpful?**")
            fb_cols = st.columns([1, 1, 4])
            with fb_cols[0]:
                if st.button("👍 Yes"):
                    log_feedback(prompt, answer, "up")
                    st.toast("Thanks! Feedback saved.", icon="✅")
            with fb_cols[1]:
                if st.button("👎 No"):
                    log_feedback(prompt, answer, "down")
                    st.toast("Thanks! Feedback saved.", icon="✅")

    st.session_state.messages.append({"role": "assistant", "content": answer})
