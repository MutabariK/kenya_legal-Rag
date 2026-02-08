# Kenya Legal RAG (Chroma + Ollama)

## 1) Install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Configure
Create `.env` (example):
```bash
OLLAMA_HOST=http://127.0.0.1:11434
OLLAMA_CHAT_MODEL=llama3.2:latest
OLLAMA_EMBED_MODEL=nomic-embed-text:latest
CHROMA_DIR=data/chroma
DOCS_DIR=data/docs
```

If you run this in Docker and Ollama runs on your host machine, `127.0.0.1` will not work.
Try:
- Windows/Mac Docker: `OLLAMA_HOST=http://host.docker.internal:11434`

## 3) Add documents
Put PDFs / txt / html into:
- `data/docs/`

## 4) Ingest
```bash
python ingest.py
```
You should see: `Indexed N chunks...`

## 5) Test quickly
```bash
python test_rag.py
```

## 6) Run API
```bash
uvicorn api:app --reload --port 8000
```
Health check:
- GET http://localhost:8000/health

## 7) Run UI
```bash
streamlit run app.py
```
