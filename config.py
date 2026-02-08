import os
from dotenv import load_dotenv

load_dotenv()

# --------------------
# Ollama (CPU friendly)
# --------------------
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:3b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

# --------------------
# Storage
# --------------------
CHROMA_DIR = os.getenv("CHROMA_DIR", "data/chroma")
DOCS_DIR = os.getenv("DOCS_DIR", "data/docs")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "kenya_legal_corpus")

# --------------------
# Chunking (laws)
# --------------------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))

# Optional: chunking for FAQ HTML (use in ingest if supported)
FAQ_CHUNK_SIZE = int(os.getenv("FAQ_CHUNK_SIZE", "700"))
FAQ_CHUNK_OVERLAP = int(os.getenv("FAQ_CHUNK_OVERLAP", "120"))

# --------------------
# Retrieval
# --------------------
TOP_K = int(os.getenv("TOP_K", "12"))
DEBUG_RETRIEVAL = os.getenv("DEBUG_RETRIEVAL", "false").lower() == "true"

# Prefer FAQ chunks slightly when near-tied (post-retrieval)
# 0.08 is often too small to change ordering.
FAQ_BOOST = float(os.getenv("FAQ_BOOST", "0.30"))

# --------------------
# Output controls
# --------------------
MAX_QUOTE_CHARS = int(os.getenv("MAX_QUOTE_CHARS", "600"))

# Prompt/context caps to stabilize latency (wire into build_sources_block)
MAX_SOURCE_CHARS = int(os.getenv("MAX_SOURCE_CHARS", "900"))
MAX_SOURCES_TOTAL_CHARS = int(os.getenv("MAX_SOURCES_TOTAL_CHARS", "4500"))