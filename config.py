import os
from pathlib import Path

# --- Paths ---
DOCS_DIR = Path("./docs")
INDEX_DIR = Path("./.index")
FAISS_INDEX_PATH = INDEX_DIR / "index.faiss"
CHUNKS_JSON_PATH = INDEX_DIR / "chunks.json"

# --- Embedding model ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
EMBEDDING_BATCH_SIZE = 100
EMBEDDING_COST_PER_1M_TOKENS = 0.0  # local model, no cost

# --- Generation model ---
GENERATION_MODEL = "claude-haiku-4-5-20251001"

# --- Chunking ---
CHUNK_STRATEGY = "fixed"  # "fixed" | "sentence"
CHUNK_SIZE = 500           # characters (fixed strategy)
CHUNK_OVERLAP = 50         # characters (fixed strategy)
SENTENCE_WINDOW = 5        # sentences per chunk (sentence strategy)

# --- Retrieval ---
TOP_K = 5

# --- API keys (loaded from environment) ---
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
