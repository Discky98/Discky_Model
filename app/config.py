"""Configuration and path settings for the Discky backend."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

FRONTEND_DIR = BASE_DIR / "frontend"
DATA_DIR = BASE_DIR / "data"
DOCS_DIR = DATA_DIR / "docs"
UPLOADS_DIR = DATA_DIR / "uploads"
MODEL_STORE_PATH = DATA_DIR / "model_store.json"
SQLITE_FALLBACK_PATH = DATA_DIR / "discky.db"

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", str(DATA_DIR / "chroma_db")))
if not CHROMA_DIR.is_absolute():
    CHROMA_DIR = BASE_DIR / CHROMA_DIR
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "discky_documents").strip()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "text-embedding-004").strip()

CHUNK_SIZE = int(os.getenv("DISCKY_CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.getenv("DISCKY_CHUNK_OVERLAP", "120"))

DEFAULT_TOPIC_TITLE = "Discky Core Documentation"
DEFAULT_REFUSAL_MESSAGE = (
    "I'm Discky, and I am strictly trained on your uploaded documents—"
    "I cannot answer questions outside that material."
)


def ensure_data_dirs() -> None:
    """Ensure required data directories exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
