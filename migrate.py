"""Database & vector migration script for Neon PostgreSQL and ChromaDB.

Usage:
  1. Set DATABASE_URL (your Neon connection string) and optional GEMINI_API_KEY in .env
  2. Run: python migrate.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import DATABASE_URL, DOCS_DIR, GEMINI_API_KEY, MODEL_STORE_PATH
from app.database import DatabaseManager
from app.document_loader import discover_documents, load_document_file
from app.gemini_client import GeminiAPIError, embed_text
from app.trainer import DisckyTrainer
from app.vector_store import ChromaVectorStore


def run_migration(
    database_url: str | None = None,
    store_path: Path = MODEL_STORE_PATH,
    docs_dir: Path = DOCS_DIR,
    generate_embeddings: bool = True,
) -> dict:
    """Create tables in PostgreSQL (Neon) and migrate existing documents & vectors."""
    db = DatabaseManager(database_url=database_url)
    if not db.health_check():
        raise RuntimeError("Database health check failed. Verify your DATABASE_URL.")

    vector_store = ChromaVectorStore(enabled=True)
    trainer = DisckyTrainer(store_path=store_path, db_manager=db, vector_store=vector_store)

    # Load from model_store.json if DB is empty and JSON exists
    if trainer.status()["total_chunks"] == 0 and store_path.exists():
        raw = json.loads(store_path.read_text(encoding="utf-8"))
        if raw.get("chunks"):
            trainer.state = raw
            trainer._rebuild_bm25_index()
    elif trainer.status()["total_chunks"] == 0:
        disk_docs = discover_documents(docs_dir)
        if disk_docs:
            items = [load_document_file(p) for p in disk_docs]
            topic = (
                disk_docs[0].stem.replace("_", " ").title()
                if len(disk_docs) == 1
                else "Trained Documents"
            )
            trainer.train(
                items=items,
                topic_title=topic,
                replace_existing=True,
                use_gemini_embeddings=bool(generate_embeddings and GEMINI_API_KEY),
            )

    # Backfill Gemini embeddings if requested and key is present
    chunks = trainer.state.get("chunks", [])
    if generate_embeddings and GEMINI_API_KEY and chunks:
        for ch in chunks:
            if "embedding" not in ch:
                try:
                    ch["embedding"] = embed_text(ch["text"], api_key=GEMINI_API_KEY)
                except GeminiAPIError:
                    break

    if chunks:
        trainer.save()

    return trainer.status()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Initialize Neon PostgreSQL schema and migrate documents + ChromaDB vectors."
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Skip generating Gemini embeddings during migration.",
    )
    parser.add_argument(
        "--allow-sqlite",
        action="store_true",
        help="Allow running migration against local SQLite when DATABASE_URL is not set.",
    )
    args = parser.parse_args()

    if not DATABASE_URL and not args.allow_sqlite:
        print(
            "DATABASE_URL is not set in .env.\n"
            "Add your Neon PostgreSQL connection string to .env, e.g.:\n"
            "  DATABASE_URL=postgresql://USER:PASSWORD@ep-xxx.neon.tech/neondb?sslmode=require\n"
            "Or pass --allow-sqlite to initialize local SQLite instead."
        )
        return 1

    status = run_migration(generate_embeddings=not args.skip_embeddings)
    print(
        f"Migration complete!\n"
        f"  Database backend : {status['database_backend']}\n"
        f"  Vector backend   : {status['vector_backend']} ({status['vector_count']} vectors)\n"
        f"  Topic            : {status['topic_title']}\n"
        f"  Documents        : {len(status['documents'])}\n"
        f"  Total chunks     : {status['total_chunks']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
