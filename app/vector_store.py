"""ChromaDB persistent vector database adapter for Discky semantic retrieval."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from app.config import CHROMA_COLLECTION, CHROMA_DIR, ensure_data_dirs


def is_chromadb_installed() -> bool:
    """Return True if the chromadb package is available in the environment."""
    return importlib.util.find_spec("chromadb") is not None


class ChromaVectorStore:
    """Persistent ChromaDB collection wrapper with graceful fallback when uninstalled."""

    def __init__(
        self,
        persist_dir: Path = CHROMA_DIR,
        collection_name: str = CHROMA_COLLECTION,
        enabled: bool = True,
    ) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self._client = None
        self._collection = None

        if enabled and is_chromadb_installed():
            import chromadb

            ensure_data_dirs()
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

    @property
    def available(self) -> bool:
        return self._collection is not None

    def count(self) -> int:
        if not self.available:
            return 0
        return int(self._collection.count())

    def clear(self) -> None:
        if not self.available or self._client is None:
            return
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def delete_source(self, source: str) -> None:
        if not self.available:
            return
        self._collection.delete(where={"source": source})

    def upsert_chunks(self, chunks: list[dict[str, Any]]) -> int:
        """Upsert chunks that carry precomputed Gemini embeddings into ChromaDB."""
        if not self.available or not chunks:
            return 0

        embedded = [c for c in chunks if c.get("embedding")]
        if not embedded:
            return 0

        self._collection.upsert(
            ids=[c["id"] for c in embedded],
            documents=[c["text"] for c in embedded],
            embeddings=[c["embedding"] for c in embedded],
            metadatas=[
                {
                    "source": c.get("source", ""),
                    "section": c.get("section", ""),
                }
                for c in embedded
            ],
        )
        return len(embedded)

    def query(self, query_embedding: list[float], top_k: int = 4) -> list[dict[str, Any]]:
        """Query ChromaDB with a Gemini query embedding and return cosine-scored matches."""
        if not self.available or not query_embedding or self.count() == 0:
            return []

        n_results = min(top_k, self.count())
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]

        matches: list[dict[str, Any]] = []
        for cid, doc_text, meta, dist in zip(ids, docs, metas, dists):
            similarity = max(0.0, 1.0 - float(dist))
            matches.append(
                {
                    "id": cid,
                    "source": (meta or {}).get("source", ""),
                    "section": (meta or {}).get("section", ""),
                    "text": doc_text,
                    "similarity": similarity,
                }
            )
        return matches
