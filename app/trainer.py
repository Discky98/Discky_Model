"""Document chunking, BM25/TF-IDF training, and persistent index store."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_REFUSAL_MESSAGE,
    DEFAULT_TOPIC_TITLE,
    GEMINI_API_KEY,
    MODEL_STORE_PATH,
    ensure_data_dirs,
)
from app.database import DatabaseManager, DocumentChunk, DocumentRecord, TopicSetting
from app.gemini_client import GeminiAPIError, embed_text
from app.vector_store import ChromaVectorStore

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is",
    "it", "its", "me", "my", "of", "on", "or", "our", "out", "so", "tell",
    "that", "the", "their", "them", "there", "these", "they", "this", "to",
    "was", "we", "were", "what", "when", "where", "which", "who", "why", "will",
    "with", "you", "your",
}


def _stem_token(word: str) -> str:
    """Apply lightweight suffix normalization for better keyword recall."""
    if len(word) <= 3:
        return word
    for suffix in ("ings", "ing", "ed", "ies", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "ies":
                return word[:-3] + "y"
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    """Tokenize text into normalized content tokens."""
    raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in STOP_WORDS:
            continue
        if len(tok) <= 1 and not tok.isdigit():
            continue
        tokens.append(_stem_token(tok))
    return tokens


def _is_section_heading(block: str) -> bool:
    """Detect standalone section headings (short, single-line, no trailing sentence period)."""
    if "\n" in block:
        return False
    if block.startswith("#"):
        return True
    if len(block) > 78:
        return False
    if block.startswith(("•", "-", "*")) or re.match(r"^\d+\.\s", block):
        return False
    if block.endswith("."):
        return False
    return True


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Split a document into section-aware overlapping text chunks."""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    chunks: list[dict[str, Any]] = []
    buffer = ""
    current_section = ""

    def _flush(buf: str, section: str) -> None:
        piece = buf.strip()
        if not piece:
            return
        chunks.append(
            {
                "id": f"{source}::chunk_{len(chunks)}",
                "source": source,
                "section": section,
                "text": piece,
            }
        )

    for para in paragraphs:
        if _is_section_heading(para):
            if buffer:
                _flush(buffer, current_section)
                buffer = ""
            current_section = para.lstrip("#").strip()
            continue

        # If a single paragraph is larger than chunk_size, split by lines/words
        if len(para) > chunk_size:
            if buffer:
                _flush(buffer, current_section)
                buffer = ""
            start = 0
            step = max(chunk_size - overlap, 100)
            while start < len(para):
                end = min(start + chunk_size, len(para))
                if end < len(para):
                    nl_split = para.rfind("\n", start + 50, end)
                    sp_split = para.rfind(" ", start + 50, end)
                    if nl_split != -1:
                        end = nl_split
                    elif sp_split != -1:
                        end = sp_split
                _flush(para[start:end], current_section)
                if end >= len(para):
                    break
                next_start = max(end - overlap, start + step // 2)
                # Snap forward to a line or word boundary so chunks never start mid-word
                while next_start < end and not para[next_start - 1].isspace():
                    next_start += 1
                start = next_start if next_start < len(para) else end
            continue

        candidate = f"{buffer}\n\n{para}" if buffer else para
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            _flush(buffer, current_section)
            buffer = para

    if buffer:
        _flush(buffer, current_section)

    return chunks


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class DisckyTrainer:
    """Trains and queries a persistent PostgreSQL + ChromaDB + BM25 index."""

    def __init__(
        self,
        store_path: Path = MODEL_STORE_PATH,
        db_manager: DatabaseManager | None = None,
        vector_store: ChromaVectorStore | None = None,
    ) -> None:
        self.store_path = store_path
        if db_manager is not None:
            self.db = db_manager
        elif store_path == MODEL_STORE_PATH:
            self.db = DatabaseManager()
        else:
            self.db = DatabaseManager(database_url=f"sqlite:///{store_path.with_suffix('.db').as_posix()}")

        if vector_store is not None:
            self.vector_store = vector_store
        elif store_path == MODEL_STORE_PATH:
            self.vector_store = ChromaVectorStore(enabled=True)
        else:
            self.vector_store = ChromaVectorStore(enabled=False)

        self.state: dict[str, Any] = self._empty_state()
        self.load()

    @staticmethod
    def _empty_state() -> dict[str, Any]:
        return {
            "topic_title": DEFAULT_TOPIC_TITLE,
            "refusal_message": DEFAULT_REFUSAL_MESSAGE,
            "trained_at": None,
            "documents": [],
            "chunks": [],
            "vocab_idf": {},
            "avg_dl": 0.0,
        }

    def _load_from_db(self) -> bool:
        with self.db.session() as session:
            docs = session.query(DocumentRecord).order_by(DocumentRecord.id).all()
            chunks = session.query(DocumentChunk).order_by(DocumentChunk.chunk_index).all()
            if not docs and not chunks:
                return False

            topic_row = session.query(TopicSetting).filter(TopicSetting.id == 1).first()
            loaded_chunks: list[dict[str, Any]] = []
            for ch in chunks:
                entry: dict[str, Any] = {
                    "id": ch.chunk_id,
                    "source": ch.source,
                    "section": ch.section,
                    "text": ch.content,
                    "tokens": json.loads(ch.tokens_json or "[]"),
                }
                if ch.embedding_json:
                    entry["embedding"] = json.loads(ch.embedding_json)
                loaded_chunks.append(entry)

            self.state = {
                "topic_title": topic_row.topic_title if topic_row else DEFAULT_TOPIC_TITLE,
                "refusal_message": topic_row.refusal_message if topic_row else DEFAULT_REFUSAL_MESSAGE,
                "trained_at": topic_row.updated_at.isoformat() if topic_row and topic_row.updated_at else None,
                "documents": [
                    {
                        "filename": d.filename,
                        "chunks": d.chunk_count,
                        "characters": d.char_count,
                    }
                    for d in docs
                ],
                "chunks": loaded_chunks,
                "vocab_idf": {},
                "avg_dl": 0.0,
            }
            self._rebuild_bm25_index()
            return True

    def _sync_to_db(self) -> None:
        with self.db.session() as session:
            topic_row = session.query(TopicSetting).filter(TopicSetting.id == 1).first()
            if topic_row is None:
                topic_row = TopicSetting(
                    id=1,
                    topic_title=self.state.get("topic_title", DEFAULT_TOPIC_TITLE),
                    refusal_message=self.state.get("refusal_message", DEFAULT_REFUSAL_MESSAGE),
                )
                session.add(topic_row)
            else:
                topic_row.topic_title = self.state.get("topic_title", DEFAULT_TOPIC_TITLE)
                topic_row.refusal_message = self.state.get("refusal_message", DEFAULT_REFUSAL_MESSAGE)
                topic_row.updated_at = datetime.now(timezone.utc)

            session.query(DocumentChunk).delete()
            session.query(DocumentRecord).delete()

            for doc in self.state.get("documents", []):
                session.add(
                    DocumentRecord(
                        filename=doc["filename"],
                        chunk_count=int(doc.get("chunks", 0)),
                        char_count=int(doc.get("characters", 0)),
                    )
                )

            for idx, ch in enumerate(self.state.get("chunks", [])):
                session.add(
                    DocumentChunk(
                        chunk_id=ch["id"],
                        source=ch["source"],
                        section=ch.get("section", ""),
                        chunk_index=idx,
                        content=ch["text"],
                        tokens_json=json.dumps(ch.get("tokens", [])),
                        embedding_json=json.dumps(ch["embedding"]) if "embedding" in ch else None,
                    )
                )
            session.commit()

    def load(self) -> None:
        try:
            if self._load_from_db():
                return
        except Exception:
            pass

        if self.store_path.exists():
            try:
                self.state = json.loads(self.store_path.read_text(encoding="utf-8"))
                return
            except (json.JSONDecodeError, OSError):
                pass
        self.state = self._empty_state()

    def save(self) -> None:
        ensure_data_dirs()
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_path.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._sync_to_db()
        if self.vector_store.available:
            self.vector_store.clear()
            self.vector_store.upsert_chunks(self.state.get("chunks", []))

    def clear(self) -> dict[str, Any]:
        self.state = self._empty_state()
        if self.vector_store.available:
            self.vector_store.clear()
        self.save()
        return self.status()

    def _rebuild_bm25_index(self) -> None:
        chunks = self.state.get("chunks", [])
        n_docs = len(chunks)
        if n_docs == 0:
            self.state["vocab_idf"] = {}
            self.state["avg_dl"] = 0.0
            return

        doc_freqs: Counter[str] = Counter()
        total_len = 0
        for chunk in chunks:
            combined_text = (
                f"{chunk['section']}\n{chunk['text']}"
                if chunk.get("section")
                else chunk["text"]
            )
            tokens = tokenize(combined_text)
            chunk["tokens"] = tokens
            chunk["length"] = len(tokens)
            total_len += len(tokens)
            for term in set(tokens):
                doc_freqs[term] += 1

        avg_dl = total_len / n_docs if n_docs > 0 else 1.0
        idf = {
            term: max(0.35, math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0))
            for term, df in doc_freqs.items()
        }
        self.state["vocab_idf"] = idf
        self.state["avg_dl"] = avg_dl

    def train(
        self,
        items: list[tuple[str, str]],
        topic_title: str | None = None,
        refusal_message: str | None = None,
        replace_existing: bool = True,
        gemini_api_key: str | None = None,
        use_gemini_embeddings: bool = False,
    ) -> dict[str, Any]:
        """Train the index on a list of (source_name, text) document pairs."""
        if not items:
            raise ValueError("No documents provided for training.")

        if replace_existing:
            documents: list[dict[str, Any]] = []
            chunks: list[dict[str, Any]] = []
        else:
            documents = list(self.state.get("documents", []))
            chunks = list(self.state.get("chunks", []))

        key = (gemini_api_key or GEMINI_API_KEY).strip()

        for source_name, text in items:
            doc_chunks = chunk_text(text, source=source_name)
            if not doc_chunks:
                continue

            if not replace_existing:
                chunks = [c for c in chunks if c.get("source") != source_name]
                documents = [d for d in documents if d.get("filename") != source_name]

            if use_gemini_embeddings and key:
                for chunk in doc_chunks:
                    try:
                        chunk["embedding"] = embed_text(chunk["text"], api_key=key)
                    except GeminiAPIError:
                        # Gracefully continue with BM25 if embedding quota/network fails
                        chunk.pop("embedding", None)

            documents.append(
                {
                    "filename": source_name,
                    "chunks": len(doc_chunks),
                    "characters": len(text),
                }
            )
            chunks.extend(doc_chunks)

        if not chunks:
            raise ValueError("Documents contained no extractable text.")

        self.state["topic_title"] = (topic_title or self.state.get("topic_title") or DEFAULT_TOPIC_TITLE).strip()
        self.state["refusal_message"] = (
            refusal_message or self.state.get("refusal_message") or DEFAULT_REFUSAL_MESSAGE
        ).strip()
        self.state["documents"] = documents
        self.state["chunks"] = chunks
        self.state["trained_at"] = datetime.now(timezone.utc).isoformat()

        self._rebuild_bm25_index()
        self.save()
        return self.status()

    def search(
        self,
        query: str,
        top_k: int = 4,
        gemini_api_key: str | None = None,
        min_score: float = 0.22,
    ) -> list[dict[str, Any]]:
        """Retrieve top-ranked document chunks matching the user query."""
        chunks = self.state.get("chunks", [])
        if not chunks:
            return []

        # Duration questions often have answers expressed only in time units.
        duration = bool(re.search(r"\bhow long\b.*\btake\b", query, re.I))
        q_tokens = tokenize(query)
        if duration:
            q_tokens = [t for t in q_tokens if t not in {"long", "take"}]
        if not q_tokens:
            return []

        idf = self.state.get("vocab_idf", {})
        avg_dl = self.state.get("avg_dl") or 1.0
        k1 = 1.5
        b = 0.75

        q_set = set(q_tokens)
        bm25_scores: list[float] = []
        coverages: list[float] = []

        for chunk in chunks:
            c_tokens = chunk.get("tokens") or tokenize(chunk["text"])
            dl = len(c_tokens) or 1
            tf_counts = Counter(c_tokens)
            sec_tokens = set(tokenize(chunk.get("section", "")))

            score = 0.0
            matched_non_generic = False
            for term in q_tokens:
                tf = tf_counts.get(term, 0)
                if tf > 0:
                    term_idf = idf.get(term, 1.0)
                    if term_idf > 0.45 or len(chunks) <= 3:
                        matched_non_generic = True
                    denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
                    score += term_idf * ((tf * (k1 + 1.0)) / denom)

            sec_overlap = len(q_set.intersection(sec_tokens))
            if sec_overlap > 0:
                score *= 1.0 + 0.18 * sec_overlap

            coverage = len(q_set.intersection(tf_counts.keys())) / max(len(q_set), 1)
            if len(q_set) >= 2 and not matched_non_generic and coverage < 1.0:
                coverage = 0.0
            # Mild boost when multiple distinct query words appear together
            bm25_scores.append(score * (0.65 + 0.35 * coverage))
            coverages.append(coverage)

        max_bm25 = max(bm25_scores) if bm25_scores else 0.0

        # Optional semantic similarity via ChromaDB or stored Gemini embeddings
        key = (gemini_api_key or GEMINI_API_KEY).strip()
        chroma_scores: dict[str, float] = {}
        has_embeddings = any("embedding" in c for c in chunks)
        use_chroma = self.vector_store.available and self.vector_store.count() > 0
        query_vec: list[float] | None = None
        if (has_embeddings or use_chroma) and key:
            try:
                query_vec = embed_text(query, api_key=key)
                if use_chroma and query_vec is not None:
                    for hit in self.vector_store.query(query_vec, top_k=max(top_k * 2, 6)):
                        chroma_scores[hit["id"]] = hit["similarity"]
            except GeminiAPIError:
                query_vec = None

        ranked: list[tuple[float, dict[str, Any]]] = []
        for idx, chunk in enumerate(chunks):
            bm25_raw = bm25_scores[idx]
            bm25_norm = (bm25_raw / max_bm25) if max_bm25 > 0 else 0.0
            cov = coverages[idx]

            if chunk["id"] in chroma_scores:
                sem_score = chroma_scores[chunk["id"]]
                combined = 0.45 * bm25_norm + 0.55 * sem_score
                passes = combined >= 0.42 and (sem_score >= 0.52 or cov > 0)
            elif query_vec is not None and "embedding" in chunk:
                sem_score = max(0.0, _cosine_similarity(query_vec, chunk["embedding"]))
                combined = 0.45 * bm25_norm + 0.55 * sem_score
                passes = combined >= 0.42 and (sem_score >= 0.52 or cov > 0)
            else:
                # Pure BM25 + token coverage guardrail
                combined = bm25_raw
                passes = bm25_raw >= min_score and cov >= (0.34 if len(q_set) >= 2 else 1.0)

            if duration and not re.search(
                r"\b(?:milliseconds?|seconds?|minutes?|hours?|days?|weeks?|months?|years?|instant(?:ly)?)\b|\d\s*(?:ms|s|min|h|hrs?)\b",
                chunk["text"], re.I,
            ):
                continue
            if passes:
                ranked.append(
                    (
                        combined,
                        {
                            "id": chunk["id"],
                            "source": chunk["source"],
                            "section": chunk.get("section", ""),
                            "text": chunk["text"],
                            "score": round(combined, 4),
                        },
                    )
                )

        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in ranked[:top_k]]

    def status(self) -> dict[str, Any]:
        vector_count = self.vector_store.count() if self.vector_store.available else 0
        if vector_count > 0:
            vector_backend = "chromadb"
        elif self.vector_store.available:
            vector_backend = "chromadb_ready"
        else:
            vector_backend = "bm25_local"

        return {
            "topic_title": self.state.get("topic_title", DEFAULT_TOPIC_TITLE),
            "refusal_message": self.state.get("refusal_message", DEFAULT_REFUSAL_MESSAGE),
            "trained_at": self.state.get("trained_at"),
            "documents": self.state.get("documents", []),
            "total_chunks": len(self.state.get("chunks", [])),
            "has_embeddings": any("embedding" in c for c in self.state.get("chunks", [])),
            "gemini_configured": bool(GEMINI_API_KEY),
            "database_backend": self.db.backend_name(),
            "vector_backend": vector_backend,
            "vector_count": vector_count,
        }
