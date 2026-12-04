"""Strict-topic Question Answering engine backed by the trained document index."""

from __future__ import annotations

import re
from typing import Any

from app.config import GEMINI_API_KEY
from app.gemini_client import GeminiAPIError, generate_strict_answer
from app.trainer import DisckyTrainer, tokenize


def _extract_relevant_sentences(query: str, chunks: list[dict[str, Any]], max_sentences: int = 4) -> str:
    """Select the highest-scoring sentences from matched chunks for local QA."""
    q_tokens = set(tokenize(query))
    scored: list[tuple[float, str]] = []
    seen: set[str] = set()

    for chunk_rank, chunk in enumerate(chunks):
        # Split on newlines or sentence endings while keeping structured key-value lines intact
        raw_parts = re.split(r"\n+|(?<=[.!?])\s+", chunk["text"])
        for part in raw_parts:
            sentence = part.strip()
            if not sentence or sentence in seen:
                continue
            seen.add(sentence)
            s_tokens = set(tokenize(sentence))
            overlap = len(q_tokens.intersection(s_tokens))
            if overlap > 0:
                score = overlap + (0.15 / (chunk_rank + 1))
                scored.append((score, sentence))

    if not scored:
        return chunks[0]["text"]

    scored.sort(key=lambda item: item[0], reverse=True)
    selected = [s for _, s in scored[:max_sentences]]
    return "\n".join(selected)


class DisckyQAEngine:
    """Answers questions strictly from the trained DisckyTrainer index."""

    def __init__(self, trainer: DisckyTrainer) -> None:
        self.trainer = trainer

    def answer(
        self,
        query: str,
        engine_mode: str = "local",
        gemini_api_key: str | None = None,
    ) -> dict[str, Any]:
        cleaned_query = query.strip()
        status = self.trainer.status()
        refusal_message = status["refusal_message"]

        if status["total_chunks"] == 0:
            return {
                "allowed": False,
                "answer": "No documents have been trained yet. Click 'Train Document' or run train.py first.",
                "sources": [],
                "engine": engine_mode,
            }

        if not cleaned_query:
            return {
                "allowed": False,
                "answer": refusal_message,
                "sources": [],
                "engine": engine_mode,
            }

        key = (gemini_api_key or GEMINI_API_KEY).strip()
        matches = self.trainer.search(cleaned_query, top_k=4, gemini_api_key=key)

        if not matches:
            return {
                "allowed": False,
                "answer": refusal_message,
                "sources": [],
                "engine": engine_mode,
            }

        sources = [
            {
                "source": m["source"],
                "snippet": m["text"],
                "score": m["score"],
            }
            for m in matches
        ]

        if engine_mode == "gemini":
            try:
                allowed, answer_text = generate_strict_answer(
                    query=cleaned_query,
                    topic_title=status["topic_title"],
                    refusal_message=refusal_message,
                    context_chunks=matches,
                    api_key=key,
                )
                return {
                    "allowed": allowed,
                    "answer": answer_text,
                    "sources": sources if allowed else [],
                    "engine": "gemini",
                }
            except GeminiAPIError as exc:
                return {
                    "allowed": False,
                    "answer": f"Gemini API Error: {exc}",
                    "sources": [],
                    "engine": "gemini",
                }

        local_answer = _extract_relevant_sentences(cleaned_query, matches)
        return {
            "allowed": True,
            "answer": local_answer,
            "sources": sources,
            "engine": "local",
        }
