"""Strict-topic Question Answering engine backed by the trained document index."""

from __future__ import annotations

import re
from typing import Any

from app.config import GEMINI_API_KEY
from app.gemini_client import GeminiAPIError, generate_strict_answer
from app.trainer import DisckyTrainer, tokenize


def _split_specific_blocks(text: str) -> list[str]:
    """Split chunk text into logical paragraphs/items while keeping key-value lines distinct."""
    blocks: list[str] = []
    for para in re.split(r"\n{2,}", text.strip()):
        p = para.strip()
        if not p:
            continue
        lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
        # If lines look like standalone bullets or Key: Value entries, keep each line as its own block
        if len(lines) > 1 and all(
            ln.startswith(("•", "-", "*")) or re.match(r"^[A-Za-z0-9 &/()'-]{2,40}:\s", ln)
            for ln in lines
        ):
            blocks.extend(lines)
        else:
            blocks.append(p)
    return blocks


def _extract_specific_answer(
    query: str,
    chunks: list[dict[str, Any]],
    vocab_idf: dict[str, float],
    all_chunks: list[dict[str, Any]],
) -> str:
    """Return the most specific section, bullet, or paragraph from matched chunks."""
    q_tokens = set(tokenize(query))

    # 1. Check if the user is asking for an entire named section (e.g. "disadvantages of AI")
    #    Only trigger section-summary mode when the query matches a section heading and doesn't
    #    specify a narrower sub-item token.
    section_groups: dict[str, list[dict[str, Any]]] = {}
    for ch in all_chunks:
        sec = ch.get("section", "").strip()
        if sec:
            section_groups.setdefault(sec, []).append(ch)

    best_section = ""
    best_sec_score = 0.0
    for sec in section_groups:
        sec_tokens = set(tokenize(sec))
        overlap = q_tokens.intersection(sec_tokens)
        if not overlap:
            continue
        # Require at least one distinctive token (not just generic document words)
        distinctive = [t for t in overlap if vocab_idf.get(t, 1.0) > 0.45 or len(sec_tokens) <= 2]
        if not distinctive:
            continue
        sec_ratio = len(overlap) / max(len(sec_tokens), 1)
        q_in_sec = len(overlap) / max(len(q_tokens), 1)
        if sec_ratio >= 0.5 and q_in_sec >= 0.5:
            score = sum(vocab_idf.get(t, 1.0) for t in overlap) + sec_ratio
            if score > best_sec_score:
                best_sec_score = score
                best_section = sec

    # Check if any individual block has a stronger rare-term match outside the section title
    if best_section:
        sec_tokens = set(tokenize(best_section))
        extra_q_tokens = q_tokens - sec_tokens
        has_narrower_target = any(
            vocab_idf.get(t, 1.0) > 0.6 for t in extra_q_tokens
        )
        if not has_narrower_target:
            sec_chunks = section_groups[best_section]
            lines: list[str] = []
            for ch in sec_chunks:
                for block in _split_specific_blocks(ch["text"]):
                    first_line = block.splitlines()[0].strip()
                    # If numbered items exist, show the numbered title + first sentence cleanly
                    if re.match(r"^\d+\.\s", first_line):
                        lines.append(block)
                    else:
                        lines.append(block)
            return f"{best_section}:\n\n" + "\n\n".join(lines[:10])

    # 2. Otherwise score every logical paragraph / bullet / key-value block using IDF weights
    scored: list[tuple[float, str]] = []
    seen: set[str] = set()

    for chunk_rank, chunk in enumerate(chunks):
        for block in _split_specific_blocks(chunk["text"]):
            if block in seen:
                continue
            seen.add(block)
            b_tokens = set(tokenize(block))
            overlap = q_tokens.intersection(b_tokens)
            if not overlap:
                continue

            idf_score = sum(vocab_idf.get(t, 1.0) for t in overlap)
            cov_bonus = (len(overlap) / max(len(q_tokens), 1)) * 1.5
            # Small boost if query terms appear in the first line / item title
            title_tokens = set(tokenize(block.splitlines()[0]))
            title_bonus = 0.6 * len(q_tokens.intersection(title_tokens))
            rank_bonus = 0.15 / (chunk_rank + 1)

            total = idf_score + cov_bonus + title_bonus + rank_bonus
            scored.append((total, block))

    if not scored:
        return chunks[0]["text"]

    scored.sort(key=lambda item: item[0], reverse=True)
    top_score, top_block = scored[0]

    # Include a second block only if it is nearly tied with the top block (e.g., complementary fact)
    selected = [top_block]
    if len(scored) > 1 and scored[1][0] >= top_score * 0.88:
        selected.append(scored[1][1])
    return "\n\n".join(selected)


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

        local_answer = _extract_specific_answer(
            cleaned_query,
            matches,
            vocab_idf=self.trainer.state.get("vocab_idf", {}),
            all_chunks=self.trainer.state.get("chunks", []),
        )
        return {
            "allowed": True,
            "answer": local_answer,
            "sources": sources,
            "engine": "local",
        }
