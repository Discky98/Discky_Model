"""Conversational strict-topic Question Answering engine backed by DisckyTrainer."""

from __future__ import annotations

import re
from typing import Any, Sequence

from app.config import GEMINI_API_KEY
from app.gemini_client import GeminiAPIError, generate_strict_answer
from app.trainer import DisckyTrainer, tokenize

_GREETING_RE = re.compile(
    r"^(hi+|hello+|hey+|yo|sup|hiya|good\s+(morning|afternoon|evening)|"
    r"how\s+are\s+you(\s+doing)?|what'?s\s+up)[!?. ,]*$",
    re.IGNORECASE,
)
_THANKS_RE = re.compile(
    r"^(thanks|thank\s+you(\s+so\s+much)?|thx|ty|cool|great|awesome|nice|"
    r"got\s+it|ok|okay|bye|goodbye|see\s+you)[!?. ,]*$",
    re.IGNORECASE,
)
_META_RE = re.compile(
    r"^(who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|help|"
    r"what\s+(documents?|topics?)\s+(are\s+you\s+trained\s+on|do\s+you\s+know|do\s+you\s+cover)|"
    r"what\s+do\s+you\s+know|list\s+(topics|sections)|summarize(\s+the\s+document)?)[!?. ,]*$",
    re.IGNORECASE,
)
_FOLLOWUP_RE = re.compile(
    r"\b(tell\s+me\s+more|more\s+details?|explain\s+(that|more|it)|elaborate|"
    r"why\??|how\s+so|what\s+about\s+(it|that|them)|give\s+(me\s+)?an?\s+example|"
    r"anything\s+else|what\s+else|go\s+on|continue)\b",
    re.IGNORECASE,
)


def _get_section_titles(chunks: list[dict[str, Any]]) -> list[str]:
    seen: set[str] = set()
    titles: list[str] = []
    for ch in chunks:
        sec = ch.get("section", "").strip()
        if sec and sec not in seen:
            seen.add(sec)
            titles.append(sec)
    return titles


def _split_specific_blocks(text: str) -> list[str]:
    """Split chunk text into logical paragraphs/items while keeping key-value lines distinct."""
    blocks: list[str] = []
    for para in re.split(r"\n{2,}", text.strip()):
        p = para.strip()
        if not p:
            continue
        lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
        if len(lines) > 1 and all(
            ln.startswith(("•", "-", "*")) or re.match(r"^[A-Za-z0-9 &/()'-]{2,40}:\s", ln)
            for ln in lines
        ):
            blocks.extend(lines)
        else:
            blocks.append(p)
    return blocks


def _format_block_conversational(block: str) -> str:
    """Format a numbered, bulleted, or multi-line block into clean markdown prose."""
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if not lines:
        return ""

    first = lines[0]
    # Numbered heading followed by body paragraph, e.g. "2. No Creativity\nA big disadvantage..."
    num_match = re.match(r"^(\d+\.)\s+(.+)$", first)
    if num_match and len(lines) > 1:
        heading = num_match.group(2).strip()
        body = " ".join(lines[1:])
        return f"**{num_match.group(1)} {heading}** — {body}"

    # Bullet item like "• Retail - AI systems..."
    bullet_match = re.match(r"^[•\-*]\s+([^:\n-]{2,45})\s*[-:]\s*(.+)$", first)
    if bullet_match:
        label = bullet_match.group(1).strip()
        rest = bullet_match.group(2).strip()
        extra = " ".join(lines[1:])
        full_rest = f"{rest} {extra}".strip()
        return f"• **{label}** — {full_rest}"

    return " ".join(lines)


def _deduplicate_sentences(text: str, max_sentences: int = 4) -> str:
    """Return clean unique sentences without mid-word fragments or repetition."""
    raw_sentences = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    seen: set[str] = set()
    clean: list[str] = []
    for sent in raw_sentences:
        s = sent.strip()
        if len(s) < 12:
            continue
        norm = s.lower()
        if norm in seen:
            continue
        seen.add(norm)
        clean.append(s)
        if len(clean) >= max_sentences:
            break
    return " ".join(clean) if clean else text.strip()


def _resolve_followup_query(query: str, history: Sequence[dict]) -> str:
    """Expand short follow-up questions using recent user/assistant turns."""
    if not history:
        return query
    q_tokens = tokenize(query)
    is_followup = bool(_FOLLOWUP_RE.search(query)) or len(q_tokens) <= 1
    if not is_followup:
        return query

    context_snippets: list[str] = []
    for turn in reversed(list(history)[-4:]):
        txt = (turn.get("text") or "").strip()
        if txt and not _GREETING_RE.match(txt) and not _THANKS_RE.match(txt):
            context_snippets.append(txt[:180])
        if len(context_snippets) >= 2:
            break

    if not context_snippets:
        return query
    return f"{query} {' '.join(context_snippets)}"


def _extract_document_answer(
    query: str,
    topic_title: str,
    chunks: list[dict[str, Any]],
    vocab_idf: dict[str, float],
    all_chunks: list[dict[str, Any]],
) -> str:
    """Select relevant passages from the document index."""
    q_tokens = set(tokenize(query))

    # 1. Check if the user is asking for an entire named section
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

    if best_section:
        sec_tokens = set(tokenize(best_section))
        extra_q_tokens = q_tokens - sec_tokens
        has_narrower_target = any(vocab_idf.get(t, 1.0) > 0.6 for t in extra_q_tokens)
        if not has_narrower_target:
            sec_chunks = section_groups[best_section]
            formatted_items: list[str] = []
            for ch in sec_chunks:
                for block in _split_specific_blocks(ch["text"]):
                    formatted_items.append(_format_block_conversational(block))
            if len(formatted_items) == 1:
                return formatted_items[0]
            body = "\n\n".join(formatted_items[:10])
            return body

    # 2. Score specific blocks (numbered item, bullet, key-value, or paragraph)
    scored: list[tuple[float, str, str]] = []
    seen: set[str] = set()

    for chunk_rank, chunk in enumerate(chunks):
        section = chunk.get("section", "").strip()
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
            title_tokens = set(tokenize(block.splitlines()[0]))
            title_bonus = 0.6 * len(q_tokens.intersection(title_tokens))
            rank_bonus = 0.15 / (chunk_rank + 1)

            total = idf_score + cov_bonus + title_bonus + rank_bonus
            scored.append((total, block, section))

    if not scored:
        cleaned = _deduplicate_sentences(chunks[0]["text"], max_sentences=3)
        return cleaned

    scored.sort(key=lambda item: item[0], reverse=True)
    top_score, top_block, top_section = scored[0]

    formatted_top = _format_block_conversational(top_block)
    if len(formatted_top) > 550 and not re.match(r"^(\*\*\d+\.|•)", formatted_top):
        # Rank before truncating so evidence late in a paragraph survives.
        sentences = re.split(r"(?<=[.!?])\s+", formatted_top)
        def relevance(i):
            shared = q_tokens.intersection(tokenize(sentences[i]))
            return sum(vocab_idf.get(t, 1.0) for t in shared)
        ranked = sorted(range(len(sentences)), key=relevance, reverse=True)
        chosen = sorted(i for i in ranked[:3] if relevance(i) > 0)
        formatted_top = " ".join(sentences[i] for i in chosen) or formatted_top

    selected = [formatted_top]
    if len(scored) > 1 and scored[1][0] >= top_score * 0.9:
        second_fmt = _format_block_conversational(scored[1][1])
        if second_fmt != formatted_top and len(second_fmt) <= 450:
            selected.append(second_fmt)
    return "\n\n".join(selected)


class DisckyQAEngine:
    """Conversational QA engine strictly bounded to the trained DisckyTrainer index."""

    def __init__(self, trainer: DisckyTrainer) -> None:
        self.trainer = trainer

    def _handle_conversational_intent(
        self,
        query: str,
        status: dict[str, Any],
    ) -> dict[str, Any] | None:
        topic = status["topic_title"]
        chunks = self.trainer.state.get("chunks", [])
        sections = _get_section_titles(chunks)

        if _GREETING_RE.match(query):
            return {
                "allowed": True, "reply_type": "conversational",
                "answer": topic,
                "sources": [],
                "engine": "conversational",
            }

        if _THANKS_RE.match(query):
            return {
                "allowed": True,
                "reply_type": "conversational",
                "answer": topic,
                "sources": [],
                "engine": "conversational",
            }

        if _META_RE.match(query):
            doc_names = ", ".join(d["filename"] for d in status.get("documents", [])) or "your trained text"
            sec_list = "\n".join(f"• {s}" for s in sections) if sections else "• General trained knowledge"
            return {
                "allowed": True,
                "reply_type": "conversational",
                "answer": (
                    f"**{topic}** ({doc_names})\n\n"
                    + sec_list
                ),
                "sources": [],
                "engine": "conversational",
            }

        return None

    def answer(
        self,
        query: str,
        engine_mode: str = "local",
        gemini_api_key: str | None = None,
        history: Sequence[dict] | None = None,
    ) -> dict[str, Any]:
        cleaned_query = query.strip()
        status = self.trainer.status()
        refusal_message = status["refusal_message"]

        if status["total_chunks"] == 0:
            return {
                "allowed": False,
                "reply_type": "refusal",
                "answer": "No documents have been trained yet. Click 'Train Document' or run train.py first.",
                "sources": [],
                "engine": engine_mode,
            }

        if not cleaned_query:
            return {
                "allowed": False,
                "reply_type": "refusal",
                "answer": refusal_message,
                "sources": [],
                "engine": engine_mode,
            }

        key = (gemini_api_key or GEMINI_API_KEY).strip()
        effective_query = _resolve_followup_query(cleaned_query, history or [])
        if engine_mode == "gemini":
            # Include the full small corpus even when the question shares no keywords.
            ranked = self.trainer.search(effective_query, top_k=32, gemini_api_key=key)
            matches = []
            seen = set()
            remaining = 60000
            for chunk in [*ranked, *self.trainer.state["chunks"]]:
                text = "\n".join(filter(None, [chunk.get("section"), chunk["text"]])).strip()
                if not text or text in seen:
                    continue
                seen.add(text)
                matches.append({"text": text[:remaining]})
                remaining -= len(text)
                if remaining <= 0:
                    break
            try:
                allowed, answer_text = generate_strict_answer(
                    query=cleaned_query.strip("* "),
                    topic_title=status["topic_title"],
                    refusal_message=refusal_message,
                    context_chunks=matches,
                    api_key=key,
                    history=history,
                )
                if not allowed:
                    outline = paired_outline(cleaned_query, self.trainer.state["chunks"])
                    if outline:
                        return {"allowed": True, "reply_type": "grounded", "answer": outline,
                                "sources": [], "engine": "document_outline"}
                return {
                    "allowed": allowed,
                    "reply_type": "grounded" if allowed else "refusal",
                    "answer": answer_text,
                    "sources": [],
                    "engine": "gemini",
                }
            except GeminiAPIError as exc:
                return {
                    "allowed": False,
                    "reply_type": "error",
                    "answer": f"Gemini API Error: {exc}",
                    "sources": [],
                    "engine": "gemini",
                }

        # Handle greetings, thanks, and document overview questions conversationally
        conv = self._handle_conversational_intent(cleaned_query, status)
        if conv is not None:
            return conv

        matches = self.trainer.search(effective_query, top_k=4, gemini_api_key=key)

        if not matches:
            return {
                "allowed": False,
                "reply_type": "refusal",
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

        local_answer = _extract_document_answer(
            effective_query,
            topic_title=status["topic_title"],
            chunks=matches,
            vocab_idf=self.trainer.state.get("vocab_idf", {}),
            all_chunks=self.trainer.state.get("chunks", []),
        )
        return {
            "allowed": True,
            "reply_type": "grounded",
            "answer": local_answer,
            "sources": sources,
            "engine": "local",
        }

def paired_outline(query, chunks):
    """Recover an exact two-section request using only numbered document headings."""
    match = re.fullmatch(r"([\w-]+) and ([\w-]+) (of .+)", query.strip("* ?.").casefold())
    if not match:
        return None
    sections = []
    for label in match.groups()[:2]:
        title = f"{label} {match[3]}"
        items = []
        for chunk in chunks:
            section = chunk.get("section", "")
            if section.casefold() == title:
                heading = section
                items.extend(re.findall(r"(?m)^\d+[.)]\s+[^\n]+", chunk["text"]))
        if not items:
            return None
        sections.append("**" + heading + "**\n" + "\n".join(dict.fromkeys(items)))
    return "\n\n".join(sections)
