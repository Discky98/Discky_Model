"""Gemini REST API client for strict-topic QA and optional semantic embeddings."""

from __future__ import annotations

from typing import Sequence
import httpx

from app.config import GEMINI_EMBEDDING_MODEL, GEMINI_MODEL

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


class GeminiAPIError(RuntimeError):
    """Raised when the Gemini API returns an error or unexpected response."""


def _resolve_key(api_key: str | None, fallback_key: str = "") -> str:
    resolved = (api_key or fallback_key or "").strip()
    if not resolved:
        raise GeminiAPIError(
            "Gemini API key is missing. Add GEMINI_API_KEY to .env or enter it in Engine Settings."
        )
    return resolved


def embed_text(
    text: str,
    api_key: str,
    model: str = GEMINI_EMBEDDING_MODEL,
    timeout: float = 20.0,
) -> list[float]:
    """Generate a dense embedding vector for text using Gemini embedContent."""
    key = _resolve_key(api_key)
    url = f"{GEMINI_BASE_URL}/{model}:embedContent"
    payload = {
        "model": f"models/{model}",
        "content": {"parts": [{"text": text}]},
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, params={"key": key}, json=payload)

    data = resp.json()
    if resp.status_code >= 400:
        msg = data.get("error", {}).get("message", f"HTTP {resp.status_code}")
        raise GeminiAPIError(f"Gemini embedding error: {msg}")

    values = data.get("embedding", {}).get("values")
    if not isinstance(values, list) or not values:
        raise GeminiAPIError("Gemini embedding response did not include vector values.")
    return [float(x) for x in values]


def generate_strict_answer(
    query: str,
    topic_title: str,
    refusal_message: str,
    context_chunks: Sequence[dict],
    api_key: str,
    history: Sequence[dict] | None = None,
    model: str = GEMINI_MODEL,
    timeout: float = 30.0,
) -> tuple[bool, str]:
    """Answer strictly from retrieved chunks using Gemini generateContent.

    Returns (allowed, answer_text).
    """
    key = _resolve_key(api_key)
    context_blocks = "\n\n".join(
        f"[Source: {c.get('source', 'Document')}]\n{c.get('text', '')}"
        for c in context_chunks
    )

    refusal_token = "OUT_OF_SCOPE_REFUSAL"
    system_instruction = (
        "You are Discky, a helpful, conversational closed-domain AI chatbot.\n"
        "Your ONLY source of factual truth is the <DOCUMENT_EXCERPTS> block below.\n\n"
        "CRITICAL RULES:\n"
        "1. Answer naturally and conversationally, using ONLY facts explicitly stated in <DOCUMENT_EXCERPTS>.\n"
        "2. Use the conversation history to understand follow-up questions (like 'tell me more' or 'why?').\n"
        "3. Never use outside world knowledge, assumptions, or facts not present in the excerpts.\n"
        f"4. If the excerpts do not contain enough information to answer the question, reply with EXACTLY: {refusal_token}\n"
        "5. Keep answers clear, well-structured, and concise.\n\n"
        f"Topic: {topic_title}\n"
        f"<DOCUMENT_EXCERPTS>\n{context_blocks}\n</DOCUMENT_EXCERPTS>"
    )

    contents: list[dict] = []
    for turn in (history or [])[-6:]:
        role = "model" if turn.get("role") in ("ai", "assistant", "model") else "user"
        text_part = (turn.get("text") or "").strip()
        if text_part:
            contents.append({"role": role, "parts": [{"text": text_part}]})
    contents.append({"role": "user", "parts": [{"text": query}]})

    url = f"{GEMINI_BASE_URL}/{model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 550,
        },
    }

    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, params={"key": key}, json=payload)

    data = resp.json()
    if resp.status_code >= 400:
        msg = data.get("error", {}).get("message", f"HTTP {resp.status_code}")
        raise GeminiAPIError(f"Gemini generation error: {msg}")

    candidates = data.get("candidates") or []
    parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
    text = "".join(p.get("text", "") for p in parts).strip()

    if not text or refusal_token in text or text == refusal_message:
        return False, refusal_message
    return True, text
