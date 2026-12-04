"""Exercise the real grounding checks without sending test data to Google."""
import json
import httpx
import pytest
from app.gemini_client import generate_strict_answer


@pytest.mark.parametrize("quote,approved,expected", [
    ("Returns close after 14 days.", True, True),
    ("Returns close after 30 days.", True, False),
    ("Returns close after 14 days.", False, False),
    ("", True, False),
])
def test_grounding(monkeypatch, quote, approved, expected):
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs["json"])
        result = ({"answer": "14 days", "ids": [0 if quote == "Returns close after 14 days." else 99]} if len(calls) == 1
                  else {"supported": approved})
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "candidates": [{"finishReason": "STOP", "content": {
                "parts": [{"text": json.dumps(result)}]}}]})

    monkeypatch.setattr(httpx, "post", post)
    result = generate_strict_answer("How much time do I have?", "Policy", "Unknown",
                                    [{"text": "Returns close after 14 days."}], "test")
    assert result == (expected, "14 days" if expected else "Unknown")
    assert len(calls) == (2 if quote == "Returns close after 14 days." else 1)


def test_no_evidence_panel():
    from pathlib import Path
    js = (Path(__file__).parents[1] / "frontend/js/app.js").read_text(encoding="utf8")
    assert "Matched Evidence" not in js


def test_paired_document_sections():
    from app.qa_engine import paired_outline
    chunks = [
        {"section": "Advantages of Artificial Intelligence", "text": "1. Availability"},
        {"section": "Disadvantages of Artificial Intelligence", "text": "1. High Costs"},
    ]
    query = "**Advantages and Disadvantages of Artificial Intelligence**"
    answer = paired_outline(query, chunks)
    assert "Availability" in answer and "High Costs" in answer
    assert paired_outline(query, chunks[:1]) is None
