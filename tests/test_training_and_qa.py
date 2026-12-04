"""Tests for Discky document loading, training, strict QA, and FastAPI server."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

from app.database import DatabaseManager, normalize_database_url
from app.document_loader import extract_text_from_bytes
from app.qa_engine import DisckyQAEngine
from app.server import create_app
from app.trainer import DisckyTrainer
from app.vector_store import ChromaVectorStore


def _make_sample_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_document_loader_formats() -> None:
    txt = extract_text_from_bytes("notes.txt", b"Hello Discky world")
    assert "Hello Discky world" in txt

    js = extract_text_from_bytes("data.json", b'{"project": "Discky", "port": 8000}')
    assert "project: Discky" in js
    assert "port: 8000" in js

    csv_text = extract_text_from_bytes("items.csv", b"name,price\nPro,12\n")
    assert "name: Pro | price: 12" in csv_text

    pdf_bytes = _make_sample_pdf_bytes("Discky PDF Manual: Backup happens daily at 2 AM.")
    pdf_text = extract_text_from_bytes("manual.pdf", pdf_bytes)
    assert "Backup happens daily at 2 AM." in pdf_text


def test_trainer_and_strict_local_qa(tmp_path: Path) -> None:
    store = tmp_path / "model_store.json"
    trainer = DisckyTrainer(store_path=store)
    status = trainer.train(
        items=[
            (
                "handbook.txt",
                "Company Name: Nova Robotics.\n"
                "Warranty Policy: All Nova arms include a 3-year hardware warranty.\n"
                "Support Email: support@novarobotics.example\n",
            )
        ],
        topic_title="Nova Robotics Handbook",
        refusal_message="Strictly outside Nova Robotics Handbook.",
    )
    assert status["total_chunks"] >= 1
    assert store.exists()

    qa = DisckyQAEngine(trainer)

    in_scope = qa.answer("What is the warranty policy?", engine_mode="local")
    assert in_scope["allowed"] is True
    assert "3-year hardware warranty" in in_scope["answer"]
    assert not in_scope["answer"].startswith(("According to", "Based on", "Here is"))
    assert len(in_scope["sources"]) >= 1

    out_of_scope = qa.answer("What is the capital of France?", engine_mode="local")
    assert out_of_scope["allowed"] is False
    assert out_of_scope["answer"] == "Strictly outside Nova Robotics Handbook."


def test_gemini_mode_strict_grounding(tmp_path: Path, monkeypatch) -> None:
    store = tmp_path / "model_store.json"
    trainer = DisckyTrainer(store_path=store)
    trainer.train(
        items=[("policy.md", "Refund window is 14 days from purchase with receipt.")],
        topic_title="Store Policy",
        refusal_message="Outside Store Policy.",
    )
    qa = DisckyQAEngine(trainer)

    def fake_generate_strict_answer(**kwargs):
        assert "14 days" in kwargs["context_chunks"][0]["text"]
        return True, "You have a 14-day refund window with a receipt."

    monkeypatch.setattr("app.qa_engine.generate_strict_answer", fake_generate_strict_answer)

    res = qa.answer("What is the refund window?", engine_mode="gemini", gemini_api_key="test-key")
    assert res["allowed"] is True
    assert "14-day" in res["answer"]
    assert res["engine"] == "gemini"


def test_fastapi_endpoints_and_static_links(tmp_path: Path) -> None:
    app = create_app(store_path=tmp_path / "api_store.json", seed_default=True)
    client = TestClient(app)

    # Verify separated frontend files are served and linked cleanly
    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert "./css/styles.css" in html_resp.text
    assert "./js/app.js" in html_resp.text

    assert client.get("/css/styles.css").status_code == 200
    assert client.get("/js/app.js").status_code == 200

    # Train via PDF upload
    pdf_bytes = _make_sample_pdf_bytes(
        "Solar Grid Spec: Maximum inverter output is 12 kilowatts."
    )
    upload_resp = client.post(
        "/api/train/upload",
        data={
            "topic_title": "Solar Grid Spec",
            "refusal_message": "Only Solar Grid Spec questions are allowed.",
            "replace_existing": "true",
        },
        files={"files": ("solar.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_resp.status_code == 200
    assert upload_resp.json()["topic_title"] == "Solar Grid Spec"

    # Ask in-scope
    ask_ok = client.post("/api/ask", json={"query": "What is the maximum inverter output?"})
    assert ask_ok.status_code == 200
    assert ask_ok.json()["allowed"] is True
    assert "12 kilowatts" in ask_ok.json()["answer"]

    # Ask out-of-scope
    ask_no = client.post("/api/ask", json={"query": "Who won the 1998 World Cup?"})
    assert ask_no.status_code == 200
    assert ask_no.json()["allowed"] is False

    # Clear trained data
    del_resp = client.delete("/api/documents")
    assert del_resp.status_code == 200
    assert del_resp.json()["total_chunks"] == 0


def test_ai_guide_specific_qa(tmp_path: Path) -> None:
    guide_path = Path("data/docs/artificial_intelligence_guide.txt")
    assert guide_path.exists()

    trainer = DisckyTrainer(store_path=tmp_path / "ai_guide_store.json")
    status = trainer.train(
        items=[(guide_path.name, guide_path.read_text(encoding="utf-8"))],
        topic_title="Artificial Intelligence Guide",
        refusal_message="Strictly outside Artificial Intelligence Guide.",
    )
    assert status["total_chunks"] >= 15

    qa = DisckyQAEngine(trainer)

    quill = qa.answer("What is Quill?")
    assert quill["allowed"] is True
    assert "No Creativity" in quill["answer"]
    assert "Forbes" in quill["answer"]

    gpus = qa.answer("How do GPUs help AI?")
    assert gpus["allowed"] is True
    assert "Graphical Processing Units" in gpus["answer"]

    disadvantages = qa.answer("What are the disadvantages of Artificial Intelligence?")
    assert disadvantages["allowed"] is True
    assert "High Costs" in disadvantages["answer"]
    assert "No Improvement" in disadvantages["answer"]

    out_of_scope = qa.answer("What is the price of an iPhone in AI?")
    assert out_of_scope["allowed"] is False
    assert out_of_scope["answer"] == "Strictly outside Artificial Intelligence Guide."

    # Conversational greetings, overview, and follow-up turns
    hi = qa.answer("hi")
    assert hi["allowed"] is True
    assert hi["reply_type"] == "conversational"
    assert "Artificial Intelligence Guide" in hi["answer"]

    meta = qa.answer("what can you do?")
    assert meta["allowed"] is True
    assert meta["reply_type"] == "conversational"
    assert "Disadvantages of Artificial Intelligence" in meta["answer"]

    followup = qa.answer(
        "tell me more about that",
        history=[
            {"role": "user", "text": "What is Quill?"},
            {"role": "ai", "text": quill["answer"]},
        ],
    )
    assert followup["allowed"] is True
    assert "Forbes" in followup["answer"] or "Creativity" in followup["answer"]


def test_database_and_session_persistence(tmp_path: Path, monkeypatch) -> None:
    # Verify Neon URL normalization (mock driver detection when psycopg isn't installed yet)
    monkeypatch.setattr("app.database._detect_postgres_driver", lambda: "psycopg")
    neon_url = normalize_database_url(
        "postgres://user:pass@ep-cool-123.us-east-2.aws.neon.tech/neondb?sslmode=require"
    )
    assert neon_url.startswith("postgresql+psycopg://")
    assert "sslmode=require" in neon_url

    # Verify DB-backed trainer reload & session persistence via FastAPI
    db = DatabaseManager(database_url=f"sqlite:///{(tmp_path / 'test_db.db').as_posix()}")
    assert db.health_check() is True

    store_path = tmp_path / "db_store.json"
    trainer = DisckyTrainer(
        store_path=store_path,
        db_manager=db,
        vector_store=ChromaVectorStore(enabled=False),
    )
    trainer.train(
        items=[("faq.txt", "Product: Discky DB Edition.\nDatabase: Neon PostgreSQL + ChromaDB.")],
        topic_title="DB Spec",
    )

    # Remove JSON file and verify trainer reloads seamlessly from SQL database
    store_path.unlink()
    reloaded = DisckyTrainer(
        store_path=store_path,
        db_manager=db,
        vector_store=ChromaVectorStore(enabled=False),
    )
    assert reloaded.status()["total_chunks"] >= 1
    assert reloaded.status()["topic_title"] == "DB Spec"
    assert reloaded.status()["database_backend"] == "sqlite"

    # Verify chat session persistence endpoints
    app = create_app(store_path=tmp_path / "sess_store.json", seed_default=True)
    client = TestClient(app)
    ask_res = client.post(
        "/api/ask",
        json={"query": "hi", "session_id": "sess_db_test"},
    )
    assert ask_res.status_code == 200
    assert ask_res.json()["reply_type"] == "conversational"

    sessions_res = client.get("/api/sessions")
    assert sessions_res.status_code == 200
    sessions = sessions_res.json()
    assert any(s["id"] == "sess_db_test" and len(s["messages"]) == 2 for s in sessions)

    del_res = client.delete("/api/sessions/sess_db_test")
    assert del_res.status_code == 200

def test_late_evidence():
    from app.qa_engine import _extract_document_answer
    paragraph = "The manual contains general background information. " * 12
    paragraph += "Calibration requires seven minutes."
    answer = _extract_document_answer("How long does calibration take?", "Manual",
                                      [{"text": paragraph}], {}, [])
    assert answer == "Calibration requires seven minutes."

def test_duration_question(tmp_path):
    trainer = DisckyTrainer(store_path=tmp_path / "duration.json")
    trainer.train(items=[("manual.txt", "Calibration requires seven minutes.")],
                  topic_title="Manual", refusal_message="Unknown", replace_existing=True)
    result = DisckyQAEngine(trainer).answer("How long does calibration take?")
    assert result["allowed"] and "seven minutes" in result["answer"]
