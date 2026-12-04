"""FastAPI backend serving the Discky frontend and document training/QA API."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import (
    DEFAULT_REFUSAL_MESSAGE,
    DEFAULT_TOPIC_TITLE,
    DOCS_DIR,
    FRONTEND_DIR,
    MODEL_STORE_PATH,
    UPLOADS_DIR,
    ensure_data_dirs,
)
from app.database import ChatMessage, ChatSession
from app.document_loader import discover_documents, extract_text_from_bytes, load_document_file
from app.qa_engine import DisckyQAEngine
from app.trainer import DisckyTrainer

DEFAULT_STARTER_DOC = (
    "Product Name: Discky (pronounced Disk) Local Voice & Strict-Topic AI.\n"
    "Activation Shortcut: Hold the Alt key (on Windows/Linux) or Option key (on macOS) "
    "or click the Discky mechanical key to wake the assistant.\n"
    "Privacy & Cloud Policy: Discky runs 100% locally on your device. "
    "Discky NEVER sends your voice audio or transcriptions to the cloud.\n"
    "Supported Platforms: macOS, Windows (x64 and ARM64), Linux, and Mobile companion.\n"
    "Installation: Download the x64/ARM64 installer or run the PowerShell command "
    "'irm https://anoma.ly/discky | iex'.\n"
    "Pricing: Discky Personal is free forever for local dictation. "
    "Discky Pro is $12/month for custom vocabulary macros."
)


class TrainTextRequest(BaseModel):
    topic_title: str = Field(default=DEFAULT_TOPIC_TITLE, min_length=1)
    content: str = Field(..., min_length=1)
    refusal_message: str = Field(default=DEFAULT_REFUSAL_MESSAGE)
    replace_existing: bool = True
    gemini_api_key: str | None = None
    use_gemini_embeddings: bool = False


class ChatTurn(BaseModel):
    role: str
    text: str


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    engine_mode: Literal["local", "gemini"] | None = None
    gemini_api_key: str | None = None
    session_id: str | None = None
    history: list[ChatTurn] = Field(default_factory=list)


def create_app(
    store_path: Path = MODEL_STORE_PATH,
    seed_default: bool = True,
    docs_dir: Path = DOCS_DIR,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    ensure_data_dirs()
    trainer = DisckyTrainer(store_path=store_path)

    if seed_default and trainer.status()["total_chunks"] == 0:
        disk_docs = discover_documents(docs_dir)
        if disk_docs:
            items = [load_document_file(p) for p in disk_docs]
            topic = disk_docs[0].stem.replace("_", " ").title() if len(disk_docs) == 1 else "Trained Documents"
            trainer.train(
                items=items,
                topic_title=topic,
                refusal_message=(
                    f"I'm Discky, and I am strictly trained on {topic}—"
                    "I cannot answer questions outside that document."
                ),
                replace_existing=True,
            )
        else:
            trainer.train(
                items=[("discky_core_docs.txt", DEFAULT_STARTER_DOC)],
                topic_title=DEFAULT_TOPIC_TITLE,
                refusal_message=(
                    "I'm Discky, and I am strictly trained on Discky Core Documentation—"
                    "I cannot answer questions outside that topic."
                ),
                replace_existing=True,
            )

    qa_engine = DisckyQAEngine(trainer=trainer)
    api = FastAPI(title="Discky Document-Trained AI API", version="1.0.0")

    @api.get("/api/status")
    def get_status() -> dict:
        return trainer.status()

    @api.post("/api/train/text")
    def train_from_text(payload: TrainTextRequest) -> dict:
        try:
            return trainer.train(
                items=[("pasted_knowledge.txt", payload.content)],
                topic_title=payload.topic_title,
                refusal_message=payload.refusal_message,
                replace_existing=payload.replace_existing,
                gemini_api_key=payload.gemini_api_key,
                use_gemini_embeddings=payload.use_gemini_embeddings,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/train/upload")
    async def train_from_upload(
        files: list[UploadFile] = File(...),
        topic_title: str = Form(DEFAULT_TOPIC_TITLE),
        refusal_message: str = Form(DEFAULT_REFUSAL_MESSAGE),
        replace_existing: bool = Form(True),
        gemini_api_key: str | None = Form(None),
        use_gemini_embeddings: bool = Form(False),
    ) -> dict:
        if not files:
            raise HTTPException(status_code=400, detail="No files uploaded.")

        ensure_data_dirs()
        items: list[tuple[str, str]] = []
        for upload in files:
            filename = Path(upload.filename or "document.txt").name
            raw = await upload.read()
            if not raw:
                continue
            try:
                text = extract_text_from_bytes(filename, raw)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            # Save uploaded file copy for traceability
            from app.storage import archive_upload
            try:
                archive_upload(filename, raw)
            except Exception as exc:
                raise HTTPException(503, "Document storage failed") from exc
            items.append((filename, text))

        if not items:
            raise HTTPException(status_code=400, detail="Uploaded files were empty.")

        try:
            return trainer.train(
                items=items,
                topic_title=topic_title,
                refusal_message=refusal_message,
                replace_existing=replace_existing,
                gemini_api_key=gemini_api_key,
                use_gemini_embeddings=use_gemini_embeddings,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/ask")
    def ask_question(payload: AskRequest) -> dict:
        result = qa_engine.answer(
            query=payload.query,
            engine_mode=payload.engine_mode or ("gemini" if payload.gemini_api_key or trainer.status()["gemini_configured"] else "local"),
            gemini_api_key=payload.gemini_api_key,
            history=[turn.model_dump() for turn in payload.history],
        )
        if payload.session_id:
            with trainer.db.session() as db:
                chat_sess = db.query(ChatSession).filter(ChatSession.id == payload.session_id).first()
                if chat_sess is None:
                    title = payload.query.strip()[:40] or "New Discky Session"
                    chat_sess = ChatSession(id=payload.session_id, title=title)
                    db.add(chat_sess)
                else:
                    chat_sess.updated_at = datetime.now(timezone.utc)
                db.add(
                    ChatMessage(
                        session_id=payload.session_id,
                        role="user",
                        text=payload.query.strip(),
                        allowed=True,
                        reply_type="user",
                        sources_json="[]",
                    )
                )
                db.add(
                    ChatMessage(
                        session_id=payload.session_id,
                        role="ai",
                        text=result["answer"],
                        allowed=bool(result.get("allowed", False)),
                        reply_type=result.get("reply_type", "grounded"),
                        sources_json=json.dumps(result.get("sources", [])),
                    )
                )
                db.commit()
        return result

    @api.get("/api/sessions")
    def list_sessions() -> list[dict]:
        with trainer.db.session() as db:
            sessions = db.query(ChatSession).order_by(ChatSession.updated_at.desc()).all()
            return [
                {
                    "id": s.id,
                    "title": s.title,
                    "updated_at": s.updated_at.isoformat() if s.updated_at else None,
                    "messages": [
                        {
                            "role": m.role,
                            "text": m.text,
                            "allowed": m.allowed,
                            "replyType": m.reply_type,
                            "sources": json.loads(m.sources_json or "[]"),
                            "timestamp": m.created_at.strftime("%I:%M %p") if m.created_at else "",
                        }
                        for m in s.messages
                    ],
                }
                for s in sessions
            ]

    @api.delete("/api/sessions/{session_id}")
    def delete_session_endpoint(session_id: str) -> dict:
        with trainer.db.session() as db:
            sess = db.query(ChatSession).filter(ChatSession.id == session_id).first()
            if sess is not None:
                db.delete(sess)
                db.commit()
        return {"deleted": session_id}

    @api.delete("/api/documents")
    def clear_documents() -> dict:
        return trainer.clear()

    if FRONTEND_DIR.exists():
        api.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

    return api


app = create_app()
