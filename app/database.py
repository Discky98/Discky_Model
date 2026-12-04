"""SQLAlchemy 2.0 main database layer supporting Neon PostgreSQL and local SQLite fallback."""

from __future__ import annotations

import importlib.util
from datetime import datetime, timezone
from typing import Iterator

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)

from app.config import DATABASE_URL, SQLITE_FALLBACK_PATH, ensure_data_dirs


class Base(DeclarativeBase):
    """Declarative base for Discky PostgreSQL/SQLite tables."""


class TopicSetting(Base):
    __tablename__ = "topic_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    topic_title: Mapped[str] = mapped_column(String(255), nullable=False)
    refusal_message: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


class DocumentRecord(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    filename: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    char_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chunk_id: Mapped[str] = mapped_column(String(512), unique=True, nullable=False, index=True)
    source: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    section: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    tokens_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    embedding_json: Mapped[str | None] = mapped_column(Text, nullable=True)


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    title: Mapped[str] = mapped_column(String(255), default="New Discky Session", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )
    messages: Mapped[list["ChatMessage"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="ChatMessage.id",
    )


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    allowed: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    reply_type: Mapped[str] = mapped_column(String(32), default="grounded", nullable=False)
    sources_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )
    session: Mapped[ChatSession] = relationship(back_populates="messages")


def _detect_postgres_driver() -> str:
    if importlib.util.find_spec("psycopg") is not None:
        return "psycopg"
    if importlib.util.find_spec("psycopg2") is not None:
        return "psycopg2"
    raise RuntimeError(
        "PostgreSQL DATABASE_URL is set, but no Postgres driver is installed. "
        "Run: pip install \"psycopg[binary]\""
    )


def normalize_database_url(raw_url: str | None = None) -> str:
    """Normalize Neon/PostgreSQL URLs for SQLAlchemy 2.0, or fall back to local SQLite."""
    url = (raw_url if raw_url is not None else DATABASE_URL).strip()
    if not url:
        ensure_data_dirs()
        return f"sqlite:///{SQLITE_FALLBACK_PATH.as_posix()}"

    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]

    if url.startswith("postgresql://"):
        driver = _detect_postgres_driver()
        url = f"postgresql+{driver}://" + url[len("postgresql://") :]

    return url


class DatabaseManager:
    """Manages SQLAlchemy engine, sessions, and schema initialization."""

    def __init__(self, database_url: str | None = None) -> None:
        self.url = normalize_database_url(database_url)
        self.is_postgres = self.url.startswith("postgresql")
        engine_kwargs: dict = {"pool_pre_ping": True}
        if self.is_postgres:
            engine_kwargs["pool_recycle"] = 300
        else:
            engine_kwargs["connect_args"] = {"check_same_thread": False}

        self.engine = create_engine(self.url, **engine_kwargs)
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, autocommit=False)
        self.init_db()

    def init_db(self) -> None:
        Base.metadata.create_all(bind=self.engine)

    def session(self) -> Session:
        return self.SessionLocal()

    def iter_session(self) -> Iterator[Session]:
        db = self.SessionLocal()
        try:
            yield db
        finally:
            db.close()

    def backend_name(self) -> str:
        return "postgresql" if self.is_postgres else "sqlite"

    def health_check(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False
