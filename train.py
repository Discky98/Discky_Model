"""CLI tool to train Discky on documents and optionally test questions."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.config import DEFAULT_REFUSAL_MESSAGE, DEFAULT_TOPIC_TITLE, DOCS_DIR, ensure_data_dirs
from app.document_loader import discover_documents, load_document_file
from app.qa_engine import DisckyQAEngine
from app.trainer import DisckyTrainer


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train Discky's strict-topic model on your documents."
    )
    parser.add_argument(
        "--files",
        nargs="+",
        type=Path,
        help="Specific document files (.pdf, .txt, .md, .json, .csv) to train on.",
    )
    parser.add_argument(
        "--topic",
        default=DEFAULT_TOPIC_TITLE,
        help="Name of the topic/document domain.",
    )
    parser.add_argument(
        "--refusal",
        default=DEFAULT_REFUSAL_MESSAGE,
        help="Message returned when a question is outside the trained documents.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to existing trained documents instead of replacing them.",
    )
    parser.add_argument(
        "--embeddings",
        action="store_true",
        help="Also generate Gemini embeddings (requires GEMINI_API_KEY in .env).",
    )
    parser.add_argument(
        "--ask",
        type=str,
        help="Optional question to test right after training.",
    )
    parser.add_argument(
        "--engine",
        choices=["local", "gemini"],
        default="local",
        help="Engine to use with --ask (default: local).",
    )
    args = parser.parse_args()

    ensure_data_dirs()
    paths = args.files if args.files else discover_documents(DOCS_DIR)
    if not paths:
        print(f"No documents found. Put .pdf/.txt/.md files in {DOCS_DIR} or pass --files.")
        return 1

    items: list[tuple[str, str]] = []
    for p in paths:
        if not p.exists():
            print(f"File not found: {p}")
            return 1
        items.append(load_document_file(p))

    trainer = DisckyTrainer()
    status = trainer.train(
        items=items,
        topic_title=args.topic,
        refusal_message=args.refusal,
        replace_existing=not args.append,
        use_gemini_embeddings=args.embeddings,
    )
    print(
        f"Trained '{status['topic_title']}' with {len(status['documents'])} document(s), "
        f"{status['total_chunks']} chunk(s)."
    )

    if args.ask:
        qa = DisckyQAEngine(trainer)
        result = qa.answer(args.ask, engine_mode=args.engine)
        label = "ANSWER" if result["allowed"] else "OUT-OF-SCOPE"
        print(f"\n[{label}] {result['answer']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
