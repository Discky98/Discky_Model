"""Document text extraction utilities for Discky training."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Iterable

import pymupdf

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".docx", ".json", ".csv", ".log"}


def _decode_bytes(raw: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_pdf_bytes(raw: bytes) -> str:
    pages: list[str] = []
    with pymupdf.open(stream=raw, filetype="pdf") as doc:
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append(f"[Page {idx}]\n{text}")
    return "\n\n".join(pages)


def _extract_docx_bytes(raw: bytes) -> str:
    try:
        import docx
    except ImportError as exc:
        raise ValueError(
            "python-docx is required to process .docx files. Run: pip install python-docx"
        ) from exc

    doc = docx.Document(io.BytesIO(raw))
    parts: list[str] = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n\n".join(parts)


def _extract_json_text(text: str) -> str:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return text

    lines: list[str] = []

    def _walk(node: object, prefix: str = "") -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                key = f"{prefix}.{k}" if prefix else str(k)
                _walk(v, key)
        elif isinstance(node, list):
            for i, item in enumerate(node):
                _walk(item, f"{prefix}[{i}]")
        else:
            lines.append(f"{prefix}: {node}")

    _walk(data)
    return "\n".join(lines) if lines else text


def _extract_csv_text(text: str) -> str:
    reader = csv.reader(io.StringIO(text))
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        return ""
    headers = rows[0]
    if len(rows) == 1:
        return ", ".join(headers)
    formatted: list[str] = []
    for row in rows[1:]:
        pairs = [
            f"{headers[i] if i < len(headers) else f'col_{i}'}: {val.strip()}"
            for i, val in enumerate(row)
            if val.strip()
        ]
        if pairs:
            formatted.append(" | ".join(pairs))
    return "\n".join(formatted)


def extract_text_from_bytes(filename: str, raw: bytes) -> str:
    """Extract readable plain text from uploaded file bytes."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        return _extract_pdf_bytes(raw)
    if ext == ".docx":
        return _extract_docx_bytes(raw)

    text = _decode_bytes(raw)
    if ext == ".json":
        return _extract_json_text(text)
    if ext == ".csv":
        return _extract_csv_text(text)
    return text


def load_document_file(path: Path) -> tuple[str, str]:
    """Read a document from disk and return (filename, extracted_text)."""
    raw = path.read_bytes()
    return path.name, extract_text_from_bytes(path.name, raw)


def discover_documents(directory: Path) -> list[Path]:
    """List supported documents inside a directory sorted by filename."""
    if not directory.exists():
        return []
    files: Iterable[Path] = (
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    return sorted(files, key=lambda p: p.name.lower())
