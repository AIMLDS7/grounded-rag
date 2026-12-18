"""Document parsing: PDF / Markdown / text → (page, section, text) segments."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from .chunking import chunk_text
from .models import ChunkDraft

log = logging.getLogger(__name__)

SUPPORTED = {".pdf", ".txt", ".md", ".markdown"}
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*)$")


def scan_data_dir(data_dir: Path) -> list[Path]:
    """All supported files under data_dir, stable order, junk skipped."""
    if not data_dir.exists():
        return []
    files: list[Path] = []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file():
            continue
        name = path.name
        if name.startswith(".") or name.startswith("~$") or name.endswith("~"):
            continue
        if path.suffix.lower() in SUPPORTED:
            files.append(path)
    return files


def _extract_pdf(path: Path) -> list[tuple[int, str, str]]:
    try:
        import pymupdf as fitz  # type: ignore
    except ImportError:  # pragma: no cover - legacy package name
        import fitz  # type: ignore

    segments: list[tuple[int, str, str]] = []
    with fitz.open(str(path)) as doc:
        for index, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            text = _clean(text)
            if text.strip():
                segments.append((index, "", text))
    return segments


def _extract_text_like(path: Path) -> list[tuple[int, str, str]]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    pages = raw.split("\f") if "\f" in raw else [raw]
    segments: list[tuple[int, str, str]] = []
    for index, page_text in enumerate(pages, start=1):
        cleaned = _clean(page_text)
        if not cleaned.strip():
            continue
        if path.suffix.lower() in {".md", ".markdown"}:
            for section, body in split_markdown_sections(cleaned):
                if body.strip():
                    segments.append((index, section, body))
        else:
            segments.append((index, "", cleaned))
    return segments


def split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, body) segments; body keeps its heading."""
    segments: list[tuple[str, str]] = []
    current_section = ""
    buf: list[str] = []

    def flush() -> None:
        body = "".join(buf).strip()
        if body:
            segments.append((current_section, body))

    for line in text.splitlines(keepends=True):
        match = _HEADING_RE.match(line.strip())
        if match:
            flush()
            current_section = match.group(2).strip()
            buf = [line]
        else:
            buf.append(line)
    flush()
    return segments if segments else [("", text)]


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse runs of blank lines, keep single paragraph breaks.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_segments(path: Path) -> list[tuple[int, str, str]]:
    """(page, section, text) tuples for a file; raises on unreadable files."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _extract_pdf(path)
    if suffix in {".md", ".markdown", ".txt"}:
        return _extract_text_like(path)
    raise ValueError(f"Unsupported file type: {path.name}")


def drafts_for_file(path: Path, *, chunk_chars: int, chunk_overlap: int) -> list[ChunkDraft]:
    """Parse one file into chunk drafts. Relative path becomes the source id."""
    segments = extract_segments(path)
    if not segments:
        return []
    drafts: list[ChunkDraft] = []
    counter = 0
    for page, section, text in segments:
        for draft in chunk_text(
            text,
            file=path.name,
            page=page,
            section=section,
            chunk_chars=chunk_chars,
            chunk_overlap=chunk_overlap,
        ):
            drafts.append(
                ChunkDraft(
                    file=draft.file,
                    page=draft.page,
                    section=draft.section,
                    ord=counter,
                    text=draft.text,
                    n_tokens=draft.n_tokens,
                )
            )
            counter += 1
    return drafts
