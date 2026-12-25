"""Turn PDF, Markdown and text files into passages that know where they came from."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .text import sentences

if TYPE_CHECKING:
    from pypdf import PageObject

SUPPORTED = (".pdf", ".md", ".markdown", ".txt")
PARSER_VERSION = "3"  # bump to force every document to be parsed again

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_KEEP_LINES = re.compile(r"^(?:\s{4,}|\s*(?:[-*+•|>]|\d+[.)])\s|\s*\|)")
_ALNUM = re.compile(r"[^\W_]")


class DocumentError(ValueError):
    """The file can't be used. The message is written for the person who uploaded it."""


@dataclass(frozen=True)
class Segment:
    """A stretch of text that shares one page and one heading."""

    page: int
    section: str
    text: str


@dataclass(frozen=True)
class Passage:
    page: int
    section: str
    text: str

    @property
    def hash(self) -> str:
        return hashlib.sha256(f"{self.section}\n{self.text}".encode()).hexdigest()


# -- finding files -----------------------------------------------------------


def scan(data_dir: Path) -> list[Path]:
    return [
        p
        for p in sorted(data_dir.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in SUPPORTED
        and not any(part.startswith((".", "~$")) for part in p.relative_to(data_dir).parts)
    ]


# -- reading files -----------------------------------------------------------


def parse(path: Path) -> list[Segment]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise DocumentError(f"Unsupported file type. Use {', '.join(SUPPORTED)}.")
    segments = _parse_pdf(path) if suffix == ".pdf" else _parse_text(path)
    if not segments:
        hint = " If it is a scan, run OCR on it first." if suffix == ".pdf" else ""
        raise DocumentError(f"No text found in the file.{hint}")
    return segments


def _parse_pdf(path: Path) -> list[Segment]:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    segments: list[Segment] = []
    current = ""  # a heading stays in force across page breaks
    try:
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError("The PDF is password protected.")
        pages = [_pdf_lines(page) for page in reader.pages]
        body_size = _usual_size(pages)
        for number, lines in enumerate(pages, start=1):
            for heading, body in _pdf_sections(lines, body_size, current):
                segments.append(Segment(number, heading, body))
                current = heading
    except DocumentError:
        raise
    except (PyPdfError, OSError, ValueError, KeyError, TypeError) as exc:
        raise DocumentError("The file is not a readable PDF.") from exc
    return segments


def _usual_size(pages: list[list[tuple[str, float]]]) -> float:
    """The type size that most of the text uses."""
    weight: Counter[float] = Counter()
    for lines in pages:
        for line, size in lines:
            weight[round(size, 1)] += len(line)
    return weight.most_common(1)[0][0] if weight else 0.0


def _pdf_lines(page: PageObject) -> list[tuple[str, float]]:
    """Each line of text with the size of its largest type."""
    sizes: list[float] = []

    def visit(text: str, cm: list[float], tm: list[float], _font: object, size: float) -> None:
        # The drawn size is the font size times the vertical scale of both matrices.
        scale = abs(tm[3] * cm[3]) or 1.0
        sizes.extend([(size or 0.0) * scale] * len(text))

    text = page.extract_text(visitor_text=visit) or ""
    sizes.extend([0.0] * (len(text) - len(sizes)))
    lines, at = [], 0
    for raw in text.split("\n"):
        used = [s for c, s in zip(raw, sizes[at:], strict=False) if not c.isspace()]
        lines.append((raw.replace("\x00", "").strip(), max(used, default=0.0)))
        at += len(raw) + 1
    return lines


def _pdf_sections(
    lines: list[tuple[str, float]], body_size: float, section: str
) -> list[tuple[str, str]]:
    """Rebuild paragraphs from lines. Short lines in clearly larger type are headings."""
    width = max((len(line) for line, _ in lines), default=0)
    out: list[tuple[str, str]] = []
    buffer: list[str] = []
    after_heading = False

    def flush() -> None:
        body = _clean("\n".join(buffer))
        if body:
            out.append((section, body))
        buffer.clear()

    for line, size in lines:
        if line and not _ALNUM.search(line):
            continue  # a ruled line or a bullet on its own
        if line and len(line) < 120 and size > body_size * 1.15:
            flush()
            section = f"{section} {line}" if after_heading else line  # headings can wrap
            after_heading = True
            continue
        after_heading = after_heading and not line
        buffer.append(line)
        # A short line that ends a sentence ends the paragraph.
        if line.endswith((".", "!", "?", ":")) and len(line) < width * 0.85:
            buffer.append("")
    flush()
    return out


def _parse_text(path: Path) -> list[Segment]:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    if "\x00" in text:
        raise DocumentError("The file is not plain text.")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    segments: list[Segment] = []
    for number, page in enumerate(text.split("\f"), start=1):
        plain = path.suffix.lower() == ".txt"
        parts = [("", _clean(page))] if plain else _markdown_sections(page)
        segments.extend(Segment(number, section, body) for section, body in parts if body)
    return segments


def _markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split on headings, naming each section by its full path ('FAQ > Prizes')."""
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.DOTALL)
    out: list[tuple[str, str]] = []
    trail: list[tuple[int, str]] = []
    buffer: list[str] = []
    fence: str | None = None

    def flush() -> None:
        out.append((" > ".join(title for _, title in trail), _clean("\n".join(buffer))))
        buffer.clear()

    for line in text.split("\n"):
        marker = _FENCE.match(line)
        if marker:
            fence = None if fence == marker.group(1) else fence or marker.group(1)
        heading = None if fence else _HEADING.match(line)
        if heading:
            flush()
            level = len(heading.group(1))
            trail = [item for item in trail if item[0] < level]
            trail.append((level, heading.group(2)))
        else:
            buffer.append(line)
    flush()
    with_body = [(section, body) for section, body in out if body]
    # A document made only of headings is still worth finding.
    return with_body or [("", _clean("\n".join(section for section, _ in out)))]


def _clean(text: str) -> str:
    """Join hard-wrapped lines into paragraphs. Leave lists, tables and code alone."""
    paragraphs = []
    for block in re.split(r"\n\s*\n", text):
        lines = [line.rstrip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        if any(_KEEP_LINES.match(line) or _FENCE.match(line) for line in lines):
            paragraphs.append("\n".join(lines))
        else:
            joined = " ".join(line.strip() for line in lines)
            paragraphs.append(re.sub(r"[ \t]+", " ", joined))
    return "\n\n".join(paragraphs)


# -- splitting into passages -------------------------------------------------


def split(segments: list[Segment], *, max_chars: int, overlap: int) -> list[Passage]:
    return [
        Passage(segment.page, segment.section, piece)
        for segment in segments
        for piece in split_text(segment.text, max_chars=max_chars, overlap=overlap)
    ]


def split_text(text: str, *, max_chars: int, overlap: int) -> list[str]:
    """Pack whole paragraphs, then sentences, then words. No text is ever dropped."""
    units: list[tuple[str, str]] = []  # (separator before the unit, unit)
    for paragraph in text.split("\n\n"):
        if len(paragraph) <= max_chars:
            units.append(("\n\n", paragraph))
            continue
        separator = "\n\n"
        for sentence in sentences(paragraph):
            for piece in _split_words(sentence, max_chars - overlap):
                units.append((separator, piece))
                separator = " "

    pieces: list[str] = []
    current = ""
    for separator, unit in units:
        if current and len(current) + len(separator) + len(unit) > max_chars:
            pieces.append(current)
            tail = _tail(current, min(overlap, max_chars - len(unit) - len(separator)))
            current = f"{tail}{separator}{unit}" if tail else unit
        else:
            current = f"{current}{separator}{unit}" if current else unit
    if current:
        pieces.append(current)
    return pieces


def _split_words(text: str, limit: int) -> list[str]:
    pieces = []
    while len(text) > limit:
        cut = max(text.rfind(" ", 0, limit), text.rfind("\n", 0, limit))
        if cut < limit // 2:
            cut = limit
        pieces.append(text[:cut].strip())
        text = text[cut:].strip()
    return [*pieces, text] if text else pieces


def _tail(text: str, limit: int) -> str:
    """The end of `text`, cut at a sentence if one fits, otherwise at a word."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    window = text[-limit:]
    spans = sentences(window)
    if len(spans) > 1:
        return window[window.find(spans[1]) :]
    space = window.find(" ")
    return window[space + 1 :] if space != -1 else ""
