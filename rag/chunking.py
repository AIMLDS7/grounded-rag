"""Text normalization, hashing and chunking."""

from __future__ import annotations

import hashlib
import re

from .models import ChunkDraft

_WS_RE = re.compile(r"[ \t]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9äöüß]+")

MIN_CHUNK_CHARS = 40


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (chars/4) — good enough for chunk sizing."""
    return max(1, len(text) // 4)


def content_hash(text: str) -> str:
    """Stable dedupe key: sha256 over whitespace-normalized text."""
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def split_sentences(text: str) -> list[str]:
    parts = _SENTENCE_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def _word_cut(text: str, limit: int) -> tuple[str, str]:
    """Split text at the last whitespace before `limit` characters."""
    cut = text.rfind(" ", 0, limit)
    if cut < limit // 2:
        cut = limit
    return text[:cut].strip(), text[cut:].strip()


def chunk_text(
    text: str,
    *,
    file: str,
    page: int = 1,
    section: str = "",
    chunk_chars: int = 2000,
    chunk_overlap: int = 300,
    min_chars: int = MIN_CHUNK_CHARS,
) -> list[ChunkDraft]:
    """Split `text` into overlapping chunks, respecting paragraph boundaries.

    Oversized paragraphs are windowed on word boundaries; consecutive chunks
    share a small character tail (`chunk_overlap`) so answers that straddle a
    boundary are still retrievable.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    buf = ""

    for para in paragraphs:
        # Hard-split paragraphs that alone exceed the chunk budget.
        while len(para) > chunk_chars:
            head, para = _word_cut(para, chunk_chars)
            if buf:
                pieces.append(buf)
                buf = ""
            pieces.append(head)
        if not para:
            continue
        if not buf:
            buf = para
        elif len(buf) + 2 + len(para) <= chunk_chars:
            buf = f"{buf}\n\n{para}"
        else:
            pieces.append(buf)
            # Carry a word-boundary tail into the next chunk so answers that
            # straddle the boundary remain retrievable.
            tail = ""
            if chunk_overlap and len(buf) > chunk_overlap:
                tail = buf[-chunk_overlap:]
                first_space = tail.find(" ")
                if first_space != -1:
                    tail = tail[first_space + 1 :].strip()
            buf = f"{tail}\n\n{para}" if tail and len(tail) + 2 + len(para) <= chunk_chars else para
    if buf:
        pieces.append(buf)

    pieces = [p.strip() for p in pieces if p.strip()]
    drafts = _drafts(pieces, file, page, section, min_chars)
    if not drafts and pieces:
        # Everything fell below min_chars — keep the largest piece anyway.
        longest = max(pieces, key=len)
        drafts = _drafts([longest], file, page, section, 0)
    return drafts


def _drafts(
    pieces: list[str], file: str, page: int, section: str, min_chars: int
) -> list[ChunkDraft]:
    drafts: list[ChunkDraft] = []
    for i, piece in enumerate(pieces):
        piece = piece.strip()
        if len(piece) < min_chars:
            continue
        drafts.append(
            ChunkDraft(
                file=file,
                page=page,
                section=section,
                ord=i,
                text=piece,
                n_tokens=estimate_tokens(piece),
            )
        )
    return drafts


def content_words(text: str) -> set[str]:
    """Lowercased content words used for support verification."""
    stop = {
        "the", "and", "for", "are", "but", "not", "you", "all", "can", "had",
        "her", "was", "one", "our", "out", "day", "get", "has", "him", "his",
        "how", "man", "new", "now", "old", "see", "two", "way", "who", "boy",
        "did", "its", "let", "put", "say", "she", "too", "use", "that", "with",
        "have", "this", "will", "your", "from", "they", "know", "want", "been",
        "good", "much", "some", "time", "very", "when", "come", "here", "just",
        "like", "long", "make", "many", "more", "only", "over", "such", "take",
        "than", "them", "well", "were", "what", "does", "into", "also", "should",
        "would", "could", "about", "which", "their", "there", "these", "those",
        "because", "while", "where", "after", "before", "between", "during",
        "der", "die", "das", "und", "ist", "ein", "eine", "nicht", "mit",
        "auf", "fur", "auch", "sich", "wird", "den", "dem", "des", "im", "am",
    }
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) >= 4 and w not in stop}
