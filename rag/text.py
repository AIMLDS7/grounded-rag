"""Small text helpers shared by indexing, search and answer checking."""

from __future__ import annotations

import re
import threading
import unicodedata
from functools import lru_cache

import snowballstemmer

STOPWORDS = frozenset(
    """
    a about after all also am an and any are as at be been before being between both but by can
    could did do does doing during each exactly for from had has have having he her here hers him
    his how i if in into is it its just like may me might more most much must my need no not of
    on once only or other our out over please same she should so some such tell than that the
    their them then there these they this those through time to too under until up us very was we
    were what when where which while who whom why will with would you your
    der die das den dem des ein eine einen einem einer und oder ist sind war waren wird werden
    im in am an auf aus bei bis fur mit nach von vor zu zum zur es er sie ich wir ihr man wie was
    wer wo wann warum welche welcher welches nicht kein keine auch als dass gibt um viel
    """.split()
)

_WORD = re.compile(r"[^\W_]+")
_NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")
_ABBREVIATION = re.compile(
    r"(?:\b(?:e\.g|i\.e|etc|vs|approx|no|nr|dr|prof|mr|mrs|ms|st|str|inc|ltd|fig|ca|bzw|z\.b|d\.h)"
    r"|\b[A-Z])\.$",
    re.IGNORECASE,
)
_CITES = r"(?:\s*\[\d{1,2}(?:\s*[,;]\s*\d{1,2})*\])*"
_SENTENCE_END = re.compile(
    rf"[.!?…]+[\"'”’»)]*{_CITES}(?=\s|$)"  # punctuation, with any citations after it
    r"|\n\s*\n|\n(?=\s*(?:[-*•]|\d+[.)])\s)"  # a new paragraph or list item
)
_NUMBER_WORDS = {
    word: str(value)
    for value, word in enumerate(
        "three four five six seven eight nine ten eleven twelve".split(), start=3
    )
}
_stemmer = snowballstemmer.stemmer("english")
_stemmer_lock = threading.Lock()  # the pure-Python stemmer keeps state between calls


def fold(text: str) -> str:
    """Lowercase and strip accents, matching SQLite FTS5's remove_diacritics."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


@lru_cache(maxsize=50_000)
def stem(word: str) -> str:
    with _stemmer_lock:
        return _stemmer.stemWord(word)


def words(text: str) -> list[str]:
    return _WORD.findall(fold(text))


def content_words(text: str) -> list[str]:
    """Words that carry meaning, in order, without stopwords or bare numbers."""
    return [w for w in words(text) if w not in STOPWORDS and not w.isdigit() and len(w) > 1]


def stems(text: str) -> set[str]:
    return {stem(w) for w in content_words(text)}


def numbers(text: str) -> set[str]:
    """Numbers in comparable form, so '1,000' equals '1000' and 'three' equals '3'.

    'One' and 'two' are left out: in prose they are rarely figures ('one of the tracks').
    """
    found = set()
    for raw in _NUMBER.findall(text):
        found.add(re.sub(r"[.,](?=\d{3}(?:\D|$))", "", raw))
    found.update(_NUMBER_WORDS[w] for w in words(text) if w in _NUMBER_WORDS)
    return found


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) offsets of each sentence. Trailing [n] citations stay attached."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        end = match.end()
        if match.group()[0] in ".":
            if _ABBREVIATION.search(text[start : match.start() + 1]) and "[" not in match.group():
                continue
            following = text[end:].lstrip()
            if following and following[0].islower() and "[" not in match.group():
                continue
        _append(spans, text, start, end)
        start = end
    _append(spans, text, start, len(text))
    return spans


def _append(spans: list[tuple[int, int]], text: str, start: int, end: int) -> None:
    piece = text[start:end]
    if piece.strip():
        lead = len(piece) - len(piece.lstrip())
        spans.append((start + lead, start + len(piece.rstrip())))


def sentences(text: str) -> list[str]:
    return [text[a:b] for a, b in sentence_spans(text)]
