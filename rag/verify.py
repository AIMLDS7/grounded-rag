"""Check an answer against the passages it cites, one sentence at a time.

The check is lexical. For each sentence it asks: is there a citation, does it point to a real
passage, do all the numbers appear there, and do most of the content words? It catches invented
figures and misplaced citations. It can't catch a sentence that reuses the right words to say
the wrong thing, which is why the interface always shows the source next to the answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .retrieval import Hit
from .text import numbers, sentence_spans, stems

REFUSAL_MARK = "NOT_IN_DOCS"
DEFAULT_REFUSAL = "The documents don't answer this question."
MIN_OVERLAP = 0.5

_CITATION = re.compile(r"\[(\d{1,2}(?:\s*[,;]\s*\d{1,2})*)\]")
_REFUSAL = re.compile(rf"^\W*{REFUSAL_MARK}\W*")


@dataclass
class Claim:
    start: int
    end: int
    citations: list[int]
    status: str  # supported | weak | uncited | plain
    note: str = ""
    evidence: list[dict[str, int]] = field(default_factory=list)


def cited_numbers(text: str) -> list[int]:
    found = [int(n) for group in _CITATION.findall(text) for n in re.findall(r"\d+", group)]
    return list(dict.fromkeys(found))


def is_refusal(text: str) -> bool:
    return bool(_REFUSAL.match(text))


def refusal_reason(text: str) -> str:
    return _REFUSAL.sub("", text).strip() or DEFAULT_REFUSAL


def could_be_refusal(partial: str) -> bool:
    """True while a streamed prefix might still turn out to be the refusal marker."""
    seen = re.sub(r"^\W+", "", partial)
    return REFUSAL_MARK.startswith(seen) or seen.startswith(REFUSAL_MARK)


def verify(answer: str, hits: list[Hit]) -> dict[str, Any]:
    if is_refusal(answer):
        return {"refused": True, "support": "refused", "citations": [], "claims": []}

    claims = [_check(answer, start, end, hits) for start, end in sentence_spans(answer)]
    factual = [c for c in claims if c.status != "plain"]
    citations = [n for n in cited_numbers(answer) if 1 <= n <= len(hits)]
    if not citations:
        support = "uncited"
    elif factual and all(c.status == "supported" for c in factual):
        support = "supported"
    else:
        support = "partial"
    return {
        "refused": False,
        "support": support,
        "citations": sorted(citations),
        "claims": [vars(c) for c in claims],
    }


def _check(answer: str, start: int, end: int, hits: list[Hit]) -> Claim:
    raw = answer[start:end]
    cited = cited_numbers(raw)
    text = _CITATION.sub("", raw).strip()
    claim_stems, claim_numbers = stems(text), numbers(text)

    if not claim_stems and not claim_numbers and not cited:
        return Claim(start, end, [], "plain")
    if text.endswith(":") and not cited:
        return Claim(start, end, [], "plain")
    if not cited:
        return Claim(start, end, [], "uncited", "No source is cited for this sentence.")

    valid = [n for n in cited if 1 <= n <= len(hits)]
    if len(valid) < len(cited):
        return Claim(start, end, valid, "weak", "It cites a source that doesn't exist.")

    sources = [hits[n - 1].chunk.indexed_text for n in valid]
    source_stems = set().union(*(stems(s) for s in sources))
    source_numbers = set().union(*(numbers(s) for s in sources))
    evidence = [
        {"rank": n, "start": a, "end": b}
        for n in valid
        for a, b in _evidence(claim_stems, claim_numbers, hits[n - 1].chunk.text)
    ]

    absent = sorted(claim_numbers - source_numbers)
    if absent:
        note = f"Not found in the cited source: {', '.join(absent)}."
        return Claim(start, end, valid, "weak", note, evidence)
    overlap = len(claim_stems & source_stems) / len(claim_stems) if claim_stems else 1.0
    if overlap < MIN_OVERLAP:
        note = "Most of its words don't appear in the cited source."
        return Claim(start, end, valid, "weak", note, evidence)
    return Claim(start, end, valid, "supported", "", evidence)


def _evidence(wanted: set[str], figures: set[str], source: str) -> list[tuple[int, int]]:
    """The one or two source sentences that best cover the claim, as text offsets."""
    options = [
        (stems(source[a:b]) & wanted, numbers(source[a:b]) & figures, (a, b))
        for a, b in sentence_spans(source)
    ]
    enough = max(1.0, 0.3 * len(wanted))  # don't mark text that only shares a stray word
    picked: list[tuple[int, int]] = []
    left_words, left_figures = set(wanted), set(figures)
    for _ in range(2):
        best = max(
            options,
            key=lambda o: len(o[0] & left_words) + 2 * len(o[1] & left_figures),
            default=None,
        )
        if best is None:
            break
        gain = len(best[0] & left_words) + 2 * len(best[1] & left_figures)
        if gain < (2 if picked else enough):
            break
        picked.append(best[2])
        left_words -= best[0]
        left_figures -= best[1]
    return sorted(picked)
