"""Score the running pipeline against a file of questions with known answers."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, TypeAdapter

from .text import fold

if TYPE_CHECKING:
    from .service import RagService

PARALLEL = 4


class Question(BaseModel):
    id: str = "?"
    question: str = Field(min_length=1, max_length=4000)
    split: str = "all"
    should_refuse: bool = False
    # One file, or several that each hold the answer.
    expect_file: str | list[str] | None = None
    # Every entry must appear in the answer. A nested list means any one of its items will do.
    expect_contains: list[str | list[str]] = Field(default_factory=list)

    @property
    def files(self) -> list[str]:
        if self.expect_file is None:
            return []
        return [self.expect_file] if isinstance(self.expect_file, str) else self.expect_file


_QUESTIONS = TypeAdapter(list[Question])


def load(path: Path) -> list[Question]:
    if not path.exists():
        return []
    return _QUESTIONS.validate_python(json.loads(path.read_text(encoding="utf-8")))


def contains_expected(answer: str, expected: list[str | list[str]]) -> bool:
    text = " ".join(fold(answer).split())
    return all(
        any(fold(option) in text for option in ([item] if isinstance(item, str) else item))
        for item in expected
    )


async def score(service: RagService, item: Question) -> dict[str, Any]:
    started = time.perf_counter()
    row: dict[str, Any] = {
        "id": item.id,
        "split": item.split,
        "question": item.question,
        "should_refuse": item.should_refuse,
        "found_at": None,
        "retrieved": None,
        "refused": False,
        "support": None,
        "correct": False,
        "answer": "",
        "error": None,
    }
    async for event in service.chat_events(item.question):
        if event["type"] == "retrieval" and item.files:
            ranks = [h["rank"] for h in event["hits"] if h["file"] in item.files]
            row["found_at"] = min(ranks, default=None)
            row["retrieved"] = bool(ranks)
        elif event["type"] == "error":
            row["error"] = event["message"]
        elif event["type"] == "done":
            row["answer"] = event["reason"] if event["refused"] else event["answer"]
            row["refused"], row["support"] = event["refused"], event["support"]
            row["correct"] = (
                event["refused"]
                if item.should_refuse
                else not event["refused"] and contains_expected(row["answer"], item.expect_contains)
            )
    row["latency_ms"] = int((time.perf_counter() - started) * 1000)
    return row


def _share(flags: list[bool]) -> float | None:
    return round(sum(flags) / len(flags), 3) if flags else None


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in rows if not r["should_refuse"]]
    unanswerable = [r for r in rows if r["should_refuse"]]
    located = [r for r in rows if r["retrieved"] is not None]
    answered = [r for r in rows if r["support"] not in (None, "refused")]
    return {
        "total": len(rows),
        "correct": _share([r["correct"] for r in rows]),
        "answers_correct": _share([r["correct"] for r in answerable]),
        "refusals_correct": _share([r["correct"] for r in unanswerable]),
        "source_found": _share([r["retrieved"] for r in located]),
        "source_first": _share([r["found_at"] == 1 for r in located]),
        "fully_cited": _share([r["support"] == "supported" for r in answered]),
    }


async def run(service: RagService, questions: list[Question]) -> AsyncIterator[dict[str, Any]]:
    """Yield a row per question, in order, then a summary for the whole set and each split."""
    gate = asyncio.Semaphore(PARALLEL)

    async def one(item: Question) -> dict[str, Any]:
        async with gate:
            return await score(service, item)

    tasks = [asyncio.create_task(one(q)) for q in questions]
    rows: list[dict[str, Any]] = []
    try:
        for task in tasks:
            rows.append(await task)
            yield {"type": "row", "row": rows[-1], "done": len(rows), "total": len(tasks)}
    finally:
        for task in tasks:  # the reader left: stop spending tokens
            task.cancel()
    splits = {name: [r for r in rows if r["split"] == name] for name in {r["split"] for r in rows}}
    yield {
        "type": "summary",
        **summarise(rows),
        "splits": {name: summarise(part) for name, part in sorted(splits.items())},
    }
