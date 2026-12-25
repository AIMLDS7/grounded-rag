"""Ties the parts together: keeps the index in step with the files, and answers questions."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import documents, evaluate
from .config import Settings
from .embed import BATCH, make_embedder
from .generate import AnswerError, ModelAnswerer, OfflineAnswerer, fit_context
from .retrieval import Hit, HybridSearch
from .store import Store
from .text import content_words
from .verify import could_be_refusal, is_refusal, refusal_reason, verify

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    files_scanned: int = 0
    files_indexed: int = 0
    files_unchanged: int = 0
    files_removed: int = 0
    total_chunks: int = 0
    duration_ms: int = 0
    errors: list[str] = field(default_factory=list)


class RagService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = Store(settings.db_path)
        self.embedder = make_embedder(settings)
        self.answerer = OfflineAnswerer() if settings.offline else ModelAnswerer(settings)
        self._ingest_lock = threading.Lock()
        self._refresh()

    def startup(self) -> None:
        if self.settings.auto_ingest:
            report = self.ingest()
            log.info("Index ready: %s", asdict(report))

    def close(self) -> None:
        self.store.close()

    # -- indexing ----------------------------------------------------------

    def _fingerprint(self, path: Path) -> str:
        """Changes when the file changes, and when anything that shapes its passages does."""
        s = self.settings
        digest = hashlib.sha256(
            f"{documents.PARSER_VERSION}:{s.chunk_chars}:{s.chunk_overlap}:".encode()
        )
        digest.update(path.read_bytes())
        return digest.hexdigest()

    def ingest(self) -> IngestReport:
        """Make the index match the data folder: add, update and remove as needed."""
        started = time.perf_counter()
        report = IngestReport()
        root = self.settings.data_dir
        with self._ingest_lock:
            if not root.is_dir():
                # Possibly an unmounted volume, so keep what is already indexed.
                report.errors.append("The data folder does not exist.")
                report.total_chunks = self.store.counts()["chunks"]
                return report

            known = self.store.fingerprints()
            files = {p.relative_to(root).as_posix(): p for p in documents.scan(root)}
            report.files_scanned = len(files)

            for name in known.keys() - files.keys():
                self.store.remove_document(name)
                report.files_removed += 1

            for name, path in files.items():
                try:
                    fingerprint = self._fingerprint(path)
                    if known.get(name) == fingerprint:
                        report.files_unchanged += 1
                        continue
                    self._index(name, path, fingerprint)
                    report.files_indexed += 1
                except (documents.DocumentError, OSError) as exc:
                    self.store.remove_document(name)  # don't keep answering from an old version
                    reason = exc if isinstance(exc, documents.DocumentError) else "Can't be read."
                    report.errors.append(f"{name}: {reason}")
                    log.warning("Skipped %s: %s", name, exc)

            embedded = 0
            try:
                embedded = self._embed_missing()
            except Exception:
                log.exception("Embedding failed")
                report.errors.append(
                    "Embedding failed, so search uses keywords only for new text."
                    " Check the API key, then rescan."
                )
            self.store.prune_vectors()
            if report.files_indexed or embedded or known.keys() != self.store.fingerprints().keys():
                self._refresh()
            report.total_chunks = self.store.counts()["chunks"]
        report.duration_ms = int((time.perf_counter() - started) * 1000)
        return report

    def _index(self, name: str, path: Path, fingerprint: str) -> None:
        segments = documents.parse(path)
        passages = documents.split(
            segments, max_chars=self.settings.chunk_chars, overlap=self.settings.chunk_overlap
        )
        self.store.replace_document(
            name,
            fingerprint=fingerprint,
            pages=max(s.page for s in segments),
            size=path.stat().st_size,
            passages=passages,
        )

    def _embed_missing(self) -> int:
        missing = self.store.missing_vectors(self.embedder.name)
        for start in range(0, len(missing), BATCH):  # saved per batch, so a failure can resume
            batch = missing[start : start + BATCH]
            matrix = self.embedder.embed([c.indexed_text for c in batch])
            self.store.save_vectors(self.embedder.name, [c.hash for c in batch], matrix)
        return len(missing)

    def _refresh(self) -> None:
        if isinstance(self.answerer, OfflineAnswerer):
            self.answerer.learn(self.store.chunks())
        self._search = HybridSearch(self.store, self.embedder)

    @contextmanager
    def incoming_file(self, name: str) -> Iterator[Path]:
        """A temporary path for an upload. It replaces `name` only if it can be parsed."""
        root = self.settings.data_dir
        root.mkdir(parents=True, exist_ok=True)
        target = root / name
        temporary = root / f".upload-{os.urandom(6).hex()}{target.suffix.lower()}"
        try:
            yield temporary
            documents.parse(temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)

    # -- reading -----------------------------------------------------------

    def search(self, query: str, top_k: int | None = None) -> list[Hit]:
        return self._search.search(query, top_k or self.settings.top_k)

    def status(self) -> dict[str, Any]:
        s = self.settings
        return {
            **self.store.counts(),
            "offline": s.offline,
            "chat_model": None if s.offline else s.chat_model,
            "embed_model": self.embedder.name,
            "top_k": s.top_k,
            "max_upload_mb": s.max_upload_mb,
            "examples": self._examples(),
        }

    def _examples(self) -> list[str]:
        """Three questions these documents answer and one they don't, from the eval file."""
        try:
            questions = evaluate.load(self.settings.eval_path)
        except ValueError:
            return []
        indexed = self.store.fingerprints().keys()
        answerable = [q.question for q in questions if indexed & set(q.files)][:3]
        refused = [q.question for q in questions if q.should_refuse][1:2]
        return answerable + refused if answerable else []

    # -- answering ---------------------------------------------------------

    async def chat_events(
        self,
        message: str,
        history: list[dict[str, str]] | None = None,
        top_k: int | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """retrieval, then token events, then done. Or an error at any point."""
        started = time.perf_counter()
        history = history or []
        try:
            if not self.store.counts()["chunks"]:
                yield _error("No documents are indexed yet. Add one, then ask again.")
                return

            query = _with_context(message, history)
            hits = fit_context(await asyncio.to_thread(self.search, query, top_k))
            yield {"type": "retrieval", "hits": [h.to_public() for h in hits]}

            answer = ""
            sent = 0
            if hits:
                async for text in self.answerer.stream(message, hits, history):
                    answer += text
                    # Hold text back until it is clear this is not a refusal marker.
                    if not could_be_refusal(answer):
                        yield {"type": "token", "text": answer[sent:]}
                        sent = len(answer)
                if not answer.strip():
                    raise AnswerError("The model returned an empty answer. Try again.")
                if sent < len(answer) and not is_refusal(answer):
                    yield {"type": "token", "text": answer[sent:]}
            else:
                answer = "NOT_IN_DOCS"

            result = verify(answer, hits)
            yield {
                "type": "done",
                **result,
                "answer": "" if result["refused"] else answer,
                "reason": refusal_reason(answer) if result["refused"] else None,
                "latency_ms": int((time.perf_counter() - started) * 1000),
            }
        except AnswerError as exc:
            yield _error(str(exc))
        except Exception:
            log.exception("Answering failed")
            yield _error("Something went wrong on the server. The log has the details.")

    async def eval_events(
        self, questions: list[evaluate.Question] | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        try:
            questions = questions or evaluate.load(self.settings.eval_path)
        except ValueError as exc:
            log.warning("Bad evaluation file: %s", exc)
            yield _error(f"{self.settings.eval_path.name} is not a valid question file.")
            return
        if not questions:
            yield _error("There are no evaluation questions yet.")
            return
        async for event in evaluate.run(self, questions):
            yield event


def _with_context(message: str, history: list[dict[str, str]]) -> str:
    """Search with the previous question too when a follow-up is too short to stand alone."""
    if len(set(content_words(message))) >= 3:
        return message
    previous = next((t["content"] for t in reversed(history) if t.get("role") == "user"), "")
    return f"{message} {previous[:500]}".strip()


def _error(message: str) -> dict[str, Any]:
    return {"type": "error", "message": message}
