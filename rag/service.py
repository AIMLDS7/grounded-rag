"""RagService — orchestrates ingest, retrieval, generation and evaluation."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator

from .config import Settings
from .db import Database
from .embed import Embedder, make_embedder
from .generate import Generator, build_context, is_refusal, refusal_reason, verify_support
from .ingest import drafts_for_file, scan_data_dir
from .models import Hit, IngestReport
from .retrieval import HybridIndex

log = logging.getLogger(__name__)

_EMBED_BATCH = 64


class RagService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db = Database(settings.db_path)
        self.embedder: Embedder = make_embedder(
            settings.mock, settings.embed_model, settings.api_key, settings.openai_base_url
        )
        self.generator = Generator(settings)
        self.index: HybridIndex | None = None
        self._lock = threading.RLock()
        self.last_ingest: dict[str, Any] | None = None

    # -- lifecycle -------------------------------------------------------
    def startup(self) -> None:
        with self._lock:
            stored_model = self.db.get_meta("embed_model")
            if stored_model and stored_model != self.embedder.name:
                log.warning(
                    "Embedder changed (%s → %s); re-embedding corpus.",
                    stored_model,
                    self.embedder.name,
                )
                self.db.clear_vectors()
                self.db.set_meta("embed_model", self.embedder.name)
            self._embed_pending()
            self._rebuild_index()

        # Cold-start self-healing (enabled in Docker): free hosts wipe the
        # SQLite file on redeploy/sleep, so an empty index re-scan data/ once.
        if self.settings.auto_ingest and (self.index is None or len(self.index) == 0):
            files = scan_data_dir(self.settings.data_dir)
            if files:
                log.info("Empty index — auto-ingesting %d files (RAG_AUTO_INGEST)", len(files))
                report = self.ingest(files)
                log.info(
                    "Auto-ingest done: +%d chunks, %d errors",
                    report.chunks_added,
                    len(report.errors),
                )

        counts = self.db.counts()
        log.info(
            "Startup complete: %d files, %d chunks, %d indexed, mock=%s",
            counts["files"],
            counts["chunks"],
            counts["indexed"],
            self.settings.mock,
        )

    def _embed_pending(self) -> None:
        """Embed any chunks that are missing vectors (idempotent, batched)."""
        pending = self.db.pending_vectors()
        if not pending:
            return
        for start in range(0, len(pending), _EMBED_BATCH):
            batch = pending[start : start + _EMBED_BATCH]
            vectors = self.embedder.embed([c.text for c in batch])
            self.db.set_vectors(
                [(c.id, vectors[i]) for i, c in enumerate(batch)], self.embedder.name
            )
        self.db.set_meta("embed_model", self.embedder.name)

    def _rebuild_index(self) -> None:
        chunks, matrix = self.db.load_index()
        self.index = HybridIndex(chunks, matrix, self.embedder) if chunks else None

    # -- ingest ----------------------------------------------------------
    def ingest(self, paths: list[Path] | None = None) -> IngestReport:
        t0 = time.perf_counter()
        report = IngestReport()
        with self._lock:
            files = paths if paths is not None else scan_data_dir(self.settings.data_dir)
            report.files_scanned = len(files)
            seen_files: set[str] = set()
            drafts = []
            for path in files:
                try:
                    file_drafts = drafts_for_file(
                        path,
                        chunk_chars=self.settings.chunk_chars,
                        chunk_overlap=self.settings.chunk_overlap,
                    )
                except Exception as exc:  # one bad file must not kill the run
                    report.errors.append(f"{path.name}: {exc}")
                    log.exception("Failed to parse %s", path)
                    continue
                if file_drafts:
                    seen_files.add(path.name)
                drafts.extend(file_drafts)

            inserted = self.db.insert_chunks(drafts)
            report.chunks_added = len(inserted)
            report.chunks_skipped_duplicate = len(drafts) - len(inserted)
            report.files_ingested = len(seen_files)

            try:
                self._embed_pending()
            except Exception as exc:
                report.errors.append(f"embedding failed (retry on next ingest): {exc}")
                log.exception("Embedding failed during ingest")

            self._rebuild_index()
            counts = self.db.counts()
            report.total_chunks = counts["chunks"]
            report.index_size = counts["indexed"]
            report.duration_ms = int((time.perf_counter() - t0) * 1000)
            self.last_ingest = report.to_public()
        return report

    # -- retrieval -------------------------------------------------------
    def search(self, query: str, top_k: int | None = None) -> list[Hit]:
        if self.index is None:
            return []
        return self.index.search(query, top_k or self.settings.top_k)

    # -- status ----------------------------------------------------------
    def status(self) -> dict[str, Any]:
        counts = self.db.counts()
        return {
            "files": counts["files"],
            "chunks": counts["chunks"],
            "indexed": counts["indexed"],
            "index_ready": self.index is not None and len(self.index) > 0,
            "mock": self.settings.mock,
            "chat_model": "mock" if self.settings.mock else self.settings.chat_model,
            "embed_model": self.embedder.name,
            "top_k": self.settings.top_k,
            "data_dir": str(self.settings.data_dir),
            "last_ingest": self.last_ingest,
        }

    def get_chunk(self, chunk_id: int) -> dict[str, Any] | None:
        chunk = self.db.get_chunk(chunk_id)
        if chunk is None:
            return None
        return {
            "id": chunk.id,
            "file": chunk.file,
            "page": chunk.page,
            "section": chunk.section,
            "text": chunk.text,
            "n_tokens": chunk.n_tokens,
        }

    # -- chat ------------------------------------------------------------
    async def chat_events(
        self, message: str, history: list[dict[str, str]] | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        t0 = time.perf_counter()
        if self.index is None or len(self.index) == 0:
            yield {
                "type": "error",
                "message": "No documents indexed yet — add files to data/ and press Rescan.",
            }
            yield {"type": "end"}
            return

        hits = self.search(message)
        context, used = build_context(hits)
        yield {"type": "retrieval", "hits": [h.to_public() for h in used]}

        if not used:
            yield {"type": "done", "refused": True, "support": "refused",
                   "citations": [], "invalid": [], "latency_ms": _ms(t0)}
            yield {"type": "end"}
            return

        answer = ""
        try:
            async for token in self.generator.stream(message, context, history):
                answer += token
                yield {"type": "token", "text": token}
        except Exception as exc:
            log.exception("Generation failed")
            yield {"type": "error", "message": f"Generation failed: {exc}"}
            yield {"type": "end"}
            return

        meta = verify_support(answer, used)
        refused = is_refusal(answer) or meta["refused"]
        yield {
            "type": "done",
            "refused": refused,
            "reason": refusal_reason(answer) if refused else None,
            "support": meta["support"],
            "citations": meta["citations"],
            "invalid": meta["invalid"],
            "latency_ms": _ms(t0),
        }
        yield {"type": "end"}

    # -- evaluation ------------------------------------------------------
    def load_questions(self) -> list[dict[str, Any]]:
        path = self.settings.eval_path
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8"))

    async def eval_events(
        self, questions: list[dict[str, Any]] | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        questions = questions or self.load_questions()
        if not questions:
            yield {"type": "error", "message": "No evaluation questions configured."}
            yield {"type": "end"}
            return

        rows: list[dict[str, Any]] = []
        for question in questions:
            row = await self._eval_one(question)
            rows.append(row)
            yield {"type": "row", "row": row}

        answerable = [r for r in rows if not r["should_refuse"]]
        refused = [r for r in rows if r["should_refuse"]]
        retrieval_hits = [r for r in answerable if r["retrieved_ok"]]
        generation_ok = [r for r in rows if r["generation_ok"]]
        yield {
            "type": "summary",
            "total": len(rows),
            "retrieval_hit_rate": round(len(retrieval_hits) / len(answerable), 3)
            if answerable
            else None,
            "answer_accuracy": round(len(generation_ok) / len(rows), 3) if rows else None,
            "refusal_accuracy": round(
                sum(1 for r in refused if r["generation_ok"]) / len(refused), 3
            )
            if refused
            else None,
        }
        yield {"type": "end"}

    async def _eval_one(self, question: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        qid = str(question.get("id", "?"))
        text = str(question.get("question", ""))
        should_refuse = bool(question.get("should_refuse", False))
        expect_file = question.get("expect_file")

        hits = self.search(text, self.settings.top_k)
        context, used = build_context(hits)
        top_files = list(dict.fromkeys(h.file for h in used))

        if expect_file:
            retrieved_ok = expect_file in top_files
        else:
            retrieved_ok = True

        if used:
            answer = await self.generator.complete(text, context, [])
        else:
            # Nothing retrieved: an answerable question is a retrieval failure;
            # an unanswerable one is correctly refused without spending tokens.
            answer = (
                "NOT_IN_DOCS: No relevant context was retrieved."
                if should_refuse or not expect_file
                else ""
            )

        refused = is_refusal(answer) or not answer
        if should_refuse:
            generation_ok = refused
        else:
            generation_ok = (not refused) and retrieved_ok and bool(answer)

        return {
            "id": qid,
            "question": text,
            "should_refuse": should_refuse,
            "expect_file": expect_file,
            "top_files": top_files,
            "retrieved_ok": retrieved_ok,
            "refused": refused,
            "generation_ok": generation_ok,
            "latency_ms": _ms(t0),
            "answer_preview": " ".join(answer.split())[:220],
        }

    # -- feedback --------------------------------------------------------
    def add_feedback(
        self, verdict: str, message: str, answer: str, citation_ids: list[int]
    ) -> dict[str, Any]:
        if verdict not in {"up", "down"}:
            raise ValueError("verdict must be 'up' or 'down'")
        feedback_id = self.db.add_feedback(verdict, message, answer, citation_ids)
        return {"ok": True, "id": feedback_id}


def _ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)
