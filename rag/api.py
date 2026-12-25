"""HTTP layer: JSON endpoints, two event streams, uploads and the web interface."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings
from .documents import SUPPORTED, DocumentError
from .evaluate import Question
from .service import RagService

log = logging.getLogger(__name__)

STATIC = Path(__file__).resolve().parent / "static"
COOKIE = "rag_session"
COOKIE_AGE = 60 * 60 * 24 * 30
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; "
    "frame-ancestors 'self' https://huggingface.co; base-uri 'none'; form-action 'self'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",  # keeps ?token= links out of other sites' logs
}


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[Turn] = Field(default_factory=list, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class EvalRequest(BaseModel):
    questions: list[Question] | None = Field(default=None, max_length=200)


class FeedbackRequest(BaseModel):
    verdict: Literal["up", "down"]
    message: str = Field(default="", max_length=4000)
    answer: str = Field(default="", max_length=20_000)
    citation_ids: list[int] = Field(default_factory=list, max_length=50)


def _rag(request: Request) -> RagService:
    return request.app.state.rag


Rag = Annotated[RagService, Depends(_rag)]


def _stream(events: AsyncIterator[dict[str, Any]]) -> StreamingResponse:
    async def lines() -> AsyncIterator[str]:
        async for event in events:
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    headers = {"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"}
    return StreamingResponse(lines(), media_type="text/event-stream", headers=headers)


def _safe_name(raw: str | None) -> str:
    """The file name alone, without folders or characters Windows rejects."""
    name = re.split(r"[\\/]", raw or "")[-1]
    name = re.sub(r'[\x00-\x1f<>:"|?*]', "_", name).strip()
    if not name or name.startswith((".", "~$")) or len(name.encode()) > 200:
        raise HTTPException(400, "That file name can't be used.")
    if Path(name).suffix.lower() not in SUPPORTED:
        raise HTTPException(400, f"Unsupported file type. Use {', '.join(SUPPORTED)}.")
    return name


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.rag = RagService(settings)
        app.state.rag.startup()
        log.info("Ready (%s)", "offline" if settings.offline else settings.chat_model)
        yield
        app.state.rag.close()

    app = FastAPI(title="Grounded RAG Workbench", version=__version__, lifespan=lifespan)
    _protect(app, settings)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/status")
    def status(rag: Rag) -> dict[str, Any]:
        return {**rag.status(), "version": __version__}

    @app.get("/api/documents")
    def list_documents(rag: Rag) -> list[dict[str, Any]]:
        return rag.store.documents()

    @app.get("/api/chunks/{chunk_id}")
    def chunk(chunk_id: int, rag: Rag) -> dict[str, Any]:
        found = rag.store.chunks([chunk_id])
        if not found:
            raise HTTPException(404, "That passage no longer exists. Its document changed.")
        return asdict(found[0])

    @app.post("/api/ingest")
    def ingest(rag: Rag) -> dict[str, Any]:
        return asdict(rag.ingest())

    @app.post("/api/upload")
    def upload(rag: Rag, file: Annotated[UploadFile, File()]) -> dict[str, Any]:
        name = _safe_name(file.filename)
        limit = settings.max_upload_mb * 1024 * 1024
        try:
            with rag.incoming_file(name) as path:
                size = 0
                with path.open("wb") as out:
                    while block := file.file.read(1 << 20):
                        size += len(block)
                        if size > limit:
                            raise HTTPException(
                                413, f"The file is larger than {settings.max_upload_mb} MB."
                            )
                        out.write(block)
        except DocumentError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"file": name, **asdict(rag.ingest())}

    @app.post("/api/chat")
    async def chat(body: ChatRequest, rag: Rag) -> StreamingResponse:
        history = [turn.model_dump() for turn in body.history]
        return _stream(rag.chat_events(body.message, history, body.top_k))

    @app.post("/api/eval/run")
    async def eval_run(rag: Rag, body: EvalRequest | None = None) -> StreamingResponse:
        return _stream(rag.eval_events(body.questions if body else None))

    @app.post("/api/feedback")
    def feedback(body: FeedbackRequest, rag: Rag) -> dict[str, Any]:
        return {"id": rag.store.add_feedback(**body.model_dump())}

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    return app


def _protect(app: FastAPI, settings: Settings) -> None:
    """Security headers for everyone, and a login when RAG_ACCESS_TOKEN is set."""
    token = settings.token
    # The cookie holds a value derived from the token, so a leaked cookie can't reveal it.
    session = hmac.new(token.encode(), b"rag-session", hashlib.sha256).hexdigest() if token else ""

    def same(given: str | None, expected: str) -> bool:
        return bool(given) and hmac.compare_digest(given.encode(), expected.encode())

    def signed_in(request: Request) -> bool:
        return same(request.cookies.get(COOKIE), session) or same(
            request.headers.get("x-rag-token"), token or ""
        )

    def enter(request: Request) -> Response:
        response = RedirectResponse("/", status_code=303)
        secure = request.url.scheme == "https"
        response.set_cookie(
            COOKIE, session, max_age=COOKIE_AGE, httponly=True, samesite="lax", secure=secure
        )
        return response

    async def answer(request: Request, call_next: Any) -> Response:
        path = request.url.path
        open_to_all = path in ("/api/health", "/api/login") or path.startswith("/static/")
        if not token or open_to_all:
            return await call_next(request)
        if path == "/" and same(request.query_params.get("token"), token):
            return enter(request)  # the redirect also takes the token out of the address bar
        if signed_in(request):
            return await call_next(request)
        if path == "/":
            return FileResponse(STATIC / "login.html", status_code=401)
        return JSONResponse({"detail": "Sign in first."}, status_code=401)

    @app.middleware("http")
    async def guard(request: Request, call_next: Any) -> Response:
        response = await answer(request, call_next)
        if not request.url.path.startswith(("/docs", "/redoc")):  # these load from a CDN
            response.headers.update(SECURITY_HEADERS)
        return response

    @app.post("/api/login", include_in_schema=False)
    def login(request: Request, given: Annotated[str, Form(alias="token")] = "") -> Response:
        if token and same(given.strip(), token):
            return enter(request)
        return RedirectResponse("/#wrong", status_code=303)
