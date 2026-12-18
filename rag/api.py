"""FastAPI application: REST endpoints + SSE streams + static UI."""

from __future__ import annotations

import hmac
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import Settings
from .ingest import SUPPORTED
from .service import RagService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("rag.api")

STATIC_DIR = Path(__file__).resolve().parent / "static"
SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}
TOKEN_COOKIE = "rag_token"

LOGIN_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sign in — Grounded RAG Workbench</title>
<style>
  body { margin:0; min-height:100vh; display:flex; align-items:center; justify-content:center;
         background:#0d1117; color:#e6edf3; font:15px/1.5 -apple-system,"Segoe UI",Roboto,sans-serif; }
  .card { background:#161b22; border:1px solid #2d3340; border-radius:12px; padding:30px 34px;
          width:min(360px,92vw); box-shadow:0 12px 40px rgba(0,0,0,.4); }
  h1 { font-size:17px; margin:0 0 6px; }
  p.sub { color:#8b949e; font-size:13px; margin:0 0 18px; }
  input { width:100%; box-sizing:border-box; padding:10px 12px; border-radius:8px;
          border:1px solid #2d3340; background:#0a0e14; color:#e6edf3; font:14px ui-monospace,Menlo,monospace; }
  input:focus { outline:none; border-color:#58a6ff; }
  button { width:100%; margin-top:12px; padding:10px; border:0; border-radius:8px; background:#1f6feb;
           color:#fff; font:600 14px inherit; cursor:pointer; }
  button:hover { background:#388bfd; }
  .err { background:#2d1517; border:1px solid #7a2a26; color:#f85149; font-size:13px;
         border-radius:8px; padding:8px 11px; margin-bottom:14px; }
  .hint { color:#8b949e; font-size:12px; margin-top:14px; text-align:center; }
</style></head><body>
<div class="card">
  <h1>🔐 Grounded RAG Workbench</h1>
  <p class="sub">This deployment is protected. Enter the access token you were given.</p>
  __ERROR__
  <form method="post" action="/api/login">
    <input type="password" name="token" placeholder="access token" autofocus autocomplete="current-password">
    <button type="submit">Unlock</button>
  </form>
  <div class="hint">Organizers: share the link with <code>?token=…</code> to skip this screen.</div>
</div>
</body></html>"""


def _login_page(error: bool = False) -> str:
    block = '<div class="err">Invalid token — check for typos and try again.</div>' if error else ""
    return LOGIN_PAGE.replace("__ERROR__", block)


class HistoryMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=40)
    top_k: int | None = Field(default=None, ge=1, le=20)


class EvalRequest(BaseModel):
    questions: list[dict[str, Any]] | None = None


class FeedbackRequest(BaseModel):
    verdict: str
    message: str = ""
    answer: str = ""
    citation_ids: list[int] = Field(default_factory=list)


async def sse(events: AsyncIterator[dict[str, Any]]) -> AsyncIterator[str]:
    async for event in events:
        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service = RagService(settings)
        service.startup()
        app.state.rag = service
        log.info("RagService ready (mock=%s)", settings.mock)
        yield

    app = FastAPI(
        title="Grounded RAG Workbench",
        version="1.0.0",
        description="Retrieval-augmented generation with page-level citations, "
        "grounded abstention and a built-in eval harness.",
        lifespan=lifespan,
    )
    app.state.settings = settings

    def service(request: Request) -> RagService:
        return request.app.state.rag

    # -- optional access control -----------------------------------------
    access_token = settings.access_token

    def _token_ok(provided: str | None) -> bool:
        if not access_token or not provided:
            return False
        return hmac.compare_digest(provided.encode("utf-8"), access_token.encode("utf-8"))

    def _cookie_secure(request: Request) -> bool:
        return request.url.scheme == "https"

    @app.middleware("http")
    async def access_guard(request: Request, call_next):
        """Protect everything when RAG_ACCESS_TOKEN is configured.

        Accepted credentials (in order): session cookie, X-RAG-Token header,
        ?token= query parameter (shareable bootstrap link — sets the cookie).
        """
        if not access_token:
            return await call_next(request)

        path = request.url.path
        if path in ("/api/login", "/api/health"):
            return await call_next(request)

        provided = (
            request.cookies.get(TOKEN_COOKIE)
            or request.headers.get("x-rag-token")
            or request.query_params.get("token")
        )
        if _token_ok(provided):
            response = await call_next(request)
            if TOKEN_COOKIE not in request.cookies and _token_ok(
                request.query_params.get("token")
            ):
                response.set_cookie(
                    TOKEN_COOKIE,
                    access_token,
                    httponly=True,
                    samesite="lax",
                    secure=_cookie_secure(request),
                    max_age=60 * 60 * 24 * 30,
                )
            return response

        if path == "/":
            return HTMLResponse(_login_page(error=request.query_params.get("error") == "1"))
        return JSONResponse({"detail": "Invalid or missing access token"}, status_code=401)

    @app.post("/api/login")
    def login(request: Request, token: str = Form(...)):
        if _token_ok(token):
            response = RedirectResponse(url="/", status_code=303)
            response.set_cookie(
                TOKEN_COOKIE,
                access_token or token,
                httponly=True,
                samesite="lax",
                secure=_cookie_secure(request),
                max_age=60 * 60 * 24 * 30,
            )
            return response
        return RedirectResponse(url="/?error=1", status_code=303)

    # -- meta ------------------------------------------------------------
    @app.get("/api/status")
    def status(request: Request) -> dict[str, Any]:
        return service(request).status()

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    # -- ingest ----------------------------------------------------------
    @app.post("/api/ingest")
    def ingest(request: Request) -> dict[str, Any]:
        report = service(request).ingest()
        return report.to_public()

    @app.post("/api/upload")
    def upload(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
        svc = service(request)
        name = Path(file.filename or "").name
        if not name or name.startswith("."):
            raise HTTPException(status_code=400, detail="Invalid file name")
        if Path(name).suffix.lower() not in SUPPORTED:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported type — allowed: {', '.join(sorted(SUPPORTED))}",
            )
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        dest = settings.data_dir / name
        with dest.open("wb") as out:
            while chunk := file.file.read(1 << 16):
                out.write(chunk)
        report = svc.ingest(paths=[dest])
        if report.errors:
            raise HTTPException(status_code=422, detail="; ".join(report.errors))
        return report.to_public()

    # -- retrieval / chat ------------------------------------------------
    @app.get("/api/chunks/{chunk_id}")
    def get_chunk(chunk_id: int, request: Request) -> dict[str, Any]:
        chunk = service(request).get_chunk(chunk_id)
        if chunk is None:
            raise HTTPException(status_code=404, detail="Chunk not found")
        return chunk

    @app.post("/api/chat")
    async def chat(payload: ChatRequest, request: Request) -> StreamingResponse:
        svc = service(request)
        history = [m.model_dump() for m in payload.history]
        events = svc.chat_events(payload.message, history)
        return StreamingResponse(sse(events), media_type="text/event-stream", headers=SSE_HEADERS)

    # -- evaluation ------------------------------------------------------
    @app.post("/api/eval/run")
    async def eval_run(payload: EvalRequest, request: Request) -> StreamingResponse:
        svc = service(request)
        events = svc.eval_events(payload.questions)
        return StreamingResponse(sse(events), media_type="text/event-stream", headers=SSE_HEADERS)

    # -- feedback --------------------------------------------------------
    @app.post("/api/feedback")
    def feedback(payload: FeedbackRequest, request: Request) -> dict[str, Any]:
        try:
            return service(request).add_feedback(
                payload.verdict, payload.message, payload.answer, payload.citation_ids
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # -- static UI -------------------------------------------------------
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
