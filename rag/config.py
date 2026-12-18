"""Application settings, sourced from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Repository root (parent of the `rag` package). All relative paths resolve here
# so the server behaves identically regardless of the process working directory.
ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    raw = os.environ.get(name)
    return default if raw is None or raw == "" else raw


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def _resolve(path_str: str) -> Path:
    path = Path(path_str).expanduser()
    return path if path.is_absolute() else (ROOT / path).resolve()


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration."""

    api_key: str | None
    openai_base_url: str | None
    chat_model: str
    embed_model: str
    mock: bool
    data_dir: Path
    db_path: Path
    eval_path: Path
    top_k: int
    chunk_chars: int
    chunk_overlap: int
    max_history: int
    temperature: float
    host: str
    port: int
    access_token: str | None = None  # None = open access (local/dev)
    auto_ingest: bool = False  # re-index data/ on startup when index is empty

    @classmethod
    def from_env(cls) -> "Settings":
        api_key = os.environ.get("OPENAI_API_KEY") or None
        if api_key is not None and api_key.strip() == "":
            api_key = None
        # Mock mode is the safe default: it activates automatically when no API
        # key is configured so the full pipeline works offline (tests, first run).
        mock = _env_bool("RAG_MOCK", default=api_key is None)
        if not mock and api_key is None:
            raise RuntimeError(
                "OPENAI_API_KEY is required when RAG_MOCK=0. "
                "Set a key or leave RAG_MOCK unset/1."
            )
        return cls(
            api_key=api_key,
            openai_base_url=(os.environ.get("OPENAI_BASE_URL") or None) or None,
            chat_model=_env("RAG_CHAT_MODEL", "gpt-4o-mini"),
            embed_model=_env("RAG_EMBED_MODEL", "text-embedding-3-small"),
            mock=mock,
            data_dir=_resolve(_env("RAG_DATA_DIR", "data")),
            db_path=_resolve(_env("RAG_DB_PATH", "var/rag.sqlite3")),
            eval_path=_resolve(_env("RAG_EVAL_PATH", "eval/questions.json")),
            top_k=_env_int("RAG_TOP_K", 5),
            chunk_chars=_env_int("RAG_CHUNK_CHARS", 2000),
            chunk_overlap=_env_int("RAG_CHUNK_OVERLAP", 300),
            max_history=_env_int("RAG_MAX_HISTORY", 8),
            temperature=_env_float("RAG_TEMPERATURE", 0.0),
            host=_env("RAG_HOST", "0.0.0.0"),
            port=_env_int("RAG_PORT", 8000),
            access_token=(_env("RAG_ACCESS_TOKEN", "") or None),
            auto_ingest=_env_bool("RAG_AUTO_INGEST", False),
        )
