"""Settings, read from environment variables or a .env file in the project root."""

from __future__ import annotations

from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
        populate_by_name=True,
    )

    api_key: SecretStr | None = Field(None, validation_alias=AliasChoices("OPENAI_API_KEY"))
    base_url: str | None = Field(None, validation_alias=AliasChoices("OPENAI_BASE_URL"))
    chat_model: str = "gpt-6-luna"
    embed_model: str = "text-embedding-3-small"
    reasoning_effort: str | None = None
    temperature: float | None = None
    mock: bool | None = None  # None: offline exactly when no key and no base URL is set

    data_dir: Path = Path("data")
    db_path: Path = Path("var/rag.sqlite3")
    eval_path: Path = Path("eval/questions.json")
    auto_ingest: bool = True

    top_k: int = Field(5, ge=1, le=20)
    chunk_chars: int = Field(1200, ge=200, le=20_000)
    chunk_overlap: int = Field(200, ge=0)
    max_history: int = Field(8, ge=0, le=40)
    max_upload_mb: int = Field(25, ge=1, le=500)

    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)
    access_token: SecretStr | None = None

    @field_validator("api_key", "access_token", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        return value.strip() or None if isinstance(value, str) else value

    @field_validator("data_dir", "db_path", "eval_path")
    @classmethod
    def _resolve(cls, path: Path) -> Path:
        path = path.expanduser()
        return path if path.is_absolute() else (ROOT / path).resolve()

    @model_validator(mode="after")
    def _check(self) -> Settings:
        if self.mock is False and self.api_key is None and self.base_url is None:
            raise ValueError("OPENAI_API_KEY is required when RAG_MOCK=0")
        if self.chunk_overlap > self.chunk_chars // 2:
            raise ValueError("RAG_CHUNK_OVERLAP must be at most half of RAG_CHUNK_CHARS")
        return self

    @property
    def offline(self) -> bool:
        if self.mock is not None:
            return self.mock
        return self.api_key is None and self.base_url is None

    @property
    def key(self) -> str:
        # Local OpenAI-compatible servers usually ignore the key, but the SDK wants one.
        return self.api_key.get_secret_value() if self.api_key else "not-needed"

    @property
    def token(self) -> str | None:
        return self.access_token.get_secret_value() if self.access_token else None

    @property
    def sampling(self) -> dict[str, object]:
        """Optional model parameters. Only sent when they are safe for the target server."""
        effort, temperature = self.reasoning_effort, self.temperature
        if self.base_url is None and self.chat_model.startswith("gpt-6-luna"):
            effort = effort or "none"
        # GPT-6 rejects temperature unless reasoning is off.
        if effort == "none" and temperature is None:
            temperature = 0.0
        out: dict[str, object] = {}
        if effort is not None:
            out["reasoning_effort"] = effort
        if temperature is not None:
            out["temperature"] = temperature
        return out
