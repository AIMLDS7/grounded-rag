import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag.api import create_app
from rag.config import Settings


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    """Keep the developer's own keys and settings out of the tests."""
    import os

    for name in list(os.environ):
        if name.startswith(("RAG_", "OPENAI_")):
            monkeypatch.delenv(name)


@pytest.fixture
def make_settings(tmp_path):
    def make(**overrides) -> Settings:
        (tmp_path / "data").mkdir(exist_ok=True)
        values = {
            "data_dir": tmp_path / "data",
            "db_path": tmp_path / "var" / "rag.sqlite3",
            "eval_path": tmp_path / "questions.json",
        }
        return Settings(_env_file=None, **(values | overrides))

    return make


@pytest.fixture
def data(tmp_path) -> Path:
    folder = tmp_path / "data"
    folder.mkdir(exist_ok=True)
    return folder


@pytest.fixture
def client(make_settings, data):
    with TestClient(create_app(make_settings())) as test_client:
        yield test_client


@pytest.fixture
def ask():
    """Post a question and return the events, keyed by type (the last one of each wins)."""

    def run(client: TestClient, message: str, **body) -> dict:
        response = client.post("/api/chat", json={"message": message, **body})
        assert response.status_code == 200, response.text
        return {event["type"]: event for event in read_events(response.text)}

    return run


def read_events(text: str) -> list[dict]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]
