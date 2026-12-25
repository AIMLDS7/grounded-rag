import sqlite3

import pytest

from rag.config import Settings
from rag.retrieval import fuse
from rag.service import RagService


@pytest.fixture
def rag(make_settings, data):
    service = RagService(make_settings())
    yield service
    service.close()


def test_index_follows_the_files(rag, data):
    policy = data / "policy.md"
    policy.write_text("The refund window is 14 days.")
    assert rag.ingest().files_indexed == 1
    assert rag.ingest().files_unchanged == 1

    policy.write_text("The refund window is 30 days.")
    assert rag.ingest().total_chunks == 1
    assert "30 days" in rag.search("refund window")[0].chunk.text

    policy.unlink()
    assert rag.ingest().files_removed == 1
    assert rag.search("refund window") == []


def test_same_file_name_in_two_folders(rag, data):
    for folder, text in (("x", "Alpha ships Monday."), ("y", "Beta ships Tuesday.")):
        (data / folder).mkdir()
        (data / folder / "readme.md").write_text(text)
    rag.ingest()
    assert [d["file"] for d in rag.store.documents()] == ["x/readme.md", "y/readme.md"]


def test_missing_data_folder_does_not_wipe_the_index(rag, data):
    (data / "a.md").write_text("The refund window is 14 days.")
    rag.ingest()
    data.rename(data.with_name("gone"))
    report = rag.ingest()
    assert report.errors
    assert report.total_chunks == 1


def test_one_bad_file_does_not_stop_the_rest(rag, data):
    (data / "bad.pdf").write_bytes(b"nope")
    (data / "good.md").write_text("The refund window is 14 days.")
    report = rag.ingest()
    assert report.files_indexed == 1
    assert report.errors == ["bad.pdf: The file is not a readable PDF."]


def test_unchanged_text_is_not_embedded_again(rag, data, monkeypatch):
    path = data / "a.md"
    path.write_text("# One\n\nFirst section text.\n\n# Two\n\nSecond section text.")
    rag.ingest()
    sent = []
    original = rag.embedder.embed
    monkeypatch.setattr(rag.embedder, "embed", lambda t: sent.extend(t) or original(t))
    path.write_text("# One\n\nFirst section text.\n\n# Two\n\nSecond section, edited.")
    rag.ingest()
    assert sent == ["Two\nSecond section, edited."]


def test_embedding_outage_falls_back_to_keywords_and_recovers(rag, data, monkeypatch):
    (data / "a.md").write_text("The refund window is 14 days.")

    def down(_texts):
        raise ConnectionError

    with monkeypatch.context() as patch:
        patch.setattr(rag.embedder, "embed", down)
        assert "Embedding failed" in rag.ingest().errors[0]
        hit = rag.search("refund window")[0]
        assert (hit.keyword_rank, hit.vector_rank) == (1, None)
    assert rag.ingest().errors == []
    assert rag.search("refund window")[0].vector_rank == 1


def test_question_with_no_match_finds_nothing(rag, data):
    (data / "a.md").write_text("The refund window is 14 days.")
    rag.ingest()
    assert rag.search("zzzz qqqq") == []


@pytest.mark.parametrize("query", ['"', "NEAR(a b)", "refund AND", "text:refund*", "a-b:c", "???"])
def test_search_syntax_in_questions_is_harmless(rag, data, query):
    (data / "a.md").write_text("The refund window is 14 days.")
    rag.ingest()
    rag.search(query)


def test_offline_search_tolerates_typos(rag, data):
    (data / "a.md").write_text("The refund window is 14 days.")
    (data / "b.md").write_text("Parking is behind the building.")
    rag.ingest()
    assert rag.search("refnud windwo")[0].chunk.file == "a.md"


def test_fuse_prefers_agreement():
    assert [item for item, _ in fuse([1, 2, 3], [2, 4])] == [2, 1, 4, 3]


def test_old_database_is_rebuilt_and_keeps_feedback(make_settings, data):
    settings = make_settings()
    settings.db_path.parent.mkdir()
    old = sqlite3.connect(settings.db_path)
    old.executescript(
        "CREATE TABLE chunks (id INTEGER PRIMARY KEY, file TEXT, vec BLOB);"
        "CREATE TABLE meta (key TEXT, value TEXT);"
        "CREATE TABLE feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, verdict TEXT NOT NULL,"
        " message TEXT NOT NULL DEFAULT '', answer TEXT NOT NULL DEFAULT '',"
        " citation_ids TEXT NOT NULL DEFAULT '[]', created_at TEXT DEFAULT '');"
        "INSERT INTO feedback (verdict, message) VALUES ('down', 'Why?');"
    )
    old.close()
    (data / "a.md").write_text("The refund window is 14 days.")
    service = RagService(settings)
    service.ingest()
    assert service.search("refund window")
    assert service.store.feedback("down")[0]["message"] == "Why?"
    service.close()


def test_settings(monkeypatch, make_settings):
    assert make_settings().offline
    assert make_settings(api_key="   ").offline
    assert not make_settings(base_url="http://localhost:11434/v1").offline
    assert make_settings(api_key="sk-x").sampling == {"reasoning_effort": "none", "temperature": 0}
    assert make_settings(base_url="http://localhost:11434/v1").sampling == {}
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        make_settings(mock=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("RAG_TOP_K", "7")
    settings = Settings(_env_file=None)
    assert (settings.key, settings.top_k) == ("sk-secret", 7)
    assert "sk-secret" not in repr(settings)
