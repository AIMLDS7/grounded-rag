import json

import pytest
from conftest import read_events
from fastapi.testclient import TestClient

from rag.api import create_app
from rag.verify import REFUSAL_MARK

DOC = "# Hall\n\nThe evening shift starts at 17:00 in the main hall."


def add(client, name="a.md", content=DOC):
    return client.post("/api/upload", files={"file": (name, content)})


def test_upload_then_ask(client, ask):
    assert add(client).json()["total_chunks"] == 1
    events = ask(client, "When does the evening shift start?")
    done = events["done"]
    assert "17:00" in done["answer"]
    assert done["support"] == "supported"
    assert events["token"]["text"] == done["answer"]
    assert events["retrieval"]["hits"][0]["file"] == "a.md"


def test_unanswerable_question_is_refused_without_leaking_the_marker(client, ask):
    add(client)
    events = ask(client, "Who won the world cup in 1998?")
    assert events["done"]["refused"]
    assert "token" not in events
    assert REFUSAL_MARK not in json.dumps(events)


def test_offline_ignores_the_wording_of_how_many(client, ask):
    add(client, content="The site has 16 containers and 8 inverters.")
    assert "8 inverters" in ask(client, "How many inverters does the site have?")["done"]["answer"]


def test_offline_cites_every_sentence_it_quotes(client, ask):
    add(client, content="The battery earns money. It sells reserve power to the grid.")
    done = ask(client, "How does the battery earn money?")["done"]
    assert done["answer"] == "The battery earns money [1]. It sells reserve power to the grid [1]."
    assert done["support"] == "supported"


def test_no_documents_yet(client, ask):
    assert "No documents" in ask(client, "Anything?")["error"]["message"]


def test_long_conversations_keep_working(client, ask):
    add(client)
    history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}] * 50
    assert "done" in ask(client, "When does the evening shift start?", history=history)


def test_top_k_is_respected(client, ask):
    for i in range(4):
        add(client, f"{i}.md", f"{DOC} Copy {i}.")
    hits = ask(client, "evening shift start", top_k=2)["retrieval"]["hits"]
    assert len(hits) == 2


@pytest.mark.parametrize(
    ("name", "content", "status"),
    [
        ("bad.pdf", b"not a pdf", 422),
        ("tool.exe", b"x", 400),
        (".hidden.md", b"x", 400),
        ("empty.md", b"", 422),
    ],
)
def test_rejected_uploads_leave_nothing_behind(client, data, name, content, status):
    assert add(client, name, content).status_code == status
    assert list(data.iterdir()) == []


def test_bad_upload_does_not_replace_a_good_file(client, data):
    add(client)
    assert add(client, "a.md", b"\x00").status_code == 422
    assert (data / "a.md").read_text() == DOC


def test_upload_names_cannot_escape_the_data_folder(client, data):
    assert add(client, "..\\..\\evil.md").json()["file"] == "evil.md"
    assert (data / "evil.md").exists()


def test_upload_size_limit(make_settings, data):
    with TestClient(create_app(make_settings(max_upload_mb=1))) as client:
        assert add(client, "big.txt", b"a" * (1024 * 1024 + 1)).status_code == 413
        assert list(data.iterdir()) == []


def test_internal_errors_do_not_reach_the_user(client, ask, monkeypatch):
    add(client)

    def broken(*_args):
        raise RuntimeError("sk-secret")

    monkeypatch.setattr(client.app.state.rag.answerer, "answer", broken)
    events = ask(client, "When does the evening shift start?")
    assert "sk-secret" not in json.dumps(events)
    assert "log" in events["error"]["message"]


def test_evaluation_checks_the_answer_itself(client, tmp_path):
    add(client)
    questions = [
        {"id": "right", "question": "When does the evening shift start?",
         "expect_file": "a.md", "expect_contains": ["17:00"]},
        {"id": "wrong", "question": "When does the evening shift start?",
         "expect_file": "a.md", "expect_contains": ["18:00"]},
        {"id": "refuse", "question": "Who won the world cup?", "should_refuse": True},
    ]  # fmt: skip
    (tmp_path / "questions.json").write_text(json.dumps(questions))
    events = read_events(client.post("/api/eval/run").text)
    assert [e["row"]["correct"] for e in events if e["type"] == "row"] == [True, False, True]
    summary = events[-1]
    assert (summary["answers_correct"], summary["refusals_correct"]) == (0.5, 1.0)


def test_broken_evaluation_file_is_reported(client, tmp_path):
    (tmp_path / "questions.json").write_text("{oops")
    assert "not a valid" in client.post("/api/eval/run").text


def test_feedback(client):
    assert client.post("/api/feedback", json={"verdict": "down", "message": "q"}).json()["id"] == 1
    assert client.post("/api/feedback", json={"verdict": "maybe"}).status_code == 422


# -- access token ------------------------------------------------------------


@pytest.fixture
def locked(make_settings, data):
    app = create_app(make_settings(access_token="open sesame"))
    with TestClient(app, follow_redirects=False) as client:
        yield client


def test_everything_but_health_needs_the_token(locked):
    assert locked.get("/api/health").status_code == 200
    assert locked.get("/").status_code == 401
    for path in ("/api/status", "/api/documents", "/docs", "/openapi.json"):
        assert locked.get(path).status_code == 401
    assert locked.get("/api/status", headers={"x-rag-token": "open sesame"}).status_code == 200


def test_login(locked):
    assert locked.post("/api/login", data={"token": "no"}).headers["location"] == "/#wrong"
    assert locked.post("/api/login", data={}).headers["location"] == "/#wrong"
    response = locked.post("/api/login", data={"token": "open sesame"})
    assert "open sesame" not in response.headers["set-cookie"]
    assert "HttpOnly" in response.headers["set-cookie"]
    assert locked.get("/api/status").status_code == 200


def test_share_link_works_despite_an_old_cookie_and_hides_the_token(locked):
    locked.cookies.set("rag_session", "stale")
    response = locked.get("/", params={"token": "open sesame"})
    assert response.status_code == 303
    assert response.headers["location"] == "/"
    locked.cookies.clear()
    locked.cookies.set("rag_session", response.cookies["rag_session"])
    assert locked.get("/api/status").status_code == 200


def test_security_headers(client):
    assert "default-src 'self'" in client.get("/").headers["content-security-policy"]
