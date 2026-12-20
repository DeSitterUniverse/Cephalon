"""Reviewed comparisons must use the selected revisions through the last write."""

from contextlib import closing
import json
import sqlite3

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from cephalon_core import routes, storage
from cephalon_core.config import Settings
from cephalon_core.schemas import SourceChunk
from cephalon_core.services import generation, metrics


def version(doc_id):
    return {"document_id": doc_id, "content_hash": "v1", "active_generation": "g1"}


REQUEST = {
    "model": "fixture", "prompt": "Compare the findings.", "response_effort": "research",
    "document_ids": ["a", "b"], "expected_document_versions": [version("b"), version("a")],
}


async def retrieve(*_args, **_kwargs):
    # The second reviewed paper has no qualifying passage. It must still be checked.
    source = SourceChunk(
        rank=1, source_id="S1", doc_id="a", doc_name="A", chunk_id="chunk",
        score=1.0, snippet="Accuracy was 86%.", document_version="v1",
        provenance={"index_generation": "g1"},
    )
    return source.snippet, [source], {"subqueries": []}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(routes, "_ensure_query_model_loaded", lambda *_: None)
    monkeypatch.setattr(routes, "_retrieve_for_turn", retrieve)
    monkeypatch.setattr(metrics, "append_retrieval_event", lambda *_: None)
    monkeypatch.setattr(generation, "stream_response_events", lambda *_args, **_kwargs: iter([
        ("token", "Accuracy was 86%. [[src:S1]]"),
    ]))
    app = FastAPI()
    app.include_router(routes.router)
    app.state.startup_error = None
    app.state.active_queries = {}
    with closing(sqlite3.connect(":memory:", check_same_thread=False)) as db, TestClient(app) as client:
        db.row_factory = sqlite3.Row
        storage.run_migrations(db, Settings())
        app.state.sqlite = db
        for doc_id in ("a", "b"):
            storage.execute(db, """
                INSERT INTO documents (id, path, display_name, content_hash, active_generation,
                                       status, type, chunk_count, stale_embedding)
                VALUES (?, ?, ?, 'v1', 'g1', 'ready', 'file', 1, 0)
            """, (doc_id, doc_id + ".pdf", doc_id))
        yield client


def events(client, **options):
    response = client.post("/query", json={**REQUEST, **options})
    assert response.status_code == 200, response.text
    assert not client.app.state.active_queries
    result = {}
    for frame in response.text.strip().split("\n\n"):
        name, data = frame.splitlines()
        result[name.removeprefix("event: ")] = json.loads(data.removeprefix("data: "))
    return result


@pytest.mark.parametrize(("selected", "versions"), [
    (None, [version("a"), version("b")]),
    (["a"], [version("a")]),
    (list("abcdefghijk"), [version(i) for i in "abcdefghijk"]),
    (["a", "b"], [version("a"), version("a")]),
    (["a", "a", "b"], [version("a"), version("b")]),
    (["a", "b"], [version("a"), version("c")]),
    (["a", " "], [version("a"), version(" ")]),
    (["a", "b"], [version("a"), {**version("b"), "content_hash": ""}]),
    (["a", "b"], [version("a"), {**version("b"), "active_generation": "  "}]),
])
def test_review_requires_exactly_one_revision_per_selected_paper(client, selected, versions):
    response = client.post("/query", json={
        **REQUEST, "document_ids": selected, "expected_document_versions": versions,
    })
    assert response.status_code == 422


@pytest.mark.parametrize("change", [
    "UPDATE documents SET content_hash = 'v2'",
    "UPDATE documents SET active_generation = 'g2'",
    "UPDATE documents SET stale_embedding = 1",
    "DELETE FROM documents",
])
def test_changed_paper_blocks_start_before_any_model_work(client, monkeypatch, change):
    monkeypatch.setattr(routes, "_ensure_query_model_loaded", lambda *_: pytest.fail("model startup"))
    db = client.app.state.sqlite
    storage.execute(db, change + " WHERE id = 'b'")
    response = client.post("/query", json=REQUEST)
    assert response.status_code == 409 and "Reviewed papers changed" in response.json()["detail"]
    assert not client.app.state.active_queries
    assert not storage.fetchall(db, "SELECT * FROM conversations")


def test_reindex_during_model_startup_still_returns_http_conflict(client, monkeypatch):
    def reindex(state, _model):
        storage.execute(state.sqlite, "UPDATE documents SET active_generation = 'g2' WHERE id = 'b'")

    monkeypatch.setattr(routes, "_ensure_query_model_loaded", reindex)
    response = client.post("/query", json=REQUEST)
    assert response.status_code == 409
    assert not client.app.state.active_queries


def test_reindex_during_retrieval_blocks_even_an_uncited_paper_before_history(client, monkeypatch):
    db = client.app.state.sqlite

    async def reindex(*args, **kwargs):
        storage.execute(db, "UPDATE documents SET active_generation = 'g2' WHERE id = 'b'")
        return await retrieve(*args, **kwargs)

    monkeypatch.setattr(routes, "_retrieve_for_turn", reindex)
    result = events(client)
    assert "Reviewed papers changed" in result["error"]["message"]
    assert set(result) == {"phase", "error"}
    assert not storage.fetchall(db, "SELECT * FROM conversations")
    assert not storage.fetchall(db, "SELECT * FROM messages")


@pytest.mark.parametrize("after", ["conversation", "final_metadata"])
def test_replacement_between_events_stops_the_stream_before_the_next_write(client, monkeypatch, after):
    db = client.app.state.sqlite
    sse = routes._sse

    def replace(name, data):
        event = "final_metadata" if name == "answer_meta" and "support" in data else name
        if event == after:
            storage.execute(db, "UPDATE documents SET content_hash = 'v2' WHERE id = 'b'")
        return sse(name, data)

    monkeypatch.setattr(routes, "_sse", replace)
    result = events(client)
    assert "Reviewed papers changed" in result["error"]["message"]
    if after == "conversation":
        assert "source" not in result and "token" not in result
    else:
        assert "token" in result
    assert "done" not in result and "message" not in result
    assert not storage.fetchall(db, "SELECT * FROM messages WHERE role = 'assistant'")
    assert not storage.fetchall(db, "SELECT * FROM answer_records")


@pytest.mark.parametrize("private", [False, True])
def test_replacement_during_generation_never_reports_completion(client, monkeypatch, private):
    def generate(state, *_args, **_kwargs):
        yield "token", "Partial result."
        storage.execute(state.sqlite, "UPDATE documents SET content_hash = 'v2' WHERE id = 'a'")

    monkeypatch.setattr(generation, "stream_response_events", generate)
    result = events(client, private=private)
    assert "Reviewed papers changed" in result["error"]["message"]
    assert "support" not in result["answer_meta"]
    assert "done" not in result and "message" not in result
    assert not storage.fetchall(client.app.state.sqlite, "SELECT * FROM answer_records")


def test_matching_revisions_allow_different_order_and_ordinary_selections_still_work(client):
    db = client.app.state.sqlite
    assert events(client)["done"]["ok"]
    storage.execute(db, "UPDATE documents SET active_generation = 'g2' WHERE id = 'b'")
    ordinary = {key: value for key, value in REQUEST.items() if key != "expected_document_versions"}
    response = client.post("/query", json=ordinary)
    assert "event: done" in response.text
    assert len(storage.fetchall(db, "SELECT * FROM answer_records")) == 2
