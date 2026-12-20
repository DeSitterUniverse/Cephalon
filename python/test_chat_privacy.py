"""Exercise privacy at the HTTP stream, durable queue and search boundaries."""

import asyncio
import json

from fastapi.testclient import TestClient
import pytest

from cephalon_core import routes, storage
from cephalon_core.app_factory import create_app
from cephalon_core.config import Settings
from cephalon_core.services import generation, metrics, retrieval


@pytest.fixture
def client(tmp_path, monkeypatch):
    for name in ("DATA", "MODEL", "METRICS"):
        monkeypatch.setenv(f"CEPHALON_{name}_DIR", str(tmp_path / name))
    monkeypatch.setattr(routes, "_ensure_query_model_loaded", lambda *_: None)
    monkeypatch.setattr(generation, "stream_response_events", lambda *_args, **_kwargs: iter([("token", "A local result.")]))
    with TestClient(create_app(Settings())) as client:
        yield client


def query(client, **options):
    response = client.post("/query", json={
        "model": "fixture", "retrieval_scope": "off", "prompt": "Confidential question",
        "settings": {"conversation_memory": False}, **options,
    })
    assert response.status_code == 200, response.text
    events = {}
    for frame in response.text.strip().split("\n\n"):
        event, payload = frame.splitlines()
        events[event.removeprefix("event: ")] = json.loads(payload.removeprefix("data: "))
    assert "done" in events, events
    return events.get("message")


def test_private_stream_never_creates_a_chat_job_or_metric(client, monkeypatch):
    monkeypatch.setattr(metrics, "append_retrieval_event", lambda *_: pytest.fail("private metric"))
    query(client, private=True, settings={"conversation_memory": True, "trace_persistence": True})
    db = client.app.state.sqlite
    for table in ("conversations", "messages", "memory_jobs", "retrieval_queries", "answer_records"):
        assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


def test_archive_and_restore_keep_history_delete_removes_related_rows(client):
    ids = query(client)
    url = f"/conversations/{ids['conversation_id']}"
    assert client.post(url + "/archive").status_code == 200
    assert not client.get("/conversations").json()["conversations"]
    assert len(client.get("/conversations?archived=true").json()["conversations"]) == 1
    assert client.post(url + "/restore").status_code == 200
    assert len(client.get(url).json()["messages"]) == 2
    db = client.app.state.sqlite
    msg = ids["assistant_message_id"]
    db.execute("INSERT INTO user_feedback(message_id, feedback_value, created_at) VALUES (?, 'negative', 0)", (msg,))
    db.execute("INSERT INTO eval_cases(id, question, source_feedback_id, created_at) VALUES ('case', 'secret', 1, 0)")
    db.commit()
    assert client.delete(url).status_code == 200
    assert client.delete(url).status_code == 404
    for table in ("conversations", "messages", "user_feedback", "eval_cases", "answer_records", "memory_jobs"):
        assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


@pytest.mark.parametrize("archived", [False, True])
def test_title_pages_seek_across_tied_timestamps_and_a_deleted_cursor(client, archived):
    db = client.app.state.sqlite
    insert = "INSERT INTO conversations(id, title, created_at, updated_at, archived) VALUES (?, ?, 0, ?, ?)"
    # Both tabs have 100 chats and the first page ends in a timestamp tie.
    with storage.SQLITE_LOCK, db:
        db.executemany(insert, [
            (f"{tab}-{i:03}", f"Étude {i}", i // 70, tab)
            for tab in (0, 1) for i in range(100)
        ])
    params = {"archived": archived}
    first = client.get("/conversations", params=params).json()
    assert first["has_more"] and len(first["conversations"]) == 50
    cursor = first["conversations"][-1]
    assert set(cursor) == {"id", "title", "created_at", "updated_at"}
    # Inserts and deletions above the next page must not shift its rows.
    with storage.SQLITE_LOCK, db:
        db.execute("DELETE FROM conversations WHERE id = ?", (cursor["id"],))
        db.execute(insert, ("new-1", "New", 10, archived))
        db.execute(insert, ("new-2", "New", 11, archived))
    second = client.get("/conversations", params={
        **params, "before_updated_at": cursor["updated_at"], "before_id": cursor["id"],
    }).json()
    assert not second["has_more"]
    chats = first["conversations"] + second["conversations"]
    assert [row["id"] for row in chats] == [f"{int(archived)}-{i:03}" for i in reversed(range(100))]
    assert chats[-1]["title"] == "Étude 0"


def test_title_page_limits_and_cursors_are_validated(client):
    for invalid in (
        {"limit": 0}, {"limit": 201}, {"before_updated_at": 10}, {"before_id": "only"},
        {"before_updated_at": 0, "before_id": ""}, {"before_updated_at": 2**63, "before_id": "overflow"},
    ):
        assert client.get("/conversations", params=invalid).status_code == 422
    assert client.get("/conversations", params={"limit": 1}).json() == {"conversations": [], "has_more": False}


def test_regenerate_branches_without_modifying_the_original_or_duplicating_the_user(client):
    first = query(client)
    opts = dict(conversation_id=first["conversation_id"], regenerate_message_id=first["assistant_message_id"])
    second = query(client, **opts)
    assert first["conversation_id"] != second["conversation_id"]
    assert client.post("/query", json={"model": "fixture", "prompt": "Wrong question",
                                      "retrieval_scope": "off", **opts}).status_code == 409
    for ids in (first, second):
        messages = client.get(f"/conversations/{ids['conversation_id']}").json()["messages"]
        assert [m["role"] for m in messages] == ["user", "assistant"]
        assert messages[-1]["id"] == ids["assistant_message_id"]


def test_delete_during_embedding_cannot_resurrect_vector(client, monkeypatch):
    ids = query(client)
    state = client.app.state
    cid = ids["conversation_id"]

    async def embed(*_):
        assert client.delete(f"/conversations/{cid}").status_code == 200
        return [1.0]

    monkeypatch.setattr(retrieval, "get_document_embedding", embed)
    monkeypatch.setattr(retrieval, "ensure_vector_table", lambda *_: pytest.fail("orphan"))
    asyncio.run(retrieval.save_permanent_memory(state, cid, ids["assistant_message_id"], "secret", "answer"))
    assert not storage.fetchall(state.sqlite, "SELECT * FROM conversation_memory")


def test_disabled_trace_is_absent_from_both_meta_copies(client):
    db = client.app.state.sqlite
    cid = storage.create_conversation(db)["id"]
    storage.save_completed_answer(
        db, cid, "answer", model="model", settings={"trace_persistence": False},
        meta={"trace": {"raw_query": "sensitive"}, "evidence_ledger": {"evidence": ["secret"]}},
        sources=[], record={"meta": {"trace": {"text": "secret"}}},
    )
    for table in ("answer_records", "messages"):
        payload = db.execute(f"SELECT meta_json FROM {table}").fetchone()[0]
        assert "secret" not in payload and "sensitive" not in payload


def test_trace_and_cited_snapshot_survive_replacement_until_chat_is_deleted(client):
    db = client.app.state.sqlite
    cid = storage.create_conversation(db)["id"]
    storage.save_completed_answer(
        db, cid, "answer", model="model", settings={"trace_persistence": True},
        meta={"trace": {"query_id": "q", "raw_query": "a question"}},
        sources=[{"doc_id": "removed", "document_version": "old", "snippet": "saved text", "rank": 1}],
        record={"query_id": "q"},
    )
    source = storage.get_conversation(db, cid)["messages"][-1]["sources"][0]
    assert source["snippet"] == "saved text"
    assert source["version_status"] == "unavailable"
    assert storage.get_retrieval_trace(db, "q")
    assert client.delete(f"/conversations/{cid}").status_code == 200
    assert not storage.get_retrieval_trace(db, "q")


def test_unavailable_vector_store_retries_without_exposing_deleted_memory(client, monkeypatch):
    from cephalon_core.services import conversation_memory

    ids = query(client)
    state = client.app.state
    memory_id = "mem_" + ids["assistant_message_id"]
    with monkeypatch.context() as m:
        def offline(*_):
            raise OSError("disk is offline")

        m.setattr(conversation_memory, "_delete_vectors", offline)
        assert client.delete(f"/conversations/{ids['conversation_id']}").status_code == 200
        assert storage.fetchone(state.sqlite, "SELECT id FROM memory_cleanup")[0] == memory_id
        assert not conversation_memory.visible(state.sqlite, [{"id": memory_id, "text": "secret"}])
    assert conversation_memory.cleanup(state) == 1
    assert not storage.fetchone(state.sqlite, "SELECT 1 FROM memory_cleanup")
