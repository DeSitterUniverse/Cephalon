"""Offline review tests use only public, synthetic text and a temporary database."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import sqlite3
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cephalon_core import storage
from cephalon_core.config import Settings
from cephalon_core.routes.reviews import router
from cephalon_core.services import collection_review as reviews
from cephalon_core.services import evidence_matrix as matrix


METHOD = "We used a randomized method for selecting the samples across all northern sites."
RESULT = "Our results show that the response time was 12 ms for the first trial."
LIMIT = "Our primary limitation was the absence of data from the southern sites."


@pytest.fixture
def conn():
    db = sqlite3.connect(":memory:", check_same_thread=False)
    db.row_factory = sqlite3.Row
    storage.run_migrations(db, Settings())
    yield db
    db.close()


def insert(db, doc_id, passages, *, name=None):
    with db:
        db.execute(
            """INSERT INTO documents(id, path, display_name, status, type, content_hash, chunk_count)
               VALUES (?,? ,?,'ready','file','v1',?)""",
            (doc_id, "private/" + doc_id, name or doc_id.title(), len(passages)),
        )
        db.executemany(
            """INSERT INTO chunks(id, doc_id, chunk_index, page_number, text, parser_version)
               VALUES (?,?,?,?,?,'synthetic')""",
            [(f"{doc_id}-{i}", doc_id, i, i + 1, text) for i, text in enumerate(passages)],
        )


def finish(db, review_id):
    for _ in range(10):
        if not reviews._step(db):
            break
    result = reviews.get_review(db, review_id)
    assert result["status"] == "completed", result
    return result


def test_three_paper_matrix_keeps_document_identity_conflicts_and_explicit_gaps(conn):
    insert(conn, "mars", [METHOD, RESULT])
    insert(conn, "venus", ["References: Mars. " + RESULT, LIMIT])
    insert(conn, "earth", [METHOD, RESULT, RESULT.replace("12 ms", "17 ms"), LIMIT])
    insert(conn, "outside", ["We used a forbidden method that must stay outside the review."])
    job = reviews.create_review(conn, ["venus", "mars", "earth", "mars"], "")
    result = finish(conn, job["id"])
    assert result["document_ids"] == ["venus", "mars", "earth"]
    assert result["completed"] == result["total"] == 3
    venus, mars, earth = result["rows"]
    assert venus["cells"]["result"] == {"status": "missing", "evidence": []}
    assert venus["cells"]["method"]["status"] == "missing"
    assert venus["cells"]["limitation"]["status"] == "sufficient"
    assert mars["cells"]["limitation"]["status"] == "missing"
    assert earth["cells"]["result"]["status"] == "conflicting"
    assert [s["page_number"] for s in earth["cells"]["result"]["evidence"]] == [2, 3]
    assert "outside" not in str(result) and "private/" not in str(result)
    for row in result["rows"]:
        for cell in row["cells"].values():
            for source in cell["evidence"]:
                assert source["doc_id"] == row["doc_id"]
                origin = source["provenance"]["evidence_spans"][0]
                assert origin["resolution"] == "exact"
                assert origin["document_version"] == row["document_version"]
                assert origin["chunk_id"] == source["chunk_id"]


def test_one_followup_is_reserved_for_unresolved_columns_in_the_same_paper(conn, monkeypatch):
    insert(conn, "single", [METHOD, RESULT] + ["A neutral paragraph."] * 30 + [LIMIT] * 25)
    insert(conn, "other", [LIMIT])
    calls = []
    original = matrix._passages

    def search(*args, **kwargs):
        calls.append(kwargs.get("gaps"))
        return original(*args, **kwargs)

    monkeypatch.setattr(matrix, "_passages", search)
    job = reviews.create_review(conn, ["single"], "")
    row = finish(conn, job["id"])["rows"][0]
    assert calls == [None, ["limitation"]]
    assert row["followup"]["attempted"] is True
    assert row["followup"]["candidates"] <= matrix.FOLLOWUP_LIMIT
    assert row["cells"]["limitation"]["evidence"][0]["retrieval_round"] == 1
    assert row["cells"]["limitation"]["evidence"][0]["doc_id"] == "single"


def test_focus_excludes_irrelevant_excerpts_and_memory(conn):
    insert(conn, "data", [METHOD, RESULT, LIMIT])
    result = finish(conn, reviews.create_review(conn, ["data"], "southern")["id"])
    cells = result["rows"][0]["cells"]
    assert cells["limitation"]["status"] == "sufficient"
    assert cells["result"]["status"] == cells["method"]["status"] == "missing"
    for ids in (["data", "absent"], ["core_memory"], []):
        with pytest.raises(reviews.ReviewConflict):
            reviews.create_review(conn, ids, "")


def test_negated_methods_and_late_followup_cannot_fill_missing_cells(conn, monkeypatch):
    insert(conn, "empty", ["No new methods were introduced in this report."] * 30 + [LIMIT])
    monkeypatch.setattr(matrix, "FOLLOWUP_SECONDS", 0)
    row = finish(conn, reviews.create_review(conn, ["empty"], "")["id"])["rows"][0]
    assert row["followup"]["status"] == "timeout"
    assert all(cell["status"] == "missing" for cell in row["cells"].values())


def test_changed_version_cannot_be_published_after_work_has_started(conn, monkeypatch):
    insert(conn, "report", [RESULT])
    job = reviews.create_review(conn, ["report"], "")
    original = matrix.review_document

    def replace(*args):
        row = original(*args)
        storage.execute(conn, "UPDATE documents SET content_hash='v2' WHERE id = 'report'")
        return row

    monkeypatch.setattr(matrix, "review_document", replace)
    assert reviews._step(conn)
    paused = reviews.get_review(conn, job["id"])
    assert paused["status"] == "paused" and not paused["rows"]
    assert storage.fetchone(conn, "SELECT row_json FROM review_documents")["row_json"] is None


def test_cancel_and_immediate_resume_cannot_publish_a_late_result(conn, monkeypatch):
    insert(conn, "a", [METHOD])
    insert(conn, "b", [RESULT])
    job = reviews.create_review(conn, ["a", "b"], "")
    assert reviews._step(conn)
    original = matrix.review_document
    computed = threading.Event()
    release = threading.Event()

    def cancelled(*args):
        row = original(*args)
        computed.set()
        assert release.wait(2)
        return row

    monkeypatch.setattr(matrix, "review_document", cancelled)
    with ThreadPoolExecutor(max_workers=1) as worker:
        late = worker.submit(reviews._step, conn)
        assert computed.wait(2)
        assert reviews.cancel_review(conn, job["id"])["completed"] == 1
        assert reviews.resume_review(conn, job["id"])["status"] == "queued"
        release.set()
        assert late.result()
    assert reviews.get_review(conn, job["id"])["completed"] == 1
    monkeypatch.setattr(matrix, "review_document", original)
    assert finish(conn, job["id"])["completed"] == 2


def test_reindex_hides_old_text_until_review_is_refreshed_and_delete_cascades(conn):
    insert(conn, "a", [METHOD])
    insert(conn, "b", [RESULT])
    job = reviews.create_review(conn, ["a", "b"], "")
    finish(conn, job["id"])
    storage.execute(conn, "UPDATE documents SET stale_embedding = 1 WHERE id = 'a'")
    stale = reviews.get_review(conn, job["id"])
    assert stale["status"] == "paused" and stale["outdated"] == 1
    assert METHOD not in matrix.export(stale, "markdown")
    with pytest.raises(reviews.ReviewConflict):
        reviews.resume_review(conn, job["id"])
    storage.execute(conn, "UPDATE documents SET content_hash = 'v2', stale_embedding = 0 WHERE id = 'a'")
    storage.execute(conn, "UPDATE chunks SET text = ? WHERE doc_id = 'a'", (LIMIT,))
    assert reviews.resume_review(conn, job["id"])["completed"] == 1
    refreshed = finish(conn, job["id"])
    assert METHOD not in str(refreshed) and LIMIT in str(refreshed)
    assert refreshed["rows"][0]["document_version"] == "v2"
    storage.execute(conn, "DELETE FROM documents WHERE id = 'a'")
    assert LIMIT not in str(reviews.get_review(conn, job["id"]))
    assert reviews.delete_review(conn, job["id"]) == {"deleted": True}
    assert not storage.fetchall(conn, "SELECT * FROM review_documents")


def test_restart_pauses_work_without_repeating_completed_rows(conn):
    insert(conn, "a", [METHOD])
    insert(conn, "b", [RESULT])
    job = reviews.create_review(conn, ["a", "b"], "")
    assert reviews._step(conn)

    async def recover():
        manager = reviews.ReviewManager(SimpleNamespace(sqlite=conn))
        await manager.start()
        try:
            resumed = reviews.get_review(conn, job["id"])
            assert resumed["status"] == "paused" and resumed["completed"] == 1
            reviews.resume_review(conn, job["id"])
            manager.wake()
            while reviews.get_review(conn, job["id"])["status"] != "completed":
                await asyncio.sleep(0.01)
        finally:
            await manager.stop()

    asyncio.run(asyncio.wait_for(recover(), timeout=3))
    assert reviews.get_review(conn, job["id"])["completed"] == 2


def test_api_lifecycle_and_safe_exports(conn):
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(app):
        app.state.sqlite = conn
        app.state.review_manager = reviews.ReviewManager(app.state)
        await app.state.review_manager.start()
        try:
            yield
        finally:
            await app.state.review_manager.stop()

    insert(conn, "item", [METHOD, RESULT], name='=HYPERLINK("example")')
    app = FastAPI(lifespan=lifespan)
    app.include_router(router)
    with TestClient(app) as client:
        assert client.post("/reviews", json={"document_ids": []}).status_code == 422
        assert client.post("/reviews", json={"document_ids": ["missing"]}).status_code == 409
        job = client.post("/reviews", json={"document_ids": ["item"]}).json()
        url = f"/reviews/{job['id']}"
        for _ in range(100):
            result = client.get(url).json()
            if result["status"] == "completed":
                break
            time.sleep(0.01)
        assert result["completed"] == 1
        assert client.get("/reviews").json()["reviews"][0]["id"] == job["id"]
        assert client.post(url + "/resume").status_code == 409
        data = client.get(url + "/export?format=csv").json()["content"]
        assert list(csv.reader(io.StringIO(data)))[1][0].startswith("'=")
        md = client.get(url + "/export?format=markdown").json()["content"]
        assert METHOD in md and "No qualifying excerpt" in md and "Page 1" in md
        assert client.delete(url).json() == {"deleted": True}
        assert client.get(url).status_code == 404
        assert not client.get("/reviews").json()["reviews"]
