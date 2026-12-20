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


def insert(db, doc_id, passages, *, name=None, generation=None):
    with db:
        db.execute(
            """INSERT INTO documents(id, path, display_name, status, type, content_hash, chunk_count, active_generation)
               VALUES (?,? ,?,'ready','file','v1',?,?)""",
            (doc_id, "private/" + doc_id, name or doc_id.title(), len(passages), generation),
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
                assert source["provenance"]["index_generation"] is None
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


@pytest.mark.parametrize("change", ["content_hash='v2'", "active_generation='new'", "stale_embedding=1"])
def test_changed_version_cannot_be_published_after_work_has_started(conn, monkeypatch, change):
    insert(conn, "report", [RESULT])
    job = reviews.create_review(conn, ["report"], "")
    original = matrix.review_document

    def replace(*args):
        row = original(*args)
        storage.execute(conn, f"UPDATE documents SET {change} WHERE id = 'report'")
        return row

    monkeypatch.setattr(matrix, "review_document", replace)
    assert reviews._step(conn)
    paused = reviews.get_review(conn, job["id"])
    assert paused["status"] == "paused" and not paused["rows"]
    assert storage.fetchone(conn, "SELECT row_json FROM review_documents")["row_json"] is None


@pytest.mark.parametrize("before,after", [(None, "a"), ("a", "b"), ("a", None)])
def test_same_bytes_reindexed_hides_only_changed_row_and_rebinds_on_resume(conn, before, after):
    insert(conn, "paper.pdf", [METHOD, RESULT, LIMIT], generation=before)
    insert(conn, "other.pdf", [LIMIT], generation="stable")
    with conn:
        conn.executemany(
            "UPDATE chunks SET bounding_box = ?, page_end = ? WHERE id = ?",
            [("[12,30.5,150,90]", 1, "paper.pdf-0"), ("[1,2,3,4]", 3, "paper.pdf-1"),
             ("[1, 2, 3, NaN]", 3, "paper.pdf-2")],
        )
    job = reviews.create_review(conn, ["paper.pdf", "other.pdf"], "")
    original = finish(conn, job["id"])
    cells = original["rows"][0]["cells"]
    assert cells["method"]["evidence"][0]["bounding_box"] == [12, 30.5, 150, 90]
    assert "bounding_box" not in cells["result"]["evidence"][0]
    assert "bounding_box" not in cells["limitation"]["evidence"][0]
    for cell in cells.values():
        assert cell["evidence"][0]["provenance"]["index_generation"] == before
    with conn:
        conn.execute("UPDATE documents SET active_generation = ? WHERE id = 'paper.pdf'", (after,))
        conn.execute("UPDATE chunks SET text = ? WHERE id = 'paper.pdf-0'", (LIMIT,))
    paused = reviews.get_review(conn, job["id"])
    for review in [paused, reviews.list_reviews(conn)[0]]:
        assert review["status"] == "paused" and review["completed"] == review["outdated"] == 1
    assert paused["rows"] == [original["rows"][1]]
    for fmt in ("markdown", "csv"):
        assert METHOD not in matrix.export(paused, fmt)
    assert reviews.resume_review(conn, job["id"])["completed"] == 1
    refreshed = finish(conn, job["id"])
    assert refreshed["rows"][1] == original["rows"][1]
    assert METHOD not in str(refreshed)
    assert refreshed["rows"][0]["cells"]["result"]["evidence"][0]["provenance"]["index_generation"] == after


def test_reindex_before_first_step_and_during_followup_never_uses_new_chunks(conn, monkeypatch):
    insert(conn, "a", [METHOD] * matrix.INITIAL_LIMIT + [LIMIT], generation="one")
    job = reviews.create_review(conn, ["a"], "")
    storage.execute(conn, "UPDATE documents SET active_generation = 'two' WHERE id = 'a'")
    with monkeypatch.context() as patch:
        patch.setattr(matrix, "review_document", lambda *args: pytest.fail("Review read a different generation."))
        assert reviews._step(conn)
    assert reviews.get_review(conn, job["id"])["status"] == "paused"
    reviews.resume_review(conn, job["id"])
    original = matrix._passages
    counts = []

    def interleave(*args, **kwargs):
        if kwargs.get("gaps"):
            storage.execute(conn, "UPDATE documents SET active_generation = 'three' WHERE id = 'a'")
        rows = original(*args, **kwargs)
        counts.append(len(rows))
        return rows

    monkeypatch.setattr(matrix, "_passages", interleave)
    assert reviews._step(conn)
    assert counts == [matrix.INITIAL_LIMIT, 0]
    assert not reviews.get_review(conn, job["id"])["rows"]


def test_completed_row_changed_during_final_step_and_restart(conn, monkeypatch):
    insert(conn, "a", [METHOD], generation="one")
    insert(conn, "b", [RESULT], generation="two")
    job = reviews.create_review(conn, ["a", "b"], "")
    assert reviews._step(conn)
    original = matrix.review_document

    def update_previous(*args):
        storage.execute(conn, "UPDATE documents SET active_generation='three' WHERE id='a'")
        return original(*args)

    with monkeypatch.context() as patch:
        patch.setattr(matrix, "review_document", update_previous)
        assert reviews._step(conn)
    assert storage.fetchone(conn, "SELECT status FROM collection_reviews")["status"] == "paused"
    assert reviews.get_review(conn, job["id"])["completed"] == 1
    assert reviews.resume_review(conn, job["id"])["completed"] == 1
    storage.execute(conn, "UPDATE documents SET active_generation='four' WHERE id='b'")

    async def restart():
        manager = reviews.ReviewManager(SimpleNamespace(sqlite=conn))
        await manager.start()
        try:
            interrupted = reviews.get_review(conn, job["id"])
            assert interrupted["status"] == "paused" and not interrupted["rows"]
            assert reviews.resume_review(conn, job["id"])["completed"] == 0
            manager.wake()
            while reviews.get_review(conn, job["id"])["status"] != "completed":
                await asyncio.sleep(0.01)
        finally:
            await manager.stop()

    asyncio.run(asyncio.wait_for(restart(), timeout=3))
    updated = reviews.get_review(conn, job["id"])
    assert [row["index_generation"] for row in updated["rows"]] == ["three", "four"]


def test_last_file_deleted_during_review_never_completes_empty_selection(conn, monkeypatch):
    insert(conn, "paper", [METHOD], generation="one")
    job = reviews.create_review(conn, ["paper"], "")
    original = matrix.review_document

    def delete(*args):
        row = original(*args)
        storage.execute(conn, "DELETE FROM documents WHERE id='paper'")
        return row

    monkeypatch.setattr(matrix, "review_document", delete)
    assert reviews._step(conn)
    result = reviews.get_review(conn, job["id"])
    assert not result["rows"] and not result["total"] and result["status"] == "failed"
    assert reviews.list_reviews(conn)[0]["status"] == "failed"
    with pytest.raises(reviews.ReviewConflict):
        reviews.resume_review(conn, job["id"])


def test_upgrade_never_attributes_historical_evidence_to_current_generation(conn):
    insert(conn, "a", [METHOD])
    insert(conn, "b", [RESULT], generation="published")
    job = reviews.create_review(conn, ["a", "b"], "")
    finish(conn, job["id"])
    with conn:
        conn.execute("ALTER TABLE review_documents DROP COLUMN index_generation")
        conn.execute("DELETE FROM schema_migrations WHERE version='032_review_generations'")
    storage.run_migrations(conn, Settings())
    upgraded = reviews.get_review(conn, job["id"])
    assert upgraded["status"] == "paused" and upgraded["outdated"] == 2 and not upgraded["rows"]
    reviews.resume_review(conn, job["id"])
    renewed = finish(conn, job["id"])
    storage.run_migrations(conn, Settings())
    assert reviews.get_review(conn, job["id"]) == renewed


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
