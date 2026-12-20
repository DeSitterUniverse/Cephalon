"""Durable local evidence reviews. One document is the unit of publication."""

import asyncio
from collections import defaultdict
import json
import time
import uuid

from .. import storage
from . import document_scope, evidence_matrix


_NO_FILES = "The selected files were removed. Start a new review."
_CHANGED = "The library changed. Resume to review the updated documents."


class ReviewConflict(Exception):
    """The selected version or review state no longer permits this operation."""


class ReviewNotFound(Exception):
    pass


def _now() -> int:
    return int(time.time())


def _find(conn, review_id: str):
    row = storage.fetchone(conn, "SELECT * FROM collection_reviews WHERE id = ?", (review_id,))
    if row is None:
        raise ReviewNotFound
    return row


def _rows(conn, review_id: str | None = None, *, details: bool):
    predicate, params = document_scope.current_filter()
    if review_id is not None:
        params = (*params, review_id)
    return storage.fetchall(
        conn, f"""SELECT rd.review_id, rd.doc_id, documents.content_hash, documents.active_generation,
                         (rd.document_version = documents.content_hash
                          AND rd.index_generation IS documents.active_generation) AS same_snapshot,
                         rd.row_json IS NOT NULL AS done, ({predicate}) AS eligible
                         {', rd.row_json' if details else ''}
                  FROM review_documents rd JOIN documents ON documents.id = rd.doc_id
                  {'WHERE rd.review_id = ?' if review_id is not None else ''}
                  ORDER BY rd.review_id, rd.position""", params,
    )


def get_review(conn, review_id: str) -> dict:
    with storage.SQLITE_LOCK:
        review = dict(_find(conn, review_id))
        documents = _rows(conn, review_id, details=True)
    return _payload(review, documents, details=True)


def _payload(review: dict, documents: list, *, details: bool) -> dict:
    review.pop("revision")
    review["document_ids"] = [item["doc_id"] for item in documents]
    review["total"] = len(documents)
    current = [d for d in documents if d["eligible"] and d["same_snapshot"]]
    ready = [d for d in current if d["done"]]
    review["completed"] = len(ready)
    review["method"] = "local_excerpts"
    review["outdated"] = len(documents) - len(current)
    if not documents and review["status"] != "cancelled":
        review.update(status="failed", error=_NO_FILES)
    elif review["status"] == "completed" and review["outdated"]:
        review.update(status="paused", error=_CHANGED)
    if details:
        # Never display or export evidence belonging to a superseded file.
        review["rows"] = [json.loads(document["row_json"]) for document in ready]
    return review


def list_reviews(conn) -> list[dict]:
    with storage.SQLITE_LOCK:
        reviews = storage.fetchall(conn, "SELECT * FROM collection_reviews ORDER BY created_at DESC, rowid DESC")
        documents = _rows(conn, details=False)
    groups = defaultdict(list)
    for document in documents:
        groups[document["review_id"]].append(document)
    return [_payload(dict(review), groups[review["id"]], details=False) for review in reviews]


def create_review(conn, ids: list[str], question: str) -> dict:
    selected = list(dict.fromkeys(ids))
    review_id = str(uuid.uuid4())
    now = _now()
    with storage.SQLITE_LOCK, conn:
        documents = document_scope.current_documents(conn, selected)
        if not selected or len(documents) != len(selected):
            raise ReviewConflict("Select current, fully indexed files before starting a review.")
        conn.execute(
            """INSERT INTO collection_reviews(id, question, status, created_at, updated_at)
               VALUES (?, ?, 'queued', ?, ?)""", (review_id, question.strip(), now, now),
        )
        conn.executemany(
            """INSERT INTO review_documents(review_id, doc_id, position, document_version, index_generation)
               VALUES (?, ?, ?, ?, ?)""",
            [(review_id, doc_id, position, documents[doc_id]["content_hash"], documents[doc_id]["active_generation"])
             for position, doc_id in enumerate(selected)],
        )
    return get_review(conn, review_id)


def cancel_review(conn, review_id: str) -> dict:
    with storage.SQLITE_LOCK, conn:
        _find(conn, review_id)
        conn.execute(
            """UPDATE collection_reviews SET status = 'cancelled', revision = revision + 1, updated_at = ?
               WHERE id = ? AND status IN ('queued','running','paused')""", (_now(), review_id),
        )
    return get_review(conn, review_id)


def resume_review(conn, review_id: str) -> dict:
    with storage.SQLITE_LOCK, conn:
        review = _find(conn, review_id)
        documents = _rows(conn, review_id, details=False)
        if review["status"] in {"running", "queued"}:
            raise ReviewConflict("This review is already running.")
        if not documents:
            raise ReviewConflict(_NO_FILES)
        if any(not item["eligible"] for item in documents):
            raise ReviewConflict("Wait for the selected files to finish indexing.")
        changed = [item for item in documents if not item["same_snapshot"]]
        if review["status"] == "completed" and not changed:
            raise ReviewConflict("This review is already complete.")
        conn.executemany(
            """UPDATE review_documents SET row_json = NULL, document_version = ?, index_generation = ?
               WHERE review_id = ? AND doc_id = ?""",
            [(item["content_hash"], item["active_generation"], review_id, item["doc_id"]) for item in changed],
        )
        conn.execute(
            """UPDATE collection_reviews SET status = 'queued', revision = revision + 1,
               updated_at = ?, error = NULL WHERE id = ?""", (_now(), review_id),
        )
    return get_review(conn, review_id)


def delete_review(conn, review_id: str) -> dict:
    deleted = storage.execute(conn, "DELETE FROM collection_reviews WHERE id = ?", (review_id,))
    if not deleted.rowcount:
        raise ReviewNotFound
    return {"deleted": True}


def _finish(conn, review_id: str):
    # Recheck earlier rows once, when the final document is published. A
    # previous generation can have been superseded while later files ran.
    documents = _rows(conn, review_id, details=False)
    if not documents:
        status, error = "failed", _NO_FILES
    elif any(not d["eligible"] or not d["same_snapshot"] for d in documents):
        status, error = "paused", _CHANGED
    else:
        status, error = "completed", None
    conn.execute(
        "UPDATE collection_reviews SET status = ?, error = ?, updated_at = ? WHERE id = ?",
        (status, error, _now(), review_id),
    )


def _pending_document(conn):
    with storage.SQLITE_LOCK, conn:
        review = conn.execute(
            """SELECT id, revision, question, status FROM collection_reviews
               WHERE status IN ('running', 'queued') ORDER BY created_at, rowid LIMIT 1"""
        ).fetchone()
        if review is None:
            return None
        document = conn.execute(
            """SELECT doc_id, position, document_version, index_generation FROM review_documents
               WHERE review_id = ? AND row_json IS NULL ORDER BY position LIMIT 1""", (review["id"],),
        ).fetchone()
        if not document:
            _finish(conn, review["id"])
            return {}
        if review["status"] == "queued":
            conn.execute(
                "UPDATE collection_reviews SET status = 'running', updated_at = ? WHERE id = ?",
                (_now(), review["id"]),
            )
        return {**review, **document}


def _current_document(conn, task):
    doc_id = task["doc_id"]
    document = document_scope.current_documents(conn, [doc_id]).get(doc_id)
    if (not document or document["content_hash"] != task["document_version"]
            or document["active_generation"] != task["index_generation"]):
        raise ReviewConflict
    return document


def _step(conn) -> bool:
    task = _pending_document(conn)
    if task is None:
        return False
    if not task:
        return True
    key = task["id"], task["revision"]
    doc_id = task["doc_id"]
    try:
        with document_scope.selected_documents([doc_id]):
            document = _current_document(conn, task)
            result = evidence_matrix.review_document(conn, document, task["position"], task["question"])
        payload = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        with storage.SQLITE_LOCK, conn:
            # A cancel, immediate resume, deletion or reindex can happen
            # while the excerpts are being evaluated outside the lock.
            _current_document(conn, task)
            saved = conn.execute(
                """UPDATE review_documents SET row_json = ? WHERE review_id = ? AND doc_id = ?
                   AND row_json IS NULL AND document_version = ? AND index_generation IS ?
                   AND EXISTS (SELECT 1 FROM collection_reviews WHERE id = ? AND revision = ?
                               AND status = 'running')""",
                (payload, task["id"], doc_id, task["document_version"], task["index_generation"], *key),
            )
            if saved.rowcount:
                pending = conn.execute(
                    "SELECT 1 FROM review_documents WHERE review_id = ? AND row_json IS NULL LIMIT 1",
                    (task["id"],),
                ).fetchone()
                if pending:
                    conn.execute("UPDATE collection_reviews SET updated_at = ? WHERE id = ?", (_now(), task["id"]))
                else:
                    _finish(conn, task["id"])
        return True
    except ReviewConflict:
        status = "paused"
        message = "A selected document changed. Resume after the file is indexed."
    except Exception as exc:
        status = "failed"
        message = f"Unable to read the selected passages ({type(exc).__name__})."
    storage.execute(
        conn, """UPDATE collection_reviews SET status = ?, error = ?, updated_at = ?
                 WHERE id = ? AND revision = ? AND status = 'running'""",
        (status, message, _now(), *key),
    )
    return True


def _pause_open(conn) -> None:
    storage.execute(
        conn, """UPDATE collection_reviews SET status = 'paused', revision = revision + 1, updated_at = ?
                 WHERE status IN ('queued','running')""", (_now(),),
    )


class ReviewManager:
    """One offline worker. Stop cooperatively before SQLite closes."""

    def __init__(self, app_state):
        self.conn = app_state.sqlite
        self._wake = asyncio.Event()
        self._closing = False
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        await asyncio.to_thread(_pause_open, self.conn)
        self._task = asyncio.create_task(self._worker())

    def wake(self) -> None:
        self._wake.set()

    async def stop(self) -> None:
        self._closing = True
        self.wake()
        if self._task is not None:
            await self._task
            self._task = None
        await asyncio.to_thread(_pause_open, self.conn)

    async def _worker(self) -> None:
        while not self._closing:
            await self._wake.wait()
            self._wake.clear()
            while not self._closing and await asyncio.to_thread(_step, self.conn):
                await asyncio.sleep(0)
