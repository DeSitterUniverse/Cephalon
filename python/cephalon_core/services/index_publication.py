"""Crash recovery for document versions spanning SQLite, LanceDB, and PDF assets.

LanceDB stores private, generation-prefixed IDs. Readers resolve them against
the generation in SQLite, where chunks, FTS rows, tables and the generation
pointer commit together. Assets live in immutable generation directories.
The only durable decision is the SQLite commit. A restart can discard any
uncommitted staging and retire superseded versions without guessing.
"""

from dataclasses import dataclass
import logging
import re
import threading
import time
import uuid

from .. import storage
from . import document_assets


# Acquired only in synchronous worker functions, never across an await.
# Order is always WRITER_LOCK before SQLITE_LOCK.
WRITER_LOCK = threading.RLock()
LOG = logging.getLogger(__name__)


def _check_identifiers(doc_id: str, generation: str | None) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", doc_id) or doc_id == "core_memory":
        raise ValueError("Invalid document identifier in the publication journal")
    if generation is not None and not re.fullmatch(r"[0-9a-f]{32}", generation):
        raise ValueError("Invalid generation in the publication journal")


def _generation_filter(doc_id: str, generation: str | None) -> str:
    _check_identifiers(doc_id, generation)
    # Legacy document IDs have no colon. Conversation memory is segregated.
    identity = f"id LIKE '{generation}:%'" if generation else "id NOT LIKE '%:%'"
    return f"doc_id = '{doc_id}' AND {identity}"


@dataclass(frozen=True)
class Publication:
    doc_id: str
    generation: str
    previous_generation: str | None
    replacing: bool

    @classmethod
    def begin(cls, conn, doc_id: str, replacing: bool) -> "Publication":
        _check_identifiers(doc_id, None)
        with WRITER_LOCK, storage.SQLITE_LOCK, conn:
            row = conn.execute(
                "SELECT active_generation FROM documents WHERE id = ? AND type = 'file'", (doc_id,),
            ).fetchone()
            if replacing != (row is not None):
                raise RuntimeError("The document was removed or replaced before indexing.")
            prior = row["active_generation"] if row else None
            _check_identifiers(doc_id, prior)
            generation = uuid.uuid4().hex
            conn.execute(
                "INSERT INTO index_publications VALUES (?, ?, ?, 'staging', ?)",
                (generation, doc_id, prior, int(time.time())),
            )
        return cls(doc_id, generation, prior, replacing)

    def check_base(self, conn) -> None:
        """Reject a stale worker if the reader deleted or replaced its input."""
        current = conn.execute(
            "SELECT active_generation FROM documents WHERE id = ? AND type = 'file'", (self.doc_id,),
        ).fetchone()
        if self.replacing != (current is not None) or (current and current[0] != self.previous_generation):
            raise RuntimeError("The document was removed or replaced while indexing.")

    def stage_vectors(self, app_state, rows: list[dict], write) -> None:
        """Append to the active model table, leaving the published generation intact."""
        with WRITER_LOCK:
            with storage.SQLITE_LOCK:
                self.check_base(app_state.sqlite)
            staged = [{**row, "id": f"{self.generation}:{row['id']}"} for row in rows]
            table = write(app_state, staged)
            expected = {row["id"]: row for row in staged}
            if len(expected) != len(staged):
                raise ValueError("Duplicate vector identifiers")
            for row in self._read_staged(table):
                original = expected.pop(row["id"], None)
                if not original or any(original[key] != row[key] for key in (
                    "doc_id", "source_kind", "embedding_model_id", "embedding_dim", "text",
                )):
                    raise ValueError("The staged vectors do not match the indexed passages or model")
            if expected:
                raise ValueError("The staged vector generation is incomplete")

    def _read_staged(self, table):
        if hasattr(table, "rows"):
            yield from (row for row in table.rows if row["id"].startswith(self.generation + ":"))
            return
        staged = table.search().where(_generation_filter(self.doc_id, self.generation))
        fields = ["id", "doc_id", "source_kind", "embedding_model_id", "embedding_dim", "text"]
        for batch in staged.select(fields).limit(None).to_batches(batch_size=256):
            yield from batch.to_pylist()

    def publish(self, conn, *, chunks: int, summaries: int) -> None:
        """Switch the pointer within the caller's open SQLite transaction."""
        for table, expected in (("chunks", chunks), ("chunks_fts", chunks), ("summary_nodes", summaries)):
            count = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE doc_id = ?", (self.doc_id,)).fetchone()[0]
            if count != expected:
                raise ValueError(f"Incomplete publication in {table}")
        conn.execute("UPDATE documents SET active_generation = ? WHERE id = ?", (self.generation, self.doc_id))
        # Superseded assets can still be open in the desktop reader. Retire
        # them on the next startup, before admitting any new readers.
        if self.replacing:
            conn.execute("UPDATE index_publications SET state = 'published' WHERE generation = ?", (self.generation,))
        else:
            conn.execute("DELETE FROM index_publications WHERE generation = ?", (self.generation,))

    def abort(self, app_state) -> None:
        with WRITER_LOCK:
            row = storage.fetchone(
                app_state.sqlite, "SELECT * FROM index_publications WHERE generation = ? AND state = 'staging'",
                (self.generation,),
            )
            if row:
                _attempt_cleanup(app_state, row)


def delete_document(app_state, doc_id: str) -> bool:
    """Unpublish first. Failure during physical cleanup leaves a retryable journal entry."""
    _check_identifiers(doc_id, None)
    conn = app_state.sqlite
    with WRITER_LOCK:
        with storage.SQLITE_LOCK, conn:
            if not conn.execute("SELECT 1 FROM documents WHERE id = ? AND type = 'file'", (doc_id,)).fetchone():
                return False
            generation = uuid.uuid4().hex
            conn.execute(
                "INSERT INTO index_publications VALUES (?, ?, NULL, 'deleted', ?)",
                (generation, doc_id, int(time.time())),
            )
            conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        _attempt_cleanup(app_state, {"generation": generation, "state": "deleted", "doc_id": doc_id})
    return True


def _attempt_cleanup(app_state, item) -> bool:
    """Remove only inactive generations. Every operation can be repeated after a crash."""
    doc_id, token, state = item["doc_id"], item["generation"], item["state"]
    try:
        _check_identifiers(doc_id, token)
        row = storage.fetchone(app_state.sqlite, "SELECT active_generation FROM documents WHERE id = ?", (doc_id,))
        if state == "deleted":
            if row:
                raise RuntimeError("A document marked for cleanup is still active")
            expression = f"doc_id = '{doc_id}'"
        elif state in ("staging", "published"):
            generation = token if state == "staging" else item["previous_generation"]
            if row and row["active_generation"] == generation:
                raise RuntimeError("The requested generation is still active")
            expression = _generation_filter(doc_id, generation)
        else:
            raise ValueError("Unknown publication state")
        name = storage.active_vector_table_name(app_state)
        if name in app_state.lance.list_tables().tables:
            app_state.lance.open_table(name).delete(expression)
        if state == "deleted":
            document_assets.delete_document_assets(app_state.settings.data_dir, doc_id)
        elif generation:
            document_assets.delete_generation_assets(app_state.settings.data_dir, doc_id, generation)
        storage.execute(app_state.sqlite, "DELETE FROM index_publications WHERE generation = ?", (token,))
    except Exception:
        LOG.exception("Index cleanup deferred for generation %s", token)
        return False
    return True


def recover(app_state) -> dict[str, int]:
    """Reconcile incomplete and superseded writes before workers or readers start."""
    with WRITER_LOCK:
        journal = storage.fetchall(app_state.sqlite, "SELECT * FROM index_publications ORDER BY created_at, generation")
        completed = sum(_attempt_cleanup(app_state, entry) for entry in journal)
    return {"completed": completed, "pending": len(journal) - completed}
