"""The file eligibility rule shared by retrieval, tables, and library search."""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from .. import storage
from ..schemas import SourceChunk


_selection: ContextVar[tuple[str, ...] | None] = ContextVar("selected_documents", default=None)


@contextmanager
def selected_documents(document_ids: Iterable[str] | None) -> Iterator[None]:
    """Bind the reader's selection to this request, including any gap queries.

    None means the complete eligible library. An empty selection matches nothing.
    ContextVar keeps concurrent requests and asyncio.to_thread calls isolated.
    """
    ids = None if document_ids is None else tuple(dict.fromkeys(document_ids))
    token = _selection.set(ids)
    try:
        yield
    finally:
        _selection.reset(token)


def is_restricted() -> bool:
    return _selection.get() is not None


def current_filter() -> tuple[str, tuple[str, ...]]:
    """SQL predicate for a query joined to the documents table."""
    predicate = (
        "documents.type = 'file' AND documents.status = 'ready' "
        "AND documents.stale_embedding = 0 AND documents.chunk_count > 0"
    )
    ids = _selection.get()
    if ids is None:
        return predicate, ()
    if not ids:
        return "0", ()
    placeholders = ",".join("?" for _ in ids)
    return f"{predicate} AND documents.id IN ({placeholders})", ids


def has_current_documents(conn, document_ids: Iterable[str] | None = None) -> bool:
    with selected_documents(document_ids if document_ids is not None else _selection.get()):
        predicate, params = current_filter()
        return storage.fetchone(conn, f"SELECT 1 FROM documents WHERE {predicate} LIMIT 1", params) is not None


def named_catalog(conn, *, limit: int = 4096) -> list[dict] | None:
    """Never infer a unique name from a partial or out-of-scope catalog."""
    predicate, params = current_filter()
    rows = storage.fetchall(
        conn,
        f"""SELECT id AS doc_id, display_name AS document_name, path AS document_path
            FROM documents WHERE {predicate} LIMIT ?""",
        (*params, limit + 1),
    )
    return [dict(row) for row in rows] if len(rows) <= limit else None


def current_documents(conn, document_ids: Iterable[str]) -> dict[str, dict]:
    """Re-check only the referenced documents, never the entire library."""
    ids = tuple(dict.fromkeys(document_ids))
    if not ids:
        return {}
    predicate, params = current_filter()
    placeholders = ",".join("?" for _ in ids)
    rows = storage.fetchall(
        conn,
        f"""SELECT id, path, display_name, content_hash, active_generation FROM documents
            WHERE id IN ({placeholders}) AND {predicate}""",
        (*ids, *params),
    )
    return {row["id"]: dict(row) for row in rows}


def sources_current(conn, sources: Iterable[SourceChunk]) -> bool:
    files = [source for source in sources if source.doc_id != "core_memory"]
    documents = current_documents(conn, (source.doc_id for source in files))
    # A parser or chunking change can move the cited passage without changing
    # a single byte in the original file.
    return all(
        source.doc_id in documents
        and documents[source.doc_id]["content_hash"] == source.document_version
        and documents[source.doc_id]["active_generation"] == source.provenance.get("index_generation")
        for source in files
    )


def vector_filter(kind: str) -> str:
    """Push down the fixed vector kind and explicit selection before nearest-neighbour search."""
    if kind not in {"child", "summary"}:
        raise ValueError("Unsupported document vector kind")
    clause = f"source_kind = '{kind}'"
    ids = _selection.get()
    if ids is None:
        return clause
    if not ids:
        return "false"
    # LanceDB accepts a SQL expression rather than SQLite's bound parameters.
    values = ", ".join("'" + doc_id.replace("'", "''") + "'" for doc_id in ids)
    return f"{clause} AND doc_id IN ({values})"


def current_vectors(conn, rows: list[dict], kind: str) -> Iterator[dict]:
    """Match each vector against its published SQLite row before assigning ranks.

    A failed write or deletion can leave LanceDB rows behind. Document identity
    alone cannot tell an old chunk from a replacement at the same ordinal.
    """
    if not rows:
        return
    table, column = {"child": ("chunks", "text"), "summary": ("summary_nodes", "summary")}[kind]
    predicate, params = current_filter()
    placeholders = ",".join("?" for _ in rows)
    # Read existing unprefixed vectors as the legacy generation. Public
    # citation IDs never contain the private generation token.
    identities = [row["id"].partition(":") for row in rows]
    public_ids = [suffix if separator else prefix for prefix, separator, suffix in identities]
    indexed = storage.fetchall(
        conn,
        f"""SELECT item.id, item.doc_id, item.{column} AS text, item.parent_id,
                   documents.content_hash, documents.active_generation
            FROM {table} AS item JOIN documents ON documents.id = item.doc_id
            WHERE item.id IN ({placeholders}) AND {predicate}""",
        (*public_ids, *params),
    )
    by_id = {row["id"]: row for row in indexed}
    for row, identity, public_id in zip(rows, identities, public_ids, strict=True):
        item = by_id.get(public_id)
        if item is None or item["doc_id"] != row.get("doc_id") or item["text"] != row.get("text"):
            continue
        generation = identity[0] if identity[1] else None
        if item["active_generation"] != generation:
            continue
        yield {
            **row, "id": public_id, "document_version": item["content_hash"],
            "active_generation": generation, "parent_id": item["parent_id"],
        }
