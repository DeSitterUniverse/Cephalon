"""Publish memories only while owned by an active conversation.

SQLite is authoritative. A durable cleanup entry precedes each vector write,
so a crash between databases leaves work to retry instead of a visible memory.
"""

import threading
import time

from .. import storage
from ..config import embedding_config_hash

_writer = threading.Lock()


def _quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _delete_vectors(state, ids: list[str]) -> None:
    from . import retrieval

    table_name = retrieval.vector_table_name(state)
    if table_name in state.lance.list_tables().tables:
        state.lance.open_table(table_name).delete(f"id IN ({', '.join(map(_quote, ids))})")


def cleanup(state) -> int:
    deleted = 0
    with _writer:
        while rows := storage.fetchall(state.sqlite, "SELECT id FROM memory_cleanup LIMIT 256"):
            ids = [row["id"] for row in rows]
            try:
                _delete_vectors(state, ids)
            except Exception as error:
                # Retrieval excludes these rows even when the index is offline.
                state.last_memory_error = str(error)
                break
            with storage.SQLITE_LOCK, state.sqlite:
                state.sqlite.executemany("DELETE FROM memory_cleanup WHERE id = ?", [(value,) for value in ids])
            deleted += len(ids)
    return deleted


def _active(conn, conversation_id, message_id):
    return storage.fetchone(conn, """
        SELECT 1 FROM messages m JOIN conversations c ON c.id = m.conversation_id
        WHERE m.id = ? AND c.id = ? AND m.role = 'assistant' AND c.archived = 0
    """, (message_id, conversation_id))


def publish(state, conversation_id: str, message_id: str, row: dict) -> None:
    from . import retrieval

    memory_id = row["id"]
    conn = state.sqlite
    with _writer:
        if not _active(conn, conversation_id, message_id):
            return
        storage.execute(conn, "INSERT OR IGNORE INTO memory_cleanup(id) VALUES (?)", (memory_id,))
        _delete_vectors(state, [memory_id])
        retrieval.ensure_vector_table(state, [row])
        with storage.SQLITE_LOCK, conn:
            if not _active(conn, conversation_id, message_id):
                return
            conn.execute("""
                INSERT OR REPLACE INTO conversation_memory
                    (id, conversation_id, message_id, created_at, text, embedding_config_hash)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (memory_id, conversation_id, message_id, int(time.time()), row["text"], embedding_config_hash()))
            conn.execute("DELETE FROM memory_cleanup WHERE id = ?", (memory_id,))


def visible(conn, candidates: list[dict]) -> list[dict]:
    if not candidates:
        return []
    ids = tuple(row["id"] for row in candidates)
    rows = storage.fetchall(conn, f"""
        SELECT m.id, m.text FROM conversation_memory m JOIN conversations c ON c.id = m.conversation_id
        WHERE c.archived = 0 AND m.id IN ({','.join('?' for _ in ids)})
          AND m.embedding_config_hash = ? AND NOT EXISTS (SELECT 1 FROM memory_cleanup x WHERE x.id = m.id)
    """, (*ids, embedding_config_hash()))
    allowed = {row["id"]: row["text"] for row in rows}
    return [row for row in candidates if row["id"] in allowed and allowed[row["id"]] == row.get("text")]
