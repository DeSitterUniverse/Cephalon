"""Conversation lifecycle operations spanning the chat, trace and feedback tables."""

from dataclasses import dataclass
import json
import sqlite3
import uuid
import time

from . import storage


@dataclass(frozen=True)
class Fork:
    origin: str
    question_id: str
    answer_id: str
    new_question_id: str


def plan_fork(conn: sqlite3.Connection, origin: str, assistant_id: str, prompt: str) -> Fork | None:
    """Validate the selected answer and its immediately preceding user turn."""
    row = storage.fetchone(conn, """
        SELECT question.id, question.content, question.role
        FROM messages answer JOIN conversations c ON c.id = answer.conversation_id
        JOIN messages question ON question.conversation_id = c.id AND question.rowid < answer.rowid
        WHERE answer.id = ? AND answer.role = 'assistant' AND c.id = ? AND c.archived = 0
        ORDER BY question.rowid DESC LIMIT 1
    """, (assistant_id, origin))
    if not row or row["role"] != "user" or row["content"] != prompt:
        return None
    return Fork(origin, row["id"], assistant_id, str(uuid.uuid4()))


def fork_history(conn: sqlite3.Connection, fork: Fork, destination: str) -> None:
    """Clone the visible prefix in the answer transaction, without duplicating trace or memory."""
    now = int(time.time())
    inserted = conn.execute("""
        INSERT INTO conversations(id, title, created_at, updated_at)
        SELECT ?, substr(title, 1, 110) || ' (branch)', ?, ? FROM conversations
        WHERE id = ? AND archived = 0 AND EXISTS (
            SELECT 1 FROM messages WHERE conversation_id = ? AND id = ?
        )
    """, (destination, now, now, fork.origin, fork.origin, fork.answer_id))
    if not inserted.rowcount:
        raise ValueError("The original chat was closed before the branch completed.")
    rows = conn.execute("""
        SELECT * FROM messages WHERE conversation_id = ?
            AND rowid <= (SELECT rowid FROM messages WHERE id = ?) ORDER BY rowid
    """, (fork.origin, fork.question_id))
    for row in rows:
        new_id = fork.new_question_id if row["id"] == fork.question_id else str(uuid.uuid4())
        meta = compact_meta(json.loads(row["meta_json"] or "{}"))
        meta.pop("query_id", None)
        conn.execute("""
            INSERT INTO messages(id, conversation_id, role, content, model, settings_json, meta_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (new_id, destination, row["role"], row["content"], row["model"], row["settings_json"],
              json.dumps(meta), row["created_at"]))
        conn.execute("""
            INSERT INTO message_sources(message_id, source_rank, source_json)
            SELECT ?, source_rank, source_json FROM message_sources WHERE message_id = ?
        """, (new_id, row["id"]))


def remove_turns(conn: sqlite3.Connection, conversation_id: str) -> None:
    """Run inside the caller's write transaction. Keep vector cleanup durable."""
    match = "conversation_id = ?"
    params = (conversation_id,)
    messages = f"SELECT id FROM messages WHERE {match}"
    conn.execute(f"""
        INSERT OR IGNORE INTO memory_cleanup(id)
        SELECT 'mem_' || id FROM messages WHERE {match} AND role = 'assistant'
    """, params)
    # Trace IDs can be present in metadata even if the trace was never saved.
    queries = f"""
        SELECT query_id FROM answer_records WHERE message_id IN ({messages})
        UNION SELECT json_extract(meta_json, '$.query_id') FROM messages
        WHERE {match} AND json_valid(meta_json)
    """
    feedback = f"message_id IN ({messages}) OR query_id IN ({queries})"
    conn.execute(f"""
        DELETE FROM eval_cases WHERE source_feedback_id IN (SELECT id FROM user_feedback WHERE {feedback})
    """, params * 3)
    conn.execute(f"DELETE FROM user_feedback WHERE {feedback}", params * 3)
    conn.execute(f"DELETE FROM retrieval_queries WHERE id IN ({queries})", params * 2)
    conn.execute(f"DELETE FROM answer_records WHERE message_id IN ({messages})", params)
    conn.execute(f"DELETE FROM messages WHERE {match}", params)


def delete(conn: sqlite3.Connection, conversation_id: str) -> bool:
    with storage.SQLITE_LOCK, conn:
        if not conn.execute("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)).fetchone():
            return False
        remove_turns(conn, conversation_id)
        conn.execute("DELETE FROM answer_records WHERE conversation_id = ?", (conversation_id,))
        conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        return True


def set_archived(conn: sqlite3.Connection, conversation_id: str, archived: bool) -> bool:
    with storage.SQLITE_LOCK, conn:
        changed = conn.execute(
            "UPDATE conversations SET archived = ?, updated_at = ? WHERE id = ?",
            (int(archived), int(time.time()), conversation_id),
        )
        if archived:
            conn.execute("DELETE FROM memory_jobs WHERE conversation_id = ?", (conversation_id,))
        return changed.rowcount == 1


def compact_meta(meta: dict) -> dict:
    """Cited excerpts live in message_sources. Keep other passages out of chat history."""
    hidden = {"trace", "subqueries", "metrics_path", "draft_claim_verification", "evidence_ledger"}
    result = {name: value for name, value in meta.items() if name not in hidden}
    ledger = meta.get("evidence_ledger") or {}
    if ledger.get("summary"):
        result["evidence_ledger"] = {"summary": ledger["summary"], "state": ledger.get("state")}
        if research := ledger.get("research"):
            cited = set(((meta.get("support") or {}).get("accounting") or {}).get("valid_source_ids", []))
            result["evidence_ledger"]["research"] = _research_summary(research, cited)
    return result


def _research_summary(research: dict, cited: set[str]) -> dict:
    """Persist status, coverage and usable links without search text or uncited passages."""
    return {
        "status": research["status"], "latency_ms": research["latency_ms"],
        "rounds": [
            {key: entry[key] for key in ("round", "status", "aspect", "added_source_count", "latency_ms")}
            for entry in research["rounds"]
        ],
        "studies": [
            {
                "title": row["title"], "requirement_id": row["requirement_id"],
                "cells": {
                    key: {"status": cell["status"], "source_ids": [sid for sid in cell["source_ids"] if sid in cited]}
                    for key, cell in row["cells"].items()
                },
            }
            for row in research["studies"]
        ],
        "contrasts": [
            {key: item[key] for key in ("reason", "conditions", "source_ids")}
            for item in research["contrasts"] if cited.issuperset(item["source_ids"])
        ],
    }
