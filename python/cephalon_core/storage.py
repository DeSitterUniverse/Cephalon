import json
import os
import sqlite3
import threading
import time
from typing import Any

import lancedb
import pyarrow as pa

from .config import ACTIVE_VECTOR_TABLE, EMBEDDING_DIMENSION, EMBEDDING_MODEL_ID, Settings, embedding_config_hash
from .schemas import LlamaServerSettings, RagSettings
from .services import import_warnings


SQLITE_LOCK = threading.RLock()
MAX_CONVERSATION_TITLES = 200

VECTOR_SCHEMA = pa.schema([
    pa.field("vector", pa.list_(pa.float32(), EMBEDDING_DIMENSION)),
    pa.field("id", pa.string()),
    pa.field("doc_id", pa.string()),
    pa.field("text", pa.string()),
    pa.field("chunk_index", pa.int64()),
    pa.field("parent_id", pa.string()),
    pa.field("source_kind", pa.string()),
    pa.field("embedding_model_id", pa.string()),
    pa.field("embedding_dim", pa.int64()),
    pa.field("chunk_length", pa.int64()),
])


def vector_schema(dimension: int = EMBEDDING_DIMENSION) -> pa.Schema:
    return pa.schema([
        pa.field("vector", pa.list_(pa.float32(), dimension)),
        pa.field("id", pa.string()),
        pa.field("doc_id", pa.string()),
        pa.field("text", pa.string()),
        pa.field("chunk_index", pa.int64()),
        pa.field("parent_id", pa.string()),
        pa.field("source_kind", pa.string()),
        pa.field("embedding_model_id", pa.string()),
        pa.field("embedding_dim", pa.int64()),
        pa.field("chunk_length", pa.int64()),
    ])


def connect_sqlite(settings: Settings) -> sqlite3.Connection:
    os.makedirs(settings.data_dir, exist_ok=True)
    conn = sqlite3.connect(os.path.join(settings.data_dir, "meta.db"), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    run_migrations(conn, settings)
    return conn


def connect_lance(settings: Settings):
    os.makedirs(settings.data_dir, exist_ok=True)
    return lancedb.connect(os.path.join(settings.data_dir, "lancedb"))


def fetchone(conn: sqlite3.Connection, query: str, params: tuple = ()):
    with SQLITE_LOCK:
        cursor = conn.cursor()
        cursor.execute(query, params)
        return cursor.fetchone()


def fetchall(conn: sqlite3.Connection, query: str, params: tuple = ()):
    with SQLITE_LOCK:
        cursor = conn.cursor()
        cursor.execute(query, params)
        return cursor.fetchall()


def execute(conn: sqlite3.Connection, query: str, params: tuple = (), commit: bool = True):
    with SQLITE_LOCK:
        cursor = conn.cursor()
        cursor.execute(query, params)
        if commit:
            conn.commit()
        return cursor


def executescript(conn: sqlite3.Connection, script: str):
    with SQLITE_LOCK:
        conn.executescript(script)
        conn.commit()


def table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row["name"] for row in fetchall(conn, f"PRAGMA table_info({table})")}


def add_column_if_missing(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    if column not in table_columns(conn, table):
        execute(conn, f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def migration_applied(conn: sqlite3.Connection, version: str) -> bool:
    row = fetchone(conn, "SELECT version FROM schema_migrations WHERE version = ?", (version,))
    return row is not None


def mark_migration(conn: sqlite3.Connection, version: str) -> None:
    execute(conn, "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)", (version, int(time.time())))


def run_migrations(conn: sqlite3.Connection, settings: Settings) -> None:
    # SQLite does not enforce declared foreign keys unless each connection opts
    # in. The normalized table layer relies on cascades for atomic replacement.
    conn.execute("PRAGMA foreign_keys = ON")
    executescript(conn, """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version TEXT PRIMARY KEY,
            applied_at INTEGER NOT NULL
        );
    """)

    if not migration_applied(conn, "001_base"):
        executescript(conn, """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                path TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                ingested_at INTEGER,
                chunk_count INTEGER,
                status TEXT DEFAULT 'pending',
                type TEXT DEFAULT 'file'
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                doc_id TEXT REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index INTEGER,
                text TEXT NOT NULL
            );
        """)
        mark_migration(conn, "001_base")

    if not migration_applied(conn, "002_workbench"):
        for column, definition in [
            ("display_name", "TEXT"),
            ("size_bytes", "INTEGER DEFAULT 0"),
            ("modified_at", "INTEGER"),
            ("last_error", "TEXT"),
            ("last_indexed_at", "INTEGER"),
        ]:
            add_column_if_missing(conn, "documents", column, definition)

        executescript(conn, """
            CREATE TABLE IF NOT EXISTS document_tags (
                doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                tag TEXT NOT NULL,
                PRIMARY KEY (doc_id, tag)
            );
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                path TEXT NOT NULL,
                status TEXT NOT NULL,
                total_files INTEGER DEFAULT 0,
                processed_files INTEGER DEFAULT 0,
                skipped_files INTEGER DEFAULT 0,
                current_file TEXT,
                error TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS job_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT,
                event_type TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
        """)
        execute(conn, "UPDATE documents SET display_name = COALESCE(display_name, path)")
        mark_migration(conn, "002_workbench")

    if not migration_applied(conn, "003_embedding_metadata"):
        for table, columns in {
            "documents": [
                ("embedding_model_id", "TEXT"),
                ("embedding_dim", "INTEGER"),
                ("stale_embedding", "INTEGER DEFAULT 0"),
                ("extraction_mode", "TEXT DEFAULT 'native'"),
                ("last_retrieved_at", "INTEGER"),
                ("retrieval_count", "INTEGER DEFAULT 0"),
            ],
            "chunks": [
                ("chunk_length", "INTEGER DEFAULT 0"),
                ("embedding_model_id", "TEXT"),
                ("embedding_dim", "INTEGER"),
            ],
            "jobs": [
                ("target_doc_id", "TEXT"),
                ("force_text", "INTEGER DEFAULT 0"),
            ],
        }.items():
            for column, definition in columns:
                add_column_if_missing(conn, table, column, definition)
        execute(
            conn,
            "UPDATE documents SET stale_embedding = 1 WHERE type = 'file' AND COALESCE(embedding_dim, 768) != ?",
            (EMBEDDING_DIMENSION,),
        )
        mark_migration(conn, "003_embedding_metadata")

    if not migration_applied(conn, "004_sqlite_fts"):
        ensure_chunks_fts(conn)
        rebuild_chunks_fts(conn)
        mark_migration(conn, "004_sqlite_fts")

    if not migration_applied(conn, "005_hierarchical_chunks"):
        for column, definition in [
            ("parent_id", "TEXT"),
            ("summary_id", "TEXT"),
            ("token_count", "INTEGER DEFAULT 0"),
            ("semantic_role", "TEXT DEFAULT 'child'"),
        ]:
            add_column_if_missing(conn, "chunks", column, definition)
        executescript(conn, """
            CREATE TABLE IF NOT EXISTS parent_chunks (
                id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                parent_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                summary TEXT NOT NULL,
                token_count INTEGER DEFAULT 0,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS summary_nodes (
                id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                parent_id TEXT NOT NULL REFERENCES parent_chunks(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                summary TEXT NOT NULL,
                token_count INTEGER DEFAULT 0,
                created_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_parent_chunks_doc ON parent_chunks(doc_id);
            CREATE INDEX IF NOT EXISTS idx_summary_nodes_doc ON summary_nodes(doc_id);
        """)
        mark_migration(conn, "005_hierarchical_chunks")

    if not migration_applied(conn, "006_conversation_history"):
        executescript(conn, """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                archived INTEGER DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                model TEXT,
                settings_json TEXT,
                meta_json TEXT,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS message_sources (
                message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
                source_rank INTEGER NOT NULL,
                source_json TEXT NOT NULL,
                PRIMARY KEY (message_id, source_rank)
            );
            CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_conversations_updated ON conversations(updated_at DESC);
        """)
        mark_migration(conn, "006_conversation_history")

    if not migration_applied(conn, "007_rag_observability"):
        for table, columns in {
            "documents": [
                ("text_hash", "TEXT"),
                ("parser_version", "TEXT"),
                ("chunking_profile", "TEXT"),
                ("chunking_config_hash", "TEXT"),
                ("embedding_config_hash", "TEXT"),
                ("parse_warnings", "TEXT"),
            ],
            "chunks": [
                ("block_type", "TEXT"),
                ("section_heading", "TEXT"),
                ("heading_path", "TEXT"),
                ("page_number", "INTEGER"),
                ("char_count", "INTEGER DEFAULT 0"),
                ("text_hash", "TEXT"),
                ("raw_text_hash", "TEXT"),
                ("contextual_text_hash", "TEXT"),
                ("chunking_profile", "TEXT"),
                ("chunking_config_hash", "TEXT"),
                ("parser_version", "TEXT"),
                ("embedded_at", "INTEGER"),
                ("embedding_status", "TEXT DEFAULT 'embedded'"),
                ("parse_warnings", "TEXT"),
            ],
        }.items():
            for column, definition in columns:
                add_column_if_missing(conn, table, column, definition)
        executescript(conn, """
            CREATE TABLE IF NOT EXISTS retrieval_queries (
                id TEXT PRIMARY KEY,
                raw_query TEXT NOT NULL,
                normalized_query TEXT NOT NULL,
                rewritten_query TEXT,
                retrieval_mode TEXT,
                created_at INTEGER NOT NULL,
                subqueries_json TEXT NOT NULL,
                no_answer_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS retrieval_candidates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_id TEXT NOT NULL REFERENCES retrieval_queries(id) ON DELETE CASCADE,
                stage TEXT NOT NULL,
                rank INTEGER NOT NULL,
                chunk_id TEXT,
                doc_id TEXT,
                source_filename TEXT,
                score REAL,
                vector_score REAL,
                bm25_score REAL,
                fusion_score REAL,
                rerank_score REAL,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS retrieval_context (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_id TEXT NOT NULL REFERENCES retrieval_queries(id) ON DELETE CASCADE,
                rank INTEGER NOT NULL,
                chunk_id TEXT,
                doc_id TEXT,
                source_id TEXT,
                context_text TEXT,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS retrieval_latency (
                query_id TEXT PRIMARY KEY REFERENCES retrieval_queries(id) ON DELETE CASCADE,
                preprocessing_ms REAL DEFAULT 0,
                rewrite_ms REAL DEFAULT 0,
                vector_ms REAL DEFAULT 0,
                bm25_ms REAL DEFAULT 0,
                fusion_ms REAL DEFAULT 0,
                rerank_ms REAL DEFAULT 0,
                context_ms REAL DEFAULT 0,
                generation_ms REAL DEFAULT 0,
                total_ms REAL DEFAULT 0,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS answer_records (
                id TEXT PRIMARY KEY,
                query_id TEXT REFERENCES retrieval_queries(id) ON DELETE SET NULL,
                conversation_id TEXT,
                message_id TEXT,
                answer_text TEXT,
                confidence REAL,
                support_status TEXT,
                created_at INTEGER NOT NULL,
                meta_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS answer_citations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                answer_id TEXT NOT NULL REFERENCES answer_records(id) ON DELETE CASCADE,
                chunk_id TEXT,
                source_id TEXT,
                support_status TEXT,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS eval_runs (
                id TEXT PRIMARY KEY,
                pipeline TEXT NOT NULL,
                top_k INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                aggregate_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS eval_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
                eval_id TEXT NOT NULL,
                question TEXT NOT NULL,
                metrics_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS user_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_id TEXT,
                message_id TEXT,
                feedback_value TEXT NOT NULL,
                failure_reason TEXT,
                correction_text TEXT,
                expected_doc_id TEXT,
                created_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_retrieval_candidates_query ON retrieval_candidates(query_id, stage, rank);
            CREATE INDEX IF NOT EXISTS idx_retrieval_context_query ON retrieval_context(query_id, rank);
            CREATE INDEX IF NOT EXISTS idx_eval_results_run ON eval_results(run_id);
        """)
        mark_migration(conn, "007_rag_observability")

    if not migration_applied(conn, "008_job_progress"):
        add_column_if_missing(conn, "jobs", "stage", "TEXT")
        add_column_if_missing(conn, "jobs", "stage_progress", "INTEGER DEFAULT 0")
        mark_migration(conn, "008_job_progress")

    if not migration_applied(conn, "009_conversation_memory"):
        executescript(conn, """
            CREATE TABLE IF NOT EXISTS conversation_memory (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
                created_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_conversation_memory_conversation ON conversation_memory(conversation_id);
        """)
        mark_migration(conn, "009_conversation_memory")

    if not migration_applied(conn, "010_feedback_eval_cases"):
        executescript(conn, """
            CREATE TABLE IF NOT EXISTS eval_cases (
                id TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                expected_doc_id TEXT,
                expected_chunk_id TEXT,
                source_feedback_id INTEGER REFERENCES user_feedback(id) ON DELETE SET NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_eval_cases_status ON eval_cases(status, created_at);
        """)
        mark_migration(conn, "010_feedback_eval_cases")

    if not migration_applied(conn, "011_structured_provenance"):
        for column, definition in [
            ("page_end", "INTEGER"),
            ("block_index", "INTEGER"),
            ("bounding_box", "TEXT"),
            ("provenance_json", "TEXT"),
        ]:
            add_column_if_missing(conn, "chunks", column, definition)
        mark_migration(conn, "011_structured_provenance")

    if not migration_applied(conn, "012_stale_index_reasons"):
        add_column_if_missing(conn, "documents", "stale_reasons", "TEXT")
        mark_migration(conn, "012_stale_index_reasons")

    if not migration_applied(conn, "013_document_assets"):
        executescript(conn, """
            CREATE TABLE IF NOT EXISTS document_assets (
                id TEXT NOT NULL,
                doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                page_number INTEGER NOT NULL,
                bounding_box TEXT,
                filename TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                caption TEXT,
                width INTEGER,
                height INTEGER,
                size_bytes INTEGER NOT NULL,
                PRIMARY KEY (doc_id, id)
            );
            CREATE INDEX IF NOT EXISTS idx_document_assets_doc_page
                ON document_assets(doc_id, page_number);
        """)
        mark_migration(conn, "013_document_assets")

    if not migration_applied(conn, "014_reindex_runs"):
        add_column_if_missing(conn, "jobs", "reindex_run_id", "TEXT")
        executescript(conn, """
            CREATE TABLE IF NOT EXISTS reindex_runs (
                id TEXT PRIMARY KEY,
                mode TEXT NOT NULL,
                status TEXT NOT NULL,
                total_documents INTEGER NOT NULL,
                processed_documents INTEGER NOT NULL DEFAULT 0,
                succeeded_documents INTEGER NOT NULL DEFAULT 0,
                failed_documents INTEGER NOT NULL DEFAULT 0,
                cancelled_documents INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                completed_at INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_reindex_runs_created ON reindex_runs(created_at DESC);
        """)
        mark_migration(conn, "014_reindex_runs")

    if not migration_applied(conn, "015_scientific_evaluation"):
        # Evaluation payloads evolve faster than the core corpus schema. JSON
        # columns keep old runs readable while allowing benchmark cases to add
        # evidence targets, numerical assertions, and reproducibility metadata.
        add_column_if_missing(conn, "eval_runs", "meta_json", "TEXT NOT NULL DEFAULT '{}'")
        add_column_if_missing(conn, "eval_results", "case_json", "TEXT NOT NULL DEFAULT '{}'")
        add_column_if_missing(conn, "eval_results", "answer_json", "TEXT")
        add_column_if_missing(conn, "eval_cases", "case_json", "TEXT NOT NULL DEFAULT '{}'")
        mark_migration(conn, "015_scientific_evaluation")

    if not migration_applied(conn, "016_layout_lookup_indexes"):
        # Layout expansion performs only small request-local walks. Composite
        # indexes make parent and document-neighbour lookup proportional to the
        # selected neighbourhood rather than the full corpus. Dropping either
        # index safely rolls back to SQLite scans without changing stored data.
        executescript(conn, """
            CREATE INDEX IF NOT EXISTS idx_chunks_parent_chunk
                ON chunks(parent_id, chunk_index);
            CREATE INDEX IF NOT EXISTS idx_chunks_doc_chunk
                ON chunks(doc_id, chunk_index);
        """)
        mark_migration(conn, "016_layout_lookup_indexes")

    if not migration_applied(conn, "017_evidence_ledger_trace"):
        # The ledger is request-scoped observability, not durable corpus state.
        # JSON keeps older traces readable and allows later control-plane
        # fields to evolve without a migration for every status transition.
        add_column_if_missing(conn, "retrieval_queries", "ledger_json", "TEXT NOT NULL DEFAULT '{}'")
        mark_migration(conn, "017_evidence_ledger_trace")

    if not migration_applied(conn, "018_typed_tables"):
        executescript(conn, """
            CREATE TABLE IF NOT EXISTS tables (
                id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                source_type TEXT NOT NULL CHECK(source_type IN ('pdf', 'csv', 'xlsx')),
                sheet_name TEXT,
                sheet_index INTEGER,
                page_number INTEGER,
                page_end INTEGER,
                table_index INTEGER NOT NULL,
                caption TEXT,
                bounding_box TEXT,
                row_count INTEGER NOT NULL,
                column_count INTEGER NOT NULL,
                parser_version TEXT NOT NULL,
                provenance_json TEXT,
                parse_warnings TEXT
            );
            CREATE TABLE IF NOT EXISTS table_columns (
                id TEXT PRIMARY KEY,
                table_id TEXT NOT NULL REFERENCES tables(id) ON DELETE CASCADE,
                column_index INTEGER NOT NULL,
                raw_header TEXT NOT NULL,
                normalized_header TEXT NOT NULL,
                inferred_type TEXT NOT NULL,
                inferred_unit TEXT,
                header_cell_ref TEXT,
                UNIQUE(table_id, column_index)
            );
            CREATE TABLE IF NOT EXISTS table_rows (
                id TEXT PRIMARY KEY,
                table_id TEXT NOT NULL REFERENCES tables(id) ON DELETE CASCADE,
                row_index INTEGER NOT NULL,
                page_number INTEGER,
                sheet_name TEXT,
                row_label TEXT,
                UNIQUE(table_id, row_index)
            );
            CREATE TABLE IF NOT EXISTS table_cells (
                id TEXT PRIMARY KEY,
                table_id TEXT NOT NULL REFERENCES tables(id) ON DELETE CASCADE,
                row_index INTEGER NOT NULL,
                column_index INTEGER NOT NULL,
                cell_ref TEXT NOT NULL,
                raw_value TEXT NOT NULL,
                normalized_value TEXT,
                value_type TEXT NOT NULL,
                unit TEXT,
                page_number INTEGER,
                sheet_name TEXT,
                bounding_box TEXT,
                formula TEXT,
                effective_value TEXT,
                parse_warnings TEXT,
                UNIQUE(table_id, row_index, column_index),
                UNIQUE(table_id, cell_ref)
            );
            CREATE INDEX IF NOT EXISTS idx_tables_doc ON tables(doc_id, table_index);
            CREATE INDEX IF NOT EXISTS idx_table_columns_name ON table_columns(table_id, normalized_header);
            CREATE INDEX IF NOT EXISTS idx_table_cells_lookup ON table_cells(table_id, column_index, row_index);
            CREATE INDEX IF NOT EXISTS idx_table_cells_normalized ON table_cells(table_id, normalized_value);
        """)
        mark_migration(conn, "018_typed_tables")

    if not migration_applied(conn, "019_table_execution_trace"):
        add_column_if_missing(conn, "retrieval_queries", "table_execution_json", "TEXT NOT NULL DEFAULT '{}'")
        mark_migration(conn, "019_table_execution_trace")

    if not migration_applied(conn, "020_deferred_conversation_memory"):
        executescript(conn, """
            CREATE TABLE IF NOT EXISTS memory_jobs (
                message_id TEXT PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                prompt TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                next_attempt_at INTEGER NOT NULL DEFAULT 0,
                last_error TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_memory_jobs_due ON memory_jobs(next_attempt_at);
        """)
        mark_migration(conn, "020_deferred_conversation_memory")

    if not migration_applied(conn, "021_embedding_vector_space"):
        add_column_if_missing(conn, "documents", "embedding_vector_space_json", "TEXT")
        mark_migration(conn, "021_embedding_vector_space")
    if not migration_applied(conn, "022_conversation_memory_vector_space"):
        add_column_if_missing(conn, "conversation_memory", "text", "TEXT")
        add_column_if_missing(conn, "conversation_memory", "embedding_config_hash", "TEXT")
        # Legacy memories refer to the retired embedding space. The source
        # conversations remain available, but their old retrieval memories
        # and queued memory work are intentionally discarded on upgrade.
        execute(conn, "DELETE FROM conversation_memory")
        execute(conn, "DELETE FROM memory_jobs")
        mark_migration(conn, "022_conversation_memory_vector_space")
    if not migration_applied(conn, "023_retrieval_model_diagnostics"):
        add_column_if_missing(conn, "retrieval_queries", "model_stack_json", "TEXT NOT NULL DEFAULT '{}'")
        mark_migration(conn, "023_retrieval_model_diagnostics")

    if not migration_applied(conn, "024_embeddinggemma2_vector_space"):
        # A 768d legacy model is still incompatible with Gemma's 768d space.
        execute(conn, "UPDATE documents SET stale_embedding = 1 WHERE type = 'file' AND COALESCE(embedding_config_hash, '') != ?", (embedding_config_hash(),))
        # Saved messages survive; retrieval memories from prior models do not.
        execute(conn, "DELETE FROM memory_jobs WHERE message_id IN (SELECT message_id FROM conversation_memory WHERE COALESCE(embedding_config_hash, '') != ?)", (embedding_config_hash(),))
        execute(conn, "DELETE FROM conversation_memory WHERE COALESCE(embedding_config_hash, '') != ?", (embedding_config_hash(),))
        mark_migration(conn, "024_embeddinggemma2_vector_space")

    if not migration_applied(conn, "025_embeddinggemma2_q8_vector_space"):
        execute(conn, "UPDATE documents SET stale_embedding = 1 WHERE type = 'file' AND COALESCE(embedding_config_hash, '') != ?", (embedding_config_hash(),))
        execute(conn, "DELETE FROM memory_jobs WHERE message_id IN (SELECT message_id FROM conversation_memory WHERE COALESCE(embedding_config_hash, '') != ?)", (embedding_config_hash(),))
        execute(conn, "DELETE FROM conversation_memory WHERE COALESCE(embedding_config_hash, '') != ?", (embedding_config_hash(),))
        mark_migration(conn, "025_embeddinggemma2_q8_vector_space")

    if not migration_applied(conn, "026_document_observations"):
        for column, definition in (
            ("indexed_mtime_ns", "INTEGER"),
            ("observed_size_bytes", "INTEGER"),
            ("observed_mtime_ns", "INTEGER"),
            ("observed_content_hash", "TEXT"),
        ):
            add_column_if_missing(conn, "documents", column, definition)
        mark_migration(conn, "026_document_observations")

    if not migration_applied(conn, "027_index_publications"):
        add_column_if_missing(conn, "documents", "active_generation", "TEXT")
        execute(conn, """
            CREATE TABLE IF NOT EXISTS index_publications (
                generation TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                previous_generation TEXT,
                state TEXT NOT NULL,
                created_at INTEGER NOT NULL
            )
        """)
        mark_migration(conn, "027_index_publications")

    if not migration_applied(conn, "028_memory_cleanup"):
        execute(conn, "CREATE TABLE IF NOT EXISTS memory_cleanup (id TEXT PRIMARY KEY)")
        execute(conn, "CREATE INDEX IF NOT EXISTS idx_answer_message ON answer_records(message_id)")
        mark_migration(conn, "028_memory_cleanup")

    if not migration_applied(conn, "029_job_checkpoints"):
        executescript(conn, """
            CREATE TABLE IF NOT EXISTS job_files (
                job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                position INTEGER NOT NULL,
                path TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                error TEXT,
                doc_id TEXT,
                PRIMARY KEY(job_id, position)
            );
            CREATE INDEX IF NOT EXISTS idx_jobs_run_status ON jobs(reindex_run_id, status);
            CREATE INDEX IF NOT EXISTS idx_jobs_queued ON jobs(created_at) WHERE status = 'queued';
        """)
        mark_migration(conn, "029_job_checkpoints")

    if not migration_applied(conn, "030_collection_reviews"):
        executescript(conn, """
            CREATE TABLE IF NOT EXISTS collection_reviews (
                id TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                status TEXT NOT NULL,
                revision INTEGER NOT NULL DEFAULT 1,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                error TEXT
            );
            CREATE TABLE IF NOT EXISTS review_documents (
                review_id TEXT NOT NULL REFERENCES collection_reviews(id) ON DELETE CASCADE,
                doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                position INTEGER NOT NULL,
                document_version TEXT NOT NULL,
                row_json TEXT,
                PRIMARY KEY(review_id, doc_id)
            );
            CREATE INDEX IF NOT EXISTS idx_review_documents_doc ON review_documents(doc_id);
            CREATE INDEX IF NOT EXISTS idx_reviews_status ON collection_reviews(status, created_at);
        """)
        mark_migration(conn, "030_collection_reviews")

    if not migration_applied(conn, "031_pending_reviews"):
        execute(conn, """
            CREATE INDEX IF NOT EXISTS idx_review_pending ON review_documents(review_id, position)
            WHERE row_json IS NULL
        """)
        mark_migration(conn, "031_pending_reviews")

    if not migration_applied(conn, "032_review_generations"):
        # A NULL generation is a valid snapshot of a legacy index. Pre-upgrade
        # reviews never recorded one, so keep their selections and require a
        # refresh before showing excerpts, even if the file bytes still match.
        add_column_if_missing(conn, "review_documents", "index_generation", "TEXT DEFAULT 'unverified'")
        mark_migration(conn, "032_review_generations")

    if not migration_applied(conn, "033_pdf_page_texts"):
        # Store the independent text layer once per page. Page offsets belong
        # to the same generation as the chunks published in this transaction.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS pdf_page_texts (
                doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                page_number INTEGER NOT NULL CHECK (page_number > 0),
                text TEXT NOT NULL,
                PRIMARY KEY (doc_id, page_number)
            ) WITHOUT ROWID
        """)
        mark_migration(conn, "033_pdf_page_texts")

    if not migration_applied(conn, "034_conversation_title_pages"):
        executescript(conn, """
            CREATE INDEX IF NOT EXISTS idx_conversation_titles
                ON conversations(archived, updated_at DESC, id DESC);
            DROP INDEX IF EXISTS idx_conversations_updated;
        """)
        mark_migration(conn, "034_conversation_title_pages")

    execute(
        conn,
        "INSERT OR IGNORE INTO documents (id, path, display_name, content_hash, chunk_count, status, type) VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("core_memory", "Internal AI Memory", "Internal AI Memory", "none", 0, "ready", "memory"),
    )
    ensure_default_settings(conn, settings)


def ensure_chunks_fts(conn: sqlite3.Connection) -> None:
    executescript(conn, """
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            chunk_id UNINDEXED,
            doc_id UNINDEXED,
            text,
            tokenize = 'unicode61'
        );
    """)


def rebuild_chunks_fts(conn: sqlite3.Connection) -> None:
    ensure_chunks_fts(conn)
    with SQLITE_LOCK:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM chunks_fts")
        cursor.execute(
            """
            INSERT INTO chunks_fts (chunk_id, doc_id, text)
            SELECT id, doc_id, text FROM chunks
            """
        )
        conn.commit()


def upsert_chunk_fts(conn: sqlite3.Connection, chunk_id: str, doc_id: str, text: str) -> None:
    ensure_chunks_fts(conn)
    with SQLITE_LOCK:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (chunk_id,))
        cursor.execute("INSERT INTO chunks_fts (chunk_id, doc_id, text) VALUES (?, ?, ?)", (chunk_id, doc_id, text))
        conn.commit()


def ensure_default_settings(conn: sqlite3.Connection, settings: Settings) -> None:
    existing = fetchone(conn, "SELECT value FROM app_settings WHERE key = 'rag'")
    if existing:
        return
    defaults = RagSettings(**settings.rag_defaults.__dict__)
    execute(conn, "INSERT INTO app_settings (key, value) VALUES (?, ?)", ("rag", defaults.model_dump_json()))


def get_llama_server_settings(conn: sqlite3.Connection, settings: Settings) -> LlamaServerSettings:
    from .services import managed_chat

    row = fetchone(conn, "SELECT value FROM app_settings WHERE key = 'llama_server'")
    stored = json.loads(row["value"]) if row else {}
    if stored.get("managed") is False:
        return LlamaServerSettings(**stored)
    if stored.get("managed") or not settings.external_chat_configured:
        return managed_chat.defaults(settings, stored.get("managed_model", "qwen"))
    return LlamaServerSettings(
        server_url=settings.llama_server_url,
        model_name=settings.llama_server_model,
        context_tokens=settings.llama_server_context_tokens,
    )


def save_llama_server_settings(conn: sqlite3.Connection, server_settings: LlamaServerSettings) -> LlamaServerSettings:
    execute(
        conn,
        "INSERT INTO app_settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        ("llama_server", server_settings.model_dump_json()),
    )
    return server_settings


def get_rag_settings(conn: sqlite3.Connection) -> RagSettings:
    row = fetchone(conn, "SELECT value FROM app_settings WHERE key = 'rag'")
    if not row:
        return RagSettings()
    return RagSettings(**json.loads(row["value"]))


def save_rag_settings(conn: sqlite3.Connection, rag_settings: RagSettings) -> RagSettings:
    execute(
        conn,
        "INSERT INTO app_settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        ("rag", rag_settings.model_dump_json()),
    )
    return rag_settings


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {key: row[key] for key in row.keys()}


def get_document_tags(conn: sqlite3.Connection, doc_id: str) -> list[str]:
    rows = fetchall(conn, "SELECT tag FROM document_tags WHERE doc_id = ? ORDER BY tag", (doc_id,))
    return [row["tag"] for row in rows]


def document_payload(
    conn: sqlite3.Connection, row: sqlite3.Row, tags: list[str] | None = None, *, detail: bool = False,
) -> dict[str, Any]:
    display_name = row["display_name"] or os.path.basename(row["path"])
    warnings = import_warnings.from_record(row["parse_warnings"])
    return {
        "id": row["id"],
        "name": display_name if display_name != row["path"] else os.path.basename(row["path"]),
        "path": row["path"],
        "content_hash": row["content_hash"],
        "active_generation": row["active_generation"],
        "status": row["status"],
        "chunks": row["chunk_count"] or 0,
        "type": row["type"],
        "size_bytes": row["size_bytes"] or 0,
        "modified_at": row["modified_at"],
        "last_error": row["last_error"],
        "parse_warning_count": len(warnings),
        **({"parse_warnings": warnings[:import_warnings.PREVIEW_LIMIT]} if detail else {}),
        "last_indexed_at": row["last_indexed_at"],
        "embedding_model_id": row["embedding_model_id"] if "embedding_model_id" in row.keys() else None,
        "embedding_dim": row["embedding_dim"] if "embedding_dim" in row.keys() else None,
        "stale_embedding": bool(row["stale_embedding"]) if "stale_embedding" in row.keys() else False,
        "stale_reasons": _json_value(row["stale_reasons"], []) if "stale_reasons" in row.keys() else [],
        "extraction_mode": row["extraction_mode"] if "extraction_mode" in row.keys() else None,
        "last_retrieved_at": row["last_retrieved_at"] if "last_retrieved_at" in row.keys() else None,
        "retrieval_count": row["retrieval_count"] if "retrieval_count" in row.keys() else 0,
        "tags": tags if tags is not None else get_document_tags(conn, row["id"]),
    }


def list_document_payloads(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = fetchall(conn, "SELECT * FROM documents WHERE type = 'file' ORDER BY ingested_at DESC")
    tag_rows = fetchall(conn, "SELECT doc_id, tag FROM document_tags ORDER BY doc_id, tag")
    tags_by_document: dict[str, list[str]] = {}
    for tag_row in tag_rows:
        tags_by_document.setdefault(tag_row["doc_id"], []).append(tag_row["tag"])
    return [document_payload(conn, row, tags_by_document.get(row["id"], [])) for row in rows]


def get_document_payload(conn: sqlite3.Connection, doc_id: str, preview_limit: int = 20) -> dict[str, Any] | None:
    # Read warnings and preview rows from the same published generation.
    with SQLITE_LOCK:
        row = fetchone(conn, "SELECT * FROM documents WHERE id = ? AND type = 'file'", (doc_id,))
        if not row:
            return None
        tags = get_document_tags(conn, doc_id)
        chunks = fetchall(
            conn,
            """
            SELECT id, chunk_index, text, block_type, section_heading, heading_path,
                   page_number, page_end, block_index, bounding_box, token_count,
                   char_count, chunking_profile, embedding_status
            FROM chunks
            WHERE doc_id = ?
            ORDER BY chunk_index
            LIMIT ?
            """,
            (doc_id, preview_limit),
        )
    payload = document_payload(conn, row, tags, detail=True)
    payload["chunk_preview"] = [
        {
            "id": chunk["id"],
            "index": chunk["chunk_index"],
            "text": chunk["text"][:500],
            "block_type": chunk["block_type"],
            "section_heading": chunk["section_heading"],
            "heading_path": _json_value(chunk["heading_path"], []),
            "page_number": chunk["page_number"],
            "page_end": chunk["page_end"],
            "block_index": chunk["block_index"],
            "bounding_box": _json_value(chunk["bounding_box"], None),
            "token_count": chunk["token_count"],
            "char_count": chunk["char_count"],
            "chunking_profile": chunk["chunking_profile"],
            "embedding_status": chunk["embedding_status"],
        }
        for chunk in chunks
    ]
    return payload


def _json_value(value: str | None, default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return default


def active_vector_table_name(app_state=None) -> str:
    return getattr(app_state, "active_vector_table", ACTIVE_VECTOR_TABLE) if app_state is not None else ACTIVE_VECTOR_TABLE


def active_embedding_metadata(app_state=None) -> dict[str, int | str]:
    return {
        "embedding_model_id": getattr(app_state, "embedding_model_id", EMBEDDING_MODEL_ID) if app_state is not None else EMBEDDING_MODEL_ID,
        "embedding_dim": getattr(app_state, "embedding_dim", EMBEDDING_DIMENSION) if app_state is not None else EMBEDDING_DIMENSION,
    }


def create_reindex_run(
    conn: sqlite3.Connection, mode: str, total_documents: int, *, commit: bool = True,
) -> dict[str, Any]:
    import uuid

    now = int(time.time())
    run_id = str(uuid.uuid4())
    status = "completed" if total_documents == 0 else "queued"
    execute(
        conn,
        """
        INSERT INTO reindex_runs (id, mode, status, total_documents, created_at, updated_at, completed_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (run_id, mode, status, total_documents, now, now, now if total_documents == 0 else None),
        commit=commit,
    )
    return get_reindex_run(conn, run_id) or {}


def get_reindex_run(conn: sqlite3.Connection, run_id: str) -> dict[str, Any] | None:
    row = fetchone(conn, "SELECT * FROM reindex_runs WHERE id = ?", (run_id,))
    return row_to_dict(row)


def latest_reindex_run(conn: sqlite3.Connection) -> dict[str, Any] | None:
    row = fetchone(conn, "SELECT * FROM reindex_runs ORDER BY created_at DESC, rowid DESC LIMIT 1")
    return row_to_dict(row)


def refresh_reindex_run(conn: sqlite3.Connection, run_id: str) -> dict[str, Any] | None:
    run = get_reindex_run(conn, run_id)
    if not run:
        return None
    rows = fetchall(
        conn, "SELECT status, count(*) AS n FROM jobs WHERE reindex_run_id = ? GROUP BY status", (run_id,),
    )
    counts = dict.fromkeys(("queued", "running", "succeeded", "failed", "cancelled"), 0)
    counts.update({row["status"]: row["n"] for row in rows})
    processed = counts["succeeded"] + counts["failed"] + counts["cancelled"]
    total = int(run["total_documents"])
    terminal = processed >= total
    if terminal:
        status = "completed" if not counts["failed"] and not counts["cancelled"] else "completed_with_errors"
    elif counts["running"]:
        status = "running"
    else:
        status = "queued"
    now = int(time.time())
    execute(
        conn,
        """
        UPDATE reindex_runs
        SET status = ?, processed_documents = ?, succeeded_documents = ?, failed_documents = ?,
            cancelled_documents = ?, updated_at = ?, completed_at = ?
        WHERE id = ?
        """,
        (status, processed, counts["succeeded"], counts["failed"], counts["cancelled"], now, now if terminal else None, run_id),
    )
    return get_reindex_run(conn, run_id)


def create_conversation(conn: sqlite3.Connection, title: str | None = None) -> dict[str, Any]:
    import uuid

    now = int(time.time())
    conversation_id = str(uuid.uuid4())
    clean_title = (title or "New chat").strip()[:120] or "New chat"
    execute(
        conn,
        "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
        (conversation_id, clean_title, now, now),
    )
    return {"id": conversation_id, "title": clean_title, "created_at": now, "updated_at": now}


def list_conversations(
    conn: sqlite3.Connection,
    limit: int = 50,
    *,
    archived: bool = False,
    before: tuple[int, str] | None = None,
) -> list[dict[str, Any]]:
    # Timestamps use whole seconds. Seek by the full sort key, even if the
    # last chat on the previous page was deleted or moved to another list.
    query = "SELECT id, title, created_at, updated_at FROM conversations WHERE archived = ?"
    params = (int(archived),)
    if before is not None:
        query += " AND (updated_at, id) < (?, ?)"
        params += before
    query += " ORDER BY updated_at DESC, id DESC LIMIT ?"
    # The API reads one extra title to tell whether another page exists.
    rows = fetchall(conn, query, (*params, min(max(limit, 0), MAX_CONVERSATION_TITLES + 1)))
    return [row_to_dict(row) for row in rows]


def append_message(
    conn: sqlite3.Connection,
    conversation_id: str,
    role: str,
    content: str,
    *,
    model: str | None = None,
    settings: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
    commit: bool = True,
) -> dict[str, Any]:
    import uuid

    now = int(time.time())
    message_id = str(uuid.uuid4())
    execute(
        conn,
        """
        INSERT INTO messages (id, conversation_id, role, content, model, settings_json, meta_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            message_id,
            conversation_id,
            role,
            content,
            model,
            json.dumps(settings or {}, separators=(",", ":")),
            json.dumps(meta or {}, separators=(",", ":")),
            now,
        ),
        commit=commit,
    )
    execute(conn, "UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id), commit=commit)
    return {
        "id": message_id,
        "conversation_id": conversation_id,
        "role": role,
        "content": content,
        "model": model,
        "settings": settings or {},
        "meta": meta or {},
        "created_at": now,
    }


def save_message_sources(conn: sqlite3.Connection, message_id: str, sources: list[dict[str, Any]], *, commit: bool = True) -> None:
    with SQLITE_LOCK:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM message_sources WHERE message_id = ?", (message_id,))
        for rank, source in enumerate(sources, start=1):
            cursor.execute(
                "INSERT INTO message_sources (message_id, source_rank, source_json) VALUES (?, ?, ?)",
                (message_id, rank, json.dumps(source, ensure_ascii=False, separators=(",", ":"))),
            )
        if commit:
            conn.commit()


def get_conversation(
    conn: sqlite3.Connection,
    conversation_id: str,
    *,
    message_limit: int = 100,
    before: int | None = None,
) -> dict[str, Any] | None:
    conversation = fetchone(conn, "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ? AND archived = 0", (conversation_id,))
    if not conversation:
        return None
    message_limit = max(1, min(int(message_limit), 200))
    before_clause = "AND rowid < ?" if before is not None else ""
    params = (conversation_id, before, message_limit + 1) if before is not None else (conversation_id, message_limit + 1)
    message_rows = fetchall(
        conn,
        f"""
        SELECT rowid AS cursor_rowid, * FROM messages
        WHERE conversation_id = ? {before_clause}
        ORDER BY created_at DESC, rowid DESC
        LIMIT ?
        """,
        params,
    )
    has_more = len(message_rows) > message_limit
    message_rows = list(reversed(message_rows[:message_limit]))
    message_ids = [row["id"] for row in message_rows]
    source_rows = []
    if message_ids:
        placeholders = ",".join("?" for _ in message_ids)
        source_rows = fetchall(
            conn,
            f"""
            SELECT message_id, source_json, d.content_hash, d.status, d.stale_embedding
            FROM message_sources s
            LEFT JOIN documents d ON d.id = json_extract(s.source_json, '$.doc_id')
            WHERE message_id IN ({placeholders})
            ORDER BY message_id, source_rank
            """,
            tuple(message_ids),
        )
    sources_by_message: dict[str, list[dict[str, Any]]] = {}
    for source in source_rows:
        saved = json.loads(source["source_json"])
        if saved.get("document_version"):
            saved["version_status"] = (
                "unavailable" if source["status"] != "ready"
                else "changed" if source["stale_embedding"] or source["content_hash"] != saved["document_version"]
                else "current"
            )
        sources_by_message.setdefault(source["message_id"], []).append(saved)
    messages = []
    for row in message_rows:
        messages.append({
            "id": row["id"],
            "role": row["role"],
            "content": row["content"],
            "model": row["model"],
            "settings": json.loads(row["settings_json"] or "{}"),
            "meta": json.loads(row["meta_json"] or "{}"),
            "created_at": row["created_at"],
            "sources": sources_by_message.get(row["id"], []),
        })
    payload = row_to_dict(conversation)
    payload["messages"] = messages
    payload["has_more"] = has_more
    payload["next_before"] = message_rows[0]["cursor_rowid"] if has_more and message_rows else None
    return payload


def rename_conversation(conn: sqlite3.Connection, conversation_id: str, title: str) -> dict[str, Any] | None:
    clean_title = title.strip()[:120]
    if not clean_title:
        return None
    execute(conn, "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?", (clean_title, int(time.time()), conversation_id))
    return get_conversation(conn, conversation_id)


def archive_conversation(conn: sqlite3.Connection, conversation_id: str) -> None:
    execute(conn, "UPDATE conversations SET archived = 1, updated_at = ? WHERE id = ?", (int(time.time()), conversation_id))


def save_retrieval_trace(conn: sqlite3.Connection, trace: dict[str, Any], *, commit: bool = True) -> None:
    query_id = trace["query_id"]
    no_answer = trace.get("no_answer") or {}
    subqueries = trace.get("subqueries") or []
    model_stack = {key: trace.get(key) for key in (
        "embedding_model_id", "embedding_model_revision", "embedding_dimension",
        "reranker_model_id", "reranker_revision", "reranker_score_type",
        "reranker_precision", "reranker_llama_cpp_revision", "reranker_degraded",
    )}
    with SQLITE_LOCK:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM retrieval_candidates WHERE query_id = ?", (query_id,))
        cursor.execute("DELETE FROM retrieval_context WHERE query_id = ?", (query_id,))
        cursor.execute("DELETE FROM retrieval_latency WHERE query_id = ?", (query_id,))
        cursor.execute("DELETE FROM retrieval_queries WHERE id = ?", (query_id,))
        cursor.execute(
            """
            INSERT INTO retrieval_queries (
                id, raw_query, normalized_query, rewritten_query, retrieval_mode,
                created_at, subqueries_json, no_answer_json, ledger_json, table_execution_json, model_stack_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                query_id,
                trace.get("raw_query", ""),
                trace.get("normalized_query", ""),
                trace.get("rewritten_query"),
                trace.get("retrieval_mode", ""),
                int(trace.get("timestamp") or time.time()),
                json.dumps(subqueries, ensure_ascii=False, separators=(",", ":")),
                json.dumps(no_answer, ensure_ascii=False, separators=(",", ":")),
                json.dumps(trace.get("evidence_ledger") or {}, ensure_ascii=False, separators=(",", ":")),
                json.dumps(trace.get("table_execution") or {}, ensure_ascii=False, separators=(",", ":")),
                json.dumps(model_stack, ensure_ascii=False, separators=(",", ":")),
            ),
        )
        stage_map = {
            "vector": trace.get("vector_candidates", []),
            "bm25": trace.get("bm25_candidates", []),
            "fused": trace.get("fused_candidates", []),
            "reranked": trace.get("reranked_candidates", []),
            "unused": trace.get("unused_candidates", []),
        }
        for stage, candidates in stage_map.items():
            for rank, candidate in enumerate(candidates, start=1):
                cursor.execute(
                    """
                    INSERT INTO retrieval_candidates (
                        query_id, stage, rank, chunk_id, doc_id, source_filename, score,
                        vector_score, bm25_score, fusion_score, rerank_score, payload_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        query_id,
                        stage,
                        int(candidate.get("rank") or rank),
                        candidate.get("chunk_id") or candidate.get("id"),
                        candidate.get("doc_id"),
                        candidate.get("doc_name") or candidate.get("source_filename"),
                        candidate.get("score"),
                        candidate.get("vector_score"),
                        candidate.get("lexical_score") if candidate.get("lexical_score") is not None else candidate.get("bm25_score"),
                        candidate.get("fusion_score"),
                        candidate.get("rerank_score"),
                        json.dumps(candidate, ensure_ascii=False, separators=(",", ":")),
                    ),
                )
        for rank, item in enumerate(trace.get("final_context", []), start=1):
            cursor.execute(
                """
                INSERT INTO retrieval_context (query_id, rank, chunk_id, doc_id, source_id, context_text, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    query_id,
                    int(item.get("rank") or rank),
                    item.get("chunk_id"),
                    item.get("doc_id"),
                    item.get("source_id"),
                    item.get("text") or item.get("snippet"),
                    json.dumps(item, ensure_ascii=False, separators=(",", ":")),
                ),
            )
        latency = trace.get("latency") or {}
        cursor.execute(
            """
            INSERT INTO retrieval_latency (
                query_id, preprocessing_ms, rewrite_ms, vector_ms, bm25_ms, fusion_ms,
                rerank_ms, context_ms, generation_ms, total_ms, payload_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                query_id,
                latency.get("preprocessing_ms", 0),
                latency.get("rewrite_ms", 0),
                latency.get("vector_ms", 0),
                latency.get("bm25_ms", 0),
                latency.get("fusion_ms", 0),
                latency.get("rerank_ms", 0),
                latency.get("context_ms", 0),
                latency.get("generation_ms", 0),
                latency.get("total_ms", latency.get("retrieval_ms", 0)),
                json.dumps(latency, ensure_ascii=False, separators=(",", ":")),
            ),
        )
        if commit:
            conn.commit()


def list_retrieval_traces(conn: sqlite3.Connection, limit: int = 50) -> list[dict[str, Any]]:
    rows = fetchall(
        conn,
        """
        SELECT retrieval_queries.*, retrieval_latency.total_ms
        FROM retrieval_queries
        LEFT JOIN retrieval_latency ON retrieval_latency.query_id = retrieval_queries.id
        ORDER BY retrieval_queries.created_at DESC
        LIMIT ?
        """,
        (limit,),
    )
    return [
        {
            "query_id": row["id"],
            "raw_query": row["raw_query"],
            "normalized_query": row["normalized_query"],
            "retrieval_mode": row["retrieval_mode"],
            "created_at": row["created_at"],
            "total_ms": row["total_ms"],
            "no_answer": json.loads(row["no_answer_json"] or "{}"),
        }
        for row in rows
    ]


def get_retrieval_trace(conn: sqlite3.Connection, query_id: str) -> dict[str, Any] | None:
    row = fetchone(conn, "SELECT * FROM retrieval_queries WHERE id = ?", (query_id,))
    if not row:
        return None
    candidate_rows = fetchall(conn, "SELECT stage, payload_json FROM retrieval_candidates WHERE query_id = ? ORDER BY stage, rank", (query_id,))
    context_rows = fetchall(conn, "SELECT payload_json FROM retrieval_context WHERE query_id = ? ORDER BY rank", (query_id,))
    latency = fetchone(conn, "SELECT payload_json FROM retrieval_latency WHERE query_id = ?", (query_id,))
    candidates: dict[str, list[dict[str, Any]]] = {"vector": [], "bm25": [], "fused": [], "reranked": [], "unused": []}
    for candidate in candidate_rows:
        candidates.setdefault(candidate["stage"], []).append(json.loads(candidate["payload_json"]))
    return {
        "query_id": row["id"],
        "raw_query": row["raw_query"],
        "normalized_query": row["normalized_query"],
        "rewritten_query": row["rewritten_query"],
        "retrieval_mode": row["retrieval_mode"],
        "created_at": row["created_at"],
        "subqueries": json.loads(row["subqueries_json"] or "[]"),
        "no_answer": json.loads(row["no_answer_json"] or "{}"),
        "evidence_ledger": json.loads(row["ledger_json"] or "{}") if "ledger_json" in row.keys() else {},
        "table_execution": json.loads(row["table_execution_json"] or "{}") if "table_execution_json" in row.keys() else {},
        "model_stack": json.loads(row["model_stack_json"] or "{}") if "model_stack_json" in row.keys() else {},
        "latency": json.loads(latency["payload_json"] or "{}") if latency else {},
        "candidates": candidates,
        "final_context": [json.loads(item["payload_json"]) for item in context_rows],
    }


def save_answer_record(conn: sqlite3.Connection, payload: dict[str, Any], *, commit: bool = True) -> None:
    answer_id = payload["id"]
    with SQLITE_LOCK:
        cursor = conn.cursor()
        query_id = payload.get("query_id")
        if query_id:
            query_exists = cursor.execute(
                "SELECT 1 FROM retrieval_queries WHERE id = ?",
                (query_id,),
            ).fetchone()
            if query_exists is None:
                # Retrieval is optional. A caller can legitimately persist an
                # answer without a retrieval query, and older callers may
                # carry a stale diagnostic id. Do not let either case violate
                # the answer_records foreign key and discard the answer.
                query_id = None
        cursor.execute(
            """
            INSERT OR REPLACE INTO answer_records (
                id, query_id, conversation_id, message_id, answer_text, confidence,
                support_status, created_at, meta_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                answer_id,
                query_id,
                payload.get("conversation_id"),
                payload.get("message_id"),
                payload.get("answer_text", ""),
                payload.get("confidence"),
                payload.get("support_status"),
                int(payload.get("created_at") or time.time()),
                json.dumps(payload.get("meta", {}), ensure_ascii=False, separators=(",", ":")),
            ),
        )
        cursor.execute("DELETE FROM answer_citations WHERE answer_id = ?", (answer_id,))
        for citation in payload.get("citations", []):
            cursor.execute(
                """
                INSERT INTO answer_citations (answer_id, chunk_id, source_id, support_status, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    answer_id,
                    citation.get("chunk_id"),
                    citation.get("source_id"),
                    citation.get("status"),
                    json.dumps(citation, ensure_ascii=False, separators=(",", ":")),
                ),
            )
        if commit:
            conn.commit()


def save_completed_answer(
    conn: sqlite3.Connection,
    conversation_id: str,
    content: str,
    *,
    model: str,
    settings: dict[str, Any],
    meta: dict[str, Any],
    sources: list[dict[str, Any]],
    record: dict[str, Any],
    memory_prompt: str | None = None,
    fork=None,
) -> dict[str, Any]:
    """Commit an assistant message and all of its evidence as one unit."""
    from . import chat_store

    with SQLITE_LOCK:
        try:
            if fork is not None:
                chat_store.fork_history(conn, fork, conversation_id)
            if not conn.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND archived = 0", (conversation_id,),
            ).fetchone():
                raise ValueError("The conversation was closed while generating a response.")
            if settings.get("trace_persistence") and meta.get("trace"):
                save_retrieval_trace(conn, meta["trace"], commit=False)
                conn.execute("""
                    DELETE FROM retrieval_queries WHERE id IN (
                        SELECT id FROM retrieval_queries ORDER BY created_at DESC, rowid DESC LIMIT -1 OFFSET 200
                    )
                """)
            message = append_message(
                conn, conversation_id, "assistant", content,
                model=model, settings=settings, meta=chat_store.compact_meta(meta), commit=False,
            )
            save_message_sources(conn, message["id"], sources, commit=False)
            save_answer_record(
                conn,
                {**record, "id": message["id"], "message_id": message["id"], "conversation_id": conversation_id,
                 "meta": {"support_status": record.get("support_status")}},
                commit=False,
            )
            if memory_prompt is not None:
                conn.execute(
                    "INSERT INTO memory_jobs (message_id, conversation_id, prompt) VALUES (?, ?, ?)",
                    (message["id"], conversation_id, memory_prompt),
                )
            conn.commit()
            return message
        except BaseException:
            conn.rollback()
            raise


def save_eval_run(conn: sqlite3.Connection, payload: dict[str, Any]) -> None:
    """Persist one immutable evaluation run and its case-level evidence."""

    with SQLITE_LOCK:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO eval_runs (
                id, pipeline, top_k, created_at, aggregate_json, meta_json
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                payload["id"],
                payload["pipeline"],
                payload["top_k"],
                payload["created_at"],
                json.dumps(payload.get("aggregate", {}), ensure_ascii=False, separators=(",", ":")),
                json.dumps(payload.get("meta", {}), ensure_ascii=False, separators=(",", ":")),
            ),
        )
        cursor.execute("DELETE FROM eval_results WHERE run_id = ?", (payload["id"],))
        for result in payload.get("results", []):
            cursor.execute(
                """
                INSERT INTO eval_results (
                    run_id, eval_id, question, metrics_json, case_json, answer_json
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["id"],
                    result["eval_id"],
                    result.get("question", ""),
                    json.dumps(result.get("metrics", {}), ensure_ascii=False, separators=(",", ":")),
                    json.dumps(result.get("case", {}), ensure_ascii=False, separators=(",", ":")),
                    json.dumps(result.get("answer"), ensure_ascii=False) if result.get("answer") is not None else None,
                ),
            )
        conn.commit()


def list_eval_runs(conn: sqlite3.Connection, limit: int = 50) -> list[dict[str, Any]]:
    rows = fetchall(conn, "SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT ?", (limit,))
    return [
        {
            "id": row["id"],
            "pipeline": row["pipeline"],
            "top_k": row["top_k"],
            "created_at": row["created_at"],
            "aggregate": json.loads(row["aggregate_json"] or "{}"),
            "meta": json.loads(row["meta_json"] or "{}"),
        }
        for row in rows
    ]


def get_eval_run(conn: sqlite3.Connection, run_id: str) -> dict[str, Any] | None:
    row = fetchone(conn, "SELECT * FROM eval_runs WHERE id = ?", (run_id,))
    if not row:
        return None
    result_rows = fetchall(conn, "SELECT * FROM eval_results WHERE run_id = ? ORDER BY id", (run_id,))
    return {
        "id": row["id"],
        "pipeline": row["pipeline"],
        "top_k": row["top_k"],
        "created_at": row["created_at"],
        "aggregate": json.loads(row["aggregate_json"] or "{}"),
        "meta": json.loads(row["meta_json"] or "{}"),
        "results": [
            {
                "eval_id": item["eval_id"],
                "question": item["question"],
                "metrics": json.loads(item["metrics_json"] or "{}"),
                "case": json.loads(item["case_json"] or "{}"),
                "answer": json.loads(item["answer_json"]) if item["answer_json"] else None,
            }
            for item in result_rows
        ],
    }
