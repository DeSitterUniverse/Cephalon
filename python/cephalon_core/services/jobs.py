"""Durable, single-worker imports with retryable per-file checkpoints."""

import asyncio
import logging
import os
import threading
import time
import uuid

from .. import storage
from ..events import EventBus
from .documents import collect_obsidian_files, collect_supported_files
from .ingestion import process_single_file, refresh_document_staleness


LOG = logging.getLogger(__name__)
INSERT_JOB = """
    INSERT INTO jobs (id, kind, path, status, stage, created_at, updated_at, target_doc_id, force_text, reindex_run_id)
    VALUES (?, ?, ?, 'queued', 'queued', ?, ?, ?, ?, ?)
"""


class JobManager:
    def __init__(self, app_state, event_bus: EventBus) -> None:
        self.app_state = app_state
        self.conn = app_state.sqlite
        self.event_bus = event_bus
        # SQLite owns the queue. Only a wake-up needs to be kept in memory,
        # even for large libraries or retries of previously queued jobs.
        self.queue: asyncio.Queue[None] = asyncio.Queue(maxsize=1)
        self.worker_task: asyncio.Task | None = None
        self.running = False
        self._active: str | None = None
        self._abort = threading.Event()

    def _wake(self) -> None:
        if self.queue.empty():
            self.queue.put_nowait(None)

    async def start(self) -> None:
        if self.running:
            return
        if self.recover_interrupted_jobs():
            self._wake()
        self.running = True
        self.worker_task = asyncio.create_task(self._worker())

    async def stop(self) -> None:
        if self.worker_task:
            # The database must stay open while any publication thread exits.
            self.running = False
            self._abort.set()
            self._wake()
            await self.worker_task
            self.worker_task = None
            if not self.queue.empty():
                self.queue.get_nowait()
                self.queue.task_done()

    async def _notify(self, event: str, payload: dict, job_id: str) -> None:
        try:
            await self.event_bus.publish(event, payload, job_id)
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise
            LOG.warning("Subscriber cancelled %s notification on job %s", event, job_id)
        except Exception:
            LOG.exception("Notification failed for %s event on job %s", event, job_id)

    async def enqueue_ingest(
        self, path: str, kind: str = "ingest", *, target_doc_id: str | None = None,
        force_text: bool = False, reindex_run_id: str | None = None,
    ) -> dict:
        now, job_id = int(time.time()), str(uuid.uuid4())
        storage.execute(self.conn, INSERT_JOB, (job_id, kind, path, now, now, target_doc_id, int(force_text), reindex_run_id))
        job = self.get_job(job_id)
        self._wake()
        await self._notify("job", job, job_id)
        return job

    async def enqueue_reindex(self, *, stale_only: bool) -> dict:
        run, ids = await asyncio.to_thread(self._create_reindex, stale_only)
        self.app_state.reindex_required = bool(ids)
        if ids:
            self._wake()
            await self._notify("job", self.get_job(ids[0]), ids[0])
        return {"status": run["status"], "run_id": run["id"], "mode": run["mode"], "total": len(ids), "job_ids": ids}

    def _create_reindex(self, stale_only: bool) -> tuple[dict, list[str]]:
        refresh_document_staleness(self.app_state, force_hash=True)
        # Publish the run and its complete work list together. A crash halfway
        # through enqueueing must not leave progress waiting for missing jobs.
        with storage.SQLITE_LOCK, self.conn:
            rows = self.conn.execute("""
                SELECT id, path, extraction_mode FROM documents
                WHERE type = 'file' AND (status = 'ready' OR chunk_count > 0) AND (? = 0 OR stale_embedding = 1)
                ORDER BY display_name, path
            """, (stale_only,)).fetchall()
            run = storage.create_reindex_run(self.conn, "stale" if stale_only else "full", len(rows), commit=False)
            now = int(time.time())
            ids = [str(uuid.uuid4()) for _ in rows]
            self.conn.executemany(INSERT_JOB, (
                (job_id, "reindex", row["path"], now, now, row["id"], row["extraction_mode"] == "text", run["id"])
                for job_id, row in zip(ids, rows, strict=True)
            ))
        return run, ids

    def recover_interrupted_jobs(self) -> list[str]:
        with storage.SQLITE_LOCK, self.conn:
            self.conn.execute("UPDATE job_files SET status = 'queued' WHERE status = 'running'")
            self.conn.execute("""
                UPDATE jobs SET status = 'failed', stage = 'failed', error = 'Job interrupted by backend restart.',
                                current_file = NULL, updated_at = ? WHERE status = 'running'
            """, (int(time.time()),))
            runs = self.conn.execute("SELECT id FROM reindex_runs WHERE status IN ('queued', 'running')").fetchall()
        for run in runs:
            storage.refresh_reindex_run(self.conn, run["id"])
        rows = storage.fetchall(self.conn, "SELECT id FROM jobs WHERE status = 'queued' ORDER BY created_at, rowid")
        return [row["id"] for row in rows]

    async def cancel_job(self, job_id: str) -> dict:
        if self._active == job_id:
            # Signal the pre-commit check before waiting for SQLite's lock.
            self._abort.set()
        with storage.SQLITE_LOCK, self.conn:
            job = self.get_job(job_id)
            if job["status"] not in {"queued", "running"}:
                return job
            self.conn.execute("UPDATE job_files SET status = 'queued' WHERE job_id = ? AND status = 'running'", (job_id,))
            self.conn.execute("""
                UPDATE jobs SET status = 'cancelled', stage = 'cancelled', current_file = NULL,
                                error = NULL, updated_at = ? WHERE id = ?
            """, (int(time.time()), job_id))
        return await self._status_changed(job_id)

    async def retry_job(self, job_id: str) -> dict:
        with storage.SQLITE_LOCK, self.conn:
            job = self.get_job(job_id)
            if self._active == job_id:
                raise ValueError("The previous attempt is still running. Retry when it stops.")
            if job["status"] not in {"failed", "cancelled"}:
                raise ValueError("Only failed or cancelled jobs can be retried.")
            self.conn.execute("""
                UPDATE job_files SET status = 'queued', error = NULL, doc_id = NULL
                WHERE job_id = ? AND status IN ('failed', 'running')
            """, (job_id,))
            self.conn.execute("""
                UPDATE jobs SET status = 'queued', stage = 'queued', stage_progress = 0, current_file = NULL,
                    processed_files = (SELECT COUNT(*) FROM job_files WHERE job_id = jobs.id AND status IN ('ready', 'skipped')),
                    skipped_files = (SELECT COUNT(*) FROM job_files WHERE job_id = jobs.id AND status = 'skipped'),
                    error = NULL, updated_at = ? WHERE id = ?
            """, (int(time.time()), job_id))
        self._wake()
        return await self._status_changed(job_id)

    def list_jobs(self) -> list[dict]:
        return [dict(row) for row in storage.fetchall(self.conn, "SELECT * FROM jobs ORDER BY created_at DESC, rowid DESC LIMIT 100")]

    def get_job(self, job_id: str) -> dict:
        row = storage.fetchone(self.conn, "SELECT * FROM jobs WHERE id = ?", (job_id,))
        if not row:
            raise KeyError(job_id)
        return dict(row)

    def list_files(self, job_id: str, *, status: str | None = None, offset: int = 0, limit: int = 100) -> dict:
        with storage.SQLITE_LOCK:
            self.get_job(job_id)
            where = "job_id = ? AND (? IS NULL OR status = ?)"
            params = (job_id, status, status)
            total = self.conn.execute(f"SELECT COUNT(*) FROM job_files WHERE {where}", params).fetchone()[0]
            rows = self.conn.execute(
                f"SELECT position, path, status, error, doc_id FROM job_files WHERE {where} ORDER BY position LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
        return {"job_id": job_id, "total": total, "offset": offset, "limit": limit, "files": [dict(row) for row in rows]}

    async def _worker(self) -> None:
        while self.running:
            await self.queue.get()
            try:
                while self.running:
                    row = storage.fetchone(self.conn, "SELECT id FROM jobs WHERE status = 'queued' ORDER BY created_at, rowid LIMIT 1")
                    if row is None:
                        break
                    await self._run_job(row["id"])
            finally:
                self.queue.task_done()

    async def _run_job(self, job_id: str) -> None:
        claimed = storage.execute(self.conn, """
            UPDATE jobs SET status = 'running', stage = 'scanning', updated_at = ?
            WHERE id = ? AND status = 'queued'
        """, (int(time.time()), job_id))
        if not claimed.rowcount:
            return
        self._active = job_id
        self._abort = threading.Event()
        try:
            job = await self._status_changed(job_id)
            if not self._abort.is_set():
                await self._process_files(job)
        except Exception as exc:
            LOG.exception("Import job %s interrupted", job_id)
            await self._finish(job_id, str(exc) or type(exc).__name__)
        finally:
            self._active = None
            if self._abort.is_set():
                # Shutdown interrupts a running attempt. A user cancellation
                # already changed its status and cannot be overwritten here.
                await self._finish(job_id, "Job interrupted during shutdown.")

    def _files(self, job: dict) -> list:
        rows = storage.fetchall(self.conn, "SELECT * FROM job_files WHERE job_id = ? ORDER BY position", (job["id"],))
        if rows:
            return rows
        if job["kind"] == "reindex":
            paths = [job["path"]]
        elif job["kind"] == "obsidian":
            paths = collect_obsidian_files(job["path"])
        else:
            paths = collect_supported_files(job["path"], force_text=bool(job["force_text"]))
        with storage.SQLITE_LOCK, self.conn:
            if self._abort.is_set():
                return []
            self.conn.executemany(
                "INSERT INTO job_files(job_id, position, path) VALUES (?, ?, ?)",
                ((job["id"], i, path) for i, path in enumerate(paths)),
            )
            self.conn.execute("UPDATE jobs SET total_files = ? WHERE id = ?", (len(paths), job["id"]))
        return [{"path": path, "position": i, "status": "queued"} for i, path in enumerate(paths)]

    async def _process_files(self, job: dict) -> None:
        job_id = job["id"]
        files = await asyncio.to_thread(self._files, job)
        if not files:
            await self._finish(job_id, "No supported files found.")
            return
        settings = storage.get_rag_settings(self.conn)
        failures = []

        async def report_progress(stage: str, percent: int) -> None:
            if stage == "complete":
                return  # Only report completion after recording the file outcome.
            if not self._abort.is_set():
                storage.execute(self.conn, """
                    UPDATE jobs SET stage = ?, stage_progress = ?, updated_at = ? WHERE id = ? AND status = 'running'
                """, (stage, percent, int(time.time()), job_id))
                await self._notify("job", self.get_job(job_id), job_id)
            if self._abort.is_set():
                raise RuntimeError("Import interrupted.")

        for item in files:
            if self._abort.is_set():
                return
            if item["status"] in ("ready", "skipped"):
                continue
            path, position = item["path"], item["position"]
            with storage.SQLITE_LOCK, self.conn:
                self.conn.execute("UPDATE job_files SET status = 'running' WHERE job_id = ? AND position = ?", (job_id, position))
                self.conn.execute("""
                    UPDATE jobs SET current_file = ?, stage = 'reading', stage_progress = 0 WHERE id = ? AND status = 'running'
                """, (path, job_id))
            try:
                result = await process_single_file(
                    self.app_state, path, settings, force_text=bool(job["force_text"]) or job["kind"] == "obsidian",
                    existing_doc_id=job["target_doc_id"] if job["kind"] == "reindex" else None,
                    progress=report_progress, cancelled=self._abort.is_set,
                )
            except Exception as exc:
                result = {"path": path, "status": "failed", "error": str(exc) or type(exc).__name__}
            if self._abort.is_set():
                return
            outcome = result["status"]
            if outcome == "failed" and len(failures) < 3:
                failures.append(f"{os.path.basename(path)}: {result.get('error', 'failed')}")
            with storage.SQLITE_LOCK, self.conn:
                self.conn.execute("""
                    UPDATE job_files SET status = ?, error = ?, doc_id = ? WHERE job_id = ? AND position = ?
                """, (outcome, result.get("error"), result.get("doc_id") if outcome != "failed" else None, job_id, position))
                self.conn.execute("""
                    UPDATE jobs SET processed_files = processed_files + 1, skipped_files = skipped_files + ?
                    WHERE id = ? AND status = 'running'
                """, (outcome == "skipped", job_id))
            await self._notify("document", result, job_id)
        await self._finish(job_id, "; ".join(failures) or None)

    async def _finish(self, job_id: str, error: str | None) -> None:
        with storage.SQLITE_LOCK, self.conn:
            changed = self.conn.execute("""
                UPDATE jobs SET status = ?, stage = ?, stage_progress = 100, current_file = NULL, error = ?, updated_at = ?
                WHERE id = ? AND status = 'running'
            """, ("failed" if error else "succeeded", "failed" if error else "complete", error, int(time.time()), job_id))
            if changed.rowcount and error:
                self.conn.execute("""
                    UPDATE job_files SET status = 'failed', error = ? WHERE job_id = ? AND status = 'running'
                """, (error, job_id))
        if changed.rowcount:
            await self._status_changed(job_id)

    async def _status_changed(self, job_id: str) -> dict:
        job = self.get_job(job_id)
        run_id = job["reindex_run_id"]
        run = storage.refresh_reindex_run(self.conn, run_id) if run_id else None
        if job["kind"] == "reindex" and job["status"] not in {"queued", "running"} and (not run or run["completed_at"]):
            self.app_state.reindex_required = bool(storage.fetchone(
                self.conn, "SELECT 1 FROM documents WHERE type = 'file' AND stale_embedding = 1 LIMIT 1",
            ))
        await self._notify("job", job, job_id)
        return job
