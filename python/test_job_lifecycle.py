"""Exercise the queue through its API and a real worker without starting a model."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

from fastapi import HTTPException
import pytest

from cephalon_core import storage
from cephalon_core.config import EMBEDDING_DIMENSION, Settings
from cephalon_core.events import EventBus
from cephalon_core.routes import jobs as api
from cephalon_core.services import embedding_runtime, jobs


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("CEPHALON_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CEPHALON_METRICS_DIR", str(tmp_path / "metrics"))
    settings = Settings()
    state = SimpleNamespace(
        settings=settings, sqlite=storage.connect_sqlite(settings), lance=storage.connect_lance(settings), embedder=True,
    )
    monkeypatch.setattr(embedding_runtime, "embed", lambda _, role, texts: [[1.0] * EMBEDDING_DIMENSION for _ in texts])
    yield state
    state.sqlite.close()


def connect(library, bus=None):
    manager = jobs.JobManager(library, bus or EventBus(library.sqlite))
    library.job_manager = manager
    return manager, SimpleNamespace(app=SimpleNamespace(state=library))


async def idle(manager):
    await asyncio.wait_for(manager.queue.join(), timeout=15)


@pytest.mark.parametrize("stage", ["scanning", "extracting", "chunking", "embedding", "persisting", "publishing"])
def test_cancel_during_final_file_is_terminal_and_retry_waits_for_exit(library, tmp_path, stage):
    path = tmp_path / "final.md"
    path.write_text("A document that must not be published.", encoding="utf-8")

    async def run():
        paused = asyncio.Event()
        release = asyncio.Event()

        class PauseAtStage(EventBus):
            async def publish(self, event_type, payload, job_id):
                if event_type == "job" and payload["stage"] == stage:
                    paused.set()
                    await release.wait()

        manager, request = connect(library, PauseAtStage())
        await manager.start()
        try:
            job_id = (await manager.enqueue_ingest(str(path)))["id"]
            await asyncio.wait_for(paused.wait(), timeout=15)
            assert (await api.cancel_job(request, job_id))["status"] == "cancelled"
            with pytest.raises(HTTPException) as conflict:
                await api.retry_job(request, job_id)
            assert conflict.value.status_code == 409
            release.set()
            await idle(manager)
            result = manager.get_job(job_id)
            assert result["status"] == result["stage"] == "cancelled"
            assert not result["current_file"] and not result["processed_files"]
            assert not storage.fetchall(library.sqlite, "SELECT * FROM documents WHERE type = 'file'")
            assert not storage.fetchall(library.sqlite, "SELECT * FROM index_publications")
            assert (await api.retry_job(request, job_id))["status"] == "queued"
            await idle(manager)
            assert manager.get_job(job_id)["status"] == "succeeded"
            assert len(storage.fetchall(library.sqlite, "SELECT * FROM documents WHERE type = 'file'")) == 1
        finally:
            release.set()
            await manager.stop()

    asyncio.run(run())


def test_cancel_after_document_notification_cannot_be_overwritten_by_success(library, tmp_path):
    path = tmp_path / "file.md"
    path.write_text("Document already committed before notification.", encoding="utf-8")

    class CancelAfterCommit(EventBus):
        async def publish(self, event_type, payload, job_id):
            if event_type == "document":
                await library.job_manager.cancel_job(job_id)

    async def run():
        manager, _ = connect(library, CancelAfterCommit())
        await manager.start()
        try:
            job = await manager.enqueue_ingest(str(path))
            await idle(manager)
            assert manager.get_job(job["id"])["status"] == "cancelled"
            assert manager.list_files(job["id"])["files"][0]["status"] == "ready"
            retry = await manager.retry_job(job["id"])
            assert retry["processed_files"] == 1
            await idle(manager)
            assert manager.get_job(job["id"])["status"] == "succeeded"
        finally:
            await manager.stop()

    asyncio.run(run())


def test_checkpointed_folder_retry_after_restart_resumes_only_unfinished_files(library, tmp_path, monkeypatch):
    folder = tmp_path / "folder"
    folder.mkdir()
    for name in ("a", "b", "c", "d"):
        (folder / f"{name}.md").write_text(name, encoding="utf-8")
    attempts = []

    async def ingest(_state, path, _settings, **kwargs):
        name = Path(path).stem
        attempts.append(name)
        if name == "b" and attempts.count(name) == 1:
            raise OSError("Permission denied")
        if name == "c" and attempts.count(name) == 1:
            return {"status": "failed", "error": "Unreadable PDF"}
        return {"status": "skipped" if name == "d" else "ready", "doc_id": name}

    monkeypatch.setattr(jobs, "process_single_file", ingest)

    async def run():
        manager, request = connect(library)
        await manager.start()
        job_id = (await manager.enqueue_ingest(str(folder)))["id"]
        await idle(manager)
        await manager.stop()
        assert manager.get_job(job_id)["status"] == "failed"
        assert attempts == list("abcd")
        page = api.job_files(request, job_id, status="failed", offset=1, limit=1)
        assert page["total"] == 2 and page["files"][0]["error"] == "Unreadable PDF"
        assert page["files"][0]["position"] == 2
        assert "Permission denied" in manager.get_job(job_id)["error"]
        (folder / "new.md").write_text("Outside the original snapshot.", encoding="utf-8")
        library.sqlite.close()
        library.sqlite = storage.connect_sqlite(library.settings)
        manager, request = connect(library)
        await manager.start()
        try:
            retry = await api.retry_job(request, job_id)
            assert retry["processed_files"] == 2 and retry["skipped_files"] == 1
            await idle(manager)
            result = manager.get_job(job_id)
            assert result["status"] == "succeeded" and result["error"] is None
            assert result["processed_files"] == result["total_files"] == 4 and result["skipped_files"] == 1
            assert attempts == list("abcdbc")
            assert manager.list_files(job_id, status="failed")["total"] == 0
            with pytest.raises(HTTPException) as unknown:
                await api.retry_job(request, "missing")
            assert unknown.value.status_code == 404
            with pytest.raises(HTTPException) as done:
                await api.retry_job(request, job_id)
            assert done.value.status_code == 409
        finally:
            await manager.stop()

    asyncio.run(run())


def test_worker_survives_discovery_and_event_failures_and_drains_durable_queue(library, tmp_path, monkeypatch):
    path = tmp_path / "entry.md"
    path.write_text("Actual file.", encoding="utf-8")
    original_scan = jobs.collect_supported_files

    def scan(path, **kwargs):
        if path == "unreadable":
            raise OSError("Folder temporarily unavailable")
        return original_scan(path, **kwargs)

    class BrokenObserver(EventBus):
        async def publish(self, *_args):
            raise OSError("Event recording failed")

    monkeypatch.setattr(jobs, "collect_supported_files", scan)

    async def run():
        manager, request = connect(library, BrokenObserver())
        failed = await manager.enqueue_ingest("unreadable")
        success = await manager.enqueue_ingest(str(path))
        assert manager.queue.qsize() == 1
        await api.cancel_job(request, success["id"])
        await api.retry_job(request, success["id"])
        await manager.start()
        try:
            await idle(manager)
            assert manager.get_job(failed["id"])["status"] == "failed"
            assert manager.get_job(success["id"])["status"] == "succeeded"
            checked = await manager.enqueue_ingest(str(path))
            await idle(manager)
            assert manager.get_job(checked["id"])["skipped_files"] == 1
            assert (await api.cancel_job(request, checked["id"]))["status"] == "succeeded"
        finally:
            await manager.stop()

    asyncio.run(run())


def test_interrupted_reindex_is_retryable_and_progress_reconciles_once_per_run(library, tmp_path, monkeypatch):
    path = tmp_path / "paper.md"
    path.write_text("A library document.", encoding="utf-8")
    manager, request = connect(library)
    refresh = jobs.refresh_document_staleness
    scans = []

    def counted(*args, **kwargs):
        scans.append(kwargs["force_hash"])
        return refresh(*args, **kwargs)

    monkeypatch.setattr(jobs, "refresh_document_staleness", counted)

    async def run():
        await manager.start()
        await manager.enqueue_ingest(str(path))
        await idle(manager)
        await manager.stop()
        path.write_text("Changed content.", encoding="utf-8")
        run = await api.reindex_stale(request)
        assert run["total"] == 1
        job_id = run["job_ids"][0]
        storage.execute(library.sqlite, "UPDATE jobs SET status = 'running' WHERE id = ?", (job_id,))
        restarted, resumed_request = connect(library)
        await restarted.start()
        try:
            progress = api.reindex_progress(resumed_request)
            assert progress["status"] == "completed_with_errors" and progress["failed"] == 1
            assert "interrupted" in restarted.get_job(job_id)["error"]
            await api.retry_job(resumed_request, job_id)
            await idle(restarted)
            progress = api.reindex_progress(resumed_request)
            assert progress["status"] == "completed" and progress["succeeded"] == 1
            assert not progress["stale_document_count"] and not progress["reindex_required"]
            assert scans == [True]
        finally:
            await restarted.stop()

    asyncio.run(run())


def test_shutdown_waits_for_active_file_and_leaves_queued_work_for_restart(library, tmp_path, monkeypatch):
    path = tmp_path / "paper.md"
    path.write_text("Resume after shutdown.", encoding="utf-8")

    async def run():
        started = asyncio.Event()

        async def paused(_state, _path, _settings, *, cancelled, **kwargs):
            started.set()
            while not cancelled():
                await asyncio.sleep(0)
            return {"status": "failed", "error": "Interrupted"}

        manager, _ = connect(library)
        with monkeypatch.context() as patch:
            patch.setattr(jobs, "process_single_file", paused)
            await manager.start()
            current = (await manager.enqueue_ingest(str(path)))["id"]
            pending = (await manager.enqueue_ingest(str(path)))["id"]
            await asyncio.wait_for(started.wait(), timeout=5)
            await asyncio.wait_for(manager.stop(), timeout=5)
            await idle(manager)
        assert manager.get_job(current)["status"] == "failed"
        assert manager.get_job(pending)["status"] == "queued"
        restarted, _ = connect(library)
        await restarted.start()
        try:
            await idle(restarted)
            assert restarted.get_job(pending)["status"] == "succeeded"
            await restarted.retry_job(current)
            await idle(restarted)
            assert restarted.get_job(current)["skipped_files"] == 1
        finally:
            await restarted.stop()

    asyncio.run(run())
