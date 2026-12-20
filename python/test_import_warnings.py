"""Offline OCR diagnostics and warnings through the library and import APIs."""

from contextlib import asynccontextmanager
import json
from pathlib import Path
import time
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pypdf import PdfWriter
import pytest

from cephalon_core import storage
from cephalon_core.config import EMBEDDING_DIMENSION, Settings
from cephalon_core.events import EventBus
from cephalon_core.routes import router
from cephalon_core.schemas import LlamaServerSettings
from cephalon_core.services import embedding_runtime, jobs


@pytest.fixture
def client(tmp_path, monkeypatch):
    for key in ("DATA", "MODEL", "METRICS"):
        monkeypatch.setenv(f"CEPHALON_{key}_DIR", str(tmp_path / key))
    monkeypatch.delenv("CEPHALON_OCR", raising=False)
    monkeypatch.delenv("CEPHALON_TESSERACT_BIN", raising=False)
    monkeypatch.setattr(embedding_runtime, "embed", lambda state, role, texts: [
        [1.0] + [0.0] * (EMBEDDING_DIMENSION - 1) for _ in texts
    ])

    @asynccontextmanager
    async def lifespan(app):
        state = app.state
        state.settings = Settings()
        state.startup_error = None
        state.llama_server_settings = LlamaServerSettings(managed=True)
        state.sqlite = storage.connect_sqlite(state.settings)
        state.lance = storage.connect_lance(state.settings)
        state.embedder = True
        state.event_bus = EventBus(state.sqlite)
        state.job_manager = jobs.JobManager(state, state.event_bus)
        await state.job_manager.start()
        try:
            yield
        finally:
            await state.job_manager.stop()
            state.sqlite.close()

    app = FastAPI(lifespan=lifespan)
    app.include_router(router)
    with TestClient(app) as api:
        yield api


def test_ocr_health_discovers_configuration_without_running_or_disclosing_a_binary(client, tmp_path, monkeypatch):
    binary = tmp_path / "private-engine-name.exe"
    monkeypatch.setenv("CEPHALON_TESSERACT_BIN", str(binary))

    def health():
        response = client.get("/health").raise_for_status()
        assert binary.name not in response.text
        assert response.json()["status"] == "ok"
        return response.json()["ocr"]

    assert health() == {"status": "disabled", "max_pages": 64, "message": None}
    monkeypatch.setenv("CEPHALON_OCR", "1")
    unavailable = health()
    assert unavailable["status"] == "unavailable" and "CEPHALON_TESSERACT_BIN" in unavailable["message"]
    binary.write_bytes(b"not a runnable binary")
    binary.chmod(0o700)
    assert health() == {"status": "configured", "max_pages": 64, "message": None}


FIXTURES = Path(__file__).resolve().parents[1] / "test-fixtures" / "pdfs"


def write_pdf(path, *names):
    writer = PdfWriter()
    for name in names:
        writer.append(FIXTURES / f"{name}.pdf", pages=[0])
    writer.write(path)


def wait_for_job(client, job_id, status="succeeded"):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        jobs = client.get("/jobs").raise_for_status().json()["jobs"]
        job = next(item for item in jobs if item["id"] == job_id)
        if job["status"] not in {"running", "queued"}:
            assert job["status"] == status, job
            return client.get(f"/jobs/{job_id}/files").raise_for_status().json()["files"][0]
        time.sleep(0.03)
    pytest.fail("Timed out waiting for an isolated import.")


def test_mixed_pdf_reports_skipped_page_without_mislabeling_the_whole_file(client, tmp_path):
    path = tmp_path / "mixed.pdf"
    write_pdf(path, "rich-layout", "scan-only")
    job = client.post("/ingest", json={"path": str(path)}).raise_for_status().json()
    result = wait_for_job(client, job["job_id"])
    listed, = client.get("/documents").raise_for_status().json()["documents"]
    assert listed["id"] == result["doc_id"] and listed["status"] == "ready"
    assert listed["parse_warning_count"] == 1 and "parse_warnings" not in listed
    detail = client.get(f"/documents/{listed['id']}").raise_for_status().json()
    assert detail["parse_warning_count"] == 1
    assert detail["parse_warnings"] == ["Page 2: no native text was found. OCR is disabled."]
    assert detail["chunk_preview"][0]["page_number"] == 1


def test_document_warning_preview_surfaces_skipped_pages_first_and_bounds_legacy_records(client):
    doc_id = str(uuid.uuid4())
    warnings = [f"Page {n}: no native text was found. Used local OCR." for n in range(1, 65)]
    warnings.extend([
        "Page 65: no native text was found. OCR page limit reached.",
        "Page 66: no native text was found. Used local OCR. Verify low-confidence lines against the original.",
        "Page 67: OCR unavailable (C:\\private-folder\\tesseract.exe).",
        "Page 68: table warning\n" + "a" * 5000,
        None, False, "", "  ", ["invalid"],
    ])
    storage.execute(
        client.app.state.sqlite,
        """INSERT INTO documents (id, path, content_hash, status, parse_warnings)
           VALUES (?, 'book.pdf', 'indexed', 'ready', ?)""", (doc_id, json.dumps(warnings)),
    )
    listed, = client.get("/documents").raise_for_status().json()["documents"]
    detail = client.get(f"/documents/{doc_id}").raise_for_status().json()
    assert listed["parse_warning_count"] == detail["parse_warning_count"] == 68
    notices = detail["parse_warnings"]
    assert len(notices) == 64 and notices[0].startswith("Page 65:")
    assert notices[1].startswith("Page 66:") and "low-confidence" in notices[1]
    assert notices[2].startswith("Page 67:") and "private-folder" not in str(notices)
    assert all(len(warning) <= 320 and "\n" not in warning for warning in notices)
    for invalid in (None, "not JSON", "{}", "null", "[null, 17]", "9", "[" * 1100 + "]" * 1100):
        storage.execute(client.app.state.sqlite, "UPDATE documents SET parse_warnings=? WHERE id=?", (invalid, doc_id))
        detail = client.get(f"/documents/{doc_id}").raise_for_status().json()
        assert detail["parse_warnings"] == [] and detail["parse_warning_count"] == 0


def test_failed_reindex_reports_attempted_pages_and_retry_replaces_warnings_atomically(client, tmp_path):
    path = tmp_path / "paper.pdf"
    write_pdf(path, "rich-layout", "scan-only")
    url = "/documents"
    ingested = client.post("/ingest", json={"path": str(path)}).raise_for_status().json()
    original = wait_for_job(client, ingested["job_id"])
    detail_url = f"{url}/{original['doc_id']}"
    active = client.get(detail_url).raise_for_status().json()

    duplicate = client.post("/ingest", json={"path": str(path)}).raise_for_status().json()
    skipped = wait_for_job(client, duplicate["job_id"])
    assert skipped["status"] == "skipped" and skipped["doc_id"] == original["doc_id"]
    assert client.get(detail_url).json() == active

    write_pdf(path, "scan-only", "scan-only")
    reindex = client.post(detail_url + "/reindex").raise_for_status().json()
    job_id = reindex["job_id"]
    failed = wait_for_job(client, job_id, "failed")
    assert "Page 1:" in failed["error"] and "Page 2:" in failed["error"]
    after = client.get(detail_url).raise_for_status().json()
    assert after["last_error"] == failed["error"]
    for key in ("active_generation", "content_hash", "parse_warnings", "parse_warning_count", "chunk_preview"):
        assert after[key] == active[key]

    write_pdf(path, "rich-layout")
    client.post(f"/jobs/{job_id}/retry").raise_for_status()
    retry = wait_for_job(client, job_id)
    updated = client.get(detail_url).raise_for_status().json()
    assert retry["status"] == "ready" and retry["error"] is None
    assert updated["active_generation"] != active["active_generation"]
    assert updated["last_error"] is None and updated["parse_warnings"] == []
    assert updated["parse_warning_count"] == client.get(url).json()["documents"][0]["parse_warning_count"] == 0


def test_unavailable_ocr_on_scan_only_file_stays_a_bounded_job_failure(client, tmp_path, monkeypatch):
    monkeypatch.setenv("CEPHALON_OCR", "1")
    monkeypatch.setenv("CEPHALON_TESSERACT_BIN", str(tmp_path / "private-ocr-path.exe"))
    path = tmp_path / "scans.pdf"
    write_pdf(path, *(["scan-only"] * 6))
    job = client.post("/ingest", json={"path": str(path)}).raise_for_status().json()
    failed = wait_for_job(client, job["job_id"], "failed")
    assert failed["doc_id"] is None
    assert "Page 1:" in failed["error"] and "Page 4:" in failed["error"]
    assert "OCR unavailable" in failed["error"] and "+2 more warnings" in failed["error"]
    assert "private-ocr-path" not in failed["error"] and len(failed["error"]) < 2000
    assert client.get("/documents").json() == {"documents": []}
