"""Library reads and scoped queries must respect the active index."""
import asyncio
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from cephalon_core.app_factory import create_app
from cephalon_core.config import Settings
from cephalon_core.services import ingestion


def test_stopping_before_generation_cancels_inflight_retrieval():
    from cephalon_core.routes import _wait_for_retrieval
    from cephalon_core.services.generation import CompletionCancellation

    async def exercise():
        cancelled = asyncio.Event()
        signal = CompletionCancellation()

        class Reader:
            async def is_disconnected(self):
                return False

        async def hanging_search():
            try:
                signal.abort()
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        assert await _wait_for_retrieval(Reader(), signal, hanging_search()) is None
        assert cancelled.is_set()

    asyncio.run(asyncio.wait_for(exercise(), timeout=2))


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("CEPHALON_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CEPHALON_MODEL_DIR", str(tmp_path / "models"))
    with TestClient(create_app(Settings())) as client:
        db = client.app.state.sqlite
        db.execute("""
            INSERT INTO documents (id, path, display_name, content_hash, status, type, chunk_count, stale_embedding)
            VALUES ('doc', 'somewhere.txt', 'Somewhere', 'hash', 'ready', 'file', 1, 1)
        """)
        db.commit()
        yield client


def test_progress_is_read_only(library):
    db = library.app.state.sqlite
    before = db.total_changes
    with patch.object(ingestion, "refresh_document_staleness", side_effect=AssertionError("rescan")):
        for _ in range(2):
            payload = library.get("/reindex/progress").json()
            assert payload["stale_document_count"] == 1
            assert payload["reindex_required"] is True
    assert db.total_changes == before


def test_reader_can_search_offline_before_models_are_installed(library):
    assert library.app.state.retrieval_error
    assert library.get("/documents/search", params={"q": "C++"}).json() == {"sources": []}
    assert library.get("/documents/search?q=foo&limit=-1").status_code == 422


@pytest.mark.parametrize("ids", [[], ["doc"], ["missing"]])
def test_explicit_selection_cannot_fall_back_to_entire_library(library, ids):
    library.app.state.retrieval_error = None
    request = {"model": "local", "prompt": "What is the policy?", "document_ids": ids}
    response = library.post("/query", json=request)
    assert response.status_code == 409
    assert "current documents" in response.json()["detail"]
