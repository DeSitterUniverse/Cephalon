"""Real SQLite and LanceDB retrieval, with no model downloads or live user data."""

import asyncio
import hashlib
import os
from types import SimpleNamespace

import pytest

from cephalon_core import storage
from cephalon_core.config import EMBEDDING_DIMENSION, EMBEDDING_MODEL_ID, Settings
from cephalon_core.schemas import RagSettings
from cephalon_core.services import (
    document_scope,
    embedding_runtime,
    ingestion,
    retrieval,
    retrieval_control,
    table_retrieval,
)
from cephalon_core.services.table_planning import TablePlan


QUERY = [1.0, 0.0] + [0.0] * (EMBEDDING_DIMENSION - 2)
DISTANT = [0.0, 1.0] + [0.0] * (EMBEDDING_DIMENSION - 2)


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("CEPHALON_DATA_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("CEPHALON_METRICS_DIR", str(tmp_path / "metrics"))
    settings = Settings()
    state = SimpleNamespace(
        sqlite=storage.connect_sqlite(settings), lance=storage.connect_lance(settings),
        settings=settings, embedder=True, embedding_model_id=EMBEDDING_MODEL_ID,
        embedding_dim=EMBEDDING_DIMENSION,
    )

    def vectors(_state, role, texts):
        return [QUERY if role == "query" or "obsolete" in text else DISTANT for text in texts]

    monkeypatch.setattr(embedding_runtime, "embed", vectors)
    yield state
    state.sqlite.close()


def index(library, path, text):
    path.write_text(text, encoding="utf-8")
    result = asyncio.run(ingestion.process_single_file(library, str(path), RagSettings()))
    assert result["status"] == "ready", result
    return result["doc_id"]


def retrieve(library, prompt, **options):
    return asyncio.run(retrieval.retrieve_context(library, prompt, QUERY, RagSettings(**options)))


def test_edits_survive_polling_restart_and_failed_publication(library, tmp_path):
    path = tmp_path / "paper.md"
    doc_id = index(library, path, "An initial finding.")
    indexed = storage.fetchone(library.sqlite, "SELECT * FROM documents WHERE id = ?", (doc_id,))
    path.write_text("A replacement finding with different evidence.", encoding="utf-8")
    observed = hashlib.sha256(path.read_bytes()).hexdigest()
    scan = ingestion.refresh_document_staleness
    assert scan(library)["reasons_by_document"] == {doc_id: ["file_hash_changed"]}
    writes = library.sqlite.total_changes
    assert scan(library)["stale_document_count"] == 1
    assert library.sqlite.total_changes == writes

    library.sqlite.close()
    library.sqlite = storage.connect_sqlite(library.settings)
    assert scan(library)["stale_document_count"] == 1
    storage.execute(library.sqlite, """
        CREATE TRIGGER fail_publication BEFORE INSERT ON chunks
        BEGIN SELECT RAISE(FAIL, 'publication interrupted'); END
    """)

    def reindex():
        return asyncio.run(ingestion.process_single_file(library, str(path), RagSettings(), existing_doc_id=doc_id))

    assert reindex()["status"] == "failed"
    row = storage.fetchone(library.sqlite, "SELECT * FROM documents WHERE id = ?", (doc_id,))
    for key in ("content_hash", "size_bytes", "modified_at", "indexed_mtime_ns"):
        assert row[key] == indexed[key]
    assert row["observed_content_hash"] == observed
    assert scan(library)["stale_document_count"] == 1
    assert not document_scope.has_current_documents(library.sqlite)
    assert not retrieve(library, "finding")[1]
    storage.execute(library.sqlite, "DROP TRIGGER fail_publication")
    assert reindex()["status"] == "ready"
    assert scan(library)["stale_document_count"] == 0
    context, sources, _ = retrieve(library, "finding")
    assert "replacement" in context
    assert sources[0].document_version == observed


def test_nanoseconds_and_explicit_hash_scan_for_same_size_edits(library, tmp_path):
    path = tmp_path / "brief.md"
    path.write_text("v1", encoding="utf-8")
    base = 1_800_000_000_000_000_000
    os.utime(path, ns=(base, base))
    result = asyncio.run(ingestion.process_single_file(library, str(path), RagSettings()))
    assert result["status"] == "ready"
    path.write_text("v2", encoding="utf-8")
    os.utime(path, ns=(base, base + 1_000_000))
    assert ingestion.refresh_document_staleness(library)["stale_document_count"] == 1
    path.write_text("v1", encoding="utf-8")
    os.utime(path, ns=(base, base + 1_000_000))
    assert ingestion.refresh_document_staleness(library, force_hash=True)["stale_document_count"] == 0
    path.write_text("v3", encoding="utf-8")
    os.utime(path, ns=(base, base + 1_000_000))
    assert ingestion.refresh_document_staleness(library, force_hash=True)["stale_document_count"] == 1
    assert ingestion.refresh_document_staleness(library)["stale_document_count"] == 1


def test_nearest_stale_or_unpublished_vectors_cannot_crowd_out_current_evidence(library, tmp_path):
    blocked = {}
    for state in ("stale", "deleted", "pending", "unindexed"):
        path = tmp_path / f"{state}.md"
        blocked[state] = index(library, path, f"An obsolete aurora finding for {state}.")
    valid = index(library, tmp_path / "active.md", "The current aurora finding.")
    table = library.lance.open_table(retrieval.vector_table_name(library))
    # Many closer obsolete hits used to exhaust both fixed over-fetch limits.
    stale = table.search().where(f"doc_id = '{blocked['stale']}'").to_list()
    assert {row["source_kind"] for row in stale} == {"summary", "child"}
    table.add(stale * 110)
    storage.execute(library.sqlite, "UPDATE documents SET stale_embedding = 1 WHERE id = ?", (blocked["stale"],))
    storage.execute(library.sqlite, "UPDATE documents SET status = 'ingesting' WHERE id = ?", (blocked["pending"],))
    storage.execute(library.sqlite, "UPDATE documents SET chunk_count = 0 WHERE id = ?", (blocked["unindexed"],))
    storage.execute(library.sqlite, "DELETE FROM documents WHERE id = ?", (blocked["deleted"],))
    context, sources, meta = retrieve(library, "aurora", top_k=1, rerank_top_n=1)
    assert "obsolete" not in context
    assert [source.doc_id for source in sources] == [valid]
    for stage in ("summary_candidates", "vector_candidates", "bm25_candidates", "fused_candidates", "final_context"):
        rows = meta["trace"][stage]
        assert [item["doc_id"] for item in rows] == [valid], stage
        assert rows[0]["document_version"] == sources[0].document_version


def test_selection_is_request_local_and_excludes_missing_files_and_memories(library, tmp_path):
    first = index(library, tmp_path / "first.md", "Aurora results for one.")
    second = index(library, tmp_path / "second.md", "Aurora results for two.")
    missing = index(library, tmp_path / "missing.md", "Aurora results for three.")
    (tmp_path / "missing.md").unlink()
    assert ingestion.refresh_document_staleness(library)["reasons_by_document"] == {missing: ["file_missing"]}

    async def selected(ids):
        with document_scope.selected_documents(ids):
            await asyncio.sleep(0)
            _, sources, _ = await retrieval_control.retrieve_with_gap_control(
                library, 'Compare aurora with "Unpublished Findings"', QUERY, RagSettings(), enable_gap_round=True,
            )
            return {source.doc_id for source in sources}

    async def concurrent():
        return await asyncio.gather(selected([first]), selected([second]), selected([missing]), selected([]))

    assert asyncio.run(concurrent()) == [{first}, {second}, set(), set()]
    assert not document_scope.is_restricted()
    assert {source.doc_id for source in retrieve(library, "aurora")[1]} == {first, second}


def test_numeric_and_table_routes_apply_the_same_scope_before_execution(library, tmp_path):
    current = index(library, tmp_path / "green.md", "2026/12/01 10/20")
    old = index(library, tmp_path / "obsolete.md", "2026/12/02 999/999")
    storage.execute(library.sqlite, "UPDATE documents SET stale_embedding = 1 WHERE id = ?", (old,))
    context, sources, _ = retrieve(library, "highest total data day")
    assert "2026/12/01" in context and "999" not in context
    assert sources[0].doc_id == current and sources[0].document_version
    with document_scope.selected_documents([old]):
        assert not retrieve(library, "highest total data day")[1]

    paper = index(library, tmp_path / "tulip.csv", "Name,Mass\nalpha,12 kg\n")
    other = index(library, tmp_path / "violet.csv", "Name,Mass\nbeta,99 kg\n")
    other_table = storage.fetchone(library.sqlite, "SELECT id FROM tables WHERE doc_id = ?", (other,))["id"]
    for ids in ([paper], None):
        if ids is None:
            storage.execute(library.sqlite, "UPDATE documents SET stale_embedding = 1 WHERE id = ?", (other,))
        with document_scope.selected_documents(ids):
            _, selected, _ = table_retrieval.execute_table_route(library, "What is the highest mass value?")
            assert [source.doc_id for source in selected] == [paper]
            assert selected[0].document_version
            assert not table_retrieval.document_unit_sources(library, 'What is expressed in kg in "Violet"?')[0]
            with pytest.raises(table_retrieval.TableExecutionError, match="unknown_table"):
                table_retrieval.execute_plan(library.sqlite, TablePlan(operation="count", table_ids=(other_table,)))


def test_exact_years_exclude_stale_tables_and_keep_the_indexed_version(library, tmp_path):
    old = index(library, tmp_path / "a_noaa.csv", "Year,Departure from Average\n1850,-1\n2024,99\n")
    valid = index(library, tmp_path / "b_noaa.csv", "Year,Departure from Average\n1850,-0.05\n2024,1.26\n")
    storage.execute(library.sqlite, "UPDATE documents SET stale_embedding = 1 WHERE id = ?", (old,))
    prompt = "Compare the global temperature departures in 1850 and 2024."
    context, sources, _ = retrieve(library, prompt)
    assert "1.26" in context and "99" not in context
    assert [source.doc_id for source in sources] == [valid]
    assert sources[0].document_version


def test_reindex_during_reranking_retries_without_returning_old_context(library, tmp_path, monkeypatch):
    blocked = index(library, tmp_path / "draft.md", "Aurora obsolete evidence.")
    valid = index(library, tmp_path / "current.md", "Aurora current evidence.")
    original = retrieval.rerank
    calls = []

    def rerank(state, prompt, rows):
        calls.append([row["doc_id"] for row in rows])
        if len(calls) == 1:
            storage.execute(state.sqlite, "UPDATE documents SET stale_embedding = 1 WHERE id = ?", (blocked,))
        return original(state, prompt, rows)

    monkeypatch.setattr(retrieval, "rerank", rerank)
    context, sources, _ = retrieve(library, "aurora", top_k=1, rerank_top_n=1)
    assert calls == [[blocked], [valid]]
    assert [source.doc_id for source in sources] == [valid]
    assert "obsolete" not in context
