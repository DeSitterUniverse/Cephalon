"""Real SQLite and LanceDB retrieval, with no model downloads or live user data."""

import asyncio
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from cephalon_core import storage
from cephalon_core.config import EMBEDDING_DIMENSION, EMBEDDING_MODEL_ID, Settings
from cephalon_core.schemas import RagSettings
from cephalon_core.services import (
    document_assets,
    document_scope,
    documents,
    embedding_runtime,
    index_publication,
    ingestion,
    pdf_parser,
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


def test_pdf_page_text_survives_parser_isolation_and_tracks_the_active_index(library, tmp_path):
    fixture = Path(__file__).resolve().parents[1] / "test-fixtures" / "pdfs" / "rich-layout.pdf"
    path = tmp_path / "paper.pdf"
    path.write_bytes(fixture.read_bytes())
    result = asyncio.run(ingestion.process_single_file(library, str(path), RagSettings()))
    assert result["status"] == "ready", result
    doc_id = result["doc_id"]

    def page_texts():
        return dict(library.sqlite.execute(
            "SELECT page_number, text FROM pdf_page_texts WHERE doc_id = ?", (doc_id,),
        ))

    pages = page_texts()
    assert sorted(pages) == [1, 2]
    assert "left column" in pages[1] and "right column" in pages[1]
    assert all("\n" not in text for text in pages.values())
    path.write_bytes(b"invalid pdf")
    failed = asyncio.run(ingestion.process_single_file(library, str(path), RagSettings(), existing_doc_id=doc_id))
    assert failed["status"] == "failed" and page_texts() == pages
    assert ingestion.delete_document(library, doc_id)
    assert not page_texts()


def test_comparison_recovers_missing_named_study_before_reranking_within_scope(library, tmp_path, monkeypatch):
    text = "We introduce a novel sensor and demonstrate improved results in the experiment using multiple control groups and calibrated instruments."
    north = index(library, tmp_path / "North Sensor Study.md", text + " Accuracy was 95%.")
    south = index(library, tmp_path / "South Sensor Study.md", text + " Accuracy was 98%.")
    question = 'Compare the results of "North Sensor Study" with "South Sensor Study".'

    async def crowded_search(state, prompt, vector, settings):
        with document_scope.selected_documents([north]):
            return retrieval._dense_search(state, retrieval.vector_table_name(state), vector, 1), "dense"

    monkeypatch.setattr(retrieval, "_search_once", crowded_search)
    monkeypatch.setattr(retrieval, "rerank", lambda state, prompt, rows: rows)
    _, sources, meta = retrieve(library, question, rerank_top_n=2)
    assert [source.doc_id for source in sources] == [north, south]
    assert meta["trace"]["named_recovery"]["added"] == 1
    with document_scope.selected_documents([north]):
        _, scoped, _ = retrieve(library, question, rerank_top_n=2)
        assert [source.doc_id for source in scoped] == [north]
    storage.execute(library.sqlite, "UPDATE documents SET stale_embedding = 1 WHERE id = ?", (south,))
    assert [source.doc_id for source in retrieve(library, question, rerank_top_n=2)[1]] == [north]


def test_research_evidence_benchmark(library, tmp_path, monkeypatch):
    """Measure exact study-to-reading coverage through SQLite, LanceDB and packing.

    Fixed vectors and the fallback ranking prior isolate candidate admission
    from model quality. Restricting the initial width stresses recovery.
    """
    from cephalon_core.routes import _retrieve_for_turn
    from cephalon_core.schemas import QueryRequest

    def fallback(_state, prompt, rows):
        return retrieval._rank_by_prior(prompt, rows, 0.0)

    monkeypatch.setattr(retrieval, "rerank", fallback)
    readings = {}
    for study, accuracy in (("Boreal", "89%"), ("Delta", "73%"), ("Glacier", "96%"), ("Ocean", "87%")):
        text = (
            f"Our results show that accuracy was {accuracy} on the {study} dataset after averaging all "
            "repeated observations collected in the same month with the calibrated instrument."
        )
        doc = index(library, tmp_path / f"{study} Trial.md", text)
        readings[doc] = accuracy
    # Only the first three documents are selected. The fourth is a distractor.
    selected = list(readings)[:3]
    questions = [
        'Compare findings across "Boreal Trial", "Delta Trial" and "Glacier Trial".',
        "Compare the findings across the selected studies.",
    ]
    totals = {}
    for mode in ("balanced", "thorough", "research"):
        hits = complete = 0
        for width in (1, 2, 3):
            for prompt in questions:
                settings = RagSettings(rerank_top_n=width, conversation_memory=False, evidence_required=True)
                req = QueryRequest(prompt=prompt, document_ids=selected, response_effort=mode)
                _, sources, meta = asyncio.run(_retrieve_for_turn(library, req, settings, []))
                assert all(source.doc_id in selected for source in sources)
                matched = {
                    s.doc_id for s in sources if readings[s.doc_id] in s.evidence_text
                    and any(span["resolution"] == "exact" for span in s.provenance["evidence_spans"])
                }
                hits += len(matched)
                complete += int(len(matched) == len(selected))
                if mode == "research":
                    assert len(meta["evidence_ledger"]["research"]["rounds"]) <= 4
                    assert not meta["no_answer"]
        totals[mode] = (hits, complete)
    print("Exact study readings / 18, all three supplied / 6:", totals)
    assert totals["research"] == (18, 6)


def test_comparison_keeps_similar_results_with_different_measurements(library, tmp_path, monkeypatch):
    """A methods paragraph or repeated heading cannot displace another study's findings."""
    from cephalon_core.routes import _retrieve_for_turn
    from cephalon_core.schemas import QueryRequest

    monkeypatch.setattr(retrieval, "rerank", lambda _, p, rows: retrieval._rank_by_prior(p, rows, 0.0))
    readings = {}
    for name, value, count in (("South", 16, 240), ("East", 19, 180), ("West", 12, 110)):
        doc = index(library, tmp_path / f"{name} paper.md", (
            f"# {name} paper\n\n## Methods\n\nThe {name} study measured response latency under sustained load "
            f"with a dataset of {count} samples using a fixed batch size.\n\n## Results\n\n"
            f"The {name} study found that mean latency was {value} ms under sustained load for {count} samples. "
            "The sample count limits how broadly the measurements can be compared.\n"
        ))
        readings[doc] = f"{value} ms"
    req = QueryRequest(
        prompt="Compare the reported mean latency results across the selected studies. Do sample counts differ?",
        document_ids=list(readings), response_effort="research",
    )
    _, sources, meta = asyncio.run(_retrieve_for_turn(library, req, RagSettings(rerank_top_n=2), []))
    assert {s.doc_id for s in sources if readings[s.doc_id] in s.evidence_text} == set(readings)
    research = meta["evidence_ledger"]["research"]
    assert len(research["contrasts"]) == 3
    assert all(row["cells"]["conditions"]["source_ids"] for row in research["studies"])


def test_staged_and_superseded_generations_recover_after_restart(library, tmp_path, monkeypatch):
    path = tmp_path / "scan.pdf"

    def fake_pdf(path, **_kwargs):
        data = Path(path).read_bytes()
        asset = pdf_parser.PdfAsset("image", 1, None, data, extension=".png")
        return documents.ExtractedDocument(text=data.decode(), extraction_mode="native", assets=[asset])

    monkeypatch.setattr(documents, "extract_document", fake_pdf)
    doc_id = index(library, path, "Original aurora findings.")
    old = retrieve(library, "aurora")[1][0]
    table = retrieval.vector_table_name(library)

    def active_image():
        row = storage.fetchone(library.sqlite, "SELECT filename FROM document_assets WHERE doc_id = ?", (doc_id,))
        return Path(document_assets.asset_path(library.settings.data_dir, doc_id, row["filename"]))

    def restart():
        library.sqlite.close()
        library.sqlite = storage.connect_sqlite(library.settings)
        library.lance = storage.connect_lance(library.settings)
        return index_publication.recover(library)

    original_image = active_image()
    path.write_text("New aurora findings.", encoding="utf-8")

    async def interrupt(stage, _percent):
        if stage == "publishing":
            raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(ingestion.process_single_file(library, str(path), RagSettings(), existing_doc_id=doc_id, progress=interrupt))
    assert storage.fetchone(library.sqlite, "SELECT state FROM index_publications")[0] == "staging"
    assert library.lance.open_table(table).count_rows() == 4
    assert retrieve(library, "aurora")[1][0].snippet == old.snippet
    assert restart() == {"completed": 1, "pending": 0}
    assert library.lance.open_table(table).count_rows() == 2
    assert active_image() == original_image and original_image.read_bytes() == b"Original aurora findings."
    assert not list((Path(library.settings.data_dir) / "document-assets" / ".staging").iterdir())

    result = asyncio.run(ingestion.process_single_file(library, str(path), RagSettings(), existing_doc_id=doc_id))
    assert result["status"] == "ready", result
    assert storage.fetchone(library.sqlite, "SELECT state FROM index_publications")[0] == "published"
    assert active_image() != original_image and original_image.exists()
    assert library.lance.open_table(table).count_rows() == 4
    current = retrieve(library, "aurora")[1][0]
    assert current.chunk_id == old.chunk_id and current.document_version != old.document_version
    assert current.snippet == "New aurora findings."
    assert restart() == {"completed": 1, "pending": 0}
    assert not original_image.exists() and active_image().read_bytes() == path.read_bytes()
    assert library.lance.open_table(table).count_rows() == 2
    assert retrieve(library, "aurora")[1][0].snippet == current.snippet
    assert restart() == {"completed": 0, "pending": 0}


def test_precommit_cancellation_rolls_back_and_concurrent_delete_wins(library, tmp_path):
    path = tmp_path / "paper.md"
    doc_id = index(library, path, "Original aurora findings.")
    path.write_text("Revised aurora data.", encoding="utf-8")
    result = asyncio.run(ingestion.process_single_file(
        library, str(path), RagSettings(), existing_doc_id=doc_id, cancelled=lambda: True,
    ))
    assert result["status"] == "failed" and "cancelled" in result["error"]
    assert "Original" in retrieve(library, "aurora")[0]
    assert not storage.fetchall(library.sqlite, "SELECT * FROM index_publications")
    table = retrieval.vector_table_name(library)
    assert library.lance.open_table(table).count_rows() == 2

    async def delete(stage, _percent):
        if stage == "publishing":
            assert ingestion.delete_document(library, doc_id)

    result = asyncio.run(ingestion.process_single_file(
        library, str(path), RagSettings(), existing_doc_id=doc_id, progress=delete,
    ))
    assert result["status"] == "failed" and "removed" in result["error"]
    assert not retrieve(library, "aurora")[1]
    assert not retrieval.keyword_search(library, "aurora")
    assert library.lance.open_table(table).count_rows() == 0
    assert not storage.fetchall(library.sqlite, "SELECT * FROM index_publications")
    assert not ingestion.delete_document(library, doc_id)


def test_cleanup_failure_cannot_republish_a_deleted_document(library, tmp_path, monkeypatch):
    doc_id = index(library, tmp_path / "paper.md", "Original aurora findings.")

    def fail(*_args):
        raise OSError("Simulated locked asset")

    with monkeypatch.context() as patch:
        patch.setattr(document_assets, "delete_document_assets", fail)
        assert ingestion.delete_document(library, doc_id)
        assert not retrieve(library, "aurora")[1]
        assert index_publication.recover(library) == {"completed": 0, "pending": 1}
    assert index_publication.recover(library) == {"completed": 1, "pending": 0}


def test_reindex_same_bytes_invalidates_current_passages_even_if_public_ids_survive(library, tmp_path):
    path = tmp_path / "point.md"
    doc_id = index(library, path, "Aurora at the pole.")
    before = retrieve(library, "aurora")[1]
    assert document_scope.sources_current(library.sqlite, before)
    result = asyncio.run(ingestion.process_single_file(library, str(path), RagSettings(), existing_doc_id=doc_id))
    assert result["status"] == "ready", result
    after = retrieve(library, "aurora")[1]
    assert after[0].document_version == before[0].document_version
    assert after[0].chunk_id == before[0].chunk_id
    assert not document_scope.sources_current(library.sqlite, before)
    assert document_scope.sources_current(library.sqlite, after)


def test_slow_scan_cannot_mark_new_parser_generation_stale(library, tmp_path, monkeypatch):
    path = tmp_path / "paper.md"
    doc_id = index(library, path, "Current aurora result.")
    storage.execute(library.sqlite, "UPDATE documents SET parser_version = 'previous' WHERE id = ?", (doc_id,))
    original_hash = documents.get_file_hash

    def reindex_while_scan_is_reading(path):
        # Interleave a real publication between the snapshot and the scan's
        # update without changing the file hash, mtime or chunking settings.
        digest = original_hash(path)
        monkeypatch.setattr(documents, "get_file_hash", original_hash)
        result = asyncio.run(ingestion.process_single_file(library, path, RagSettings(), existing_doc_id=doc_id))
        assert result["status"] == "ready", result
        return digest

    monkeypatch.setattr(documents, "get_file_hash", reindex_while_scan_is_reading)
    scan = ingestion.refresh_document_staleness(library, force_hash=True)
    assert scan["stale_document_count"] == 0 and scan["reasons_by_document"] == {}
    assert [source.doc_id for source in retrieval.keyword_search(library, "aurora")] == [doc_id]


def test_fresh_import_avoids_full_fts_scans_and_reindex_removes_only_the_previous_text(library, tmp_path):
    first = index(library, tmp_path / "first.md", "Unrelated observation in a neighbouring document.")
    path = tmp_path / "second.md"
    statements = []
    library.sqlite.set_trace_callback(statements.append)
    try:
        second = index(library, path, "Superseded observation.")
    finally:
        library.sqlite.set_trace_callback(None)
    sql = [" ".join(command.lower().split()) for command in statements]
    assert any(command.startswith("insert into chunks_fts ") for command in sql)
    assert not any(command.startswith(("delete from chunks_fts ", "select count(*) from chunks_fts ")) for command in sql)
    assert {source.doc_id for source in retrieval.keyword_search(library, "observation")} == {first, second}
    path.write_text("Replacement finding.", encoding="utf-8")
    result = asyncio.run(ingestion.process_single_file(library, str(path), RagSettings(), existing_doc_id=second))
    assert result["status"] == "ready", result
    assert [source.doc_id for source in retrieval.keyword_search(library, "observation")] == [first]
    assert [source.doc_id for source in retrieval.keyword_search(library, "replacement")] == [second]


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


def test_exact_keyword_search_works_without_models_or_fts_operators(library, tmp_path):
    target = index(
        library, tmp_path / "paper.md",
        "IL-6 concentration was measured at pH < 7 using C++. DOI 10.1234/xyz.1. A double blind trial.",
    )
    other = index(
        library, tmp_path / "control.md",
        "IL 6 concentration at pH > 7 with C#. DOI 10.1234/xyz-1. A double open blind trial.",
    )
    library.retrieval_error = "Embedder offline"
    for prompt in ("IL-6", "pH < 7", "pH<7", "C++", "10.1234/xyz.1", '"double blind"'):
        hits = retrieval.keyword_search(library, prompt, limit=1)
        assert [source.doc_id for source in hits] == [target], prompt
        assert hits[0].lexical_score is not None
        assert hits[0].vector_score is None and hits[0].rerank_score is None
        with document_scope.selected_documents([other]):
            assert not retrieval.keyword_search(library, prompt), prompt
    assert [source.doc_id for source in retrieval.keyword_search(library, "C#")] == [other]
    for prompt in ("AND OR NOT", '""', "   ", "C++ OR (", 'NEAR(x) NOT "'):
        assert not retrieval.keyword_search(library, prompt)


def test_vector_similarity_has_same_direction_in_trace_and_sources(library, tmp_path):
    nearest = index(library, tmp_path / "close.md", "Aurora obsolete passage.")
    farthest = index(library, tmp_path / "far.md", "Aurora background passage.")
    _, sources, meta = retrieve(library, "aurora", rerank_top_n=2)
    scores = {source.doc_id: source.vector_score for source in sources}
    assert scores == {row["doc_id"]: row["vector_score"] for row in meta["trace"]["vector_candidates"]}
    assert scores[nearest] == 1.0
    assert 0 < scores[farthest] < scores[nearest]


def test_embedding_batch_deduplicates_text_without_changing_order_or_role(library, monkeypatch):
    calls = []

    def embed(_state, role, texts):
        calls.append((role, texts))
        return [QUERY if text == "one" else DISTANT for text in texts]

    monkeypatch.setattr(embedding_runtime, "embed", embed)
    vectors = asyncio.run(retrieval.get_document_embeddings(library, ["one", "two", " one  ", "two"]))
    assert vectors == [QUERY, DISTANT, QUERY, DISTANT]
    assert asyncio.run(retrieval.get_query_embedding(library, "one")) == QUERY
    assert calls == [("document", ["one", "two"]), ("query", ["one"])]


def test_compressed_evidence_excludes_dropped_sentences_and_keeps_memory(library, tmp_path, monkeypatch):
    paper = index(library, tmp_path / "source.md", "Aurora is present in this document.")
    index(library, tmp_path / "unrelated.md", "Aurora is also described in the second document.")
    memory = {
        "id": "memory", "doc_id": "core_memory", "source_kind": "memory",
        "text": "Past conversation about aurora.", "score": 0.65, "dense_rank": 1,
    }
    monkeypatch.setattr(retrieval, "_memory_dense_search", lambda *_: [memory])

    def compress(_prompt, candidates, **_kwargs):
        selected = next(item for item in candidates if item.doc_id == paper)
        return f"[[src:{selected.source_id}]] Aurora is present.", {}, {selected.source_id: "Aurora is present."}

    monkeypatch.setattr(retrieval, "compress_context", compress)
    context, sources, _ = retrieve(library, "aurora", rerank_top_n=3, conversation_memory=True)
    evidence = {source.doc_id: source.evidence_text for source in sources}
    assert evidence[paper] == "Aurora is present."
    assert evidence["core_memory"] == memory["text"] and memory["text"] in context
    assert "" in evidence.values() and "second document" not in context
