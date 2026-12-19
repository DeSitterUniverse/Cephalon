"""Scope is a document identity, including when only one candidate survived retrieval."""

import sqlite3
from types import SimpleNamespace

import pytest

from cephalon_core import storage
from cephalon_core.config import Settings
from cephalon_core.schemas import RagSettings, SourceChunk
from cephalon_core.services import document_scope, evidence_ledger, generation, retrieval
from cephalon_core.services.table_retrieval import requested_unit_values


QUESTION = 'What pressure is expressed in kPa in the paper "Delta River Survey", not in "Delta River Survey Pilot"?'


def pack(prompt, *filenames, conn=None, **options):
    sources, rows = [], []
    for index, filename in enumerate(filenames, start=1):
        text = f"Reactor pressure was {index * 4} kPa."
        source = SourceChunk(
            rank=index, doc_id=f"doc-{index}", doc_name=filename, source_id=f"S{index}", chunk_id=f"c{index}",
            score=1, snippet=text, evidence_text=text,
        )
        sources.append(source)
        rows.append({"source_id": source.source_id, "values": requested_unit_values(prompt, text)})
    meta = {
        "trace": {"table_execution": {"requested_unit_candidates": rows}},
        "subqueries": retrieval.plan_subqueries(prompt),
    }
    context, visible = generation.prepare_answer_evidence(
        SimpleNamespace(sqlite=conn), prompt, "", sources, [], RagSettings(**options), meta,
    )
    return context, visible, meta, generation._deterministic_unit_answer(prompt, meta)


@pytest.mark.parametrize(("prompt", "other"), [
    (QUESTION, "Delta River Notes.pdf"),
    (QUESTION, "Delta River Survey_Pilot.pdf"),
    (QUESTION.split(",")[0] + "?", "Delta River Survey Pilot.pdf"),
    ('What pressure is expressed in kPa in "Delta River Survey Revised"?', "Delta River Survey.pdf"),
    ('What pressure is expressed in kPa in "Aster Revised", not in "Aster"?', "Aster.pdf"),
    ('What pressure is expressed in kPa in "Aster Revised"?', "Aster.pdf"),
    ('What was measured in kPa? Use "Aster Revised" as the target source.', "Aster.pdf"),
])
def test_another_document_cannot_answer_a_scoped_unit_question(prompt, other):
    context, visible, meta, answer = pack(prompt, other)
    assert answer is None
    assert meta["no_answer"] and meta["grounding_required"]
    assert not visible and "4 kPa" not in context
    assert meta["trace"]["table_execution"]["requested_unit_candidate_count"] == 0


@pytest.mark.parametrize("ledger_enabled", [True, False])
def test_scope_survives_compression_with_an_excluded_edition_and_a_similar_title(ledger_enabled):
    context, visible, meta, answer = pack(
        QUESTION, "Delta River Notes.pdf", "Delta_River_Survey.pdf", "Delta River Survey Pilot.pdf",
        evidence_ledger=ledger_enabled,
    )
    assert [s.source_id for s in visible] == ["S2"]
    assert "4 kPa" not in context and "12 kPa" not in context
    assert not meta["no_answer"]
    assert answer == "The named document reports **8 kPa**. [[src:S2]]"


def test_two_distinct_files_with_the_same_display_name_are_ambiguous():
    _, visible, meta, answer = pack(QUESTION, "Delta River Survey.pdf", "Delta_River_Survey.pdf")
    assert answer is None and not visible and meta["no_answer"]


@pytest.mark.parametrize(("target", "wrong"), [
    ("Delta River Survey Revised", "collection-01-Delta-River-Survey.pdf"),
    ("Delta River Survey Pilot", "collection-01-Delta-River-Survey.pdf"),
    ("Delta River Survey Revised Edition", "collection-01-Delta-River-Survey.pdf"),
    ("Delta River Survey: 2nd edition", "Delta River Survey.pdf"),
    ("Delta River Survey.csv", "Delta River Survey.pdf"),
])
def test_extension_and_edition_are_part_of_the_requested_identity(target, wrong):
    _, visible, meta, answer = pack(f'What pressure is expressed in kPa in "{target}"?', wrong)
    assert meta["no_answer"] and not visible and answer is None


def test_quoted_quantity_is_distinct_from_an_explicit_filename():
    prompt = 'What is the "pressure" expressed in kPa in "Delta River Survey.csv"?'
    _, visible, meta, answer = pack(prompt, "Delta River Survey.pdf", "Delta River Survey.CSV")
    assert not meta["no_answer"] and [s.source_id for s in visible] == ["S2"]
    assert answer == "The named document reports **8 kPa**. [[src:S2]]"
    requirements = meta["evidence_ledger"]["requirements"]
    assert [r["requested_title"] for r in requirements] == ["Delta River Survey.csv"]


def test_multiple_positive_files_remain_distinct_after_a_quoted_quantity():
    query = 'Compare the "pressure" expressed in kPa in "Aster" and "Beryl".'
    requirements = evidence_ledger.plan_requirements(query, [])
    assert [r["requested_title"] for r in requirements] == ["Aster", "Beryl"]


def test_excluding_one_file_format_keeps_the_other_format_of_the_same_title():
    prompt = 'What is expressed in kPa in "Aster.csv", not in "Aster.pdf"?'
    _, visible, _, answer = pack(prompt, "Aster.pdf", "Aster.csv")
    assert [s.source_id for s in visible] == ["S2"]
    assert answer == "The named document reports **8 kPa**. [[src:S2]]"


def test_a_missing_search_hit_does_not_disambiguate_files_but_reader_selection_can():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    try:
        storage.run_migrations(conn, Settings())
        conn.executemany(
            """INSERT INTO documents(id, path, display_name, content_hash, status, type, chunk_count)
               VALUES (?, ?, 'Delta River Survey.pdf', 'v1', 'ready', 'file', 1)""",
            [("doc-1", "a/Delta River Survey.pdf"), ("doc-2", "b/Delta River Survey.pdf")],
        )
        assert document_scope.named_catalog(conn, limit=1) is None
        assert pack(QUESTION, "Delta River Survey.pdf", conn=conn)[-1] is None
        with document_scope.selected_documents(["doc-1"]):
            answer = pack(QUESTION, "Delta River Survey.pdf", conn=conn)[-1]
            assert answer == "The named document reports **4 kPa**. [[src:S1]]"
        with document_scope.selected_documents(["doc-2"]):
            assert pack(QUESTION, "Delta River Survey.pdf", conn=conn)[-1] is None
    finally:
        conn.close()


def test_ledger_does_not_assign_a_rejected_edition_to_a_shorter_title():
    source = SourceChunk(
        rank=1, doc_id="other", doc_name="Delta River Survey_Pilot.pdf", source_id="S1",
        chunk_id="c", score=1, snippet="Reactor pressure was 12 kPa.",
    )
    ledger = evidence_ledger.build_evidence_ledger("id", QUESTION, [], [source])
    assert ledger["requirements"][0]["status"] == "missing"


def test_download_name_needs_a_distinctive_ordered_prefix_and_no_competing_file():
    title = "Lake measurements of vegetation in Göteborg during spring"
    file = {"doc_id": "first", "document_name": "collection-01-lake-measurements-of-vegetation-in-g-teb.pdf"}
    assert evidence_ledger.resolve_answer_title(title, [file]) == "first"
    assert evidence_ledger.resolve_answer_title(title, [file, {**file, "doc_id": "second"}]) is None
    wrong = {"doc_id": "other", "document_name": "collection-01-lake-measurements-of-vegetation-in-Leeds.pdf"}
    assert evidence_ledger.resolve_answer_title(title, [wrong]) is None


def test_answer_cannot_cite_a_unit_candidate_beyond_the_emitted_source_limit():
    from cephalon_core.services.evidence_ledger import MAX_LEDGER_SOURCES

    prompt = 'What pressure is expressed in kPa in "Observations"?'
    sources, rows = [], []
    for i in range(1, MAX_LEDGER_SOURCES + 4):
        value = f"{i} kPa"
        sources.append(SourceChunk(
            rank=i, doc_id="same", doc_name="Observations.pdf", source_id=f"S{i}", chunk_id=f"c{i}",
            score=1, snippet=value, evidence_text=value,
        ))
        rows.append({"source_id": f"S{i}", "values": [value]})
    table = {"requested_unit_candidates": rows}
    meta = {"trace": {"table_execution": table}}
    _, visible = generation.prepare_answer_evidence(
        SimpleNamespace(), prompt, "", sources, [], RagSettings(), meta,
    )
    answer = generation._deterministic_unit_answer(prompt, meta)
    tags = {m.group(1) for m in generation.support.SOURCE_TAG_PATTERN.finditer(answer)}
    assert tags == {s.source_id for s in visible}
    assert table["requested_unit_candidate_count"] == len(visible) == MAX_LEDGER_SOURCES
