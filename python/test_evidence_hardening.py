"""Regression checks for grounded lookups, joint citations and SI symbols."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from cephalon_core.schemas import RagSettings, SourceChunk, TableCellCitation
from cephalon_core.services import evaluation, generation, ingestion, retrieval, retrieval_control, support


POLICY = (Path(__file__).parents[1] / "docs/demo-files/support-policy.md").read_text(encoding="utf-8")


def _source(index, text, **extra):
    return SourceChunk(
        rank=index, source_id=f"S{index}", doc_id="d", doc_name="Support Policy.md", chunk_id=f"c{index}",
        score=0.9, rerank_score=0.9, snippet=text, evidence_text=text, **extra,
    )


def _pack(question, text=POLICY, *, table=None):
    meta = {"trace": {"table_execution": table or {}}, "subqueries": retrieval.plan_subqueries(question)}
    context, sources = generation.prepare_answer_evidence(
        SimpleNamespace(), question, "", [_source(1, text)], [], RagSettings(), meta,
    )
    return context, sources, meta


@pytest.mark.parametrize("question", [
    'What is the capital of Antarctica? Use "Support Policy" as the target source.',
    'According to "Support Policy", what is the capital of Antarctica?',
    'Use Support Policy as the target document. What is the capital of Antarctica?',
    'How many business days do refunds take? Use "Support Policy" as the target paper.',
    'What is the refund window in business days? Use "Support Policy" as the target source.',
])
def test_quoted_or_unquoted_target_name_and_incidental_topic_words_are_not_fact_support(question):
    _, _, meta = _pack(question)
    assert meta["grounding_required"] and meta["no_answer"]
    assert meta["evidence_status"] == "missing"
    requirement = meta["evidence_ledger"]["requirements"][0]
    assert requirement["named_document"]
    assert not requirement["matched_needs"]
    if "Antarctica" in question:
        query = retrieval_control._build_gap_query(question, [requirement])
        assert "antarctica" in query.casefold() and "support policy" in query.casefold()


def test_indexed_markdown_keeps_table_rows_separate_from_headings_and_questions():
    text = POLICY + '\n\nAsk: "What is the P4 response target for model loading?"'
    [parent] = ingestion.build_parent_chunks(text)
    [child] = asyncio.run(ingestion.build_semantic_child_chunks(None, parent))
    question = "According to the support policy, what is the target for P2 when a model fails to load?"
    assert not _pack(question, child)[2]["no_answer"]
    assert _pack(question.replace("P2", "P4"), child)[2]["no_answer"]
    assert "| P2 | Model fails to load | 1 business day |" in child.splitlines()


def test_child_overlap_respects_the_chunk_limit_and_never_emits_a_duplicate_tail():
    settings = RagSettings(child_target_tokens=32, child_max_tokens=32, child_overlap_tokens=20)
    text = " ".join(f"word{i}" for i in range(64))
    children = asyncio.run(ingestion.build_semantic_child_chunks(None, text, settings))
    assert [len(child.split()) for child in children] == [32, 32]
    assert " ".join(children) == text


def test_explicit_document_lookup_accepts_a_short_fact():
    _, _, meta = _pack(
        'What is the response target for a model loading issue? Use "Support Policy" as the target source.',
        "| P2 | Model fails to load | 1 business day |",
    )
    assert meta["grounding_required"] and not meta["no_answer"]
    assert meta["evidence_status"] == "sufficient"


def test_quoted_identifiers_keep_their_role_when_the_target_document_is_explicit():
    prompt = 'What is the response target for "P4"? Use "Support Policy" as the target source.'
    meta = _pack(prompt)[2]
    assert meta["no_answer"]
    assert len(meta["evidence_ledger"]["requirements"]) == 1
    assert "P4" in meta["evidence_ledger"]["requirements"][0]["fact_query"]
    assert not _pack(prompt.replace("P4", "P2"))[2]["no_answer"]


def test_real_comparison_still_requests_per_paper_topics():
    _, _, meta = _pack('Compare the methods and limitations in "Support Policy" and "Second Study".')
    rows = meta["evidence_ledger"]["comparison_matrix"]
    assert [row["title"] for row in rows] == ["Support Policy", "Second Study"]
    assert set(rows[0]["cells"]) == {"method", "limitation"}


def test_support_attaches_to_each_tag_even_for_excerpts_of_the_same_document():
    sources = [_source(1, "Whales migrate across oceans."), _source(2, "Penguins hatch from eggs.")]
    answer = "Whales migrate across oceans. [[src:S1]] [[src:S2]]"
    result = support.classify_answer_support(answer, sources)
    assert [c["status"] for c in result["citations"]] == ["supported", "unsupported"]
    assert result["status"] == "unsupported"
    assert result["claim_validation"]["claims"][0]["entailment_status"] == "entailed"
    metrics = evaluation.answer_metrics(
        item={"expected_doc_ids": ["d"], "accepted_answers": ["whales migrate"]},
        answer=answer, sources=[s.model_dump() for s in sources],
    )
    assert metrics["citation_id_validity"] == 1
    assert metrics["citation_support_precision"] == 0.5
    assert metrics["end_to_end_pass"] == 0


def test_exact_number_in_first_source_does_not_clear_a_different_value_in_the_second():
    sources = [_source(1, "Peak voltage was 1 mV."), _source(2, "Peak voltage was 8 mV.")]
    result = support.classify_answer_support("Peak voltage was 1 mV. [[src:S1]] [[src:S2]]", sources)
    assert [item["status"] for item in result["citations"]] == ["supported", "unsupported"]
    assert result["status"] == "unsupported"


def test_both_operands_contribute_to_a_correctly_recomputed_mean():
    sources = [_source(1, "Response latency was 4 ms."), _source(2, "Response latency was 8 ms.")]
    result = support.classify_answer_support("Mean response latency was 6 ms. [[src:S1]] [[src:S2]]", sources)
    assert [item["status"] for item in result["citations"]] == ["supported", "supported"]
    assert result["status"] == "supported"


@pytest.mark.parametrize(("claimed", "observed"), [("MV", "mV"), ("MW", "mW"), ("MHz", "mHz"), ("GB", "Gb")])
def test_si_prefixes_and_units_are_case_sensitive_for_text_and_tables(claimed, observed):
    cell = TableCellCitation(cell_ref="B2", row_index=1, column_index=1, raw_value=f"1 {observed}", normalized_value="1", unit=observed)
    wrong = f"Peak measurement was 1 {claimed}. [[src:S1]]"
    exact = f"Peak measurement was 1 {observed}. [[src:S1]]"
    for source in (
        _source(1, f"Peak measurement was 1 {observed}."),
        _source(1, f"Peak measurement was 1 {observed}.", table_id="t", table_operation="lookup", cells=[cell], cell_refs=["B2"]),
    ):
        rejected = support.validate_answer_claims(wrong, [source])["claims"][0]
        assert rejected["numeric_verification"]["status"] == "unit_mismatch"
        assert rejected["status"] == "unsupported"
        good = support.validate_answer_claims(exact, [source])["claims"][0]
        assert good["numeric_verification"]["status"] == "entailed"


def test_named_unit_shortcut_never_silently_swaps_megavolts_for_millivolts():
    _, _, meta = _pack(
        'What is expressed in MV? Use "Support Policy" as the target source.', "Peak voltage was 1 mV.",
        table={"requested_unit_candidates": [{"source_id": "S1", "values": ["1 mV"]}]},
    )
    assert meta["no_answer"]
    assert not meta["trace"]["table_execution"]["requested_unit_candidates"]


def test_deterministic_numeric_lookup_is_verified_without_crediting_unrelated_prose():
    prompt = 'What is expressed in kg? Use "Support Policy" as the target source.'
    context, sources, meta = _pack(
        prompt, "Mass was 3 kg.", table={"requested_unit_candidates": [{"source_id": "S1", "values": ["3 kg"]}]},
    )
    events = list(generation.stream_response_events(SimpleNamespace(), prompt, context, [], RagSettings(), meta, sources=sources))
    assert meta["completion_call_count"] == 0
    for answer in (events[-1][1], "- **3 kg** [[src:S1]]", "3 kilograms. [[src:S1]]"):
        assert support.classify_answer_support(answer, sources)["status"] == "supported"
    for unrelated in ("Penguins weigh 3 kg. [[src:S1]]", "-3 kg. [[src:S1]]"):
        assert support.classify_answer_support(unrelated, sources)["status"] == "unsupported"
