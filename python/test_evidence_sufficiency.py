import asyncio
from pathlib import Path

import pytest

from cephalon_core.schemas import RagSettings, SourceChunk
from cephalon_core.services import observability, retrieval_control
from cephalon_core.services.evidence_ledger import build_evidence_ledger


def source(index, text, **overrides):
    return SourceChunk(**{
        "rank": index, "source_id": f"S{index}", "doc_id": f"d{index}", "doc_name": f"paper-{index}",
        "chunk_id": f"chunk-{index}", "score": 0.8, "rerank_score": 0.8, "vector_score": 0.6,
        "snippet": text, "subquery_id": "q1", **overrides,
    })


def assess(query, sources):
    ledger = build_evidence_ledger("query", query, [{"id": "q1", "text": query}], sources)
    return ledger, observability.no_answer_diagnostics(sources, ledger=ledger)


def test_diversity_zero_scores_and_large_fallback_prior_are_never_proof():
    sources = [source(i, "Unrelated data.", score=0, vector_score=0, rerank_score=0) for i in (1, 2)]
    result = observability.no_answer_diagnostics(sources)
    assert result["no_answer"] is True
    assert result["confidence"] < 0.35
    degraded = observability.no_answer_diagnostics([source(1, "No match.", score=4.7, vector_score=0, rerank_score=None)])
    assert degraded["no_answer"] is True
    assert degraded["top_scores"]["rerank"] is None
    assert degraded["assessment_mode"] == "degraded"


@pytest.mark.parametrize("query", [
    "What is the capital of Antarctica according to the support policy?",
    "According to the support policy, what is the capital of Antarctica?",
    "What was the P2 response target in 2024?",
])
def test_matching_document_and_subquery_are_insufficient_for_an_unrelated_fact(query):
    text = (Path(__file__).parents[1] / "docs/demo-files/support-policy.md").read_text(encoding="utf-8")
    ledger, result = assess(query, [source(1, text, doc_name="support-policy.md")])
    assert not ledger["summary"]["sufficient"]
    assert result["no_answer"] is True
    assert "missing_evidence" in result["reasons"]


def test_supported_lookup_survives_missing_reranker_without_faking_a_score():
    ledger, result = assess(
        "What is the response target for a model loading issue?",
        [source(1, "| P2 | Model fails to load | 1 business day |", rerank_score=None)],
    )
    assert ledger["summary"]["sufficient"] == 1
    assert result["no_answer"] is False
    assert result["assessment_mode"] == "degraded"


def test_empty_compressed_evidence_and_embedded_questions_do_not_prove_an_answer():
    question = "Which enzyme controls synthesis?"
    for src in (source(1, "An enzyme controls synthesis.", evidence_text=""), source(2, question)):
        ledger, result = assess(question, [src])
        assert ledger["summary"]["sufficient"] == 0
        assert result["no_answer"] is True


def test_conflicting_excerpts_and_partial_queries_remain_distinct():
    query = "What latency was measured?"
    sources = [source(1, "The measured latency was 4 ms."), source(2, "The measured latency was 8 ms.")]
    ledger, result = assess(query, sources)
    assert ledger["summary"]["conflicting"] == 1
    assert result["evidence_status"] == "conflicting"
    assert ledger["conflicts"][0]["evidence_ids"] == ["E1", "E2"]
    parts = [{"id": "q1", "text": query}, {"id": "q2", "text": "Which enzyme controls synthesis?"}]
    ledger = build_evidence_ledger("case", "two questions", parts, sources[:1])
    result = observability.no_answer_diagnostics(sources[:1], ledger=ledger)
    assert result["evidence_status"] == "partial"
    assert result["no_answer"] is False


def test_comparison_identifies_each_missing_topic_and_rejects_references():
    question = 'Compare methods, findings and limitations in papers "Mars Survey" and "Venus Analysis".'
    sources = [
        source(1, "We used a new method for measuring ancient terrain across the full planet in all seasons from several orbiting instruments.", doc_name="Mars Survey.pdf"),
        source(2, "Our results show that the average slope reached a peak of 14 degrees in the northern regions across both seasonal transitions.", doc_name="Mars Survey.pdf", doc_id="d1"),
        source(3, "References: We used methods and reported results and limitations from multiple scientific studies published on terrestrial planets for decades.", doc_name="Venus Analysis.pdf"),
    ]
    ledger, result = assess(question, sources)
    rows = ledger["comparison_matrix"]
    assert rows[0]["cells"]["method"]["source_ids"] == ["S1"]
    assert rows[0]["cells"]["result"]["source_ids"] == ["S2"]
    assert rows[0]["cells"]["limitation"]["status"] == "missing"
    assert all(cell["status"] == "missing" for cell in rows[1]["cells"].values())
    assert result["evidence_status"] == "partial"


def _gap_state(context):
    return context, [], {
        "query_id": "q", "evidence_ledger": {"requirements": [{"id": "R1", "text": "missing", "status": "missing"}]},
        "search_modes": [], "trace": {},
    }


def test_gap_deadline_includes_query_embedding(monkeypatch):
    calls = []

    async def search(*_args):
        calls.append("initial")
        return _gap_state("Evidence " * 100)

    async def slow(*_args):
        await asyncio.sleep(1)
        return []

    monkeypatch.setattr(retrieval_control.retrieval, "retrieve_context", search)
    monkeypatch.setattr(retrieval_control.retrieval, "get_query_embedding", slow)
    monkeypatch.setattr(retrieval_control, "GAP_TIMEOUT_SECONDS", 0.01)
    _, _, meta = asyncio.run(retrieval_control.retrieve_with_gap_control(None, "query", [], RagSettings(), enable_gap_round=True))
    assert calls == ["initial"]
    assert meta["trace"]["gap_retrieval"]["status"] == "timeout"


def test_gap_half_budget_charges_formatted_label_and_separator(monkeypatch):
    async def search(_app, query, *_args):
        if query == "query":
            return _gap_state("Tiny context.")
        return "answer", [source(1, "yes", doc_name="A long source label" * 20)], {}

    async def embed(*_args):
        return []

    monkeypatch.setattr(retrieval_control.retrieval, "retrieve_context", search)
    monkeypatch.setattr(retrieval_control.retrieval, "get_query_embedding", embed)
    context, sources, meta = asyncio.run(retrieval_control.retrieve_with_gap_control(None, "query", [], RagSettings(), enable_gap_round=True))
    assert context == "Tiny context."
    assert not sources
    trace = meta["trace"]["gap_retrieval"]
    assert trace["added_context_tokens"] == 0
    assert trace["token_budget"] <= retrieval_control.estimate_tokens(context) // 2
