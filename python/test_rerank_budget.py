"""Opt-in shortlist invariants and listwise worker telemetry."""

import asyncio
from types import SimpleNamespace

import pytest

from cephalon_core import storage
from cephalon_core.config import EMBEDDING_DIMENSION, Settings
from cephalon_core.schemas import RagSettings
from cephalon_core.services import embedding_runtime, ingestion, rerank_budget, reranker_runtime, retrieval
from cephalon_core.services.evidence_ledger import plan_requirements


def candidate(key, source="primary", text="Unrelated text", **fields):
    return {"id": key, "doc_id": source, "text": text, **fields}


def test_soft_budget_keeps_anchors_literals_named_papers_sources_and_subqueries_in_input_order():
    prompt = 'Compare the paper "Aurora Results" with C++ and IL-6 at pH < 7.'
    rows = [
        candidate("anchor", dense_rank=1, subquery_ids=["q1"]),
        candidate("ordinary"),
        candidate("first-word", lexical_rank=1),
        candidate("colliding", text="C# IL 6 pH > 7"),
        candidate("literal1", text="Use C++."),
        candidate("literal2", text="IL-6 was detected."),
        candidate("literal3", text="Status at pH<7."),
        candidate("other-query", subquery_ids=["q2"]),
        candidate("named-1", "paper", document_name="Aurora Results.pdf"),
        candidate("named-2", "paper", document_name="Aurora Results.pdf"),
        candidate("unseen", "another"),
        candidate("memory", "core_memory"),
    ]
    short, stats = rerank_budget.shortlist(prompt, rows, plan_requirements(prompt, []), limit=2, final_count=2)
    assert short == [row for row in rows if row["id"] not in {"ordinary", "colliding"}]
    assert stats["submitted_count"] == stats["protected_count"] == 10
    assert stats["source_count"] == 4 and stats["over_limit"]
    assert stats["protected_by_reason"]["literal"] == 3
    assert stats["protected_by_reason"]["named_document"] == 2
    assert stats["protected_by_reason"]["subquery"] == 2


def test_limit_never_reduces_context_quota_or_skips_literal_checks_for_long_prompts():
    rows = [candidate(str(i)) for i in range(20)]
    rows[-1]["text"] = "The finding is double blind."
    prompt = "statement " * 40 + "“double blind”"
    short, stats = rerank_budget.shortlist(prompt, rows, [], limit=1, final_count=4)
    assert short == [*rows[:3], rows[-1]]
    assert stats["omitted_count"] == 16
    overflow = " ".join(f"IL-{i}" for i in range(40))
    assert rerank_budget.shortlist(overflow, rows, [], limit=1, final_count=1)[0] == rows
    assert rerank_budget.shortlist(prompt, rows, [], limit=None, final_count=1)[0] == rows
    assert RagSettings().rerank_candidate_limit is None
    for invalid in (0, -1, 257):
        with pytest.raises(ValueError):
            RagSettings(rerank_candidate_limit=invalid)


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("CEPHALON_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CEPHALON_METRICS_DIR", str(tmp_path / "metrics"))
    config = Settings()
    state = SimpleNamespace(
        sqlite=storage.connect_sqlite(config), lance=storage.connect_lance(config), settings=config,
        embedder=True, reranker_runtime_status={"status": "idle"},
    )
    query = [1.0] + [0.0] * (EMBEDDING_DIMENSION - 1)
    monkeypatch.setattr(embedding_runtime, "embed", lambda _state, _role, texts: [query[:] for _ in texts])
    settings = RagSettings(
        child_target_tokens=32, child_max_tokens=32, parent_target_tokens=96, parent_max_tokens=96,
        top_k=12, rerank_top_n=2, hierarchical_context=False, conversation_memory=False,
    )
    path = tmp_path / "aurora.md"
    path.write_text("\n\n".join(
        f"Aurora patterns at the pole were measured on observation {i}. " * 3 for i in range(20)
    ), encoding="utf-8")
    result = asyncio.run(ingestion.process_single_file(state, str(path), settings))
    assert result["status"] == "ready" and result["chunks"] >= 12, result

    def ask(limit, prompt="aurora patterns"):
        request = settings.model_copy(update={"rerank_candidate_limit": limit})
        return asyncio.run(retrieval.retrieve_context(state, prompt, query, request))

    yield state, ask
    state.sqlite.close()


def test_real_hybrid_candidates_are_reduced_only_on_request_and_cache_hits_do_not_restore_health(library, monkeypatch):
    state, ask = library
    calls = []

    def worker(_state, prompt, documents):
        calls.append((prompt, len(documents)))
        if prompt == "aurora failure":
            raise RuntimeError("Worker stopped")
        return [{"index": index, "score": 1 / (1 + index)} for index in range(len(documents))]

    monkeypatch.setattr(reranker_runtime, "rerank", worker)
    baseline = ask(None)[2]["trace"]
    assert baseline["rerank_source"] == "worker"
    assert len(baseline["fused_candidates"]) == len(baseline["reranked_candidates"]) == 12
    assert state.reranker_runtime_status["status"] == "running"
    trial = ask(4)[2]["trace"]
    assert calls == [("aurora patterns", 12), ("aurora patterns", 4)]
    assert trial["rerank_budget"]["submitted_count"] == len(trial["reranked_candidates"]) == 4
    assert len([row for row in trial["unused_candidates"] if "budget" in row["reason"]]) == 8
    assert trial["latency"]["rerank_worker_ms"] >= 0
    assert trial["latency"]["rerank_shortlist_ms"] >= 0
    fallback = ask(4, "aurora failure")[2]["trace"]
    assert fallback["rerank_source"] == "fallback" and fallback["reranker_degraded"]
    assert len(fallback["reranked_candidates"]) == 12
    assert all(row["rerank_score"] is None for row in fallback["reranked_candidates"])
    cached = ask(4)[2]["trace"]
    assert cached["rerank_source"] == "cache" and cached["latency"]["rerank_worker_ms"] == 0
    assert cached["reranked_candidates"] == trial["reranked_candidates"]
    assert state.reranker_runtime_status == {"status": "error", "last_failure": "Worker stopped"}
    assert len(calls) == 3
    assert ask(None, "aurora recovery")[2]["trace"]["rerank_source"] == "worker"
    assert state.reranker_runtime_status == {"status": "running", "last_failure": None}
