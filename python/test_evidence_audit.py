import json
from types import SimpleNamespace

import pytest

from cephalon_core.schemas import RagSettings, SourceChunk
from cephalon_core.services import generation, support


def _source(number, text, score=1.0):
    return SourceChunk(
        rank=number, source_id=f"S{number}", doc_id="doc", doc_name="paper", chunk_id=f"chunk-{number}",
        score=score, snippet=text, evidence_text=text,
    )


def _draft():
    return support.validate_answer_claims(
        "Whales migrate across oceans. [[src:S1]] Penguins migrate across islands. [[src:S2]]",
        [_source(1, "A tiny flower."), _source(2, "Penguins migrate across islands.")],
    )


def verdict(index, **fields):
    return {"claim_id": f"C{index}", "source_ids": [f"S{index}"], "status": "entailed", "reason": "ok", **fields}


def _merge(*verdicts):
    return generation._merge_semantic_and_deterministic_audits(_draft(), {"claims": list(verdicts)})


def test_omitted_verdict_never_upgrades_unrelated_claim():
    result = _merge(verdict(2))
    assert [c["entailment_status"] for c in result["claims"]] == ["unsupported", "entailed"]
    assert result["unresolved_claim_ids"] == ["C1"]
    assert result["overall"] == "unsupported"


def test_reordered_verdicts_are_matched_by_id_and_citations():
    result = _merge(verdict(2, status="contradicted"), verdict(1))
    assert [c["entailment_status"] for c in result["claims"]] == ["entailed", "contradicted"]
    assert result["unresolved_claim_ids"] == []


@pytest.mark.parametrize("bad", [
    [verdict(1), verdict(1, status="contradicted")],
    [verdict(1, source_ids=["S2"])],
    [verdict(1, claim="A different statement.")],
    [verdict(1, claim_id="C99")],
    [verdict(1, source_ids=None)],
    [{"claim": "Whales migrate across oceans.", "source_ids": ["S1"], "status": "entailed"}],
    [None],
])
def test_unknown_duplicate_or_mismatched_verdict_cannot_promote_claim(bad):
    result = _merge(*bad, verdict(2))
    assert result["claims"][0]["entailment_status"] == "unsupported"
    assert result["rejected_verdict_count"] >= 1


@pytest.mark.parametrize("status", ["unsupported", "contradicted", "unit_mismatch", "missing_cell", "ambiguous_operation"])
def test_numerical_vetoes_always_win(status):
    draft = _draft()
    draft["claims"][0]["numeric_verification"]["status"] = status
    result = generation._merge_semantic_and_deterministic_audits(draft, {"claims": [verdict(1), verdict(2)]})
    assert result["claims"][0]["entailment_status"] == "unsupported"


def test_claims_are_sent_to_validator_with_stable_ids(monkeypatch):
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            content = json.dumps({"claims": [verdict(1)], "overall": "entailed"})
            return json.dumps({"choices": [{"message": {"content": content}}]}).encode()

    def complete(_state, messages, _settings, *, stream, response_format, cancellation=None):
        captured.update(messages=messages, schema=response_format["json_schema"]["schema"])
        return Response()

    monkeypatch.setattr(generation, "_server_completion", complete)
    result = generation.validate_draft_claims(
        SimpleNamespace(), "Penguins can swim. [[src:S1]]", "[[src:S1]] Penguins can swim.", RagSettings(),
    )
    assert result["overall"] == "entailed"
    assert "claim_id" in captured["schema"]["properties"]["claims"]["items"]["required"]
    assert "C1" in captured["messages"][-1]["content"]
    assert "Penguins can swim" not in captured["messages"][0]["content"]


def test_rank_is_not_proof_and_missing_or_unused_citations_remain_visible():
    source = _source(1, "Penguins can swim.")
    wrong = support.classify_answer_support("Whales migrate across oceans. [[src:S1]]", [source])
    assert wrong["status"] == wrong["citations"][0]["status"] == "unsupported"
    uncited = support.classify_answer_support("Penguins can swim. [[src:S1]] Dolphins can swim.", [source])
    assert uncited["status"] != "supported"
    unused = support.classify_answer_support("[[src:S1]]", [source])
    assert unused["status"] != "supported"
    low_rank = support.classify_answer_support("Penguins can swim. [[src:S1]]", [_source(1, "Penguins can swim.", 0.0)])
    assert low_rank["status"] == "supported"


def test_compound_statements_keep_adjacent_citations_and_flag_unverified_tail():
    sources = [_source(1, "Whales migrate across oceans."), _source(2, "Penguins can swim.")]
    clauses = support.validate_answer_claims(
        "Whales migrate across oceans [[src:S1]], but penguins can swim [[src:S2]].", sources,
    )
    assert [claim["source_ids"] for claim in clauses["claims"]] == [["S1"], ["S2"]]
    long = support.classify_answer_support("Whales migrate across oceans. [[src:S1]] " * 33, sources)
    assert long["claim_validation"]["truncated"] is True
    assert long["status"] != "supported"


def test_disabled_repair_returns_reviewed_draft_without_extra_completion(monkeypatch):
    draft = "An unverified answer."
    monkeypatch.setattr(generation, "_draft_answer", lambda *_a, **_k: draft)
    monkeypatch.setattr(generation, "validate_draft_claims", lambda *_a, **_k: {
        "claims": [{"entailment_status": "citation_missing"}], "overall": "unsupported",
    })
    meta = {}
    events = list(generation.stream_response_events(
        SimpleNamespace(), "What happened?", "", [], RagSettings(verified_answer_repair=False), meta,
        response_effort="thorough",
    ))
    assert events[-2:] == [("phase", "reviewed"), ("token", draft)]
    assert meta["repair_attempted"] is False
    assert meta["completion_call_count"] == 2
