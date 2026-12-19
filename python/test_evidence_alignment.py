"""Synthetic text targets for the parallel PDF layout diagnostic."""

import pytest

from cephalon_core.services import evaluation


LOCATION = {"doc_id": "paper", "document_version": "v2", "chunk_id": "passage", "page_number": 5}
CLAIM = "The filter retained 7 mg."
ANSWER = CLAIM + " [[src:S1]]"
DIAGNOSTICS = {"citation_literal_precision", "citation_literal_recall", "citation_layout_recovery"}


def source(text, **changes):
    return {**LOCATION, "source_id": "S1", "evidence_text": text, **changes}


def grade(sources, terms, *, location=LOCATION, answer=ANSWER):
    return evaluation.answer_metrics(
        item={"gold_evidence": [{**location, "text_contains": terms}], "accepted_answers": ["7 mg"]},
        sources=sources, answer=answer,
    )


def test_formatting_only_recovery_never_changes_any_original_v2_measure_or_joint_pass(monkeypatch):
    sources = [source("The ﬁlter \t retained\u00a07\nmg.")]
    scores = grade(sources, [CLAIM])
    assert scores["citation_literal_precision"] == scores["citation_literal_recall"] == 1
    assert scores["citation_layout_recovery"] == 1
    assert scores["citation_evidence_precision"] == scores["citation_evidence_recall"] == 0
    assert scores["end_to_end_pass"] == 0
    monkeypatch.setattr(evaluation, "_literal_diagnostics", lambda *args: {})
    assert {k: v for k, v in scores.items() if k not in DIAGNOSTICS} == grade(sources, [CLAIM])


def test_an_exact_match_keeps_a_strict_pass_and_never_counts_as_layout_recovery():
    scores = grade([source(CLAIM)], [CLAIM])
    assert scores["citation_literal_recall"] == scores["citation_evidence_recall"] == 1
    assert scores["end_to_end_pass"] == 1
    assert scores["citation_layout_recovery"] == 0


@pytest.mark.parametrize(("literal", "visible"), [
    ("efficient flows", "eﬃcient\r\n ﬂows"),
    ("observation", "obser\u00ad\nvation"),
    ("re\u00adproducible", "reproducible"),
    ("−7 mV", "−7\u2009mV"),
    ("did not improve", "did\nnot   improve"),
])
def test_formatting_equivalences_work_in_either_direction(literal, visible):
    for term, text in ((literal, visible), (visible, literal)):
        assert grade([source(text)], [term])["citation_literal_recall"] == 1


@pytest.mark.parametrize(("literal", "visible"), [
    ("7 m", "−7 m"), ("7 m", "- 7  m"), ("7 m", "+7 m"), ("−7 m", "7 m"),
    ("7 m", "17 m"), ("7 m", "1.7  m"), ("7 m", "1e−7 m"), ("7", "7.9"),
    ("7 m", "7 M"), ("7 m", "7 ms"), ("7 m", "7 m²"), ("7 m", "7 m / s"),
    ("7 m", "7 m^2"), ("7 m", "7 m⁻¹"), ("7 mg", "7 µg"), ("7 mV", "7 MV"),
    ("12 mg", "1 2 mg"), ("12 mg", "1\u00ad2 mg"), ("12 mg", "1-\n2 mg"),
    ("effective", "not effective"), ("effective", "ineffective"), ("effective", "wasn't effective"),
    ("increased", "did not\nincrease"), ("did not improve", "did improve"),
    ("cofactor", "co-\nfactor"), ("", "empty"), ("  ", "empty"),
])
def test_scientific_tokens_and_negation_are_not_relaxed(literal, visible):
    scores = grade([source(visible)], [literal])
    assert scores["citation_literal_recall"] == scores["citation_literal_precision"] == 0
    assert scores["citation_layout_recovery"] == 0


@pytest.mark.parametrize("change", [
    {"doc_id": "other"}, {"chunk_id": "sibling"}, {"document_version": "v1"},
    {"document_version": None}, {"page_number": 6}, {"page_number": None},
])
def test_layout_match_never_overrides_identity(change):
    scores = grade([source("7\nmg", **change)], ["7 mg"])
    assert scores["citation_literal_recall"] == scores["citation_layout_recovery"] == 0


def test_slice_before_normalizing_and_never_borrow_a_siblings_text_or_join_across_spans():
    prefix, suffix = "The ﬁlter retained", "7  mg."
    first = {**LOCATION, "evidence_start": 0, "evidence_end": len(prefix), "resolution": "exact"}
    second = {
        **first, "chunk_id": "sibling", "page_number": 6,
        "evidence_start": len(prefix) + 1, "evidence_end": len(prefix) + 1 + len(suffix),
    }
    sources = [source(prefix + "\n" + suffix, provenance={"evidence_spans": [first, second]})]
    assert grade(sources, ["7 mg"])["citation_literal_recall"] == 0
    other = {**LOCATION, "chunk_id": "sibling", "page_number": 6}
    assert grade(sources, ["7 mg"], location=other)["citation_layout_recovery"] == 1
    for terms in ([CLAIM], ["filter", "7 mg"]):
        assert grade(sources, terms, location={"doc_id": "paper"})["citation_literal_recall"] == 0
    for change in ({"resolution": "ambiguous"}, {"doc_id": "other"}, {"document_version": "old"},
                   {"evidence_start": -1}, {"evidence_end": 999}):
        sources[0]["provenance"]["evidence_spans"] = [first, {**second, **change}]
        assert grade(sources, ["7 mg"], location=other)["citation_literal_recall"] == 0


def test_all_terms_required_and_only_visible_unique_references_earn_credit():
    sources = [source("7\nmg"), source(CLAIM, source_id="S2")]
    assert grade(sources, ["filter", "7 mg"])["citation_literal_recall"] == 0
    assert grade([source("", snippet=CLAIM)], ["7 mg"])["citation_literal_recall"] == 0
    assert grade([source(CLAIM)] * 2, ["7 mg"])["citation_literal_recall"] == 0
    assert grade(sources, ["7 mg"], answer=CLAIM)["citation_literal_recall"] == 0
    result = evaluation.answer_metrics(
        item={"gold_evidence": [{**LOCATION, "text_contains": [t]} for t in ("7 mg", "absent")]},
        sources=sources, answer=ANSWER + " [[src:missing]]",
    )
    assert result["citation_literal_precision"] == result["citation_literal_recall"] == 0.5
    assert result["citation_layout_recovery"] == 0.5
    plain = evaluation.answer_metrics(item={"expected_doc_ids": ["paper"]}, sources=sources, answer=ANSWER)
    assert not DIAGNOSTICS.intersection(plain)
