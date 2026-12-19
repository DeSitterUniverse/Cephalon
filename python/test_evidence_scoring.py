"""Small public end-to-end grading fixtures independent of any private library."""

import sqlite3

import pytest
from pydantic import ValidationError

from cephalon_core import storage
from cephalon_core.config import Settings
from cephalon_core.schemas import EvalItem
from cephalon_core.services import evaluation


WORKBOOK = {"doc_id": "gold", "document_version": "v1", "table_id": "measurements"}
GOLD_CELL = {**WORKBOOK, "id": "E1", "source_kind": "cell", "cell_refs": ["Sheet1!B2"]}
ITEM = {"expected_doc_ids": ["gold"], "gold_evidence": [GOLD_CELL], "accepted_answers": ["20 kg"]}
SOURCE = {**GOLD_CELL, "source_id": "S1", "evidence_text": "The payload weighed 20 kg."}


@pytest.mark.parametrize("field", ["document_id_map", "_resolved_doc_ids_by_key"])
def test_manifest_keys_are_resolved_before_scoring_and_persistence(field):
    case = {
        **ITEM, "id": "mass", "question": "What was the mass?",
        field: {"manifest-key": "gold"},
        "gold_evidence": [{**GOLD_CELL, "doc_id": "manifest-key"}],
    }
    item = EvalItem.model_validate(case).model_dump()
    assert item["gold_evidence"][0]["doc_id"] == "gold"
    assert case["gold_evidence"][0]["doc_id"] == "manifest-key"
    assert field not in item
    scores = evaluation.answer_metrics(item=item, answer="The payload weighed 20 kg. [[src:S1]]", sources=[SOURCE])
    assert scores["citation_evidence_recall"] == scores["cell_citation_recall"] == 1
    wrong = {**SOURCE, "doc_id": "manifest-key"}
    scores = evaluation.answer_metrics(item=item, answer="The payload weighed 20 kg. [[src:S1]]", sources=[wrong])
    assert scores["citation_evidence_recall"] == scores["cell_citation_recall"] == 0


@pytest.mark.parametrize(("key", "mapping"), [
    ("unknown", {"paper": "gold"}),
    ("paper", {"paper": "wrong"}),
    ("gold", {"gold": "other"}),
])
def test_manifest_map_rejects_missing_unexpected_and_shadowed_document_ids(key, mapping):
    with pytest.raises(ValidationError, match="document"):
        EvalItem.model_validate({
            **ITEM, "id": "mass", "question": "What was the mass?", "expected_doc_ids": ["gold", "other"],
            "document_id_map": mapping, "gold_evidence": [{**GOLD_CELL, "doc_id": key}],
        })


def test_numeric_grader_respects_complete_units_and_unicode_signs():
    item = {"numeric_assertions": [{"expected_value": 7, "unit": "m"}]}
    for answer in ("7 m/s", "7 m^2", "−7 m"):
        assert evaluation.answer_metrics(item=item, answer=answer, sources=[])["numeric_accuracy"] == 0
    signed = {"numeric_assertions": [{"expected_value": -7, "unit": "μV"}]}
    assert evaluation.answer_metrics(item=signed, answer="−7 µV", sources=[])["numeric_accuracy"] == 1


@pytest.mark.parametrize("other", [
    {"doc_id": "wrong"},
    {"document_version": "v0"},
    {"table_id": "other"},
    {"document_version": None},
])
def test_same_address_in_other_workbook_version_or_table_earns_no_credit(other):
    sources = [SOURCE, {**SOURCE, **other, "source_id": "S2"}]
    scores = evaluation.answer_metrics(item=ITEM, answer="The payload weighed 20 kg. [[src:S2]]", sources=sources)
    assert scores["citation_id_validity"] == 1
    assert scores["citation_evidence_precision"] == 0
    assert scores["cell_citation_precision"] == scores["cell_citation_recall"] == 0
    assert scores["end_to_end_pass"] == 0
    if "doc_id" in other or "document_version" in other:
        assert scores["citation_source_recall"] == 0


def test_incomplete_gold_cell_identity_is_explicitly_unscorable():
    item = {**ITEM, "gold_evidence": [{**GOLD_CELL, "document_version": None}]}
    scores = evaluation.answer_metrics(item=item, answer="The payload weighed 20 kg. [[src:S1]]", sources=[SOURCE])
    assert scores["cell_citation_scorable"] == scores["scorable"] == 0
    assert "cell_citation_precision" not in scores
    assert "end_to_end_pass" not in scores


def test_claim_and_joint_evidence_require_actual_attached_support():
    source = {"source_id": "S1", "doc_id": "gold", "evidence_text": "The method achieved 95% accuracy."}
    item = {"expected_doc_ids": ["gold"], "accepted_answers": ["95%"]}
    good = evaluation.answer_metrics(item=item, answer="The method achieved 95% accuracy. [[src:S1]]", sources=[source])
    assert good["citation_completeness"] == good["claim_support_precision"] == good["end_to_end_pass"] == 1
    wrong = evaluation.answer_metrics(
        item=item, answer="The method achieved 95% accuracy and reduced latency by 81 ms. [[src:S1]]", sources=[source],
    )
    assert wrong["accepted_answer_match"] == 1
    assert wrong["claim_support_precision"] == wrong["end_to_end_pass"] == 0
    uncited = evaluation.answer_metrics(item=item, answer="The method achieved 95% accuracy.", sources=[source])
    assert uncited["citation_source_recall"] == uncited["citation_completeness"] == uncited["end_to_end_pass"] == 0


@pytest.mark.parametrize("text", ["p-7", "p−7", "− 7", "− 7 kg", "−\u20097 kg"])
def test_unsigned_suffix_of_signed_number_cannot_earn_positive_credit(text):
    assertion = {"expected_value": 7, "unit": "kg" if text.endswith("kg") else None}
    item = {"numeric_assertions": [assertion]}
    assert evaluation.answer_metrics(item=item, answer=text, sources=[])["numeric_accuracy"] == 0
    if text.startswith("−"):
        assertion["expected_value"] = -7
        assert evaluation.answer_metrics(item=item, answer=text, sources=[])["numeric_accuracy"] == 1


def test_numeric_assertions_bind_units_and_ignore_citation_tokens():
    item = {"numeric_assertions": [{"expected_value": 12, "unit": "kg"}]}
    scores = evaluation.answer_metrics(item=item, answer="12 ms and 27 kg [[src:12]]", sources=[])
    assert scores["numeric_accuracy"] == 0
    assert evaluation.answer_metrics(item=item, answer="12 kg", sources=[])["numeric_accuracy"] == 1


def test_persisted_v2_scores_use_conditional_denominators_and_preserve_v1_in_metadata():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    storage.run_migrations(db, Settings())
    sources = [SOURCE, {**SOURCE, "doc_id": "wrong", "source_id": "S2"}]
    run = evaluation.run_eval_set(
        db,
        [{**ITEM, "id": "cell"}, {"id": "missing", "expected_refusal": True}, {"id": "unlabelled"}],
        "test", {"cell": sources}, 2,
        answers_by_id={"cell": "The payload weighed 20 kg. [[src:S2]]", "missing": "Not enough evidence.", "unlabelled": ""},
        sources_by_id={"cell": sources}, run_meta={"metrics_version": 1, "label": "demo"},
    )
    assert run["meta"]["metrics_version"] == 2
    assert run["meta"]["label"] == "demo"
    assert run["meta"]["legacy_metrics_by_id"]["cell"]["cell_citation_recall"] == 1
    assert run["aggregate"]["cell_citation_recall"] == 0
    assert run["aggregate"]["correct_refusal"] == 1
    assert run["aggregate"]["over_refusal"] == 0
    assert run["aggregate"]["end_to_end_pass"] == 0.5
    assert run["aggregate"]["metric_counts"]["correct_refusal"] == 1
    assert run["aggregate"]["metric_counts"]["end_to_end_pass"] == 2
    db.close()
