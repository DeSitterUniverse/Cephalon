"""Synthetic scorecards exercise pairing, redaction, units and denominator rules."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import benchmark_scorecard as scorecard


def row(recall, seconds, **extra):
    return {"recall_at_k": recall, "elapsed": seconds, "rerank_error": None, **extra}


def compare(before, after, **kwargs):
    return scorecard.compare(before, after, bootstrap=250, seed=41, **kwargs)


def test_paired_metrics_measure_actual_pairs_and_direction_not_input_order():
    before = {"x": row(1, 1), "y": row(0, 2), "z": row(0, 9)}
    after = {"z": row(1, 7), "y": row(1, 4), "x": row(1, 1)}
    result = compare(before, after)
    metrics = result["aggregate"]["metrics"]
    assert metrics["recall_at_k"]["delta"] == pytest.approx(2 / 3, abs=1e-6)
    assert metrics["recall_at_k"]["wins"] == 2 and metrics["recall_at_k"]["ties"] == 1
    assert metrics["elapsed"]["wins"] == metrics["elapsed"]["losses"] == 1
    assert metrics["elapsed"]["p50"]["baseline"] == 2
    assert metrics["elapsed"]["p95"]["baseline"] == pytest.approx(8.3)
    assert metrics["elapsed"]["p95"]["candidate"] == pytest.approx(6.7)
    assert metrics["elapsed"]["p95"]["delta"] == pytest.approx(-1.6)
    assert metrics["recall_at_k"]["ci95"][0] <= 2 / 3 <= metrics["recall_at_k"]["ci95"][1]
    assert compare(dict(reversed(before.items())), after) == result


def test_every_case_improves_by_the_same_amount_so_paired_ci_has_zero_width():
    old = {"a": row(0, 1), "b": row(0.5, 3), "c": row(0.75, 5)}
    new = {key: row(value["recall_at_k"] + 0.25, value["elapsed"] - 0.2) for key, value in old.items()}
    result = compare(old, new)
    assert result["aggregate"]["metrics"]["recall_at_k"]["ci95"] == [0.25, 0.25]


def test_partial_runs_require_explicit_intersection_and_count_unmatched_errors():
    before = {"private-x": row(1, 1), "private-y": row(0, 2, rerank_error="sensitive details")}
    after = {"private-x": row(0, 3, rerank_error="private error"), "private-z": row(1, 1)}
    with pytest.raises(ValueError, match="case"):
        compare(before, after)
    result = compare(before, after, allow_partial=True)
    assert result["paired_cases"] == result["baseline_only"] == result["candidate_only"] == 1
    assert result["all_errors"]["baseline"] == 1
    assert result["aggregate"]["errors"]["candidate_only"] == 1
    assert result["aggregate"]["metrics"]["elapsed"]["ci95"] is None
    assert "private" not in json.dumps(result) and "sensitive" not in json.dumps(result)
    with pytest.raises(ValueError, match="case"):
        compare({"a": row(1, 1)}, {"b": row(1, 1)}, allow_partial=True)


def test_v2_abstention_citations_and_joint_pass_are_conditionally_paired():
    def run(answerable, missing, unscorable):
        return {
            "top_k": 10, "meta": {"metrics_version": 2},
            "results": [
                {"eval_id": "a", "case": {"domain": "public"}, "metrics": answerable},
                {"eval_id": "b", "case": {"domain": "public"}, "metrics": missing},
                {"eval_id": "c", "case": {"domain": "other"}, "metrics": unscorable},
            ],
        }

    before = run(
        {"over_refusal": 1, "scorable": 1, "end_to_end_pass": 0},
        {"correct_refusal": 0, "scorable": 1, "end_to_end_pass": 0},
        {"over_refusal": 0, "scorable": 0, "citation_evidence_precision": 0.5},
    )
    after = run(
        {"over_refusal": 0, "scorable": 1, "end_to_end_pass": 1, "citation_evidence_precision": 1},
        {"correct_refusal": 1, "scorable": 1, "end_to_end_pass": 1},
        {"over_refusal": 0, "scorable": 0, "citation_evidence_precision": 1},
    )
    result = compare(before, after)
    metrics = result["aggregate"]["metrics"]
    assert metrics["over_refusal"]["pairs"] == 2 and metrics["over_refusal"]["wins"] == 1
    assert metrics["correct_refusal"]["pairs"] == 1
    assert metrics["end_to_end_pass"]["pairs"] == 2
    assert metrics["citation_evidence_precision"]["pairs"] == 1
    assert metrics["citation_evidence_precision"]["candidate_only"] == 1
    assert len(result["groups"]["domain"]) == 2
    with pytest.raises(ValueError, match="top_k"):
        compare(before, {**after, "top_k": 5})
    with pytest.raises(ValueError, match="version"):
        compare(before, {**after, "meta": {"metrics_version": 1}})


def test_grouping_supports_redacted_files_and_never_prints_identifiers_or_raw_errors():
    cases = {
        "secret-001": row(1, 1, rerank_error="Prompt and file: hidden"),
        "secret-002": row(1, 2), "private-001": row(0, 3),
    }
    data = compare(cases, cases, group_by=["id_prefix"])
    assert len(data["groups"]["id_prefix"]) == 2
    assert sorted(group["cases"] for group in data["groups"]["id_prefix"].values()) == [1, 2]
    assert not any(word in json.dumps(data) for word in ("secret", "hidden", "private"))
    by_label = compare(cases, cases, labels={key: "Public" for key in cases}, show_groups=True)
    assert by_label["groups"]["group"]["Public"]["cases"] == 3


def test_unversioned_refusal_only_data_requires_positive_identification_of_the_grader():
    refusal = {"a": {"correct_refusal": 1}}
    with pytest.raises(ValueError, match="version 2"):
        compare(refusal, refusal)
    result = compare(refusal, refusal, assume_v2=True)
    assert result["conditions"]["metrics_version"] == 2
    assert result["conditions"]["metric_versions_explicit"] is False
    with pytest.raises(ValueError, match="refusal class"):
        compare(refusal, {"a": {"over_refusal": 0}}, assume_v2=True)


def test_labels_must_agree_and_repeated_cases_are_rejected_in_nested_runs():
    with pytest.raises(ValueError, match="labels disagree"):
        compare({"a": row(1, 1, domain="biology")}, {"a": row(1, 1, domain="history")})
    sample = {"eval_id": "same", "metrics": row(1, 1)}
    duplicated = {"results": [sample, sample]}
    with pytest.raises(ValueError, match="Duplicate"):
        compare(duplicated, duplicated)


@pytest.mark.parametrize("bad", [
    {"case_count": 3}, {"elapsed": -1}, {"elapsed": float("nan")}, {"recall_at_k": 1.5},
    {"over_refusal": 1, "correct_refusal": 1}, {"elapsed": "1.5"},
])
def test_bogus_or_already_aggregated_rows_are_rejected(bad):
    with pytest.raises(ValueError):
        compare({"a": row(1, 2)}, {"a": {**row(1, 2), **bad}})


def test_cli_output_contains_no_ids_paths_or_duplicate_cases(tmp_path):
    sample = tmp_path / "secret-name.json"
    sample.write_text(json.dumps({"secret-id": row(1, 1)}))
    cmd = [sys.executable, str(Path(scorecard.__file__)), str(sample), str(sample), "--bootstrap", "100"]
    result = subprocess.run(cmd, capture_output=True, encoding="utf-8", check=True)
    assert json.loads(result.stdout)["paired_cases"] == 1
    assert "secret" not in result.stdout
    sample.write_text('{"secret-id": {}, "secret-id": {}}')
    invalid = subprocess.run(cmd, capture_output=True, encoding="utf-8")
    assert invalid.returncode != 0 and "secret" not in invalid.stderr
