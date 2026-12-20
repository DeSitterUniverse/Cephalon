"""Scientific benchmarks must measure the evidence seen by each writer."""

from dataclasses import asdict, replace
import json

import pytest

from scripts import science_evaluation as ev, science_replay


PARAGRAPH = "After six weeks the study showed a lower latency of 18 ms under load."
CASE = ev.Question("2101.00001", "a", "Which latency?", ("18 ms", "eighteen milliseconds"), (PARAGRAPH,), False)
SOURCES = [{"source_id": "S1", "evidence_text": PARAGRAPH},
           {"source_id": "S2", "evidence_text": "Unrelated passage", "snippet": PARAGRAPH}]


def test_paper_split_and_question_sampling_do_not_use_answers_to_rank_models():
    def annotation(absent=False):
        return {"answer": {"unanswerable": absent, "evidence": [] if absent else [PARAGRAPH],
                           "yes_no": None if absent else False, "free_form_answer": "", "extractive_spans": []}}

    def paper(n):
        return {"qas": [
            {"question_id": f"{n}a", "question": "A?", "answers": [annotation()]},
            {"question_id": f"{n}b", "question": "B?", "answers": [annotation(True), annotation()]},
            {"question_id": f"{n}c", "question": "C?", "answers": [annotation(True)]},
        ]}

    papers = {"2001.10001": paper(1), "2002.10002": paper(2)}
    questions = ev.sample(papers, 2, 4)
    assert questions == ev.sample(dict(reversed(list(papers.items()))), 2, 4)
    assert [q.unanswerable for q in questions] == [True, False, True, False]
    assert questions[1].alternatives == ("no",)
    assert ev.sample(papers, 1, 2) == questions[:2]
    with pytest.raises(ValueError):
        ev.sample(papers, 3, 2)


def test_alternative_wording_and_citation_quality_are_independent():
    good = ev.score(CASE, "Eighteen milliseconds. [[src:S1]]", SOURCES)
    assert good["best_token_f1"] == good["passage_precision"] == good["passage_recall"] == 1
    mixed = ev.score(CASE, "18 ms [[src:S1]][[src:S2]][[src:S9]]", SOURCES)
    assert mixed["best_token_f1"] == mixed["passage_recall"] == 1
    assert mixed["passage_precision"] == pytest.approx(1 / 3)
    assert not mixed["valid_citation_ids"]
    wrong = ev.score(CASE, "−18 ms [[src:S2]]", SOURCES)
    assert wrong["evidence_found"] and not wrong["evidence_cited"]
    assert wrong["best_token_f1"] < 1
    duplicate = ev.score(CASE, "18 ms [[src:S1]]", [SOURCES[0]] * 2)
    assert not duplicate["valid_citation_ids"] and not duplicate["passage_precision"]


def test_evidence_omission_and_negative_cases_have_separate_denominators():
    empty = ev.score(CASE, "", [])
    assert not empty["answered"] and not empty["passage_recall"]
    negative = replace(CASE, unanswerable=True, alternatives=(), evidence=())
    marked = ev.score(negative, "This result is not specified in the paper.", [])
    assert marked == {"answered": 1, "absence_language": 1}
    result = ev.summarize([{"seconds": 1, "metrics": empty, "error": "timeout"},
                           {"seconds": 2, "metrics": marked}])
    assert result["errors"] == 1 and result["median_seconds"] == 1.5
    assert result["passage_precision"] == {"mean": 0, "n": 1}
    assert result["absence_language"] == {"mean": 1, "n": 1}


def test_reviewer_does_not_see_model_identity_timing_or_automatic_grades(tmp_path):
    left = dict(case=asdict(CASE), answer="left response", sources=SOURCES,
                pdf_sha256="a", model="SecretAlpha", seconds=457, metrics={"automatic": 0})
    right = {**left, "answer": "right response", "model": "SecretBeta"}
    folder = tmp_path / "pair"
    ev.blind_review([left], [right], folder)
    raw = (folder / "review.json").read_text(encoding="utf-8")
    assert all(s not in raw for s in ("Secret", "457", "automatic"))
    pairs, key = json.loads(raw), json.loads((folder / "key.json").read_text())
    with pytest.raises(ValueError):
        ev.review_summary(pairs, key)
    for side in pairs[0]["answers"]:
        side["ratings"] = dict.fromkeys(ev.RUBRIC, side["answer"].startswith("left"))
        side["ratings"]["units_correct"] = "n/a"
    summary = ev.review_summary(pairs, key)
    assert summary["left"]["correct"] == {"passed": 1, "rated": 1}
    assert summary["right"]["correct"] == {"passed": 0, "rated": 1}
    assert summary["right"]["units_correct"]["rated"] == 0
    with pytest.raises(ValueError):
        ev.blind_review([left, left], [right], tmp_path / "duplicate")
    with pytest.raises(ValueError):
        ev.blind_review([left], [{**right, "pdf_sha256": "different"}], tmp_path / "different")


def test_wrong_archive_rejected_before_use(tmp_path):
    archive = tmp_path / "qasper.tgz"
    archive.write_bytes(b"wrong revision")
    with pytest.raises(ValueError, match="official"):
        ev.load_test(archive)


def test_replay_uses_only_packed_excerpts_and_preserves_the_original_request_ids():
    question = "Which latency?"
    row = {"eval_id": "1", "question": question, "case": {"question": question, "label": "secret"},
           "answer": "original reference"}
    source = {**SOURCES[0], "doc_id": "p", "doc_name": "Test.pdf", "chunk_id": "c",
              "rank": 1, "snippet": "omitted", "score": 0.9}
    meta = {"completion_call_count": 3, "evidence_ledger": {"query": question},
            "prompt_packing": {"source_ids": ["S1"]}}
    saved = {"complete": True, "answers": {"1": row["answer"], "2": row["answer"]},
             "answer_meta_by_id": {"1": meta, "2": {"completion_call_count": 0}},
             "sources_by_id": {"1": [source]}}
    cases = [row, {**row, "eval_id": "2"}]
    item, = science_replay.requests(cases, saved)
    assert item.id == "1" and item.original_calls == 3
    assert PARAGRAPH in item.excerpts and "[[src:S1]]" in item.excerpts
    assert all(hidden not in item.excerpts for hidden in ("omitted", "secret", "original reference"))
    with pytest.raises(ValueError, match="complete checkpoint"):
        science_replay.requests(cases[:1], saved)
    meta["prompt_packing"]["source_ids"] = ["S2"]
    with pytest.raises(ValueError, match="final packed"):
        science_replay.requests(cases, saved)


def test_reference_writer_only_sees_passages_and_empty_output_is_a_failed_trial(monkeypatch):
    from types import SimpleNamespace

    from scripts import benchmark_science as runner

    def answer(_state, prompt, context, history, *_args):
        assert prompt == CASE.question and PARAGRAPH in context and not history
        assert "eighteen milliseconds" not in context
        return iter([])

    monkeypatch.setattr(runner.generation, "stream_response", answer)
    client = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(active_model_name="fixture")))
    result = runner._run_one(client, CASE, {"sha256": "hash"}, "reference", None, "research")
    assert "no visible answer" in result["error"] and not result["metrics"]["answered"]
    assert result["effort"] == "balanced"
