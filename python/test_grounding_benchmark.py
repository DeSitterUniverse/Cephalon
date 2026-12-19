"""Check exact citations and refusals in the synthetic generator comparison."""
import runpy
from pathlib import Path

import pytest

from cephalon_core.config import CHAT_MODEL_NAME
from cephalon_core.services import managed_chat
from cephalon_core.services.citation_tags import expand_citations


bench = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark_grounding.py"))
cases = {case.name: case for case in bench["CASES"]}
grade = bench["grade"]


def test_facts_and_tag_sets_must_both_match():
    case = cases["two_hop"]
    assert not grade(case, "Acorn [[src:S3]]")
    assert not grade(case, "Cirrus [[src:S1]][[src:S3]]")
    assert not grade(case, "Acorn [[src:S1]][[src:S2]][[src:S3]]")
    assert grade(case, expand_citations("Acorn [[src:S1, S3]]"))


def test_refusals_need_no_citation_and_only_refusal_cases_can_pass():
    assert grade(cases["missing"], "INSUFFICIENT.")
    assert not grade(cases["missing"], "INSUFFICIENT [[src:S1]]")
    assert not grade(cases["lookup"], "INSUFFICIENT")
    assert len(bench["CASES"]) == len(cases) == 22


def test_managed_comparison_authenticates_and_stops_on_errors(monkeypatch, tmp_path):
    events = []
    runner = bench["run_managed"]
    output = tmp_path / "synthetic.jsonl"

    def fail(port, model, path, headers, **options):
        assert options == {"app_prompt": False, "validation": False}
        assert model == CHAT_MODEL_NAME and port == events[0].settings.chat_port
        assert path == output and headers == {"Authorization": "Bearer synthetic"}
        raise TimeoutError

    monkeypatch.setattr(managed_chat, "start", events.append)
    monkeypatch.setattr(managed_chat, "headers", lambda state: {"Authorization": "Bearer synthetic"})
    monkeypatch.setattr(managed_chat, "stop", events.append)
    monkeypatch.setitem(runner.__globals__, "run", fail)
    with pytest.raises(TimeoutError):
        runner(output)
    assert len(events) == 2 and events[0] is events[1]
    output.write_text("existing")
    with pytest.raises(FileExistsError):
        runner(output)
    assert len(events) == 2 and output.read_text() == "existing"


def test_validation_cases_are_disjoint_and_use_the_production_message_builder():
    validation = bench["VALIDATION_CASES"]
    assert len({case.name for case in validation}) == len(validation) == 12
    for case in validation:
        assert case.name not in cases
        assert all(1 <= i <= len(case.documents) for i in case.citations)
        system, user = bench["messages"](case, app_prompt=True)
        assert system["role"] == "system" and "Cephalon" in system["content"]
        assert user["role"] == "user" and user["content"].count("[[src:S") == len(case.documents)
        assert case.question in user["content"] and "INSUFFICIENT" in user["content"]
