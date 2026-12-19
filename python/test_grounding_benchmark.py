"""Check exact citations and refusals in the synthetic generator comparison."""
import runpy
from pathlib import Path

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
