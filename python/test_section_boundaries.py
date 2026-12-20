"""Distinguish section headings from inline references in extracted PDF prose."""

from types import SimpleNamespace

import pytest

from cephalon_core.schemas import RagSettings, SourceChunk
from cephalon_core.services import generation, section_overview


BODY = (
    "We study helium transport in glass. The two chambers are connected "
    "through a permeable membrane under low pressure."
)


@pytest.mark.parametrize("section, prefix", [
    ("abstract", "The authors refer to the Abstract of another paper."),
    ("introduction", "We omitted the Introduction."),
    ("conclusions", "Their Conclusions are quoted in the appendix."),
    ("executive summary", "See Executive Summary for details."),
    ("abstract", "This paper’s Abstract:"),
    ("abstract", "For details please read the\nAbstract of the previous study."),
    ("abstract", "See A B S T R A C T for details."),
    ("abstract", "a b s t r a c t of a related study."),
    ("abstract", "Abstract of another paper."),
    ("introduction", "The word Introduction appears on the cover."),
    ("conclusions", "In Conclusion,"),
    ("introduction", "Introduction. Methods."),
])
def test_describing_a_section_does_not_supply_its_contents(section, prefix):
    assert section_overview.excerpt(f"{prefix} {BODY}", section) is None


@pytest.mark.parametrize("section, before, heading", [
    ("abstract", "Quartz dynamics L. Chen and E. Patel ", "Abstract "),
    ("abstract", "Quartz dynamics. ", "Abstract — "),
    ("abstract", "Department of Physics, Example University ", "ABSTRACT\n"),
    ("abstract", "Department of Physics, Example University ", "A B S T R A C T — "),
    ("abstract", "", "abstract: "),
    ("abstract", "Quartz dynamics\n", "Abstract\nMethods: "),
    ("introduction", "Quartz dynamics\n1. ", "Introduction "),
    ("introduction", "Quartz dynamics\n1. ", "I N T R O D U C T I O N "),
    ("introduction", "Quartz dynamics\n  ", "introduction\n"),
    ("executive summary", "Quartz dynamics\n", "Executive\nSummary\n"),
    ("executive summary", "Quartz dynamics ", "EXECUTIVE   SUMMARY — "),
    ("conclusions", "Quartz dynamics\nIV. ", "Conclusions. "),
    ("conclusions", "Discussion and ", "Conclusions\n"),
])
def test_real_title_blocks_keep_their_original_offsets(section, before, heading):
    text = f"{before}{heading}{BODY} References [1] A. Author."
    assert section_overview.excerpt(text, section) == (len(before), heading + BODY)


def test_inline_reference_cannot_move_the_quote_ahead_of_the_actual_heading():
    prefix = "For the Abstract see the next page. " + BODY + "\n\n"
    actual = "Abstract — " + BODY
    assert section_overview.excerpt(prefix + actual, "abstract") == (len(prefix), actual)


def test_spaced_abstract_does_not_absorb_the_introduction():
    actual = "A B S T R A C T  " + BODY
    text = actual + " I N T R O D U C T I O N  We start here."
    assert section_overview.excerpt(text, "abstract") == (0, actual)


def test_inline_reference_is_insufficient_in_answer_packing():
    question = 'What is the main topic of the abstract? Use "Quartz dynamics" as the target paper.'
    state = SimpleNamespace(architecture_context="", active_context_tokens=8192)
    for prefix, insufficient in (("The authors refer to the Abstract of another paper. ", True),
                                 ("Quartz dynamics L. Chen Abstract ", False)):
        source = SourceChunk(
            rank=1, source_id="S1", doc_id="sample", doc_name="Quartz dynamics.pdf", chunk_id="c1",
            snippet=prefix + BODY, evidence_text=prefix + BODY, score=0.9, rerank_score=0.9,
        )
        meta = {}
        generation.prepare_answer_evidence(state, question, "", [source], [], RagSettings(), meta)
        assert meta["no_answer"] is insufficient
        assert meta["evidence_status"] == ("missing" if insufficient else "sufficient")
