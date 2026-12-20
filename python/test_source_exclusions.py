"""A negated source is distinct from a negated claim or a comparison."""

from types import SimpleNamespace

from cephalon_core.schemas import RagSettings, SourceChunk
from cephalon_core.services import evidence_ledger, generation


def excerpt(name, text):
    return SourceChunk(rank=1, doc_id="sample", doc_name=name, source_id="S1", chunk_id="c", score=1,
                       snippet=text, evidence_text=text)


def test_excluded_titles_cannot_supply_or_become_a_required_fact():
    query = ('Considering these reports, what did the authors report in "Delta River Survey", '
             'instead of in "Delta River Survey Pilot" or "Delta River Survey Draft"?')
    evidence = (
        "We measured sediment transport during the flood season. "
        "Our results show that most of the sediment was transported during two rain storms."
    )
    for title, expected in (("Delta River Survey", "sufficient"), ("Delta River Survey Pilot", "missing"),
                            ("Delta River Survey Draft", "missing")):
        ledger = evidence_ledger.build_evidence_ledger("test", query, [], [excerpt(title + ".pdf", evidence)])
        requirement, = ledger["requirements"]
        assert requirement["requested_title"] == "Delta River Survey"
        assert requirement["evidence_need"] == ["result"]
        assert requirement["status"] == expected


def test_a_measurement_lookup_keeps_the_entity_and_does_not_require_the_rejected_title():
    query = ('What was the reactor pressure in "Aster", rather than in "Beryl sensor calibration"? '
             'Use "Aster" as the target report.')
    requirement, = evidence_ledger.plan_requirements(query, [])
    assert "Beryl" not in requirement["fact_query"]
    assert evidence_ledger.named_evidence_score(requirement, "The reactor pressure was 5 kPa.")
    assert not evidence_ledger.named_evidence_score(requirement, "The calibration temperature was 8 °C.")


def test_positive_comparison_and_ordinary_negation_keep_their_subjects():
    reqs = evidence_ledger.plan_requirements('Compare findings in the studies "Pilot" and "Reproduction".', [])
    assert [row["requested_title"] for row in reqs] == ["Pilot", "Reproduction"]
    req, = evidence_ledger.plan_requirements(
        'Did the authors select "deferred" rather than "denied"? Use "Policy" as the target document.', [],
    )
    assert "denied" in req["fact_query"]


def test_longer_requested_title_wins_and_explicitly_excluded_file_stays_out_of_the_prompt():
    prompt = 'What was the reactor pressure in the paper "Aster Revised", not in "Aster"?'
    wanted = excerpt("Aster Revised.pdf", "Reactor pressure was 5 kPa.")
    rejected = excerpt("Aster.pdf", "Reactor pressure was 8 kPa.").model_copy(
        update={"source_id": "S2", "doc_id": "other", "rank": 2},
    )
    state = SimpleNamespace(architecture_context="", active_context_tokens=8192)
    meta = {}
    text, sources = generation.prepare_answer_evidence(
        state, prompt, "", [wanted, rejected], [], RagSettings(), meta,
    )
    assert [s.source_id for s in sources] == ["S1"]
    assert "8 kPa" not in text and "5 kPa" in text
    assert meta["prompt_packing"]["omitted_source_ids"] == ["S2"]
