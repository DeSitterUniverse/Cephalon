"""Synthetic sentence, group and polarity controls for the public claim verifier."""

import pytest

from cephalon_core.schemas import SourceChunk
from cephalon_core.services.claim_verification import verify_answer_claims


def verify(claim, *passages):
    sources = [
        SourceChunk(rank=i, source_id=f"S{i}", doc_id=f"doc{i}", doc_name="Study",
                    chunk_id=f"page{i}", source_kind="page_text", score=0, snippet=text, evidence_text=text)
        for i, text in enumerate(passages, 1)
    ]
    tags = " ".join(f"[[src:{s.source_id}]]" for s in sources)
    result, = verify_answer_claims(f"{claim} {tags}", sources)["claims"]
    return result


POSITIVE = "The catalyst improved conversion."
NEGATIVE = "The catalyst did not improve conversion."
BACKGROUND = "The equipment was maintained by independent technicians during scheduled weekly inspections."


@pytest.mark.parametrize("claim, opposite", [(POSITIVE, NEGATIVE), (NEGATIVE, POSITIVE)])
def test_polarity_is_local_but_conflicting_sources_still_veto_a_pass(claim, opposite):
    assert verify(claim, claim + " No contamination occurred.")["entailment_status"] == "entailed"
    assert verify(claim, "No contamination occurred. " + claim)["entailment_status"] == "entailed"
    assert verify(claim, opposite + " " + BACKGROUND)["entailment_status"] == "contradicted"
    for passages in [(claim, opposite + " " + BACKGROUND), (opposite, claim), (claim + " " + opposite,)]:
        result = verify(claim, *passages)
        assert result["entailment_status"] == "contradicted"
        assert set(result["source_support"].values()) == {"unsupported"}


@pytest.mark.parametrize(("evidence", "expected"), [
    ("The catalyst didn't improve conversion.", "contradicted"),
    ("The catalyst didn’t improve conversion.", "contradicted"),
    ("The catalyst failed to improve conversion.", "contradicted"),
    ("The catalyst not only improved conversion but stabilized temperature.", "entailed"),
    ("The catalyst improved conversion without heating.", "entailed"),
    ("Did the catalyst not improve conversion? " + POSITIVE, "entailed"),
])
def test_negation_qualifies_the_matching_assertion(evidence, expected):
    assert verify(POSITIVE, evidence)["entailment_status"] == expected


def test_opposite_polarities_for_two_groups_do_not_cancel_each_other():
    passage = "Drug A improved recovery. Drug B did not improve recovery."
    for label, correct, incorrect in (("A", "improved", "did not improve"), ("B", "did not improve", "improved")):
        assert verify(f"Drug {label} {correct} recovery.", passage)["entailment_status"] == "entailed"
        assert verify(f"Drug {label} {incorrect} recovery.", passage)["entailment_status"] == "contradicted"


@pytest.mark.parametrize(("claim", "opposite"), [
    ("The infection rate decreased by 12%.", "The infection rate increased by 12%."),
    ("The test result was positive.", "The test result was negative."),
    ("The treatment improved clinical outcomes.", "The treatment worsened clinical outcomes."),
    ("The frequency dropped from 9 kHz to 7 kHz.", "The frequency increased from 7 kHz to 9 kHz."),
])
def test_explicit_opposites_cannot_share_a_verdict(claim, opposite):
    assert verify(claim, claim)["entailment_status"] == "entailed"
    assert verify(claim, opposite)["entailment_status"] == "contradicted"
    assert verify(opposite, claim)["entailment_status"] == "contradicted"


def test_direction_follows_the_relevant_pair_instead_of_the_first_two_numbers():
    claim = "The current increased from 7 mA to 9 mA."
    assert verify(claim, "Temperature fell from 12 K to 8 K. " + claim)["entailment_status"] == "entailed"
    assert verify(claim, "Control current fell from 12 mA to 8 mA. " + claim)["entailment_status"] == "entailed"
    reverse = "Temperature rose from 8 K to 12 K. The current decreased from 9 mA to 7 mA."
    assert verify(claim, reverse)["entailment_status"] == "contradicted"
    sensor = "The sensor rose from 5 V to 8 V."
    assert verify(sensor, "The background fell from 8 V to 5 V. " + sensor)["entailment_status"] == "entailed"


@pytest.mark.parametrize("extra", [
    "Temperature was measured separately.",
    "Pressure was measured at 12 kPa.",
    "The measured latency of Group B was 9 ms.",
])
def test_numeric_subject_survives_incidental_reporting_language_in_adjacent_sentences(extra):
    claim = "The measured latency of Group A was 7 ms."
    finding = "Group A latency was 7 ms."
    assert verify(claim, finding + " " + extra)["entailment_status"] == "entailed"
    assert verify(claim, extra + " " + finding)["entailment_status"] == "entailed"
    result = verify(claim, finding, extra)
    assert result["source_support"] == {"S1": "supported", "S2": "unsupported"}


@pytest.mark.parametrize(("claim", "evidence"), [
    ("Group A latency was 7 ms.", "Group B latency was 7 ms."),
    ("Group Alpha latency was 7 ms.", "Group Beta latency was 7 ms."),
    ("Group A latency was 7 ms.", "Group latency was 7 ms."),
    ("Group A latency was 7 ms.", "Group A latency was pending. Group B latency was 7 ms."),
    ("Group A latency was 7 ms.", "Group A latency was pending. Temperature was measured within 7 ms."),
    ("The mean latency of Group A was 7 ms.", "The mean latency of Group B was 7 ms."),
    ("The target for P2 was 1 day.", "| Priority | Target |\n| --- | --- |\n| P3 | 1 day |"),
    ("The study counted 42 reports.", "The study counted 42 sessions."),
    ("The study counted 42 records.", "The study counted 42 sessions."),
])
def test_a_missing_or_different_group_cannot_supply_the_claimed_reading(claim, evidence):
    assert verify(claim, evidence)["status"] == "unsupported"


def test_filter_by_subject_before_matching_value_sign_or_unit():
    text = "Probe A offset was −7 mV. The measured offset of probe B was 7 mV."
    for value, expected in (("−7 mV", "entailed"), ("7 mV", "contradicted"), ("−7 MV", "contradicted")):
        result = verify(f"The measured offset of probe A was {value}.", text)
        assert result["entailment_status"] == expected
    assert verify("Probe A offset was 7 mV.", "Probe A offset was 7 mV.", "Probe B offset was 7 mV.")[
        "source_support"
    ] == {"S1": "supported", "S2": "unsupported"}


def test_initial_a_in_an_unbordered_table_is_a_label_not_an_article():
    rows = "Group | Latency\n--- | ---\nA | 7 ms\nB | 9 ms"
    assert verify("Group A latency was 7 ms.", rows)["entailment_status"] == "entailed"
    assert verify("Group A latency was 9 ms.", rows)["entailment_status"] == "contradicted"


def test_prose_citation_of_another_drug_cannot_inherit_support_even_with_shared_terms():
    claim = "Drug A improved recovery."
    other = "Drug B improved recovery."
    assert verify(claim, other)["status"] == "unsupported"
    assert verify(claim, claim, other)["source_support"] == {"S1": "supported", "S2": "unsupported"}
