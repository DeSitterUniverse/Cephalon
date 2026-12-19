"""Scientific claim checks through the answer verifier's public interface."""

import pytest

from cephalon_core.schemas import SourceChunk
from cephalon_core.services.claim_verification import verify_answer_claims


def verify(answer, *excerpts):
    sources = [
        SourceChunk(rank=i, source_id=f"S{i}", doc_id="doc", doc_name="Study", chunk_id=f"c{i}",
                    score=1, snippet=text, evidence_text=text)
        for i, text in enumerate(excerpts, 1)
    ]
    return verify_answer_claims(answer, sources)["claims"]


@pytest.mark.parametrize("pipe", ["|", ""])
def test_markdown_headers_describe_each_row_but_cannot_supply_another_rows_value(pipe):
    table = "\n".join(f"{pipe}{line}{pipe}" for line in (
        " Priority | Example | Target ",
        " :--- | --- | ---: ",
        " P2 | Model fails to load | 1 business day ",
        " P3 | Question about settings | 3 business days ",
    ))
    claim = "The target for a P2 priority issue where a model fails to load is 1 business day. [[src:S1]]"
    footer = '\n## Help\nAsk: "What is the target for a model loading issue?"'
    correct, = verify(claim, table + footer)
    assert correct["entailment_status"] == "entailed"
    wrong, = verify("The target for priority P2 is 3 business days. [[src:S1]]", table)
    assert wrong["entailment_status"] != "entailed"
    unrelated, = verify(claim, table.replace("1 business day", "pending") + "\n1 business day")
    assert unrelated["entailment_status"] != "entailed"


@pytest.mark.parametrize("reading", ["p−7", "− 7", "- 7", "−.7e1", "− 70e−1"])
def test_explicit_minus_in_source_cannot_be_discarded(reading):
    evidence = f"The measured offset was {reading} mV."
    positive, = verify("The measured offset was 7 mV. [[src:S1]]", evidence)
    negative, = verify("The measured offset was −7 mV. [[src:S1]]", evidence)
    assert positive["entailment_status"] == "contradicted"
    assert negative["entailment_status"] == "entailed"


@pytest.mark.parametrize(("claimed", "observed"), [
    ("m", "m/s"), ("mg/L", "mg/mL"), ("m/s", "m/s²"), ("m²", "m^3"),
    ("kg·m⁻²", "kg·m⁻³"), ("g cm⁻³", "g cm⁻²"), ("m", "m / s"),
])
def test_unit_prefix_is_not_the_entire_measurement(claimed, observed):
    source = f"The measured quantity was 7 {observed}."
    wrong, = verify(f"The measured quantity was 7 {claimed}. [[src:S1]]", source)
    right, = verify(f"The measured quantity was 7 {observed}. [[src:S1]]", source)
    assert wrong["numeric_verification"]["status"] == "unit_mismatch"
    assert right["entailment_status"] == "entailed"
    assert right["numeric_verification"]["checks"][0]["evidence_value"] == f"7 {observed}"


def test_prose_after_a_count_is_not_a_unit_or_a_bare_lookup():
    passage = "The study recruited 42 participants."
    claim = "The study recruited 42. [[src:S1]]"
    same, = verify(claim, passage)
    assert same["entailment_status"] == "entailed"
    assert same["numeric_verification"]["checks"][0]["evidence_value"] == "42"
    unrelated, = verify("42 penguins. [[src:S1]]", passage)
    assert unrelated["status"] == "unsupported"
    # An actual unit must still prevent this becoming a scalar count.
    changed, = verify(claim, "The study recruited 42 kg.")
    assert changed["numeric_verification"]["status"] == "unit_mismatch"


@pytest.mark.parametrize("separator", [". ", "\n", "; "])
def test_a_different_groups_measurement_does_not_verify_the_target(separator):
    evidence = f"Alpha response time was 5 ms{separator}Beta response time was 7 ms."
    wrong, = verify("Alpha response time was 7 ms. [[src:S1]]", evidence)
    right, = verify("Beta response time was 7 ms. [[src:S1]]", evidence)
    assert wrong["entailment_status"] == "contradicted"
    assert right["entailment_status"] == "entailed"


def test_a_second_citation_with_same_value_for_another_group_cannot_borrow_credit():
    claim, = verify("Alpha response time was 7 ms. [[src:S1,S2]]",
                    "Alpha response time was 7 ms.", "Beta response time was 7 ms.")
    assert claim["source_support"] == {"S1": "supported", "S2": "unsupported"}


@pytest.mark.parametrize("separator", [" ", "\n2. "])
def test_numbered_and_emphasized_markdown_attaches_each_value_to_its_own_citation_group(separator):
    result = verify(
        f"1. **Alpha speed was 7 m/s.** [[src:S1]], [[src:S2]]{separator}__Beta speed was 5 m/s.__ [[src:S3]]",
        "Alpha speed was 7 m/s.", "Alpha speed was 7 m/s.", "Beta speed was 5 m/s.",
    )
    assert [claim["source_ids"] for claim in result] == [["S1", "S2"], ["S3"]]
    assert [claim["text"] for claim in result] == ["Alpha speed was 7 m/s.", "Beta speed was 5 m/s."]
    assert all(claim["status"] == "supported" for claim in result)
    scalar, = verify("7. [[src:S1]]", "Seven readings yielded 7.")
    assert scalar["status"] == "supported"


def test_short_labels_and_distinct_comparison_clauses_do_not_cross_assign_values():
    passage = "Group A latency was 9 ms, whereas group B latency was 7 ms."
    wrong, = verify("Group A latency was 7 ms. [[src:S1]]", passage)
    right, = verify("Group B latency was 7 ms. [[src:S1]]", passage)
    assert wrong["entailment_status"] == "contradicted"
    assert right["entailment_status"] == "entailed"


def test_opposite_scientific_signs_do_not_match_below_the_absolute_tolerance():
    wrong, = verify("Measured displacement was 1e-8 m. [[src:S1]]", "Measured displacement was −1e−8 m.")
    assert wrong["entailment_status"] == "contradicted"


def test_a_matching_count_cannot_justify_another_category():
    wrong, = verify("The trial reported 42 hospitalizations. [[src:S1]]", "The trial reported 42 recoveries.")
    assert wrong["status"] == "unsupported"
    assert wrong["numeric_verification"]["status"] != "unit_mismatch"


@pytest.mark.parametrize("reported", ["7 ± 1 mV", "7 +/- 1 mV", "7 mV ± 1 mV"])
def test_measurement_uncertainty_cannot_become_the_measurement(reported):
    evidence = f"The peak voltage was {reported}."
    central, = verify("The peak voltage was 7 mV. [[src:S1]]", evidence)
    uncertainty, = verify("The peak voltage was 1 mV. [[src:S1]]", evidence)
    changed, = verify("The peak voltage was 7 ± 2 mV. [[src:S1]]", evidence)
    assert central["entailment_status"] == "entailed"
    assert uncertainty["status"] == changed["status"] == "unsupported"


def test_a_finding_with_a_separate_subject_cannot_be_attributed_to_an_earlier_trial():
    answer = "Our trial significantly improved mood. [[src:S1]]"
    introduction = "Our trial evaluated drug allocation. "
    unrelated, = verify(answer, introduction + "Unrelated control experiments significantly improved mood.")
    assert unrelated["status"] == "unsupported"
    for continuation in (
        "It significantly improved mood.", "This study significantly improved mood.",
        "Our trial markedly improved mood.", "The trial improved mood significantly.",
    ):
        same, = verify(answer, introduction + continuation)
        assert same["status"] == "supported"


@pytest.mark.parametrize(("claimed", "observed"), [("cm²", "cm^2"), ("µg·kg⁻¹", "μg ⋅ kg^−1")])
def test_typographic_unit_powers_match_the_same_explicit_exponent(claimed, observed):
    exact, = verify(f"The recorded reading was 6 {claimed}. [[src:S1]]",
                    f"The recorded reading was 6 {observed}.")
    assert exact["entailment_status"] == "entailed"
