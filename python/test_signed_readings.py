"""A single measurement must retain its sign along every citation path."""

import pytest

from cephalon_core.schemas import SourceChunk
from cephalon_core.services import claim_verification, evaluation, table_retrieval


@pytest.mark.parametrize("reading", ["− 7", "−\u20097", "minus 7", "Negative 7", "−7"])
def test_a_negative_reading_cannot_turn_positive(reading):
    prompt = "Which reading is expressed in mV?"
    text = f"The offset was {reading} mV."
    values = table_retrieval.requested_unit_values(prompt, text)
    assert values == [" ".join(f"{reading} mV".split())]
    source = SourceChunk(rank=1, source_id="S1", doc_id="d", doc_name="Measurements",
                         chunk_id="c1", score=1, snippet=text)
    for number, status in ((-7, "entailed"), (7, "contradicted")):
        answer = f"The offset was {number} mV. [[src:S1]]"
        claim, = claim_verification.verify_answer_claims(answer, [source])["claims"]
        assert claim["entailment_status"] == status
        for unit in ("mV", ""):
            assertion = {"expected_value": number, "unit": unit}
            scores = evaluation.answer_metrics(item={"numeric_assertions": [assertion]}, answer=text, sources=[])
            assert scores["numeric_accuracy"] == float(number == -7)


def test_unrelated_words_and_list_markers_are_not_signs():
    text = "The negative control measured 7 mV.\n- 12 mV"
    assert table_retrieval.requested_unit_values("Which values are expressed in mV?", text) == ["7 mV", "12 mV"]
    scores = evaluation.answer_metrics(item={"numeric_assertions": [{"expected_value": 12, "unit": "mV"}]},
                                       answer=text, sources=[])
    assert scores["numeric_accuracy"] == 1


def test_line_boundary_before_another_reading_cannot_form_a_decimal():
    text = "The trial number was 5.\n8 mV was the result."
    assert table_retrieval.requested_unit_values("Which values are expressed in mV?", text) == ["8 mV"]
