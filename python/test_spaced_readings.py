"""Published PDF excerpts retain their original spacing through verification."""

from contextlib import closing
from types import SimpleNamespace

import pytest

from cephalon_core.schemas import RagSettings, SourceChunk
from cephalon_core.services import generation, support
from cephalon_core.services.claim_verification import verify_answer_claims
from cephalon_core.services.table_retrieval import document_unit_sources
from test_table_execution import table_state


def test_requested_unit_answer_is_supported_by_the_original_signed_excerpt():
    prompt = 'What value is expressed in kg in "Laboratory"?'
    text = "Correction was − 0 . 25 kg."
    state, _ = table_state(name="Laboratory.pdf")
    with closing(state.sqlite) as conn:
        conn.execute(
            "INSERT INTO chunks(id, doc_id, text, page_number) VALUES ('sample', 'doc-1', ?, 6)", (text,),
        )
        sources, trace = document_unit_sources(state, prompt)
        source, = sources
        trace["requested_unit_candidates"] = [
            {"source_id": source.source_id, "values": source.provenance["requested_unit_candidates"]},
        ]
        meta = {"trace": {"table_execution": trace}}
        app, settings = SimpleNamespace(sqlite=conn), RagSettings()
        context, visible = generation.prepare_answer_evidence(app, prompt, "", sources, [], settings, meta)
        assert visible[0].evidence_text == text
        events = generation.stream_response_events(app, prompt, context, [], settings, meta, sources=visible)
        answer = "".join(value for event, value in events if event == "token")
        assert answer == "The named document reports **− 0.25 kg**. [[src:S1]]"
        result = support.classify_answer_support(answer, visible)
        assert result["status"] == "supported"
        claim, = result["claim_validation"]["claims"]
        assert claim["numeric_verification"]["checks"][0]["evidence_value"] == "− 0 . 25 kg"


def verify(claim, passage):
    source = SourceChunk(
        rank=1, doc_id="doc", doc_name="Laboratory.pdf", source_id="S1", chunk_id="sample",
        score=1, snippet=passage, evidence_text=passage,
    )
    result, = verify_answer_claims(f"{claim}. [[src:S1]]", [source])["claims"]
    return result


@pytest.mark.parametrize(("raw", "normalized"), [
    ("− 0 . 25", "−0.25"), ("0. 25", "0.25"), ("+0 .25", "+0.25"),
    ("minus 0\u2009.\u200925", "−0.25"), ("1 . 25e−3", "1.25e-3"),
])
def test_reading_remains_attached_to_its_subject(raw, normalized):
    passage = f"Group A correction was {raw} kg. Group B correction was 5 kg."
    claim = verify(f"Group A correction was {normalized} kg", passage)
    assert claim["entailment_status"] == "entailed"
    assert claim["numeric_verification"]["checks"][0]["evidence_value"] == f"{raw} kg"
    assert verify(f"Group B correction was {normalized} kg", passage)["status"] == "unsupported"


@pytest.mark.parametrize("claimed", ["0.25 kg", "−0.26 kg", "25 kg", "−0.25 g", "0.04 kg", "−0.25 ± 0.05 kg"])
def test_signed_reading_cannot_support_a_near_miss_or_its_fractional_digits(claimed):
    passage = "Correction was − 0 . 25 ± 0 . 04 kg."
    assert verify("−0.25 ± 0.04 kg", passage)["status"] == "supported"
    assert verify(claimed, passage)["status"] == "unsupported"


@pytest.mark.parametrize("separator", [".\n", "\r\n. ", " .\r\n", ".\f", ".\u2028"])
def test_decimal_does_not_join_different_lines_or_pages(separator):
    assert verify("1.25 kg", f"Section 1{separator}25 kg.")["status"] == "unsupported"


def test_two_counts_in_successive_sentences_do_not_form_a_measurement():
    passage = "The trial enrolled 12. 3 participants withdrew."
    assert verify("The trial enrolled 12", passage)["status"] == "supported"
    assert verify("3 participants withdrew", passage)["status"] == "supported"
    assert verify("12.3", passage)["status"] == "unsupported"


def test_nonbreaking_space_before_the_unit_does_not_hide_a_negative_reading():
    reading = "−0 . 25\u00a0kg"
    result = verify("−0.25 kg", f"Correction was {reading}.")
    assert result["numeric_verification"]["checks"][0]["evidence_value"] == reading
