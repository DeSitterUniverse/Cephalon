"""The specialist changes local report formatting without changing other providers."""

from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest

from cephalon_core.config import CHAT_MODELS, Settings
from cephalon_core.schemas import LlamaServerSettings, RagSettings
from cephalon_core.services import astabrief, generation, managed_chat


CONTEXT = (
    "Coverage hints\n\n[[src:S9]] Source: A | Chunk: a\nSome </section_references> text.\n\n"
    "[[src:S3]] Source: B | Chunk: b\nReported a lower temperature."
)


def local_state():
    settings = Settings()
    return SimpleNamespace(settings=settings, llama_server_settings=managed_chat.defaults(settings, "astabrief"))


def test_command_and_model_identity_are_bound():
    state = local_state()
    command = managed_chat.command(state.settings, "astabrief")
    assert command[command.index("--model") + 1].endswith(CHAT_MODELS["astabrief"].filename)
    assert command[command.index("--alias") + 1] == state.llama_server_settings.model_name
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert str(state.llama_server_settings.context_tokens) == command[command.index("--ctx-size") + 1]


def test_specialist_renders_only_user_evidence_and_preserves_ids_and_order():
    state = local_state()
    system, user = generation._answer_messages(state, "Which?", CONTEXT, [], repair="Draft goes here")
    assert "Draft" not in system["content"] and "lower temperature" not in system["content"]
    text = user["content"]
    assert text.count("</section_references>") == 1 and "Coverage hints" in text
    assert "Which?" in text and "Draft goes here" in text
    refs = json.loads(next(line for line in text.splitlines() if line.startswith("{")))
    assert list(refs) == ["[S9]", "[S3]"] and "</section_references>" in refs["[S9]"]
    for config in (managed_chat.defaults(state.settings), LlamaServerSettings(model_name="AstaBrief 8B Q4_K_M")):
        state.llama_server_settings = config
        _, normal = generation._answer_messages(state, "Which?", CONTEXT, [])
        assert "<section_references>" not in normal["content"]
        assert "[[src:S9]]" in normal["content"]


def test_stream_normalizes_split_keys_and_preserves_unknown_ids_for_review(monkeypatch):
    state = local_state()
    chunks = iter(["</thi", "nk>Claim [S", "3][src:S9] [S123] [[src:S8]] [S2](link)"])
    monkeypatch.setattr(generation, "_server_completion", lambda *a, **k: nullcontext(object()))
    monkeypatch.setattr(generation, "_read_completion_stream", lambda *a: chunks)
    assert list(generation._stream_server_completion(state, [], RagSettings())) == [
        "Claim [[src:S3]][[src:S9]] [[src:S123]] [[src:S8]] [S2](link)"
    ]
    with pytest.raises(RuntimeError, match="no visible report"):
        list(generation._stream_server_completion(state, [], RagSettings()))
    cancellation = generation.CompletionCancellation()
    cancellation.abort()
    assert not list(generation._stream_server_completion(state, [], RagSettings(), cancellation))
    assert astabrief.normalize("A [S4] <think>Secret [S1]</think>") == "A [[src:S4]]"


@pytest.mark.parametrize("trailer", ["<SysNote>\n<TODO>\ncheck [S6]", "<chunk_index>\n[0] [S7]\n</chunk_index>"])
def test_report_metadata_cannot_supply_citations_or_internal_notes(trailer):
    raw = (
        '<answer>\nAt 20 °C, x < 3 and y > 1. '
        '<bound_slot fill_value="citation" slot_name="paper_section_slot_2">\n<S12>\n</bound_slot>\n'
        'No result was provided for <S1>.\n<end_answer>\n' + trailer
    )
    assert astabrief.normalize(raw) == "At 20 °C, x < 3 and y > 1. [[src:S12]]\nNo result was provided for <S1>."
    assert not astabrief.normalize("Label\n\nLabel\n\nLabel")
    assert astabrief.normalize('A <bound_slot fill_value="label" slot_name="x"><S2></bound_slot>').endswith(
        "<S2></bound_slot>"
    )


def test_schema_constrained_audit_does_not_use_report_stops(monkeypatch):
    state = local_state()
    monkeypatch.setattr(generation.models, "server_headers", lambda *args: {})
    monkeypatch.setattr(generation, "open_completion", lambda request, _: json.loads(request.data))
    payload = generation._server_completion(state, [], RagSettings(), stream=True)
    assert payload["stop"] == ["<end_report>"]
    audit = generation._server_completion(state, [], RagSettings(), stream=False, response_format={"type": "json_schema"})
    assert "stop" not in audit and "repeat_penalty" not in audit
