"""Compare local writers on a completed scientific v2 run's frozen evidence."""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import socket
import time
from types import SimpleNamespace

from cephalon_core.config import Settings
from cephalon_core.schemas import RagSettings, SourceChunk
from cephalon_core.services import evaluation, evidence_packing, generation, managed_chat, models


@dataclass(frozen=True)
class Replay:
    id: str
    question: str
    excerpts: str
    sources: list[dict]
    case: dict
    original_calls: int


def requests(results: list[dict], checkpoint: dict) -> list[Replay]:
    """Validate the pair before launching a model. Keep repeated modes separate."""
    ids = {row["eval_id"] for row in results}
    if not checkpoint["complete"] or len(ids) != len(results) or ids != checkpoint["answers"].keys():
        raise ValueError("Expected a complete checkpoint with exactly the graded requests.")
    items = []
    for row in results:
        key = row["eval_id"]
        if row["answer"] != checkpoint["answers"][key] or row["case"]["question"] != row["question"]:
            raise ValueError(f"Inconsistent reference data for {key}.")
        meta = checkpoint["answer_meta_by_id"][key]
        calls = meta.get("completion_call_count")
        if not calls:
            continue  # Deterministic lookup or evidence refusal.
        ledger = meta["evidence_ledger"]
        if ledger.get("research") or ledger.get("query") != row["question"]:
            raise ValueError(f"Expected a matching standard evidence ledger for {key}.")
        sources = checkpoint["sources_by_id"][key]
        visible = [SourceChunk.model_validate(s) for s in sources]
        labels = [s.source_id for s in visible]
        if (not labels or len(set(labels)) != len(labels) or labels != meta["prompt_packing"]["source_ids"]
                or any(not s.source_id or not (s.evidence_text or "").strip() for s in visible)):
            raise ValueError(f"Source list does not match the final packed passages for {key}.")
        excerpts = evidence_packing.render_passages(ledger, visible)
        items.append(Replay(key, row["question"], excerpts, sources, row["case"], calls))
    if not items:
        raise ValueError("No model calls to replay.")
    return items


@contextmanager
def _local_writer(model: str):
    state = SimpleNamespace(settings=Settings())
    with socket.socket() as port:
        port.bind(("127.0.0.1", 0))
        state.settings.chat_port = port.getsockname()[1]
    state.llama_server_settings = managed_chat.defaults(state.settings, model)
    try:
        models.load_llm(state)
        yield state
    finally:
        managed_chat.stop(state)


def replay(results: Path, checkpoint: Path, output: Path, model: str) -> None:
    items = requests(json.loads(results.read_text(encoding="utf-8"))["run"]["results"],
                     json.loads(checkpoint.read_text(encoding="utf-8")))
    settings = RagSettings(temperature=0, max_tokens=1024, context_tokens=8192, conversation_memory=False,
                           trace_persistence=False)
    passed = failures = 0
    with output.open("x", encoding="utf-8") as stream, _local_writer(model) as state:
        for n, item in enumerate(items, start=1):
            started = time.monotonic()
            answer, error = "", ""
            try:
                # No target answers, score labels, or original answer in the prompt.
                answer = "".join(generation.stream_response(state, item.question, item.excerpts, [], settings))
                if not answer.strip():
                    raise RuntimeError("No visible answer.")
            except (OSError, RuntimeError, ValueError) as exc:
                failures += 1
                error = str(exc)[:300]
            seconds = round(time.monotonic() - started, 3)
            metrics = evaluation.answer_metrics(item=item.case, answer=answer if not error else "", sources=item.sources)
            passed += int(not error and metrics.get("end_to_end_pass") == 1)
            stream.write(json.dumps({
                "id": item.id, "model": state.active_model_name, "original_calls": item.original_calls,
                "context_sha256": hashlib.sha256(item.excerpts.encode()).hexdigest(), "text": answer,
                "seconds": seconds, "error": error, "metrics": metrics,
            }, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{n}/{len(items)}  strict passes {passed}  errors {failures}", flush=True)
            time.sleep(0.45)
    if failures:
        raise RuntimeError(f"{failures} incomplete generations. See the per-request output.")
