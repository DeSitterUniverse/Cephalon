"""Run managed models against the same independent scientific PDFs and expert evidence."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import time

from fastapi.testclient import TestClient
import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]

from cephalon_core.config import CHAT_MODELS, Settings  # noqa: E402
from cephalon_core.schemas import RagSettings  # noqa: E402
from cephalon_core.services import generation, retrieval  # noqa: E402
from scripts import science_evaluation as evaluation, smoke_qwen  # noqa: E402


def _dump(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def _dataset(args):
    papers = evaluation.load_test(args.archive)
    return evaluation.sample(papers, args.count, args.per_paper)


def _pages(conn, document: dict, questions: list, client: TestClient, output: Path) -> None:
    """Render candidate pages to let a reviewer check labels independently of either model."""
    from cephalon_core import storage

    rows = storage.fetchall(conn, "SELECT page_number, text FROM pdf_page_texts WHERE doc_id = ?", (document["id"],))
    pages = {row["page_number"]: evaluation.shingles(row["text"]) for row in rows}
    candidates = {}
    rendered = set()
    for question in questions:
        matches = []
        for excerpt in question.evidence:
            tokens = evaluation.shingles(excerpt)
            overlap, number = max(((len(tokens & text), n) for n, text in pages.items()), default=(0, None))
            if not overlap:
                matches.append(None)
                continue
            matches.append({"page": number, "overlapping_runs": overlap})
            if number in rendered:
                continue
            response = client.post(f"/documents/{document['id']}/page-preview", json={
                "document_version": document["content_hash"], "index_generation": document["active_generation"],
                "page_number": number,
            }).raise_for_status()
            (output / f"{question.paper}-{number}.png").write_bytes(response.content)
            rendered.add(number)
        candidates[question.id] = matches
    _dump(output / f"{document['name']}.json", candidates)


def _reference_answer(state, question, settings):
    """Give the writer the annotated paragraphs, with no reference answer or other labels."""
    sources = [{"source_id": f"S{n}", "evidence_text": paragraph}
               for n, paragraph in enumerate(question.evidence, start=1)]
    context = "\n\n".join(retrieval.format_source_context(s["source_id"], question.paper + ".pdf",
                                                          s["source_id"], s["evidence_text"]) for s in sources)
    meta = {}
    text = "".join(generation.stream_response(state, question.question, context, [], settings, meta))
    return text, sources, meta


def _run_one(client, case, document, mode, settings, effort):
    state = client.app.state
    start = time.monotonic()
    error = ""
    try:
        if mode == "reference":
            answer, sources, meta = _reference_answer(state, case, settings)
        else:
            answer, sources, meta, _ = smoke_qwen.query(
                client, state.active_model_name, case.question, private=True, document_ids=[document["id"]],
                settings=settings.model_dump(), response_effort=effort, retrieval_scope="high",
            )
            if meta.get("reranker_degraded"):
                raise RuntimeError("Retrieval ran with degraded reranking.")
        if not answer.strip():
            raise RuntimeError("Writer returned no visible answer.")
    except (RuntimeError, ValueError, OSError, httpx.HTTPError) as exc:
        answer, sources, meta = "", [], {}
        error = str(exc)[:300]
    seconds = time.monotonic() - start
    visible = [{k: s[k] for k in ("source_id", "doc_name", "evidence_text", "snippet", "page_number",
                                    "page_end", "bounding_box") if k in s} for s in sources]
    return {
        "case": asdict(case), "pdf_sha256": document["sha256"], "model": state.active_model_name,
        "mode": mode, "effort": effort if mode == "retrieved" else "balanced",
        "answer": answer, "sources": visible, "error": error, "seconds": round(seconds, 3),
        "diagnostics": {k: meta[k] for k in (
            "no_answer", "reasons", "top_scores", "evidence_status", "completion_call_count",
            "retrieval_latency_ms", "generation_latency_ms",
        ) if k in meta},
        "passes": (meta.get("prompt_packing") or {}).get("passes", []),
        "metrics": evaluation.score(case, answer, visible),
    }


def run(args):
    cases = _dataset(args)
    failures = 0
    pdfs = {q.paper: args.papers / (q.paper + ".pdf") for q in cases}
    hashes = {}
    for key, path in pdfs.items():
        with path.open("rb") as stream:
            hashes[key] = hashlib.file_digest(stream, "sha256").hexdigest()
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("The sample has duplicate PDFs.")
    args.output.mkdir(parents=True, exist_ok=False)
    _dump(args.output / "sample.json", {"pdfs": hashes, "questions": [asdict(q) for q in cases]})
    settings = RagSettings(conversation_memory=False, trace_persistence=False, temperature=0,
                           context_tokens=8192, max_tokens=1024, evidence_required=True)
    with tempfile.TemporaryDirectory(prefix="cephalon-scientific-") as tmp:
        smoke_qwen.configure(Path(tmp), args.data.resolve())
        os.environ.setdefault("CEPHALON_RERANKER_MAX_CONTEXT_TOKENS", "16384")
        from cephalon_core.app_factory import create_app
        from cephalon_core.services import embedding_runtime, reranker_runtime

        token = secrets.token_hex(32)
        app = create_app(Settings(), api_token=token)
        with TestClient(app, headers={"Authorization": f"Bearer {token}"}) as client:
            for _ in range(160):
                if all(r.status(app.state)["status"] == "running" for r in (embedding_runtime, reranker_runtime)):
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError("The managed retrieval services did not start.")
            for path in pdfs.values():
                smoke_qwen.ingest(client, path.resolve())
            documents = {Path(doc["path"]).stem: doc for doc in client.get("/documents").json()["documents"]}
            if documents.keys() != pdfs.keys() or not all(doc["chunks"] for doc in documents.values()):
                raise RuntimeError("The isolated library does not match the sample.")
            pages = args.output / "pages"
            pages.mkdir()
            for paper, doc in documents.items():
                if doc["content_hash"] != hashes[paper]:
                    raise RuntimeError("PDF changed while indexing the sample.")
                doc["sha256"] = hashes[paper]
                _pages(app.state.sqlite, doc, [q for q in cases if q.paper == paper], client, pages)
            for model in args.models:
                selected = client.put("/models/server", json={"managed": True, "managed_model": model})
                name = selected.raise_for_status().json()["model_name"]
                client.post("/models/load", json={"model": name}).raise_for_status()
                try:
                    for mode in ("retrieved", "reference"):
                        records = []
                        path = args.output / f"{model}-{mode}.jsonl"
                        with path.open("x", encoding="utf-8") as stream:
                            for case in cases:
                                if mode == "reference" and case.unanswerable:
                                    continue
                                row = _run_one(client, case, documents[case.paper], mode, settings, args.effort)
                                records.append(row)
                                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                                stream.flush()
                                print(model, mode, len(records), row["seconds"], row["error"], flush=True)
                                time.sleep(0.5)
                        summary = evaluation.summarize(records)
                        failures += summary["errors"]
                        _dump(path.with_suffix(".json"), summary)
                        print(json.dumps(summary), flush=True)
                finally:
                    client.post("/models/unload").raise_for_status()
    if failures:
        raise RuntimeError(f"{failures} incomplete trials. Inspect the individual results before comparing scores.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for action in ("sample", "run"):
        task = sub.add_parser(action)
        task.add_argument("--archive", type=Path, required=True)
        task.add_argument("--count", type=int, default=8)
        task.add_argument("--per-paper", type=int, default=2)
        if action == "run":
            task.add_argument("--papers", type=Path, required=True)
            task.add_argument("--output", type=Path, required=True)
            task.add_argument("--models", nargs="+", choices=tuple(CHAT_MODELS), default=list(CHAT_MODELS))
            task.add_argument("--data", type=Path, default=Path.home() / "cephalon-data")
            task.add_argument("--effort", choices=("balanced", "research"), default="balanced")
    replay = sub.add_parser("replay", help="Replay the model calls from a completed scientific v2 run")
    replay.add_argument("--results", type=Path, required=True)
    replay.add_argument("--checkpoint", type=Path, required=True)
    replay.add_argument("--output", type=Path, required=True)
    replay.add_argument("--model", choices=tuple(CHAT_MODELS), required=True)
    blind = sub.add_parser("blind")
    blind.add_argument("left", type=Path)
    blind.add_argument("right", type=Path)
    blind.add_argument("output", type=Path)
    review = sub.add_parser("review")
    review.add_argument("ratings", type=Path)
    review.add_argument("key", type=Path)
    args = parser.parse_args()
    if args.command == "sample":
        for paper in dict.fromkeys(q.paper for q in _dataset(args)):
            print(f"https://arxiv.org/pdf/{paper}")
    elif args.command == "run":
        if len(set(args.models)) != len(args.models):
            parser.error("Choose each managed model once.")
        run(args)
    elif args.command == "replay":
        from scripts import science_replay

        science_replay.replay(args.results, args.checkpoint, args.output, args.model)
    elif args.command == "blind":
        def read(path):
            return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        evaluation.blind_review(read(args.left), read(args.right), args.output)
    else:
        scores = evaluation.review_summary(json.loads(args.ratings.read_text(encoding="utf-8")),
                                           json.loads(args.key.read_text(encoding="utf-8")))
        print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
