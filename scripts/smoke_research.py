"""Check a real managed Research answer and optionally read a verified fixture crop."""

import argparse
import json
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile
import time

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]
from scripts import smoke_qwen  # noqa: E402


def check_crop(client, model):
    fixture = ROOT / "test-fixtures" / "pdfs" / "rich-layout.pdf"
    smoke_qwen.ingest(client, fixture)
    document = next(d for d in client.get("/documents").json()["documents"] if d["name"] == fixture.name)
    target = client.get("/health").raise_for_status().json()["local_vision"]
    assert target["configured"] and target["model"] == model
    # Points from the top-left, including a margin around the bordered table.
    request = {
        "page_number": 1, "bounding_box": [48, 174, 370, 260],
        "document_version": document["content_hash"], "index_generation": document["active_generation"],
        "expected_model": model, "expected_port": target["port"], "confirm_local": True,
        "question": "Read the two method labels and their recall values, one per line.",
    }
    started = time.monotonic()
    response = client.post(f"/documents/{document['id']}/read-region", json=request)
    if not response.is_success:
        raise RuntimeError(response.text)
    result = response.json()
    assert not result["verified"] and result["bounding_box"] == request["bounding_box"]
    text = result["interpretation"]
    print(json.dumps({"crop_seconds": round(time.monotonic() - started, 2), "reading": text,
                      "matched_values": [value for value in ("72.4", "81.7") if value in text]}), flush=True)
    assert "[[src:" not in text
    for label, value in (("Baseline", "72.4"), ("RATE", "81.7")):
        assert any(label.casefold() in line.casefold() and value in line for line in text.splitlines()), text


def check_studies(client, model, root):
    studies = (("Boreal", 18, 120), ("Delta", 32, 400), ("Cedar", 25, 200))
    for name, value, count in studies:
        path = root / f"{name} study.md"
        path.write_text(
            f"# {name} study\n\n## Methods\n\nThe {name} study measured response latency under sustained load "
            f"with a dataset of {count} samples using a fixed batch size.\n\n## Results\n\n"
            f"The {name} study found that mean latency was {value} ms under sustained load for {count} samples. "
            "The sample count limits how broadly the measurements can be compared.\n",
            encoding="utf-8",
        )
        smoke_qwen.ingest(client, path)
    docs = client.get("/documents").raise_for_status().json()["documents"]
    ids = {d["id"] for d in docs if d["name"].endswith(" study.md")}
    assert len(ids) == len(studies)
    text, sources, meta, _ = smoke_qwen.query(
        client, model, "Compare the reported mean latency results across the selected studies. "
        "Do the studies disagree or do the sample counts differ? Give each study's result with its citation.",
        private=True, document_ids=sorted(ids), response_effort="research", retrieval_scope="high",
        settings={"temperature": 0, "max_tokens": 1024, "context_tokens": 8192, "rerank_top_n": 2},
    )
    research = meta["evidence_ledger"]["research"]
    assert {s["doc_id"] for s in sources} == ids
    assert len(research["studies"]) == len(studies) and len(research["rounds"]) <= 4
    assert not meta["reranker_degraded"] and 0 < meta["completion_call_count"] <= 3
    reported = []
    for name, value, count in studies:
        matching = [
            s for s in sources if s["doc_name"] == f"{name} study.md"
            and f"{value} ms" in s["evidence_text"] and f"{count} samples" in s["evidence_text"]
        ]
        assert matching, f"The excerpt for {name} lost its measurement or study population"
        if any(
            re.search(rf"\b{value}\s*(?:ms|milliseconds)\b", line, re.I)
            and any(f"[[src:{s['source_id']}]]" in line for s in matching)
            for line in text.splitlines()
        ):
            reported.append(value)
    print(json.dumps({"study_count": len(research["studies"]), "followups": len(research["rounds"]),
                      "differences": len(research["contrasts"]), "calls": meta["completion_call_count"],
                      "support": meta["support"]["status"],
                      "reported_with_citation": reported}), flush=True)
    assert research["contrasts"] and len(reported) == len(studies), text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("qwen", "qwen_vision", "astabrief"), default="qwen")
    parser.add_argument("--data", type=Path, default=Path.home() / "cephalon-data")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cephalon-research-") as tmp:
        root = Path(tmp)
        smoke_qwen.configure(root / "index", args.data.resolve())
        os.environ.setdefault("CEPHALON_RERANKER_MAX_CONTEXT_TOKENS", "16384")
        from cephalon_core.app_factory import create_app
        from cephalon_core.config import Settings
        from cephalon_core.services import embedding_runtime, reranker_runtime

        token = secrets.token_hex(32)
        app = create_app(Settings(), api_token=token)
        with TestClient(app, headers={"Authorization": f"Bearer {token}"}) as client:
            result = client.put("/models/server", json={"managed": True, "managed_model": args.model})
            model = result.raise_for_status().json()["model_name"]
            loaded = client.post("/models/load", json={"model": model})
            if not loaded.is_success:
                raise RuntimeError(loaded.text)
            for _ in range(160):
                if all(r.status(app.state)["status"] == "running" for r in (embedding_runtime, reranker_runtime)):
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError("Local retrieval services did not start.")
            if args.model == "qwen_vision":
                check_crop(client, model)
            check_studies(client, model, root)
            client.post("/models/unload").raise_for_status()
            assert app.state.chat_process is None


if __name__ == "__main__":
    main()
