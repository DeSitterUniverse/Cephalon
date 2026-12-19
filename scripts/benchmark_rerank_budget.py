"""Replay fused candidates offline and measure the cost and recall of pruning.

Pass a JSONL file containing one {prompt, candidates, expected_chunk_ids} object
per case. Candidates are deduplicated in listwise input order with id, doc_id,
text and optional dense_rank, lexical_rank, subquery_ids and document_name.
Without a file this runs four deliberately small synthetic checks, including a
late semantic match that pruning may discard. No model is loaded.
"""

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from cephalon_core.services.evidence_ledger import plan_requirements  # noqa: E402
from cephalon_core.services.rerank_budget import shortlist  # noqa: E402


def synthetic():
    for prompt, expected, target, sources in (
        ("What did IL-6 indicate?", "IL-6", "IL-6 was higher in the second sample.", 3),
        ('Compare results from "Polar Atlas".', "Polar Atlas", "Sample mass exceeded nine grams.", 5),
        ("Which site observed the eclipse?", "all sources", "The event was visible from station X.", 32),
        ("Where was the expedition based?", "semantic", "The team lived in Nuuk.", 1),
    ):
        rows = [
            {"id": str(i), "doc_id": f"doc-{i % sources}", "text": f"Background passage {i}.",
             "dense_rank": i + 1, "lexical_rank": 32 - i}
            for i in range(32)
        ]
        rows[28]["text"] = target
        if expected == "Polar Atlas":
            for row in rows:
                if row["doc_id"] == rows[28]["doc_id"]:
                    row["document_name"] = "Polar Atlas.pdf"
        yield {"prompt": prompt, "candidates": rows, "expected_chunk_ids": ["28"]}


def measure(cases, limit, final_count, repeats):
    before = after = over = total = hits_before = hits_after = expected = 0
    timings = []
    for number, case in enumerate(cases, start=1):
        prompt, rows = case["prompt"], case["candidates"]
        gold = set(case["expected_chunk_ids"])
        ids = {row["id"] for row in rows}
        if len(ids) != len(rows) or not gold or any("doc_id" not in row or "text" not in row for row in rows):
            raise ValueError(f"Case {number} requires unique, complete candidates and at least one expected ID.")
        requirements = plan_requirements(prompt, [])
        for _ in range(repeats):
            start = time.perf_counter_ns()
            selected, stats = shortlist(prompt, rows, requirements, limit=limit, final_count=final_count)
            timings.append((time.perf_counter_ns() - start) / 1e6)
        total += 1
        over += stats["over_limit"]
        before += len(rows)
        after += len(selected)
        expected += len(gold)
        hits_before += len(gold & ids)
        hits_after += len(gold & {row["id"] for row in selected})
    if not total:
        raise ValueError("Expected a non-empty case file.")
    return {
        "cases": total, "candidate_limit": limit, "final_count": final_count, "over_limit_cases": over,
        "full_candidates": before, "shortlist_candidates": after, "labeled_chunks": expected,
        "full_candidate_recall": round(hits_before / expected, 6),
        "shortlist_candidate_recall": round(hits_after / expected, 6),
        "lost_labeled_chunks": hits_before - hits_after,
        "median_shortlist_ms": round(statistics.median(timings), 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="?")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--final-count", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if not (1 <= args.limit <= 256 and 1 <= args.final_count <= 20 and args.repeats > 0):
        parser.error("Specify limit 1–256, final count 1–20, and positive repeats.")
    if args.cases:
        with args.cases.open(encoding="utf-8-sig") as handle:
            cases = (json.loads(line) for line in handle if line.strip())
            report = measure(cases, args.limit, args.final_count, args.repeats)
    else:
        report = measure(synthetic(), args.limit, args.final_count, args.repeats)
    print(json.dumps({"synthetic": args.cases is None, "measurement": "candidate_only", **report}, indent=2))


if __name__ == "__main__":
    main()
