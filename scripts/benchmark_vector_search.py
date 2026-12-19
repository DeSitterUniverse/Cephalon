"""Measure local LanceDB vector search on disposable synthetic data.

python scripts/benchmark_vector_search.py --rows 10k --ann --churn
python scripts/benchmark_vector_search.py --rows 100k --allow-large --ann
python scripts/benchmark_vector_search.py --rows 1m --allow-large --ann --timeout 1800

Run one size per process. Queries are held out from the generated rows and
paired across search modes. These are informational vector-search timings.
The app also loads text, checks publication state, fuses and reranks results.
"""

import argparse
from contextlib import closing
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time


# Limit standalone CLI work before native libraries initialize their pools.
THREAD_LIMITS = {
    "RAYON_NUM_THREADS": "2", "TOKIO_WORKER_THREADS": "2",
    "LANCE_CPU_THREADS": "2", "LANCE_IO_THREADS": "2",
    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
}
if __name__ == "__main__":
    os.environ.update(THREAD_LIMITS)

import lancedb
from lancedb.index import IvfFlat
import numpy as np
import pyarrow as pa


DIM = 768
K = 10
FILE_ROWS = 128
BATCH_SIZE = 1024
INDEX_NAME = "synthetic_ivf"
SCHEMA = pa.schema([
    ("id", pa.int64()), ("doc_id", pa.string()), ("source_kind", pa.string()),
    ("vector", pa.list_(pa.float32(), DIM)),
])


def _unit_noise(rng, count):
    vectors = rng.standard_normal((count, DIM), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors


def _centers(seed, rows):
    # Files about the same topic share a component but have their own variation.
    rng = np.random.default_rng([seed, 0])
    files = math.ceil(rows / FILE_ROWS)
    topics = _unit_noise(rng, min(64, files // 3))
    centers = _unit_noise(rng, files) * 0.35
    for start in range(0, files, len(topics)):
        group = centers[start:start + len(topics)]
        group += topics[:len(group)] * 0.35
    return centers


def _vectors(rng, centers, docs):
    vectors = _unit_noise(rng, len(docs))
    vectors += centers[docs]
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors


def _batches(seed, centers, rows, *, replacement=False):
    rng = np.random.default_rng([seed, 2 if replacement else 1])
    first, end = (rows, rows + FILE_ROWS) if replacement else (0, rows)
    for start in range(first, end, BATCH_SIZE):
        ids = np.arange(start, min(start + BATCH_SIZE, end), dtype=np.int64)
        docs = np.ones_like(ids) if replacement else ids // FILE_ROWS
        vectors = _vectors(rng, centers, docs)
        yield pa.RecordBatch.from_arrays([
            pa.array(ids),
            pa.array([f"file-{doc}" for doc in docs]),
            pa.array(["summary" if i % 20 == 0 else "child" for i in ids]),
            pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), DIM),
        ], schema=SCHEMA)


def _cases(seed, centers, count, *, selected, churn):
    rng = np.random.default_rng([seed, 3, int(selected), int(churn)])
    # Never choose a deleted file or the potentially incomplete final file.
    files = np.arange(int(churn), len(centers) - 1)
    for number in range(count):
        first, second = rng.choice(files, size=2, replace=False)
        if churn and number % 3 == 0:
            first, second = 1, max(2, second)
        scope = (f"file-{first}", f"file-{second}") if selected else ()
        # Alternate focused lookups and weaker, mixed-topic questions.
        signal = centers[first] if number % 2 == 0 else (centers[first] + centers[second]) * 0.25
        vector = _unit_noise(rng, 1)[0] + signal
        yield vector / np.linalg.norm(vector), scope


def _query(table, vector, scope, probes):
    query = table.search(vector, vector_column_name="vector", fast_search=False).distance_type("l2")
    if scope:
        # IDs here are exclusively generated integers with a fixed prefix.
        where = f"source_kind = 'child' AND doc_id IN ('{scope[0]}', '{scope[1]}')"
        query = query.where(where, prefilter=True)
    query = query.bypass_vector_index() if probes is None else query.nprobes(probes)
    return query.select(["id", "doc_id", "source_kind", "_distance"]).limit(K)


def _checked_ids(results, scope, churn):
    ids = set()
    for row in results:
        if scope and (row["doc_id"] not in scope or row["source_kind"] != "child"):
            raise RuntimeError("A selected-file query returned an out-of-scope result.")
        if churn and row["id"] < 2 * FILE_ROWS:
            raise RuntimeError("A deleted or superseded row was returned.")
        ids.add(row["id"])
    if len(ids) != len(results) or len(ids) > K:
        raise RuntimeError("The result set contains duplicate or excess rows.")
    return ids


def _recall(exact, indexed):
    if len(exact) != K:
        raise RuntimeError("Expected ten distinct exact neighbors for every query.")
    # Missing ANN neighbors count as misses, including a completely empty result.
    return len(exact & indexed) / K


def _check_time(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("Benchmark exceeded its time budget between native operations.")


def _measure(table, cases, warmup, probes, deadline, *, churn):
    modes = [("exact", None)]
    if probes is not None:
        modes.append(("indexed", probes))
    timings = {name: [] for name, _ in modes}
    recall = []
    short = 0
    for number, (vector, scope) in enumerate(cases):
        hits = {}
        # Reverse in pairs so neither mode always goes first on focused queries.
        for name, count in (modes if number % 4 < 2 else reversed(modes)):
            _check_time(deadline)
            if number == 0:
                plan = _query(table, vector, scope, count).explain_plan()
                if ("ANNSubIndex" in plan) != (count is not None):
                    raise RuntimeError(f"Unexpected {name} execution plan. Check index use before benchmarking.")
            start = time.perf_counter_ns()
            rows = _query(table, vector, scope, count).to_list()
            elapsed_ms = (time.perf_counter_ns() - start) / 1e6
            hits[name] = _checked_ids(rows, scope, churn)
            if number >= warmup:
                timings[name].append(elapsed_ms)
        if len(hits["exact"]) != K:
            raise RuntimeError("Exact search returned fewer than ten neighbors.")
        if probes is not None and number >= warmup:
            recall.append(_recall(hits["exact"], hits["indexed"]))
            short += len(hits["indexed"]) < K
    result = {"queries": len(timings["exact"])}
    for name, values in timings.items():
        p50, p95 = np.percentile(values, [50, 95])
        result[name] = {"p50_ms": round(float(p50), 4), "p95_ms": round(float(p95), 4)}
    if recall:
        result["indexed"].update(recall_at_10=round(float(np.mean(recall)), 6), short_results=short)
    return result


def _directory_bytes(path):
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def _check_resources(args, directory):
    if not 1024 <= args.rows <= 1_000_000:
        raise ValueError("Choose between 1024 and 1000000 rows.")
    if not 1 <= args.queries <= 256 or not 0 <= args.warmup <= 32 or not 1 <= args.timeout <= 7200:
        raise ValueError("Use 1–256 queries, 0–32 warmups and a 1–7200 second budget.")
    if args.seed < 0 or not 1 <= args.nprobes <= math.isqrt(args.rows):
        raise ValueError("Use a nonnegative seed and 1 to floor(sqrt(rows)) probes.")
    # Reserve room for manifests, temporary files and index construction.
    estimate = args.rows * DIM * 4 * (4 if args.ann else 2) + 256 * 1024**2
    if args.rows > 10_000:
        print(f"Large synthetic run. Allow {estimate / 1024**3:.2f} GiB of temporary space. "
              "Native operations may run past the soft time limit.", file=sys.stderr)
        if not args.allow_large:
            raise ValueError("Pass --allow-large for more than 10000 rows.")
    if shutil.disk_usage(directory).free < estimate:
        raise ValueError(f"Insufficient free temporary disk space. Reserve at least {estimate} bytes.")
    return estimate


def _row_count(text):
    aliases = {"10k": 10_000, "100k": 100_000, "1m": 1_000_000}
    return aliases[text.lower()] if text.lower() in aliases else int(text)


def _benchmark(args, directory):
    estimate = _check_resources(args, directory)
    deadline = time.monotonic() + args.timeout
    centers = _centers(args.seed, args.rows)
    report = {
        "rows": args.rows, "dimensions": DIM, "seed": args.seed, "k": K, "metric": "l2",
        "batch_size": BATCH_SIZE, "chunks_per_file": FILE_ROWS, "files": len(centers),
        "warmup_per_scope": args.warmup, "soft_timeout_seconds": args.timeout,
        "reserved_space_estimate_bytes": estimate,
        "versions": {"python": platform.python_version(), "lancedb": lancedb.__version__,
                     "pyarrow": pa.__version__, "numpy": np.__version__, "platform": platform.platform()},
        "threads": {key: os.environ.get(key) for key in THREAD_LIMITS},
        "conditions": [
            "Synthetic clustered float32 unit vectors. Selected scope uses two file IDs and child rows.",
            "Queries alternate between focused and weaker mixed-topic signals.",
            "Unique warmup queries are discarded. OS and process caches are retained.",
            "When enabled, exact and ANN queries alternate order. Times include ID, scope and distance projection.",
            "Informational local timings. IVF training may vary between builds despite identical input data.",
        ],
    }
    with closing(lancedb.connect(str(directory))) as db:
        start = time.perf_counter()
        reader = pa.RecordBatchReader.from_batches(SCHEMA, _batches(args.seed, centers, args.rows))
        table = db.create_table("chunks", reader)
        report["generate_and_write_seconds"] = round(time.perf_counter() - start, 4)
        report["table_bytes"] = _directory_bytes(directory)
        _check_time(deadline)
        if table.count_rows() != args.rows:
            raise RuntimeError("Incomplete synthetic corpus.")
        if args.ann:
            params = {"num_partitions": math.isqrt(args.rows), "max_iterations": 10, "sample_rate": 32}
            start = time.perf_counter()
            table.create_index("vector", config=IvfFlat(distance_type="l2", **params), name=INDEX_NAME)
            elapsed = time.perf_counter() - start
            stats = table.index_stats(INDEX_NAME)
            if not stats or stats.num_indexed_rows != args.rows:
                raise RuntimeError("IVF_FLAT did not index the entire initial corpus.")
            report["index"] = {
                "type": "IVF_FLAT", **params, "nprobes": args.nprobes,
                "build_seconds": round(elapsed, 4), "table_with_index_bytes": _directory_bytes(directory),
            }
        for churn in ([False, True] if args.churn else [False]):
            _check_time(deadline)
            if churn:
                table.delete("doc_id IN ('file-0', 'file-1')")
                table.add(next(_batches(args.seed, centers, args.rows, replacement=True)))
                if table.count_rows() != args.rows - FILE_ROWS or table.count_rows(f"id < {2 * FILE_ROWS}"):
                    raise RuntimeError("Unexpected rows after delete and replacement.")
                report["conditions"].append(
                    "After churn, one file was deleted and a second replaced without rebuilding the index. "
                    "Every third query targets the replacement. This workload differs from the initial one."
                )
            phase = {"live_rows": table.count_rows(), "directory_bytes": _directory_bytes(directory)}
            if args.ann:
                phase["unindexed_rows"] = table.index_stats(INDEX_NAME).num_unindexed_rows
            for selected in (False, True):
                cases = _cases(args.seed, centers, args.warmup + args.queries, selected=selected, churn=churn)
                phase["selected_files" if selected else "unfiltered"] = _measure(
                    table, cases, args.warmup, args.nprobes if args.ann else None, deadline, churn=churn,
                )
            report["after_churn" if churn else "initial"] = phase
        _check_time(deadline)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=_row_count, default=2048, help="1024–1000000, including 10k, 100k or 1m")
    parser.add_argument("--queries", type=int, default=24, help="Measured queries per scope")
    parser.add_argument("--warmup", type=int, default=3, help="Discarded queries per scope")
    parser.add_argument("--seed", type=int, default=2481)
    parser.add_argument("--ann", action="store_true", help="Build and compare an IVF_FLAT index")
    parser.add_argument("--nprobes", type=int, default=16, help="Fixed IVF partitions searched per query")
    parser.add_argument("--churn", action="store_true", help="Also test one deletion and a file replacement")
    parser.add_argument("--timeout", type=int, default=300, help="Soft budget in seconds between native calls")
    parser.add_argument("--allow-large", action="store_true", help="Permit more than 10000 rows")
    parser.add_argument("--output", type=Path, help="Optional path for the JSON report")
    args = parser.parse_args(argv)
    try:
        with tempfile.TemporaryDirectory(prefix="cephalon-vector-") as path:
            report = _benchmark(args, Path(path))
    except (ValueError, TimeoutError) as error:
        parser.error(str(error))
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
