"""Small deterministic checks for the synthetic vector scaling benchmark."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import benchmark_vector_search as bench


def test_corpus_is_seeded_batched_normalized_and_replacement_has_fresh_ids():
    rows = bench.BATCH_SIZE + 3
    centers = bench._centers(42, rows)
    batches = list(bench._batches(42, centers, rows))
    assert [batch.num_rows for batch in batches] == [bench.BATCH_SIZE, 3]
    assert batches[0].equals(next(bench._batches(42, bench._centers(42, rows), rows)))
    vectors = batches[0].column("vector").values.to_numpy().reshape(-1, bench.DIM)
    assert vectors.shape == (bench.BATCH_SIZE, 768) and vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
    replacement = next(bench._batches(42, centers, rows, replacement=True))
    assert set(replacement.column("doc_id").to_pylist()) == {"file-1"}
    assert replacement.column("id").to_pylist() == list(range(rows, rows + bench.FILE_ROWS))


def test_queries_are_unique_across_scopes_phases_and_warmup_and_replayable():
    centers = bench._centers(92, 1024)
    seen = set()
    for churn in (False, True):
        for selected in (False, True):
            cases = list(bench._cases(92, centers, 20, selected=selected, churn=churn))
            repeat = bench._cases(92, centers, 20, selected=selected, churn=churn)
            for (vector, scope), (copy, same_scope) in zip(cases, repeat, strict=True):
                assert np.array_equal(vector, copy) and scope == same_scope
                assert np.linalg.norm(vector) == pytest.approx(1)
                assert vector.tobytes() not in seen
                seen.add(vector.tobytes())
                assert len(set(scope)) == (2 if selected else 0)
                if churn:
                    assert "file-0" not in scope


def test_measurement_omits_warmups_pairs_queries_and_counts_short_results_as_misses(monkeypatch):
    calls = []

    def query(table, vector, scope, probes):
        def results():
            calls.append((vector, probes))
            count = 10 if probes is None else (0, 6, 10)[vector]
            return [{"id": i} for i in range(count)]

        return SimpleNamespace(to_list=results, explain_plan=lambda: "ANNSubIndex" if probes else "KNNVectorDistance")

    monkeypatch.setattr(bench, "_query", query)
    times_ms = iter([0, 900, 0, 900, 0, 2, 0, 4, 0, 6, 0, 8])
    monkeypatch.setattr(bench.time, "perf_counter_ns", lambda: next(times_ms) * 1_000_000)
    result = bench._measure(None, [(i, ()) for i in range(3)], 1, 8, float("inf"), churn=False)
    assert calls == [(0, None), (0, 8), (1, None), (1, 8), (2, 8), (2, None)]
    assert result["queries"] == 2
    assert result["indexed"] == {"p50_ms": 5, "p95_ms": 5.9, "recall_at_10": 0.8, "short_results": 1}
    assert result["exact"] == {"p50_ms": 5, "p95_ms": 7.7}
    assert bench._recall(set(range(10)), set(range(7, 17))) == 0.3
    assert bench._recall(set(range(10)), set()) == 0
    with pytest.raises(RuntimeError, match="ten distinct"):
        bench._recall({1}, {1})


def test_invalid_results_and_silent_flat_fallback_fail_loudly(monkeypatch):
    row = {"id": 0, "doc_id": "file-0", "source_kind": "child"}
    for invalid in [dict(row, source_kind="summary"), dict(row, doc_id="file-2")]:
        with pytest.raises(RuntimeError, match="out-of-scope"):
            bench._checked_ids([invalid], ("file-0", "file-1"), False)
    with pytest.raises(RuntimeError, match="superseded"):
        bench._checked_ids([row], (), True)
    with pytest.raises(RuntimeError, match="duplicate"):
        bench._checked_ids([row, row], (), False)
    flat = SimpleNamespace(explain_plan=lambda: "KNNVectorDistance", to_list=lambda: [{"id": i} for i in range(10)])
    monkeypatch.setattr(bench, "_query", lambda *args: flat)
    with pytest.raises(RuntimeError, match="indexed execution plan"):
        bench._measure(None, [(0, ())], 0, 8, float("inf"), churn=False)
    with pytest.raises(TimeoutError):
        bench._measure(None, [(0, ())], 0, None, 0, churn=False)


def test_cli_resource_guards_before_creating_any_database(monkeypatch, capsys):
    monkeypatch.setattr(bench.lancedb, "connect", lambda *args: pytest.fail("unexpected database creation"))
    monkeypatch.setattr(bench.shutil, "disk_usage", lambda _: SimpleNamespace(free=1))
    for argv, warning in [
        (["--rows", "1m"], "--allow-large"),
        (["--rows", "100k", "--allow-large"], "Insufficient free"),
        (["--rows", "10k", "--ann"], "Insufficient free"),
        (["--rows", "1000001"], "between 1024"),
        (["--queries", "0"], "queries"),
        (["--nprobes", "5000"], "probes"),
    ]:
        with pytest.raises(SystemExit) as exc:
            bench.main(argv)
        assert exc.value.code == 2 and warning in capsys.readouterr().err
