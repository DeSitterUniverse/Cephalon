# Scientific RAG evaluation

The [December measurements](local-benchmarks.md) separate managed Qwen checks,
generation on fixed excerpts, paired retrieval and synthetic vector search.
See [the full Qwen evaluation](scientific-benchmark.md) for the rebuilt PDF
index, complete answer schedule and citation failure analysis.
The [paired Terra study](terra-comparison.md) explains the fixed-evidence
comparison, alternate instructions and updated routing replay.

## Reading current reports

New runs record `meta.metrics_version = 2`. Compare runs only when their
versions, case IDs and model configurations match. Each applicable metric
reports a denominator in `aggregate.metric_counts`. The original answer grader
remains available in `meta.legacy_metrics_by_id` for historical comparisons.
It does not contribute to the v2 aggregate.

- `citation_id_validity` (also exposed as `citation_precision` for existing
  clients) measures whether the tags resolve to unique supplied IDs. This
  says nothing about the truth of the answer.
- `citation_source_recall` counts only cited expected documents, including
  version checks when labelled. `citation_chunk_recall` tracks expected chunks.
  `citation_evidence_precision` and `citation_evidence_recall` compare cited
  sources with labelled locations, cells, assets or text. Without detailed
  labels they use the expected chunks or documents.
- For exact cells, label every gold target with `doc_id`, `document_version`
  (the indexed content hash), `table_id` and `cell_refs`. A bare sheet address
  can occur in multiple workbooks. Missing gold identity sets
  `cell_citation_scorable = 0` and excludes the case from cell and joint
  averages. Missing identity in the answer earns no credit. Verification-only
  cells never count as cited result cells.
- For text labels, `citation_literal_recall` and `citation_literal_precision`
  require the terms together in a single cited span. They allow whitespace
  differences, typographic ligatures and discretionary soft hyphens inside
  words. They retain case, signs, units, document identity and location.
  `citation_layout_recovery` counts text targets missed by the original
  check and found by this diagnostic, divided by all text targets. These
  three values never contribute to `end_to_end_pass`. The original evidence
  checks still use case-insensitive substring matching. Numeric assertions
  now reject the unsigned suffix of a negative value, including a Unicode
  minus separated from its number by horizontal whitespace.
- `citation_support_precision` counts cited IDs whose excerpts support all
  their attached claims. An irrelevant second citation cannot inherit support
  from a correct first one. Unused or malformed tags count against precision.
- `claim_support_precision` counts deterministically supported cited claims
  among cited claims. `citation_completeness` uses all assessed statements as
  its denominator. Both are conservative diagnostic heuristics. Audit a sample
  of paraphrases, contradictions and compound statements by hand.
- `correct_refusal` applies only to cases labelled for refusal and
  `over_refusal` only to answerable cases. `end_to_end_pass` requires all
  applicable answer, numeric and citation checks. Missing answer labels or
  unresolved gold targets set `scorable = 0`. Missing answers on labelled
  cases fail. Retrieval-only runs omit answer metrics.

The small public regression set in `python/test_evidence_scoring.py` runs
without model files. Keep private holdout labels separate from tuning queries.

### Resolving manifest keys

For a corpus imported on a different machine, send the current indexed IDs in
`expected_doc_ids`. If a target in `gold_evidence` still uses a manifest key,
provide the explicit mapping on that evaluation item. For example, a case for
the file identified by `paper-a` can use the following fields.

```json
{
  "id": "mass",
  "question": "What was the payload mass?",
  "expected_doc_ids": ["local-42"],
  "document_id_map": {"paper-a": "local-42"},
  "gold_evidence": [{"id": "E1", "doc_id": "paper-a", "page_number": 2, "text_contains": ["20 kg"]}],
  "accepted_answers": ["20 kg"]
}
```

The evaluator also accepts the runner's `_resolved_doc_ids_by_key` field.
With a map, each supplied gold document must resolve to an expected ID.
An alias cannot change the meaning of an existing indexed ID. The saved
case uses resolved IDs. No mapping is applied to the model's citations.
Rerun evaluations that compared manifest keys with indexed IDs before using
their evidence scores. Document retrieval scores are unaffected.

## Comparing matched measurements

Run the public scorecard from the project root. It uses the Python standard
library and performs no inference or network access.

```powershell
.venv/Scripts/python.exe scripts/benchmark_scorecard.py base.json candidate.json --output paired.json
.venv/Scripts/python.exe scripts/benchmark_scorecard.py base.json candidate.json --groups labels.json --group-by domain --group-by category
.venv/Scripts/python.exe -m pytest python/test_benchmark_scorecard.py
```

The scorecard accepts exports from `/eval/runs/{id}`, scientific benchmark
reports with a graded `run.results` list, and JSON objects keyed by opaque
case IDs. Each entry represents one measurement. A synthetic retrieval
input looks like this.

```json
{
  "demo-01": {"recall_at_k": 1, "ndcg_at_k": 0.8, "mrr": 0.5, "elapsed": 3.1, "rerank_error": null},
  "demo-02": {"recall_at_k": 0, "ndcg_at_k": 0, "mrr": 0, "elapsed": 1.9, "rerank_error": "degraded"}
}
```

- Match hardware, index snapshot, top-k, prompts, model artifacts, query
  order, response mode and timing boundaries. Use separate runs for cold
  startup, first unique queries, later unique queries and exact repeats.
  `elapsed` is per-case wall time in seconds. A timer around `POST /eval/runs`
  includes API work, retrieval and persistence. It cannot identify GPU time.
- For scientific reports the tool pairs graded answers by ID, including
  alternate response modes. Timing-only repeats and raw prompts stay out
  of the results. A failure, including a failed timing repeat, flags the
  affected ID once. A degraded reranker counts as an error with scores.
  If a report includes several retrieval repetitions, select one explicitly.
  When recorded on both sides, corpus hashes, case definition hashes and
  matched response modes must agree. Two modes of one question can still
  be correlated. Treat intervals over those rows as descriptive.
- Provide `metrics_version: 2` for flat answer rows. The script can infer v2
  from distinctive fields such as `over_refusal` or `end_to_end_pass`. Only
  use `--assume-v2` after checking the original grader. Explicit version or
  top-k mismatches fail. Null conditions in the output require manual checks.
- The default comparison requires equal ID sets. `--allow-partial` reports
  unmatched counts and compares only shared cases. Each metric reports its
  paired denominator and one-sided counts. Missing values stay missing.
  Answerable and unanswerable cases have separate refusal denominators.
  Degraded rows with scores still contribute. Inspect `errors` and missing
  counts alongside quality, since failed runs can omit their worst cases.
- Group metadata can come from the row, its `case` object, or a `--groups`
  file keyed by case ID. An entry can be a label or an object containing
  `domain`, `category`, `group`, `mode` or `workload`. Use `--group-by id_prefix`
  only when text before the first hyphen encodes the intended group. The
  report omits case IDs, questions, paths and error text. Group names are
  anonymized by default. `--show-groups` can expose sensitive labels. Review
  small groups for disclosure risk before sharing any aggregate.
- Deltas are candidate minus baseline. Lower latency, over-refusal, invalid
  citation rate and reranker error rate count as wins. The script computes
  p50 and p95 at interpolated rank `(n - 1) × q`. Each 95% interval uses the
  2.5th and 97.5th percentiles of 2,000 paired case resamples with seed 73
  by default. A one-case group has no interval. Small samples, correlated
  questions about the same paper and repeated timings can yield misleadingly
  narrow intervals. A flat interval on a tiny slice cannot establish parity.

The public tests use synthetic paired data, including omitted scores,
reordered cases, malformed runs and private error messages. They verify
scorecard arithmetic and redaction. Any retrieval or answer quality estimate
requires actual measurements from both systems.

Earlier recorded runs in this document used the former retrieval models. Their
scores and thresholds are historical; a new run is required before making a
quantitative quality claim about EmbeddingGemma 2 and Jina v3.5. The current production
setup is documented in [operations.md](operations.md).

The behavioral benchmark is intentionally private and outside Git. This keeps
72 PDFs, 120 curated cases, generated answers, database copies, and large
reports out of the product repository while production evaluator schemas and
metrics remain versioned in Cephalon.

## Frozen inputs

The default Windows private workspace is `C:\tmp\cephalon-private-rag`:

- Corpus PDFs: `C:\tmp\cephalon-scientific-corpus-frozen`
- Manifest and cases: `a1-full-private\benchmarks\scientific_rag`
- Versioned execution profiles: `a1-full-private\benchmarks\scientific_rag\profiles.json`
- Runner: `a1-full-private\scripts\scientific_rag_benchmark.py`
- Reusable 72-paper index: `a2-live-data`
- Per-PR reports and database copies: sibling directories under the private
  workspace

VDocRAG, OCR adapters, and image-caption adapters are excluded. Missing or
changed PDFs are reported; a replacement may be selected for app testing, but
it must receive a new private manifest entry and baseline rather than silently
reusing the old hash.

## Commands

Run from the Cephalon repository in PowerShell with Python 3.14:

```powershell
$private = 'C:\tmp\cephalon-private-rag\a1-full-private'
$runner = "$private\scripts\scientific_rag_benchmark.py"
$manifest = "$private\benchmarks\scientific_rag\corpus_manifest.json"
$cases = "$private\benchmarks\scientific_rag\cases.json"
$profiles = "$private\benchmarks\scientific_rag\profiles.json"
$env:PYTHONIOENCODING = 'utf-8'

# Validate frozen metadata without network or models.
py -3.14 $runner validate --manifest $manifest --cases $cases --profiles $profiles

# Full end-to-end run against an isolated backend.
py -3.14 $runner run --manifest $manifest --cases $cases `
  --cache-dir 'C:\tmp\cephalon-scientific-corpus-frozen' `
  --data-dir 'C:\tmp\cephalon-private-rag\a8-live-data' `
  --base-url 'http://127.0.0.1:8767' `
  --model 'ling-3.0-tiny' `
  --output 'C:\tmp\cephalon-private-rag\a8-e2e.json' --skip-download

# Cross-path smoke profile: 12 logical cases and 15 generated answers.
py -3.14 $runner run --manifest $manifest --cases $cases `
  --cache-dir 'C:\tmp\cephalon-scientific-corpus-frozen' `
  --data-dir 'C:\tmp\cephalon-private-rag\a8-live-data' `
  --base-url 'http://127.0.0.1:8767' `
  --model 'ling-3.0-tiny' `
  --output 'C:\tmp\cephalon-private-rag\a8-smoke.json' `
  --skip-download --skip-ingest --profile smoke-v1 --profiles $profiles

# Routine paired PR gate: 36 logical cases and 42 generated answers.
py -3.14 $runner run --manifest $manifest --cases $cases `
  --cache-dir 'C:\tmp\cephalon-scientific-corpus-frozen' `
  --data-dir 'C:\tmp\cephalon-private-rag\a8-live-data' `
  --base-url 'http://127.0.0.1:8767' `
  --model 'ling-3.0-tiny' `
  --output 'C:\tmp\cephalon-private-rag\a8-pr-core.json' `
  --skip-download --skip-ingest --profile pr-core-v1 --profiles $profiles

# Full retrieval-only release run (one cold and four warm repetitions).
py -3.14 $runner run --manifest $manifest --cases $cases `
  --cache-dir 'C:\tmp\cephalon-scientific-corpus-frozen' `
  --data-dir 'C:\tmp\cephalon-private-rag\a8-live-data' `
  --base-url 'http://127.0.0.1:8767' `
  --model 'ling-3.0-tiny' `
  --output 'C:\tmp\cephalon-private-rag\a8-retrieval.json' `
  --skip-download --skip-ingest --retrieval-only

# Compact base/head comparison.
py -3.14 $runner compare BASE.json HEAD.json `
  --output 'C:\tmp\cephalon-private-rag\base-head-comparison.json'
```

Profiled retrieval runs use the repetition count pinned by their definition.
`pr-core-v1`, `a8-critical-v1`, and `tables-v1` perform one cold and one warm
pass. Use the unprofiled full command for cache work or release measurement.

The comparator uses aggregate metrics only when both reports contain the same
evaluated case IDs. When profiles differ, it recomputes metrics over the exact
case-ID intersection, labels the result `matched_cases`, and omits the
whole-run latency delta. This keeps legacy full reports usable without
presenting a reduced profile as equivalent to the 120-case baseline.

For the focused named-paper gate, limit the private runner without changing
the frozen cases file:

```powershell
py -3.14 $runner run --manifest $manifest --cases $cases `
  --cache-dir 'C:\tmp\cephalon-scientific-corpus-frozen' `
  --data-dir 'C:\tmp\cephalon-private-rag\a2-live-data' `
  --base-url 'http://127.0.0.1:8767' `
  --model 'ling-3.0-tiny' `
  --output 'C:\tmp\cephalon-private-rag\a8-synthesis-focused.json' `
  --skip-download --skip-ingest --category synthesis_list
```

Run one frozen domain without changing the validated cases file:

```powershell
py -3.14 $runner run --manifest $manifest --cases $cases `
  --cache-dir 'C:\tmp\cephalon-scientific-corpus-frozen' `
  --data-dir 'C:\tmp\cephalon-private-rag\a8-live-data' `
  --base-url 'http://127.0.0.1:8767' `
  --model 'ling-3.0-tiny' `
  --output 'C:\tmp\cephalon-private-rag\a8-climate.json' `
  --skip-download --skip-ingest --domain climate
```

## Interpretation and gates

The 120-case file is frozen gold data; profiles change only which cases and
repetitions execute. Do not delete cases or edit `run_in_both_modes` and
`latency_sentinel` merely to shorten a run. Every new report records the
profile name, definition hash, selected-case hash, counts, and repetition
policy. The unprofiled full schedule preserves the legacy checkpoint
signature.

Use the gates in increasing cost order:

1. `smoke-v1` while developing.
2. `pr-core-v1` for ordinary behavioral PRs, plus the relevant feature slice.
3. Full 120-case retrieval for retrieval-affecting changes.
4. Full 136-answer generation for the final stack PR, releases, and changes to
   the model, prompts, or reranker contract.

Use `a8-critical-v1` for evidence-control and verification work,
`tables-v1` for every Stack B behavioral PR, and `performance-v1` when repeated
latencyâ€”not answer qualityâ€”is the target. Reuse a validated immutable index for
request-time changes. Reingest all 72 papers after parsing, chunking, summary,
embedding, table-schema, or index-version changes.

Deterministic grading is authoritative; chat-model semantic grading is
supplementary. Compare retrieval evidence/requirement coverage, answer and
numerical correctness, refusal behavior, citation precision/completeness,
latency, prompt/completion calls, peak RSS, and SQLite/Lance/assets/trace size.
Report every domain separately. For synthesis, report candidate retrieval
recall, final selected-document recall, distinct named-document coverage,
component coverage and citation attachment, gap rounds, validator parse and
fallback counts, reasoning leakage, calls, tokens, latency, and storage. A
changed manifest, cases file, prompt, model, llama.cpp build, seed, or server
argument invalidates a paired baseline.

Generated JSON and PDFs must remain untracked. Only compact PR descriptions and
durable production code/docs belong in Git.

## B2 table-execution result

The 2026-08-12 B1/B2 pair reused one immutable 72-paper index and ran
`tables-v1` with Ling 3.0 Tiny Q6_K and the adopted Jina v3.5 Q8_0 reranker.
B1 scored 1/18 numeric assertions (5.56%); B2 scored 17/18 (94.44%), a 94.12%
relative reduction in numeric error and above the 90% exact-value gate. There
were no request failures. Mean answer latency changed from 21.47 s to 5.95 s;
the bounded unit-answer route made zero chat-completion calls. Exact-string
accepted-answer matching fell to zero because ambiguity-preserving candidate
lists intentionally do not copy the frozen prose answer, so numeric grading,
valid citation accounting, and the explicit safety behavior are the relevant
B2 gates.

## B3 cell-citation gates

B3 adds `cell_citation_precision` and `cell_citation_recall` only when a case
declares table/cell gold evidence. The evaluator counts cells only from source
IDs actually cited in the answer; uncited retrieved cells receive no credit,
and inapplicable text cases omit both metrics instead of diluting them with
zeros. The checked-in synthetic gate declares gold cells independently for all
11 cell-bearing operations and requires 100% precision and recall. Count is
separately required to retain table-level provenance and the exact
verification-only row cells. All 12 supported operations are covered by exact
arithmetic/provenance tests.

The frozen B2/B3 `tables-v1` pair reuses the same immutable typed index, Ling
3.0 Tiny Q6_K server, and Jina v3.5 Q8_0 worker. Its report belongs under the
private benchmark workspace; no generated cases, answers, or reports enter
Git. On 2026-08-12, B2 and B3 both scored 94.44% numeric accuracy, 100%
citation precision, and 100% retrieval recall with no request failures. Mean
answer latency changed from 5.95 s to 5.51 s and wall time from 107.67 s to
99.89 s. The shared mutable benchmark database grew by 22,607,294 bytes during
the second run because it appended evaluation, trace, and metrics records; that
number is reported for transparency but is not an isolated B3 schema delta. A
representative three-cell mean-result source JSON grows from 1,427 to 2,494
bytes to carry the exact cell/header contract.

## 2026-08-12 full Stack B release result

The final unprofiled release schedule completed all 120 retrieval cases (one
cold plus four warm passes) and all 136 generated-answer variants with zero
request failures. Retrieval scored 93.06% recall@10, 0.925 MRR, and 0.9252
nDCG in 557.21 s. The answer run scored 81.62% accepted-answer match, 94.44%
numeric accuracy, 100% valid-citation precision, 94.85% correct-refusal, 2.21%
over-refusal, and 95.28% requirement coverage. Mean/p50/p95 answer latency was
31.61/18.42/84.09 s; total wall time including three latency measurements for
each of 12 sentinels was 4,675.23 s.

Ling 3.0 Tiny Q6_K remains the principal answer-quality limitation. Retrieval
found the named synthesis documents (the ledger averaged 2.75 sufficient named
requirements out of 3), while strict synthesis component coverage was 19.44%
and complete component pass rate was 2.78%. Unanswerable correct-refusal was
55.56%, and neuroscience had 20% over-refusal. These are reported as
generation/composition limitations rather than cell-citation regressions. The
validator produced valid constrained JSON in all 53 Thorough cases with no
fallback, but every one required its single allowed repair; final answers had
no `<think>` or `reasoning_content` leakage. The run used 224 total completion
calls: 18 zero-call table answers, 65 one-call answers, and 53 three-call
Thorough answers.

The shared benchmark database measured 472,057,605 bytes after the full run
(238,166,016 SQLite and 69,163,501 LanceDB; the total also includes other data
directory files). Because evaluation/trace rows accumulate in this reused
database, this is an end-state operational measurement rather than an isolated
B3 storage delta.
