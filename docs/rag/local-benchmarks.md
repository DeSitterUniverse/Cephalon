# Local search and Qwen checks

Measured on 19 December 2026 on an actively used Windows workstation with a
12 GB Radeon RX 6700 XT. The desktop, builds and other tests shared resources.
Use the timings to size future experiments. Cache state and scheduling varied
between runs.

The [full scientific PDF benchmark](scientific-benchmark.md) covers four
complete Qwen runs on the rebuilt index. It separates document retrieval,
page and passage citations, supported claims and correct refusals.

## End-to-end application check

The default [Qwen3.5 4B Q5_K_M](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523)
ran with the pinned b11456 Vulkan server, one 8,192-token context and reasoning
disabled. The check used fresh ports, a temporary database and real
EmbeddingGemma 2 and Jina v3.5 workers. No existing chat or index was needed.

- Balanced and Thorough both answered **1 business day** with a supported
  citation to the P2 row. The saved excerpt reopened against the current version.
- The app declined an unrelated question. Cancellation left the next request
  usable. The private turns left the storage counters unchanged.
- A second import contained a direct instruction to override the question.
  The packing step excluded that excerpt. Qwen named the project supported
  by the other file and cited only that file.
- The local llama.cpp process rejected a request without a credential.
  Explicit stop, restart and backend shutdown released the owned process.

Run `python scripts/smoke_qwen.py` after [model setup](operations.md).
The override filter handles a narrow set of explicit directives. It can
exclude a legitimate quotation at the start of a passage, and reworded
directions can still influence the model. The library remains searchable.
Inspect `prompt_packing.instruction_source_ids` for omitted passages.

## Fixed evidence and generation

The 22 synthetic questions cover lookups, missing evidence, multiple sources,
conditions and misleading excerpts. All models received the same reference
prompt, 256 output tokens, temperature zero and seed 73. Passing requires
the requested facts, no forbidden facts and exactly the expected cited IDs.
A missing answer must be the single word `INSUFFICIENT` with no citation.
The normalized score expands grouped citation tags.

| Model | Raw passes | After tag expansion |
| --- | ---: | ---: |
| Qwen3.5 4B Q5_K_M | 18/22 | 18/22 |
| Gemma 4 12B IT QAT Q4_0 | 16/22 | 19/22 |
| Ornith 1.5 9B Q5_K_M | 12/22 | 12/22 |

A second Qwen run using Cephalon's managed server reproduced 18/22 and four
of five required refusals. A 27B trial stopped for memory pressure before
producing any scored answers. The small differences here do not establish a
general model ranking.

For a separate comparison, the application message builder wrapped the same
excerpts and a user instruction requesting the exact refusal format. These
checks bypass retrieval, evidence filtering, audit and repair.

| Application instructions | Original 22 | Separate 12 | Median input tokens on original 22 |
| --- | ---: | ---: | ---: |
| Earlier instructions | 13 | 10 | 246 |
| Short grounded instructions | 16 | 10 | 202 |

The shorter prompt gained four strict passes and lost one when a correct
refusal included extra explanation. Both prompts missed a boundary condition
and followed a misleading instruction in the separate set. The end-to-end
test above exercises the additional application filter. Neither set is an
independent estimate of accuracy on a research library.

```powershell
python scripts/benchmark_grounding.py --managed --output "$env:TEMP/qwen-reference.jsonl"
python scripts/benchmark_grounding.py --managed --app-prompt --output "$env:TEMP/qwen-app.jsonl"
python scripts/benchmark_grounding.py --managed --app-prompt --validation --output "$env:TEMP/qwen-validation.jsonl"
```

Each invocation expects a new output file. To benchmark an existing compatible
loopback server, replace `--managed` with `--model MODEL_ALIAS --port PORT`.

## Paired document retrieval

The 72 private PDFs passed checksum checks. A fresh 18,194-chunk index was
copied for the comparison. Both runs used the same document IDs, vectors,
EmbeddingGemma 2 Q8_0 and full Jina v3.5 reranking. The baseline was
`eb6f1e2` on LanceDB 0.34.0. The candidate used the ranking changes in
`76ade21` on LanceDB 0.42.1. The harness retained the original chunking
profile on the isolated copy to compare ranking over identical passages.
The newer Markdown chunker was exercised separately in the end-to-end test.

All 120 retrieval requests completed. Eight questions without a positive
target were excluded from ranking averages. Completeness counts cases that
retrieved every expected document in the first ten results. This comparison
does not measure answer correctness or refusal behavior.

| Metric over 112 positive cases | Baseline | Candidate | Paired changes |
| --- | ---: | ---: | --- |
| All expected documents found | 109 | 111 | Two improvements |
| Mean document recall@10 | 98.81% | 99.55% | Two wins, no losses |
| nDCG@10 | 0.9852 | 0.9834 | Five wins, three losses |
| Mean reciprocal rank | 0.9955 | 0.9821 | Three first hits moved to second |

A 2,000-resample paired bootstrap gave a 95% interval of 0.00 to +2.08
percentage points for the recall difference and −0.0158 to +0.0124 for
nDCG. The cases informed debugging and were replayed, so treat these as
regression results. The extra named-document pass ran on 24 requests and
added 17 candidate passages overall. No candidate request fell back to the
degraded reranker.

Median wall time over all 120 requests was 5.23 s for the baseline and
4.83 s for the candidate. The median candidate reranking stage took 4.47 s.
The runs used different query orders and overlapped other activity. No
causal speedup is claimed. Raw questions, document names, traces, answers
and per-case labels are excluded from this repository.

## Search scale

The vector-only benchmark generates clustered 768-dimensional unit vectors
in batches of 1,024. Each file has 128 rows. Alternating focused and mixed
queries are distinct from stored rows. Scope restricts searches to two files.
IVF_FLAT uses the integer square root of the row count for its partition
count and 16 probes. Recall compares returned IDs against exact search.

| Rows | Measured queries per scope | Exact median | IVF median | IVF recall@10 | Two-file IVF recall@10 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 24 | 14.53 ms | 2.34 ms | 95.00% | 97.50% |
| 100,000 | 12 | 100.06 ms | 5.97 ms | 70.83% | 94.17% |
| 1,000,000 | 6 | 1,045.53 ms | — | — | — |

The first two timings in each row use unrestricted search. The 100k index
grew from 307 MB to 616 MB. After a deletion and a replacement without an
index rebuild, the 100k two-file recall fell to 85.83%. Exact search remains
the default. The million-row run measured exact search only.

```powershell
python scripts/benchmark_vector_search.py --rows 10k --ann --churn
python scripts/benchmark_vector_search.py --rows 100k --allow-large --ann --churn --queries 12 --warmup 2
python scripts/benchmark_vector_search.py --rows 1m --allow-large --queries 6 --warmup 1
```

These timings omit document loading, version checks, lexical retrieval,
reranking and generation. Use [the scorecard](evaluation.md) for paired
application measurements.
