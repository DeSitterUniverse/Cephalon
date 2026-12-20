# Research mode

Select **Research** when an answer needs support from multiple studies. For
example, select three papers and ask “Compare the findings and limitations.
Which differences could reflect different test populations?” You can also
quote the paper titles in the question. The default effort remains Balanced.

Open **Research evidence** on an answer to inspect the study rows, candidate
passages and potential differences. A located passage matches a search cue.
Read it before accepting the finding. Missing means that the final excerpts
did not establish that part of the comparison. The original paper may contain
additional evidence.

## How Cephalon investigates

1. The initial local search uses the chosen document scope. Research requires
   evidence and excludes saved conversation memories from search. Off skips
   retrieval and returns a request to choose a document scope.
2. Cephalon maps quoted titles, or up to ten explicitly selected files in a
   comparison, to separate evidence requirements. It resolves names within
   the eligible selection. It can search for a method, contribution, result,
   limitation, experimental conditions or a specific fact. An open-ended
   question without target studies uses the question's subqueries.
3. After each local search, the planner checks the evidence again. It gives
   missing studies priority over additional details. Differences and explicit
   questions about disagreements can trigger a search for counterevidence.
   A secondary search can narrow the user's selection to one identified
   study. Its search terms come from the question and a fixed vocabulary.
   There is no web search or model-based planning call.
4. The packer fits whole passages into the model window and rebuilds the
   study map after each cut. It shows the model which passages might support
   each finding. Only the final source IDs can receive citation credit.
5. The model drafts a comparison, checks cited claims and can repair the
   answer once. An omitted study with available evidence can trigger repair.
   The deterministic checks run on the final answer. If a claim explicitly
   attributes a result to one identified study while citing only other
   papers, a model verdict cannot override that mismatch.

For API clients, set `response_effort` to `research` on `POST /query`.
For a pinned comparison, send `document_ids` and an `expected_document_versions`
array containing the same 2–10 unique files. Each entry includes
`document_id`, `content_hash` and `active_generation`. Changes to any reviewed
file, even one without cited passages, return HTTP 409 before streaming
or stop a running answer without saving it. A question already saved in the
conversation may remain.

During retrieval, phase events can include `research_planning`,
`research_searching` and `research_synthesis`. A search event has a round,
limit and target. The first `answer_meta` event includes
`evidence_ledger.research` with rounds, stop reason, time, limits, studies
and contrasts. Final `claim_verification.uncited_studies` identifies
unaddressed candidates. Search completion and claim support are separate.

## Limits and failure handling

| Resource | Bound |
|---|---|
| Study map | 10 named or explicitly selected studies, 20 visible sources |
| Additional local searches | 4 sequential searches sharing 45 seconds |
| Search width | Up to 12 initial results per follow-up, bounded by the configured top k |
| New evidence | Up to 2 sources per search and 8 in total |
| Additional context | Up to 2,400 estimated tokens or four parent budgets, whichever is smaller |
| Retrieval and final packing | 120 seconds total |
| Answer generation | 300 seconds, at most 3 completion requests |
| Per-call output | User's token limit capped at 4,096 and reduced as needed for the context window |

The follow-up estimates include source labels. The final packer measures
rendered requests independently. Exact unit lookups retain the deterministic
route. Structured operations skip follow-up searches. Disabling
`evidence_ledger` disables the study map and extra searches.
`gap_retrieval` controls extra searches and `verified_answer_repair` controls
the last completion.

Research stops on duplicate searches or when it exhausts a budget. A failed
optional search preserves earlier evidence. Overall timeout, Stop, disconnect
or stale documents at the final retrieval check prevent publication of an
unfinished answer. A local worker already running in a thread may finish
after its caller stops waiting.

With cloud chat enabled, the selected provider can receive the same excerpts
on several billable calls. Private chat follows that same provider selection
and skips saved history and traces. Ordinary history retains cited source
snapshots, compact study rows and links to saved passages. Full trace
storage follows the existing trace setting.

The study map uses English language cues. It can flag differences in a
limited set of explicitly labelled measures with identical units, opposing
effect statements, and different participant counts. These checks cannot
establish causality, compare protocols statistically or rule out subtler
disagreements. A study set above the limit receives a partial-comparison
warning. The planner cannot guarantee a passage for each study in a large set.

## Offline evidence benchmark

Run the comparison from the repository root with the project's Python
environment.

```powershell
python -m pytest -qs python/test_index_integrity.py::test_research_evidence_benchmark
python -m pytest -q python/test_adaptive_research.py
```

The benchmark ingests four synthetic studies into isolated SQLite and
LanceDB stores. It selects three, leaves the fourth as a distractor and
asks two versions of the same question at initial context widths of one,
two and three. Each reading must appear in a passage from the right paper
with an exact indexed origin. The fixture uses fixed vectors and the
fallback ranking prior to isolate evidence selection.

| Mode | Exact readings supplied | All three readings supplied |
|---|---:|---:|
| Balanced | 12/18 | 2/6 |
| Thorough | 12/18 | 2/6 |
| Research | 18/18 | 6/6 |

These six measurements exercise constrained retrieval and packing. They
use no live language model and give no estimate of scientific answer accuracy,
production search quality or end-to-end latency.
