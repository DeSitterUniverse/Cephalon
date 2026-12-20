# Scientific PDF benchmark with Qwen3.5 4B

The [Terra comparison](terra-comparison.md) reuses the same evidence to
separate generation quality from local numerical lookups and abstentions.

On 19 December 2026 the final build cited all requested papers in **116 of
127 answerable requests**. It cited every required excerpt in **28**. Only
**2** answerable requests passed every check. All nine expected refusals
passed, bringing the strict total to **11 of 136**. Readers should still
check the passage behind an individual claim.

## Four complete runs

Each column uses the same 72 checksum-verified PDFs, 120 logical questions
and 136 graded responses. Sixteen questions run in both modes. The runner
also collected three timings for each of 12 designated requests, including
the original measurement. The 24 extra requests per run affect timing only.
All four runs finished without request failures, empty answers or degraded
reranking. The counts below require the entire condition to pass.

| Condition | `13882eb` | `453c5a2` | `44305e0` | `8818371` |
| --- | ---: | ---: | ---: | ---: |
| Strict pass / 136 | 9 | 11 | 11 | 11 |
| Accepted wording / 136 | 94 | 99 | 99 | 99 |
| Correct refusal / 9 | 9 | 9 | 9 | 9 |
| Incorrect refusal / 127 | 22 | 11 | 11 | 11 |
| All requested terms / 127 | 99 | 99 | 99 | 102 |
| All papers cited / 127 | 105 | 113 | 113 | 116 |
| All required pages cited / 127 | 67 | 65 | 67 | 73 |
| All reference excerpts supplied / 127 | 31 | 35 | 37 | 37 |
| All reference excerpts cited / 127 | 25 | 25 | 27 | 28 |
| Every assessed claim supported / 127 | 31 | 40 | 40 | 32 |
| All citation IDs valid / answers with tags | 104/105 | 116/116 | 116/116 | 115/116 |
| Numeric assertion matched / 18 | 16 | 16 | 17 | 17 |
| All numeric passages located / 18 | 3 | 3 | 18 | 18 |
| All papers cited in comparisons / 37 | 37 | 34 | 34 | 37 |
| Synthesis components passing / 36 | 11 | 8 | 8 | 11 |

The first build already included the new PDF parser. The second changed section
selection, claim verification and citation instructions. The third tightened
file and edition matching and kept measurements attached to published text.
The final build restored the earlier comparison instructions for multiple named
papers and kept the concise guidance for single-paper questions.

All 99 responses outside the comparison group were identical in the last
two runs. For comparisons, complete document coverage rose from 34 to 37
and all requested terms from 33 to 36. Mean per-answer support among cited
claims rose from 61.4% to 65.6%, but the number with every cited claim
supported fell from 11 to 3. One comparison used an unknown citation ID
and the application flagged it as unsupported. The final policy favors
coverage across papers. No three-paper synthesis passed all three components.

## Where the evidence went

Across the 112 answerable primary questions, the older index contained 13
of 154 reference texts inside single chunks on the specified page. The new
index contained 20 in chunks and 72 in the independent page reading, including
those 20. The other 82 warrant review. Removing all whitespace would match
53 more on the requested page, while 14 appeared on other pages, one crossed
a boundary and 14 remained unmatched. This diagnostic gives no scoring credit.
Joining words or digits can change their meaning.

On the final graded schedule the supplied sources covered all requested papers
in 127 cases, all requested pages in 100 and every reference excerpt in 37.
These are the sources emitted with the answer, including direct lookups and
abstentions. A resolved page does not guarantee the right paragraph.

| First unmet condition on the final build | Answerable requests |
| --- | ---: |
| At least one reference absent verbatim from the indexed page | 73 |
| All references available but absent in part from supplied evidence | 17 |
| All references supplied but missing at least one citation | 9 |
| All references cited alongside additional sources outside the labels | 19 |
| Wording, required terms or numeric check failed | 3 |
| Claim support or another remaining check failed | 4 |
| Passed all checks | 2 |

The [v2 grader](evaluation.md) requires the expected refusal decision, all
applicable wording, term and numeric checks, and complete, precise citations
with support for each assessed claim. Text matching uses a case-insensitive
substring at the labelled location. Additional supporting evidence outside
the labels can fail precision. The bounded unit route lists ambiguous readings.
A numeric match can be one of several values. One assertion failed even
when checked against its own labelled excerpt. The frozen labels were unchanged.

## How much changed

The strict pass count rose from 8 to 10 on the 120 primary questions and from
9 to 11 on the full schedule. Rechecking both sets of captured answers and
sources with the final verifier preserved that strict difference. It changed
the first run's count with every assessed claim supported from 31 to 28.
With 5,000 paired bootstrap samples of logical questions (seed 73), keeping both
modes together, the 95% interval for the strict change was 0.0 to +3.7
percentage points. Complete paper citations gained 8.7 points (+3.8 to +14.4),
while complete excerpt citations gained 2.4 points (−2.5 to +7.8). The latter
included seven gains and four losses. These questions informed development.
An independent holdout and human assessment are still needed.

## Retrieval-only checks

The separate final-build search run completed all 600 requests. On each
of five passes, **112/112 positive questions** returned every expected paper
in the first ten results. The first result was an expected paper in 111/112.
Mean document recall@10 was 1.0000, reciprocal rank was 0.9955 and nDCG@10
was 0.9956. The eight questions without a target were excluded from those
averages. Per-question values for all three metrics matched across passes.

The first 120 requests went to the reranker worker. The next 480 reused
cached scores. No fallback occurred. The median time inside retrieval was
3.77 s on the first pass and 0.13–0.14 s on the four exact repeats. This
timer excludes the initial question embedding, application startup and
evaluation writes. The entire retrieval run took 651.8 s. A new question
can still incur full reranking cost.

## Run conditions

The [managed Qwen setup](local-benchmarks.md) used Qwen3.5 4B Q5_K_M,
llama.cpp b11456 Vulkan, EmbeddingGemma 2 Q8_0 and Jina v3.5 Q8_0.
The answer window was 8,192 tokens, with temperature zero, reasoning off,
a 1,024-token answer limit and no fixed generation seed. The reranker had
a 16,384-token context cap for these tests. Conversation memory was disabled.
Each build ran in a fresh process with normal retrieval caches and an isolated
index of 17,204 chunks and 1,491 published page readings. A malformed
secondary font mapping required one file to be retried during initial indexing.

The private runner called the authenticated application routes in process.
The times include retrieval and all model passes for graded requests. On the
final run the 81 Balanced requests had a median of 8.69 s and p95 of 29.02 s.
The 55 Thorough requests had a median of 40.88 s and p95 of 73.48 s. These
are different workloads. Percentiles interpolate at rank `(n − 1) × q`.
The full run took 60.6 minutes including timing repeats, model connection,
checkpoints and pauses between requests. Initial indexing was separate.
Other applications shared the Windows workstation and 12 GB RX 6700 XT
throughout. These measurements do not establish a speedup.
