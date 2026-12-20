# Scientific validation

**Keep Qwen3.5 4B as the default writer.** AstaBrief 8B is available for
local comparisons. AstaBrief cited a labelled passage on two more public
questions, but a smaller fraction of its citations matched labelled evidence.
Neither model was reliable enough to accept a synthesis without checking
the original passages.

## Independent PDF sample

We used the [QASPER test split](https://aclanthology.org/2021.naacl-main.365/)
to check the scientific pipeline against annotations made outside this
project. We chose eight papers by hashing their arXiv IDs with a fixed seed,
then selected up to two questions per paper in hash order, prioritizing
unanimously unanswerable cases. We excluded disagreements on answerability
and positive cases without a reference answer and text evidence. The sample
contains 14 answerable questions and two negatives. These are public papers.
The models may have seen them during training. This small sample cannot
establish a general model ranking.

Each PDF was indexed locally in a fresh library. Both models ran with an
8,192-token context, a 1,024-token answer limit and temperature zero. The
retrieval condition used Balanced, high search depth, a one-paper selection
and the normal evidence gate. All 16 pairs received identical ordered
passages. The reference condition gave the writer only the question and
annotated paragraphs. It omitted negative cases and bypassed retrieval,
gating and draft review. Reference answers were withheld in both conditions.

Of 46 annotated paragraphs, 44 shared at least one consecutive eight-token
sequence with an independent page transcript. The runner rendered 21
candidate pages for inspection. The matching rule preserves case, numerical
signs and decimals. The shared text may occur on more than one page.

| Answerable questions | Qwen retrieved | AstaBrief retrieved | Qwen reference | AstaBrief reference |
| --- | ---: | ---: | ---: | ---: |
| Matching passage supplied | 9/14 | 9/14 | 14/14 | 14/14 |
| At least one matching passage cited | 5/14 | 7/14 | 14/14 | 13/14 |
| Citations present and every ID valid | 9/14 | 9/14 | 14/14 | 12/14 |
| Mean passage precision | 35.7% | 22.4% | 100% | 91.1% |
| Mean passage recall | 16.3% | 29.9% | 64.8% | 66.1% |
| Best reference token F1, averaged | 0.170 | 0.109 | 0.364 | 0.214 |

Precision counts the fraction of distinct cited IDs matching a labelled
paragraph. Recall counts the fraction of labelled paragraphs matched by
cited IDs. Each is averaged by question, with missing citations scoring
zero. Matching uses the same eight-token rule on the model-visible passage.
A legitimate alternative passage may go uncredited. A text match alone
cannot establish that the passage supports the claim. Token F1 rewards
wording overlap and penalizes longer explanations.

Both writers indicated missing information on the two negatives. Both
received a local refusal on the same five answerable questions. These
cases remain in the denominator. No request errors occurred across the
60 trials. Median elapsed times were 9.02 s and 9.28 s for Qwen and AstaBrief
with retrieval, including refusals. Generation from supplied reference text
took 2.20 s and 3.29 s. Measurements were sequential on a Windows computer
in active use. They include different work in each condition, so do not
use the differences as hardware or throughput claims.

### Blinded assessment

A separate model reviewer saw both answers in randomized order with their
visible passages, question and annotations. Model labels and automatic
scores were withheld. No human specialist adjudicated these ratings.
The reviewer flagged five cases as ambiguous. Errors included treating
training data as test data and attributing a two-method gain to three
methods. The review covered the retrieved answers only.

| Rated dimension | Qwen | AstaBrief |
| --- | ---: | ---: |
| Correct | 6/16 | 6/16 |
| Complete | 8/16 | 7/16 |
| Preserves scope | 6/10 | 5/10 |
| Citations support claims | 5/10 | 4/10 |
| Correct units | 4/6 | 4/4 |

Each model received four correct positive answers and two correct
abstentions. The last three dimensions exclude answers the reviewer marked
inapplicable. Completeness is judged separately from correctness.

## Reproduce the public comparison

Use the project environment and [install both local writers](operations.md#optional-local-models)
with the embedder and reranker. Download the [official v0.3 archive](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz).
The runner checks its SHA-256 before reading the test JSON. The sample
command prints the PDF links. Save each PDF as its arXiv ID with the
`.pdf` suffix in a dedicated directory. Keep outputs outside the checkout.
The output includes passages, reference material and rendered pages.

```powershell
python scripts/benchmark_science.py sample --archive ../qasper.tgz
python scripts/benchmark_science.py run --archive ../qasper.tgz --papers ../papers --output ../trial
python scripts/benchmark_science.py blind ../trial/qwen-retrieved.jsonl ../trial/astabrief-retrieved.jsonl ../review
python scripts/benchmark_science.py review ../review/ratings.json ../review/key.json
```

Compare the file digests in `sample.json` with the [sample manifest](qasper-sample.json).
For a new comparison, use a fresh output path. To test the full research
path, add `--effort research`. This changes the retrieved condition only.
Give the reviewer only `review.json`. Have them fill each rating with
`true`, `false` or `"n/a"` and save as `ratings.json` before scoring.
The left column is the first input to `blind`. Retain the key separately.

## Frozen scientific evidence

The [private scientific run](scientific-benchmark.md) used 72 PDFs, 120
logical questions and 136 scored requests. Only 98 requests invoked a
writer. The remaining 18 unit lookups and 20 local refusals are excluded
from the writer comparison. We reconstructed all 98 questions, source
headers, coverage hints and passages and compared them with the earlier
[Terra input](terra-comparison.md). Every input matched. No private
documents, answers or labels are included in this repository.

AstaBrief used one local generation per request with a model-specific
reference format, temperature zero and up to 1,024 output tokens. The
original Qwen run used one call on 48 requests and an audit or repair on
the remaining 50. Terra's earlier single responses came from an agent
experiment. The rows below use the existing v2 grader. They measure
generation on fixed text and provide no end-to-end score for a rebuilt
PDF index.

| Complete condition over 98 requests | Qwen 4B | AstaBrief 8B | Terra |
| --- | ---: | ---: | ---: |
| Passed every check | 2 | 0 | 19 |
| Every assessed claim supported | 30 | 7 | 56 |
| All labelled passages cited | 24 | 26 | 33 |
| All labelled passages cited and no unrelated citations | 8 | 0 | 32 |
| Every requested paper cited | 98 | 89 | 98 |
| Accepted answer wording | 90 | 95 | 90 |
| All required terms present | 84 | 88 | 70 |

All 98 AstaBrief calls returned. Median time was 9.03 s on a computer
in active use. We also rescored the saved Qwen and Terra answers with
the same evaluator. The scores for AstaBrief include a subsequent offline
pass with the final formatting filter. It removed generated checklists
and indexes, recognized complete citation slots and suppressed a repeated
one-word response. The suppressed answer counts as a failure. The filter
changed 17 texts and moved complete paper coverage from 87 to 89, with
no change to strict passes, full claim support or full passage recall.
It left the 16 public retrieved answers unchanged and changed the
reference condition's mean token F1 from 0.2136 to 0.2138.

AstaBrief often included the expected terminology without attaching each
claim to the right source. On the 48 single-call questions, Qwen passed all
checks on two, AstaBrief on zero and Terra on thirteen. The strict gate
requires every applicable check to succeed, including term matching, all
labelled evidence, support for every claim and citation precision. A
failed request can still contain useful, correct facts.

With a completed v2 result file and matching checkpoint, run

```powershell
python scripts/benchmark_science.py replay --results ../run.json --checkpoint ../run.json.checkpoint.json --model astabrief --output ../replay.jsonl
```

The command checks request IDs, saved answers, questions and final source
order before starting a private loopback model. It writes one result and a
context digest per request. It never sends scoring labels or the prior
answer to the writer. The output contains generated text and should remain
private.

## End-to-end checks

Run the following commands separately to exercise real retrieval, chat
and the optional vision projector in temporary libraries.

```powershell
python scripts/smoke_research.py --model qwen_vision
python scripts/smoke_research.py --model astabrief
```

The smoke test indexes three short studies with closely matching methods
and different latency values. Before the compression fix, the live Qwen
answer had only one measurement. De-duplicating similar passages separately
within each study preserved all three. Each writer returned the 18, 25 and
32 ms measurements with their correct study citations. Both saw three
potential differences, ran three follow-up searches and used three model
calls. Qwen with vision took 14.22 s and AstaBrief took 19.58 s for this
one question. Do not use a single run on a shared machine to rank speed.

Both final answers still received **weak** support. The concluding
comparison lacked a direct citation. AstaBrief also implied an order of
investigation absent from the excerpts. The smoke check verifies passage
delivery and cited values. It does not certify the whole answer.

Qwen with vision read both labels and values in a crop of the bundled
PDF table, Baseline 72.4 and RATE 81.7, in 1.52 s. This is a small
integration check on a legible table. The generated reading remained
unverified and outside the search index.

See [Research mode](adaptive-research.md) for the fixed-vector regression
benchmark and [PDF recovery](pdf-recovery.md) for highlight, figure and
real OCR measurements.
