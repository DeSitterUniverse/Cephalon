# Terra and Qwen on the scientific PDF benchmark

On 19 December 2026, GPT-6.1 Terra passed every check on **19 of the 98**
requests where Cephalon had called Qwen3.5 4B. Qwen passed **2 of 98**.
Terra improved the attachment of claims to specific passages. Both models
matched the accepted wording on 90 of these 98 requests. Qwen included
more of the terms requested by the grader.

## What ran

The [Qwen run](scientific-benchmark.md) at `8818371` used the real local
application, 72 PDFs and a single isolated index. Its 136 graded requests
cover 120 distinct questions, including 16 run in both modes. All original
scores were reproduced from the saved answers and source events with the
[unchanged v2 grader](evaluation.md). No PDF was reindexed for this comparison.

The first five Terra requests covered a direct question, comparison,
three-paper synthesis, numerical reading and missing fact. Both systems
passed two. Terra gained the synthesis and lost the refusal on phrasing.
These five were counted once in the first full schedule.

Terra ran via Codex subagents at medium reasoning effort. Each record had
a neutral ID, question, application instruction, coverage hints where
available, and the same ordered source IDs, titles and excerpts emitted by
Cephalon. The agents received no answers, labels or scoring code. They were
asked to work independently per item and keep each answer under 1,024
tokens. Records were processed in small batches. Items could share an agent
context. The token limit was an instruction, without server-side enforcement.

Each of three instruction sets produced 136 graded answers and 24 extra
answers on 12 repeated questions. The first set used the original grounded
instructions. Two alternatives used more explicit guidance on reporting
conditions, separating papers and citing individual claims. Questions,
excerpts and order were checked for equality across variants. All 480
responses were present. Repeats affect consistency checks only.

Terra generated a single answer per record. The original Qwen run included
48 single-call answers, 50 answers with an audit or repair, 18 local numeric
lookups and 20 local abstentions. These comparisons describe answer quality
with saved evidence. There was no live API deployment, end-to-end cloud
latency measurement or provider cost estimate.

## Where a model was called

| Complete condition on the original 98 model requests | Qwen | Terra |
| --- | ---: | ---: |
| Passed all checks | 2 | 19 |
| Every assessed claim supported by the verifier | 30 | 56 |
| All reference passages cited | 24 | 33 |
| Every cited source matches a label and all labels covered | 8 | 32 |
| All required pages cited | 58 | 60 |
| Accepted wording | 90 | 90 |
| All requested term checks passed | 84 | 70 |

Terra gained 17 strict passes and lost none. Resampling logical questions
5,000 times with paired modes kept together gave a 95% interval of +9.6 to
+25.7 percentage points for that 17.3-point difference. The corresponding
change in required-term coverage was −14.3 points (−24.2 to −4.1).
Paraphrases sometimes missed title words or exact inflections. A human
review is needed to distinguish omitted material from equivalent wording.
Among the 48 single-call Qwen requests, the closest comparison to Terra's
one pass, strict passes rose from 2 to 13 and full claim support from 18 to 33.

## Full schedule and routing

| Complete condition | Original Qwen app | Terra on frozen excerpts | Updated routing replay |
| --- | ---: | ---: | ---: |
| Strict pass / 136 | 11 | 19 | 28 |
| Answerable strict pass / 127 | 2 | 19 | 19 |
| Refusal recognized / 9 | 9 | 0 | 9 |
| Accepted wording / 136 | 99 | 102 | 102 |
| All requested terms / 127 | 102 | 95 | 92 |
| All target papers cited / 127 | 116 | 127 | 120 |
| All required pages cited / 127 | 73 | 77 | 79 |
| All reference passages supplied / 127 | 37 | 37 | 40 |
| All reference passages cited / 127 | 28 | 36 | 40 |
| All assessed claims supported / 127 | 32 | 66 | 57 |
| Numeric target matched / 18 | 17 | 13 | 17 |

All nine original Terra refusals explicitly said the requested value was
absent. The grader did not recognize that wording. Its refusal markers and
scores were left intact. A numeric match can be one of several reported
values. Cephalon therefore keeps its local ambiguity-preserving unit lookup.

For the final column, the updated app at `e89ee5c` repacked the saved sources
for the 118 nonnumeric requests with its local index and a 32,768-token cloud
budget. The original 98 model requests remained eligible. Four additional
questions cleared the evidence check after handling title punctuation,
compact version names and exact PDF headings. Seven abstract requests still
lacked a verified section. All nine negatives remained blocked.

The replay reused 93 Terra answers with identical inputs and requested nine
fresh ones. Four gained new evidence or eligibility. Five had changed source
labels after reconstructing the input from saved events. Two recovered
questions passed strictly, while two previously passing questions with new
labels failed on the fresh attempt. The other 34 results used the local
answers for 18 numeric lookups and 16 unchanged abstentions. This is a
single-pass replay with local routing. It does not exercise a live provider's
Thorough audit, or rerun retrieval from the original vector candidates.

## Why keep the original citation instructions?

| Terra instruction set | Strict / 136 | Answerable strict / 127 | All claims supported / 127 | All terms / 127 |
| --- | ---: | ---: | ---: | ---: |
| Original, selected | 19 | 19 | 66 | 95 |
| Detailed | 27 | 18 | 54 | 101 |
| Shorter, emphasizing source terms | 27 | 18 | 51 | 102 |

Both alternatives standardized negative-answer wording and recovered all
nine refusal scores. Both lost support on answerable cases. The app uses
the stronger original citation instructions for cloud chat, including the
separate prompt for comparing named papers. The local evidence gate handles
clear abstentions before generation.

Across all three instruction sets the strict verdict stayed the same on all
three attempts for 9 of 12 repeated questions per set. The suite informed
development. No independent holdout was used. The final replay still scored
0/16 on cross-document comparison, 0/9 on conflict and 2/12 on three-paper
synthesis. For scientific work, inspect the cited passages directly.
