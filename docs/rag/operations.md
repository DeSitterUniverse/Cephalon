# RAG operations

Cephalon runs local Qwen chat on demand at `127.0.0.1:8080`, EmbeddingGemma 2 Q8_0 on port 8090 and Jina v3.5 on port 8091. The backend defaults to port 8765. The managed services use installed files offline. Opening Cephalon does not download models or start Qwen.

## Install local Qwen

Run the installer from the checkout or extracted release folder with Python 3.14. For an online install, use these commands. The last command installs the shared [llama.cpp b11456 Vulkan runtime](https://github.com/ggml-org/llama.cpp/releases/tag/b11456) on Windows AMD64 or Linux x86_64. If the runtime is already installed for EmbeddingGemma, the same command verifies it.

```sh
python -m pip install -r requirements-setup.txt
python scripts/setup_retrieval_models.py qwen
python scripts/setup_retrieval_models.py llama
```

The default chat model is [Unsloth's Qwen3.5 4B Q5_K_M GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q5_K_M.gguf).

| Pin | Value |
| --- | --- |
| File | `Qwen3.5-4B-Q5_K_M.gguf` |
| Revision | `e87f176479d0855a907a41277aca2f8ee7a09523` |
| Size | 3,143,656,608 bytes |
| SHA-256 | `8814232b85594dcd46c50e5b8b29324a7efe9e746edbe8a3d1df3d3fce7aad39` |
| Default location | `~/cephalon-data/models/qwen3.5-4b-q5_k_m/` |

For an offline install, supply the exact GGUF and your platform's pinned Vulkan archive. These commands need only Python's standard library. On Linux, substitute `llama-b11456-bin-ubuntu-vulkan-x64.tar.gz` for the Windows archive.

```sh
python scripts/setup_retrieval_models.py qwen --from-file "/path/to/Qwen3.5-4B-Q5_K_M.gguf"
python scripts/setup_retrieval_models.py llama --archive "/path/to/llama-b11456-bin-win-vulkan-x64.zip"
```

The installer checks space on the destination volume, stages a copy there and verifies its size and SHA-256 before replacing the GGUF. It publishes `cephalon-model-manifest.json` last. Rerun `qwen` to verify an existing copy or recover a missing manifest without fetching the model again. A failed copy or checksum check leaves the previous files in place.

For a custom model root, set `CEPHALON_MODEL_DIR` for both the installer and the app. Qwen uses the `qwen3.5-4b-q5_k_m` subfolder. The installer also accepts `qwen --model-dir PATH` for staging directly into that dedicated folder. This flag does not change the app's configured model root. The runtime lives under `CEPHALON_DATA_DIR` in `runtimes/llama-b11456-vulkan`.

In **Settings → Chat model → Local Qwen**, choose **Check installation** if shown, then **Start Qwen**. Cephalon verifies the GGUF and starts a dedicated llama.cpp process with a single 8,192-token context, reasoning disabled and an ephemeral API key. The context budget includes evidence, history and the answer. Qwen and EmbeddingGemma share an executable but use separate model files, processes and ports.

If port 8080 is occupied, set `CEPHALON_CHAT_PORT` to an available local port before launching Cephalon. To use an existing llama.cpp service, choose **External server**, enter its URL and context limit, save the endpoint and select **Connect**. Confirm the destination before sending evidence to a remote service. Select **Local Qwen → Reset to recommended Qwen** to return to the managed model.

Choose **Stop Qwen** to release chat memory without closing the library. Active answers must finish or be cancelled first. The local model stays selected for the next start. Cephalon cannot stop an external server.

After installing all three models, run `python scripts/smoke_qwen.py` from a development checkout. This uses a temporary index and separate loopback ports. It checks the managed process, authentication, Balanced and Thorough answers to a Markdown table question, a missing fact, a saved citation, cancellation, private chat and restart.

## Optional local models

The default Qwen chat model and both optional models use the same local
llama.cpp runtime, port and 8,192-token context. Select one profile at a time
under **Settings → Chat model**. Cephalon never switches to a cloud provider
when a local file or model is unavailable. Stop an active answer before
switching. The retrieval index is independent of the chat model.

```sh
python scripts/setup_retrieval_models.py qwen-vision
python scripts/setup_retrieval_models.py astabrief
```

- **Local Qwen → Use vision projector → Apply Qwen + Vision** adds the
  [F16 projector](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523)
  to the text model. The setup command verifies both files. For an offline
  install use `--from-file PATH` for Qwen and `--projector-file PATH` for
  `mmproj-F16.gguf` (672,423,616 bytes).
- **Local AstaBrief → Use AstaBrief** selects an experimental local
  [scientific writer](https://huggingface.co/allenai/AstaBrief_8B). The pinned
  [Q4_K_M conversion](https://huggingface.co/mradermacher/AstaBrief_8B-GGUF/tree/a40b9eb85c6e349898737726b4b9ee69688b63a3)
  is `AstaBrief_8B.Q4_K_M.gguf` (5,027,784,736 bytes). Offline setup accepts
  `--from-file PATH`. The app waits for the report before displaying it to
  convert bracketed references into source links. Always inspect those links.

Choose **Check installation** and start the model. The runtime checks the three
files against the SHA-256 values in `python/cephalon_core/config.py` as needed.
[Research workspace](research-workspace.md) explains confirmed local image
reading, pinned reviews and report export. See [scientific validation](scientific-validation.md)
before changing the default writer.

## Cloud chat

Local Qwen is the default. Switching chat providers keeps the existing index. Import, embeddings, search, reranking and deterministic citation checks run on this computer. A cloud provider receives the question, relevant chat history and selected evidence, including filenames and excerpts. Thorough and Research modes can send evidence again with a draft, claim audit and correction request. Private chat turns off local history and traces. It still uses the selected provider. Review the destination, data policy and API charges before approving.

1. In **Settings → Chat model → Cloud API**, select **OpenAI** or **Compatible API**. For OpenAI, choose Terra or Sol, or enter a [Chat Completions model ID](https://developers.openai.com/api/docs/models). The official base is fixed to `https://api.openai.com/v1`. Cephalon needs a provider API key and does not use a Codex sign-in.
2. For **Compatible API**, enter the base URL, such as `https://provider.example/api/v1`, and exact model ID. A bare origin defaults to `/v1`. Include the version in any custom path. Leave off `/models` and `/chat/completions`. HTTPS is required except on loopback. Keys belong in the password field only.
3. Set a context limit the model can handle. The initial 32,768 tokens cover history, evidence and output. Cephalon estimates input size conservatively without sending tokenization requests. Small limits can leave less room for passages.
4. Choose **Review and enter key…**. Check the model and address before entering the API key. Select **Allow and save**, then **Connect**. Connecting checks whether the model appears in the provider's list without sending a prompt. A successful check cannot guarantee generation permissions or quota.
5. The API base, model and limit survive a restart. The key stays in the backend session and is excluded from saved settings, events and diagnostics. Re-enter the key after restart or when changing provider settings. **Local Qwen → Reset to recommended Qwen** discards the cloud configuration and key.

The compatible endpoint must support bearer authentication, `GET /models` returning `data[].id` and [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) with streaming text and a final `[DONE]` event. Compatible APIs receive `max_tokens` and temperature. OpenAI requests set `store=false`, use `max_completion_tokens` and leave sampling at the model default. Providers can still apply their own retention policies. The inference client bypasses system proxies and declines redirects.

**Balanced** typically makes one completion request. **Thorough** and **Research** can use three, including a separate structured JSON audit and one repair. An unavailable JSON audit falls back to local checks. The answer limit applies to each draft and answer, including reasoning on providers that count it. The audit has a separate budget of up to 4,096 tokens. Some exact unit lookups and insufficient-evidence responses need no completion. An interrupted or truncated stream raises an error. Cephalon does not retry against another provider.

## Retrieval setup

The embedder uses `embeddinggemma-2-Q8_0.gguf` from [Unsloth's EmbeddingGemma 2 conversion](https://huggingface.co/unsloth/embeddinggemma-2-GGUF), pinned to commit `ba3888272494be64ed88c9eb536ddc61a1be73d5` and SHA-256 `6f1bd4ac6c5df7444f9cca7ca36cafe6cfa34cd6f49fefb1e0b4be8143aed8bc`. It is the 270M text model, with 768 output dimensions and an 8192-token input limit. The source Google model revision is `914f7f89142e33e77833254d9c9b90c3cef7303b`. No multimodal projector or Transformers embedding environment is required.

Install the GGUF and, if needed, the same llama.cpp b11456 Vulkan runtime used by local Qwen.

```powershell
py -3.14 scripts\setup_retrieval_models.py embeddinggemma `
  --model-dir "$env:USERPROFILE\cephalon-data\models\embeddinggemma-2-text-270m-q8_0"

py -3.14 scripts\setup_retrieval_models.py llama `
  --runtime-dir "$env:USERPROFILE\cephalon-data\runtimes\llama-b11456-vulkan"
```

The installer verifies the pinned model and runtime archive checksums. Automatic runtime setup supports Windows AMD64 and Linux x86_64. On Linux, use `python3` and the corresponding `~/cephalon-data` paths; install the system Vulkan loader and the GPU driver. Linux inference has not been validated in this change. On other platforms, install the same build manually and set `CEPHALON_EMBEDDER_LLAMA_SERVER_BIN`. The runtime installer requires an empty versioned directory or an unchanged installation whose manifest verifies; it does not replace another runtime. The application never downloads weights or binaries at startup.

The default executable is `~/cephalon-data/runtimes/llama-b11456-vulkan/llama-server.exe` on Windows and `llama-server` on Linux. `CEPHALON_EMBEDDER_LLAMA_SERVER_BIN` overrides this path for both managed processes. The embedding server requires the pinned build. Cephalon isolates chat-server settings and `LLAMA_ARG_*` overrides from the managed embedder.

The server uses mean pooling including prompt tokens, full 768-dimensional output, and L2 normalization. Queries use `task: search result | query: `; documents use `title: none | text: `. The backend tokenizes with the GGUF tokenizer, treats special-token spellings in document text as ordinary text, truncates at 8192 tokens, and sends token arrays without re-tokenization. Embedding cache keys include the role and the complete vector-space fingerprint.

One server slot, flash attention, and fixed context/logical/physical batch limits of 8192 bound concurrent attention allocation while allowing a complete bidirectional sequence in one physical batch. `CEPHALON_EMBEDDER_BATCH_SIZE` defaults to 16 texts per backend request; the single server slot processes sequences in order without padded batches. `CEPHALON_EMBEDDER_GPU_LAYERS` defaults to 99 (all text layers); `CEPHALON_EMBEDDER_DEVICE` defaults to automatic device selection. For this workstation, an explicit GPU selection is:

```powershell
$env:CEPHALON_EMBEDDER_DEVICE="Vulkan0"
```

For CPU inference, set `CEPHALON_EMBEDDER_GPU_LAYERS=0` and `CEPHALON_EMBEDDER_DEVICE=none`. Q8_0 is fixed; there is no embedding dtype or embedding Python setting.

Jina v3.5 uses the [official Q8_0 GGUF artifacts](https://huggingface.co/jinaai/jina-reranker-v3.5-GGUF) at commit `884f7c67aa3ac24edb89064da8c7bfd03f4a90f5`. Install all three files: `jina-reranker-v3.5-Q8_0.gguf`, `projector.safetensors`, and `tokenizer.json`. The explicit installer verifies their pinned SHA-256 hashes and installs the worker. The worker needs only `numpy==2.5.1` and `tokenizers==0.22.2`; the GGUF trunk runs in Vulkan, while the small BF16 projector weights are promoted exactly to FP32 for NumPy scoring. No Transformers, PyTorch or ROCm installation is needed.

```powershell
py -3.14 scripts\setup_retrieval_models.py jina `
  --model-dir "$env:USERPROFILE\cephalon-data\models\jina-reranker-v3.5-gguf-q8_0"
py -3.14 scripts\setup_retrieval_models.py jina-worker `
  --runtime-dir "$env:USERPROFILE\cephalon-data\runtimes\jina35-python"
py -3.14 scripts\setup_retrieval_models.py jina-llama `
  --source-dir "C:\AI\bench\cephalon-jina35-pr26286\llama.cpp" `
  --runtime-dir "$env:USERPROFILE\cephalon-data\runtimes\jina35-pr26286-491219a2"
```

The Jina runtime is built from [llama.cpp PR #26286](https://github.com/ggml-org/llama.cpp/pull/26286), pinned to its current head `491219a2bfa0a5a51acfc6a233bea911515b2134`. Build prerequisites are Git, CMake, a C++ compiler, the Vulkan SDK, and `uv` for the isolated worker environment. The installer fetches the exact commit into a dedicated checkout and rejects a changed checkout or a different revision. It builds only `llama-embedding` and records hashes of the helper and its libraries. The backend checks the manifest, hashes, and reported source commit before startup. The application does not fetch a moving PR branch. PR #26286 is still open; retain this pin until a separately validated replacement is available.

Jina uses the Qwen3 model's causal attention, pooling `none`, and `--output-token-ids` to obtain only the document and query marker states, matching the published `rerank.py` inference path. It scores the full candidate set using the official dual-marker prompt and weighted block-query fusion. Inputs are bounded to 125 documents per block, 8191 tokens per document, 1984 query tokens, and a default 32768-token context including prompt markup. Control markers in source text are removed. The worker returns raw cosine scores in [-1, 1], which remain separate from the fused retrieval score. Its runtime identity includes the model manifest, helper checksum, exact PR head, device, GPU layers, context limit, and package versions.

Default paths match the commands above. Overrides are `CEPHALON_RERANKER_PYTHON_BIN`, `CEPHALON_RERANKER_LLAMA_EMBEDDING_BIN`, `CEPHALON_RERANKER_DEVICE` (default `Vulkan0`), `CEPHALON_RERANKER_GPU_LAYERS` (99), and `CEPHALON_RERANKER_MAX_CONTEXT_TOKENS` (32768, accepted range 16384–131072). The helper loads the model for each bounded block and releases its VRAM after the block finishes. Rerank caching includes the model revision, precision, PR head, worker checksum, runtime settings, exact query, and candidate text.

The backend checks the local GGUF checksum and manifest before starting the embedding server, then checks `/health` and `/props` for its model path, precision, alias, modalities, slot count, and context. Both retrieval runtimes refuse occupied ports and stop only their owned processes; stopping Jina also stops an active helper child. Logs are `data/logs/embeddinggemma2-q8-embedder.log` and `data/logs/jina35-q8-reranker.log`.

## Reindex and degraded behavior

When upgrading an existing Q8 library, use **Settings → Reindex stale** to rebuild documents affected by the new chunking profile or table parser. Wait for indexing to finish, then choose **Resume** on paused collection reviews. Older reviews keep their selected files and question. Cephalon hides any excerpt it cannot match to the current index generation, even when the underlying file is unchanged.

After setup, restart Cephalon and run **Reindex all documents**. The new LanceDB table is `vectors_embeddinggemma2_text_270m_q8_0_768`; earlier BF16 and other model vectors remain in separate tables and are never mixed into it. The vector-space fingerprint records Q8_0, the GGUF hash/revision, runtime build, prompts, pooling, and normalization. Migration 025 marks incompatible documents stale and removes incompatible conversation retrieval memories while preserving saved messages and conversations. Reindex preserves the old document on a failed replacement. Check `/reindex/progress`, `/observability/index-health`, and `/models/status` before treating the index as current.

Changing the chat model or reranker leaves an existing EmbeddingGemma 2 Q8 index usable without reindexing. If Jina is unavailable, dense plus FTS5 retrieval continues with explicit degraded status and no reranker score. If EmbeddingGemma 2 is unavailable, keyword search over the existing index still works. Chat generation can run independently.

## Feature controls

All controls are booleans, default `true`, have no unit, and accept only
`true/false` in API settings or `1/0` in environment defaults.

| `RagSettings` field | Environment default | Effect when false | Reindex |
|---|---|---|---|
| `hierarchical_context` | `CEPHALON_HIERARCHICAL_CONTEXT` | Exact selected children only | No |
| `layout_evidence` | `CEPHALON_LAYOUT_EVIDENCE` | No structural graph expansion | No |
| `evidence_ledger` | `CEPHALON_EVIDENCE_LEDGER` | Empty disabled ledger; gap round cannot start | No |
| `coverage_selection` | `CEPHALON_COVERAGE_SELECTION` | Pre-A6 selection and compression | No |
| `gap_retrieval` | `CEPHALON_GAP_RETRIEVAL` | Thorough and Research use one retrieval pass | No |
| `verified_answer_repair` | `CEPHALON_VERIFIED_ANSWER_REPAIR` | Skip repair completions and flag unresolved claims for review | No |
| n/a | `CEPHALON_TYPED_TABLES` | Typed table rows are not written or routed; table text remains retrievable | Yes when re-enabled |
| n/a | `CEPHALON_TABLE_EXECUTION` | No typed planning, deterministic execution, or named-document unit scan; hybrid text retrieval remains | No |

A2 parent-summary v2 is the only Stack A change that requires reindexing. Its
rollback requires checking out the earlier ingestion code and reindexing again.
Migration 016 indexes may be dropped for rollback with a performance cost;
migrations 015/017 only extend evaluation/trace JSON storage.

Migration 018 adds the typed table schema without rewriting documents at
startup. Explicitly reindex the library to populate it. Disabling
`CEPHALON_TYPED_TABLES` is the runtime rollback and leaves dense/FTS table text
available; re-enable and reindex to refresh structured rows.

Migration 019 adds only `retrieval_queries.table_execution_json`; it does not
rewrite the index. `CEPHALON_TABLE_EXECUTION=0` is the B2 rollback and requires
no reindex. The trace records the validated plan, bounds, fallback reason,
candidate sources, execution latency, and completion-call count.

B3 adds no migration, flag, or index format. Its optional cell-citation fields
travel inside the existing source, ledger, trace, message-source, and
answer-citation JSON contracts. Rolling back B3 is therefore a code checkout;
old and new conversations remain readable and no reindex is required.

## Shutdown verification

Benchmark-owned processes must be stopped after a run. Verify both process and
port state rather than assuming a close request succeeded:

```powershell
Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue |
  Where-Object LocalPort -in 8080,8090,8767 |
  Select-Object LocalAddress,LocalPort,OwningProcess
```

Do not stop the user's normal backend on port 8765 when cleaning an isolated
benchmark. Private artifacts and logs remain under
`C:\tmp\cephalon-private-rag`; the repository should return clean.

## Troubleshooting

- `active_context_tokens=None`: the request's validated `context_tokens` is the
  authoritative fallback; do not cast the nullable server report directly.
- Embedding startup failure: verify the Q8_0 manifest, pinned llama.cpp build,
  Vulkan driver, loopback port, and embedding log. For Jina, check its isolated
  Python executable, pinned packages, PR #26286 helper manifest, and worker log.
- CP1252 output errors: set `PYTHONIOENCODING=utf-8` before the private runner.
- Stale A2 index: use explicit reindex; do not silently mix summary versions.
- Gap timeout/error: the trace records the stop reason and the initial evidence
  remains valid.
## Document parsing and OCR

Cephalon parses PDFs and Office documents in a separate process with a 180-second deadline.
The input limits are 128 MiB for PDF and Office files, 32 MiB for text, 2,000 PDF pages
and 256 MiB of expanded Office archive data. The import queue shows file-level errors.

Check **Imports** for the OCR configuration before adding a scanned PDF.
**Configured** means Cephalon can find the executable. Use the diagnostic
below to verify language data and recognition. A document with a mix of
readable and scanned pages may be searchable even if some pages were skipped.
Open **Notes** in the library to see files with extraction notes, then select
a file to inspect affected pages. Details show up to 64 notes, prioritizing
skipped pages and low-confidence readings. A failed replacement leaves the
last successful index and its notes intact. Check the job for the new error.

For scanned pages, install Tesseract locally and set `CEPHALON_OCR=1` before launch.
Put `tesseract` on PATH or set `CEPHALON_TESSERACT_BIN` to its full executable path.
Reindex stale files after enabling or disabling OCR. Pages with missing or visibly
corrupted native text are eligible for OCR, up to 64 pages with a 20-second limit per
page inside the overall deadline. The stored region, page hash and confidence identify
the recovered text. On mixed pages the reader masks the native text and
tries up to four uncovered image regions. Check numerical signs, exponents
and units against the original scan even at high confidence.
See [PDF recovery](pdf-recovery.md) for the coverage checks and limitations.

To verify a local OCR installation from the development checkout, run
`python scripts/smoke_ocr.py`. For a portable installation, pass
`--tesseract PATH` and `--tessdata DIR`. The data directory must contain
`eng.traineddata` and `configs/tsv`.

The check creates an image-only PDF and a temporary library. It verifies the
disabled path, imports the file with OCR, reopens the catalog and searches
for the measured value. It compares the citation coordinates with the
original text position. It uses real Tesseract and constant test vectors,
so no inference server is required.
