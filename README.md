# Cephalon

Cephalon is a local-first desktop app for researching your own documents. Ask a question across a collection, check each citation against the original PDF, compare papers side by side and turn verified excerpts into a Markdown report.

Qwen3.5 4B runs locally by default. EmbeddingGemma 2 retrieves passages and Jina v3.5 reranks them on your computer. [Remote chat](#runtime-separation) is optional and can send excerpts to your provider, including in private chats.

[Quick start](#quick-start) · [Research guide](docs/rag/research-workspace.md) · [Keyboard shortcuts](docs/native-frontend.md#workspace-and-chat) · [Scientific benchmarks](docs/rag/scientific-validation.md)

![Cephalon showing a table, inline equation and page citations for a synthetic research question](docs/screenshots/workspace.png)

## Quick start

**Using a packaged release?** Follow the [first launch guide](LOCAL_STARTUP_NOTES.md). The package includes the backend and setup tools. Model weights are separate downloads.

**Upgrading an existing library?** Update the desktop app and backend together. Under **Settings → Index**, choose **Reindex stale** to rebuild affected documents with the new PDF extraction and citation locations. Saved citations stay tied to their original document version. Switching chat models alone does not require reindexing.

### Run from source

The commands below use Windows PowerShell and the default data directory. Cephalon also supports Linux. See [retrieval setup](docs/rag/operations.md#retrieval-setup) for runtime requirements and custom paths.

1. Install Python 3.14 and Rust via rustup. The workspace pins Rust 1.100.1. Run these commands in the repository root.

   ```powershell
   py -3.14 -m venv .venv
   .\.venv\Scripts\python.exe scripts\setup_python.py
   ```

2. Install Qwen, the shared llama.cpp runtime and the embedding model for document questions. To browse saved chats and search indexed text without installing models, skip to step 4 and leave Qwen stopped.

   ```powershell
   .\.venv\Scripts\python.exe scripts\setup_retrieval_models.py qwen
   .\.venv\Scripts\python.exe scripts\setup_retrieval_models.py llama
   .\.venv\Scripts\python.exe scripts\setup_retrieval_models.py embeddinggemma --model-dir "$env:USERPROFILE\cephalon-data\models\embeddinggemma-2-text-270m-q8_0"
   ```

3. For full reranking, follow the [Jina setup instructions](docs/rag/operations.md#retrieval-setup). The worker requires `uv`. Building its helper requires Git, CMake, a C++ compiler and the Vulkan SDK. Use `.\.venv\Scripts\python.exe` in place of `py -3.14` in those commands. Without Jina, Cephalon can still retrieve passages and shows **Without reranking**.

4. Run `cargo run --locked`. Check **Settings → Index** for retrieval status, then choose **Start Qwen**. Use **Settings → Model → Stop Qwen** to release its memory while keeping the library open.

5. Import [the example support policy](docs/demo-files/support-policy.md). When the document is ready, ask “What is the target for P2 when a model fails to load?” Select the citation and check that the table says **1 business day**.

For a repeatable check with installed models and a temporary database, run `.\.venv\Scripts\python.exe scripts\smoke_qwen.py`.

## Everyday use

Press **Ctrl+P** to search all 13 panels. **Balanced** is the default effort. Choose [Research](docs/rag/adaptive-research.md) to look for missing evidence and disagreements across selected papers.

| Task | Where to go |
| --- | --- |
| Check a claim | **Support** shows claim verdicts and individual citation checks when available. Read the original evidence before relying on an answer. |
| Inspect a citation | In **Sources**, open the [PDF preview](docs/rag/pdf-recovery.md) and select **Expand page** for the [reader](docs/screenshots/reader.png). Page Up and Page Down browse nearby pages. Alt+J returns to the cited passage. |
| Compare studies | Select papers in **Library**, create a review in **Reviews**, then choose **Compare** to [align methods, findings and limitations](docs/screenshots/comparison.png). A completed review can prepare a comparison question for 2–10 current papers. |
| Write a report | Add a quote or answer to **Report**. Ctrl+S saves a new file. [Unsaved drafts](docs/rag/research-workspace.md#prepare-a-report) recover from local plaintext after a restart. |
| Find an older chat | Open **Chats** or **View archive**. The filter searches loaded titles. **Load older chats** extends the search. |

Private chat skips saved history and local traces. The shared report is unavailable in a private chat. Deleting a conversation leaves quotes already copied into a report or export intact.

## What it does

I built Cephalon to research a large collection of scientific and technical papers. These retrieval and verification steps help trace an answer back to its source.

- **Hybrid retrieval** — Semantic search finds passages with similar meaning, while SQLite FTS5 finds exact terms. Cephalon keeps the result sets independent, combines their ranks, and preserves strong candidates from either path.
- **Full-set reranking** — Jina v3.5 scores the complete fused candidate set. Cephalon then selects the final context without discarding a useful passage too early.
- **Hierarchical context assembly** — Cephalon retrieves precise child chunks first, then adds bounded sibling or parent context when it improves completeness. The original child remains the citation anchor. See [HiChunk](https://arxiv.org/abs/2509.11552).
- **Layout-aware PDF evidence** — Text can be expanded to related headings, captions, tables, figures, and cross-page continuations. This avoids treating every block as unrelated. See [LAD-RAG: Layout-Aware Dynamic RAG framework](https://arxiv.org/abs/2510.07233).
- **Coverage-aware evidence control** — Cephalon breaks a question into concrete evidence needs and selects sources that cover them. Thorough can run one targeted follow-up search. Research can run up to four follow-up searches. See [S2G-RAG](https://arxiv.org/abs/2604.23783).
- **Claim checks** — Cited claims are checked for missing support, contradictions, negation errors, and incorrect numbers or units. Thorough and Research modes can audit the draft and repair it once. See [OpenScholar](https://arxiv.org/abs/2411.14199) and [RAGChecker](https://arxiv.org/abs/2408.08067).
- **Structured table reasoning** — PDF, CSV, and XLSX tables retain row, column, cell, and location data. Cephalon can run bounded lookups, filters, comparisons, and arithmetic, then cite and recheck the exact cells used. See [T-RAG](https://arxiv.org/abs/2203.16714) and [T²-RAGBench](https://arxiv.org/abs/2506.12071).
- **Exact provenance and retrieval traces** — Citations point to stable source chunks with page, layout, bounding-box, table-cell, and asset details when available. The Sources and Trace views show what was retrieved, reranked, selected, and verified.

## Local models

| Role | Model | Runtime |
| --- | --- | --- |
| Chat | [Qwen3.5 4B Q5_K_M](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523) | on-demand llama.cpp Vulkan server, 8,192 tokens, reasoning disabled |
| Optional local vision | Qwen3.5 4B with F16 projector | explicit PDF crops, one at a time |
| Experimental local writer | [AstaBrief 8B Q4_K_M](https://huggingface.co/mradermacher/AstaBrief_8B-GGUF/tree/a40b9eb85c6e349898737726b4b9ee69688b63a3) | on-demand llama.cpp, 8,192 tokens, bracketed report citations |
| Embedder | EmbeddingGemma 2 Text 270M Q8_0 | managed llama.cpp Vulkan server, mean pooling, L2-normalized 768-dimensional vectors |
| Reranker | Jina Reranker v3.5 | Q8_0 GGUF through pinned llama.cpp PR #26286, Vulkan, listwise cosine scores |

Dense LanceDB and SQLite FTS5 results remain independent and are fused with reciprocal-rank fusion. When the reranker is available, the full fused candidate set is reranked listwise. If the reranker is unavailable, Cephalon continues in clearly marked degraded mode. If the embedder is unavailable, local keyword search and collection reviews still work.

Qwen remains the default. See [optional model setup](docs/rag/operations.md#optional-local-models) and the [scientific validation results](docs/rag/scientific-validation.md) for the comparison, limitations and reproducible checks.

## Retrieval model provenance

EmbeddingGemma 2 uses the pinned text-only Q8_0 [Unsloth GGUF conversion](https://huggingface.co/unsloth/embeddinggemma-2-GGUF) of [Google's model](https://huggingface.co/google/embeddinggemma-2). Jina v3.5 uses a pinned [official GGUF snapshot](https://huggingface.co/jinaai/jina-reranker-v3.5-GGUF). Install manifests record immutable revisions and hashes. Queries use `task: search result | query: ` and indexed passages use `title: none | text: `. The embedder runs without a vision or audio projector.

Review each model repository's license before distributing its files.

## Runtime separation

Local chat and embedding use separate llama.cpp processes. They share the pinned executable. Qwen starts only when requested and uses a per-launch credential.

Under **Settings → Model**, choose **External server** for llama.cpp or **Cloud API** for OpenAI and compatible providers. [Review the connection instructions](docs/rag/operations.md#cloud-chat) before enabling remote inference. The selected provider receives your questions, relevant chat history, filenames and excerpts, including in private chat. API charges may apply. Changing chat models leaves the retrieval index usable.

EmbeddingGemma starts after explicit installation. Jina uses an isolated NumPy and tokenizers worker with a dedicated GGUF helper. The embedding server defaults to Vulkan GPU offload. To select CPU inference:

```powershell
$env:CEPHALON_EMBEDDER_GPU_LAYERS="0"
$env:CEPHALON_EMBEDDER_DEVICE="none"
```

## Local files and configuration

Cephalon stores its database, retrieval index, extracted document assets, and model files under `~/cephalon-data` by default. On Windows, this normally resolves to:

```text
C:\Users\<you>\cephalon-data
```

The default model folder contains the following installations.

```text
~/cephalon-data/models/
  qwen3.5-4b-q5_k_m/
    Qwen3.5-4B-Q5_K_M.gguf
    cephalon-model-manifest.json
  embeddinggemma-2-text-270m-q8_0/
    embeddinggemma-2-Q8_0.gguf
    cephalon-model-manifest.json
  jina-reranker-v3.5-gguf-q8_0/
    jina-reranker-v3.5-Q8_0.gguf
    projector.safetensors
    tokenizer.json
    cephalon-jina-worker.py
    cephalon-model-manifest.json
    ...
```

Install models explicitly. The startup checks use local files, and Qwen’s SHA-256 digest is verified before launch.

The following variables override the defaults.

| Variable                               | Purpose                                         | Default                   |
| -------------------------------------- | ----------------------------------------------- | ------------------------- |
| `CEPHALON_DATA_DIR`                    | Database, indexes, assets, and application data | `~/cephalon-data`         |
| `CEPHALON_MODEL_DIR`                   | Model directory                       | `<data directory>/models` |
| `CEPHALON_CHAT_PORT` | Managed chat port | `8080` |
| `CEPHALON_LLAMA_SERVER_URL` | Opt into an external chat server on first launch | Unset |
| `CEPHALON_LLAMA_SERVER_CONTEXT_TOKENS` | Chat model context limit override               | Detected when available   |
| `CEPHALON_EMBEDDER_DEVICE`             | llama.cpp device selection, e.g. `Vulkan0`     | Auto-selected GPU         |
| `CEPHALON_EMBEDDER_GPU_LAYERS`         | Embedding layers offloaded to GPU, 0 for CPU  | `99`                      |
| `CEPHALON_EMBEDDER_LLAMA_SERVER_BIN`   | Shared Qwen and embedding executable  | data/runtimes/llama-b11456-vulkan/llama-server |
| `CEPHALON_RERANKER_PYTHON_BIN`         | Isolated Jina NumPy/tokenizers executable       | `runtimes/jina35-python`         |
| `CEPHALON_RERANKER_LLAMA_EMBEDDING_BIN` | Pinned PR #26286 Vulkan helper | Versioned Jina runtime |
| `CEPHALON_RERANKER_DEVICE` | Vulkan device for Jina | `Vulkan0` |
| `CEPHALON_RERANKER_GPU_LAYERS` | Jina GPU offload layers | `99` |
| `CEPHALON_RERANKER_MAX_CONTEXT_TOKENS` | Maximum listwise prompt tokens | `32768` |

Set environment variables in the shell that launches Cephalon.

```powershell
$env:CEPHALON_EMBEDDER_DEVICE="Vulkan0"
cargo run
```

### Default ports

| Service                    | Port |
| -------------------------- | ---: |
| Cephalon local API         | 8765 |
| Chat llama.cpp server      | 8080 |
| Managed embedding server   | 8090 |
| Managed Jina v3.5 worker        | 8091 |

See [retrieval operations](docs/rag/operations.md) for current embedding settings and troubleshooting. [LOCAL_STARTUP_NOTES.md](LOCAL_STARTUP_NOTES.md) covers first launch.

## Development and packaging

The desktop shell is a native Rust application built with GPUI Kit. Kit provides the native runtime, editable fields, controls, dialogs, notifications, and forms. Cephalon supplies the research workspace, citation-aware chat, and Graphite theme.

See [native-frontend.md](docs/native-frontend.md) for the dependency and packaging boundary.

| Task                                    | Windows command                                    |
| --------------------------------------- | -------------------------------------------------- |
| Run the native desktop application      | `cargo run`                                         |
| Run only the Python backend             | `.\.venv\Scripts\python.exe python\main.py`                          |
| Check the native GPUI Kit application   | `cargo check`                                       |
| Build the native release                | `cargo build --release`                             |
| Build the packaged desktop directory    | `.\.venv\Scripts\python.exe scripts\build_release.py`                |

The packaged application includes the Python backend and setup tools. Follow the [first launch instructions](LOCAL_STARTUP_NOTES.md) to install model weights, llama.cpp and the isolated Jina environment.

## Diagnostics and local API

The Settings page reports model installation state, integrity checks, runtime health, process IDs, active paths, and reindex progress. Diagnostic views expose retrieval evidence, claim validation, candidate rankings, latency measurements, and index-health information.

The desktop starts a loopback-only API with a per-launch bearer token. Only the process identity is public. To use scripts, launch a dedicated backend with a shared, randomly generated credential. Keep the key in the current shell and out of files and command arguments.

```powershell
$env:CEPHALON_API_TOKEN = .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))"
$env:CEPHALON_EXTERNAL_BACKEND = '1'
$server = Start-Process -PassThru -WindowStyle Hidden .\.venv\Scripts\python.exe -ArgumentList 'python/main.py'
$headers = @{ Authorization = "Bearer $env:CEPHALON_API_TOKEN" }
# Once the dedicated server has started
Invoke-RestMethod http://127.0.0.1:8765/health -Headers $headers
```

Run the native app or the smoke scripts in that same shell. When finished, stop the dedicated process with `Stop-Process -Id $server.Id` if it is still running, and remove both session environment variables. Choose the same `CEPHALON_PORT` for client and API. Remote chat inference requires explicit approval for the destination in Settings. A remote operator receives the prompts, relevant history and excerpts that the app sends to generate or verify an answer, including in private sessions.

| Endpoint                          | Purpose                                                     |
| --------------------------------- | ----------------------------------------------------------- |
| `POST /documents/{doc_id}/page-preview` | View a verified current PDF page and highlight its cited region when possible |
| `POST /documents/{doc_id}/read-region` | Read one confirmed PDF crop with the selected loopback vision server |
| `GET /documents/search?q=term`    | Search the current index without models                    |
| `GET /privacy/storage`            | Local chat, trace and memory record counts                  |
| `POST /reviews`                   | Compare a selection of papers and save each evidence row    |
| `GET /health`                     | Overall backend and retrieval-stack health                  |
| `GET /models/server` | Read the selected local or external chat provider |
| `POST /models/load` | Start the selected local model or connect to the configured provider |
| `POST /models/unload` | Release the managed chat process or disconnect from the selected provider |
| `GET /models/status`              | Installed models, integrity state, and reindex requirements |
| `GET /runtime/embedder/status`    | Embedding-server process and health                         |
| `GET /runtime/reranker/status`    | Reranker worker and queue health                            |
| `POST /reindex/full`              | Reindex the complete document library                       |
| `POST /reindex/stale`             | Reindex only documents whose indexes are stale              |
| `GET /reindex/progress`           | Current or most recently completed reindex operation        |
| `GET /observability/index-health` | Document, chunk, index, and retrieval statistics            |
| `GET /retrieval/traces`           | Recently persisted retrieval traces                         |

All endpoints are local by default and are served from `http://127.0.0.1:8765`.

## Validation

Run the checks for the part you changed. For Python tests alone, install `requirements-test.txt` in a Python 3.14 environment. The full development setup already includes these packages.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
cargo fmt --all --check
cargo test --locked
```

To focus on one area, pass a file to pytest (for example, `python/test_pdf_preview.py`) or a name filter to Cargo (`cargo test --locked backend::`). Before packaging, also run `cargo clippy --locked --all-targets -- -D warnings`. See [local UI checks](docs/native-frontend.md#local-ui-checks) for Windows screenshot comparison.

[Python CI](.github/workflows/python-ci.yml) runs the full suite on Linux for relevant pull requests and adds Windows on pushes to `master`. [Native CI](.github/workflows/ci.yml) runs the Rust tests on both platforms for native changes. Changes to `python/main.py` trigger both because the desktop checks the backend entry point. README and screenshot changes alone skip both workflows. Either workflow can also be run manually on both platforms.

## License

Cephalon’s source code is available under the [MIT License](LICENSE). Retrieval-model files remain subject to their respective licenses described above.
