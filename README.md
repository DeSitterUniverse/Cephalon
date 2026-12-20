# Cephalon

Cephalon is a local-first desktop workbench for asking grounded questions about your own documents. Import a library, start Qwen3.5 4B, and get answers with stable citations such as `[[src:S1]]`.

It is designed for private research, technical documentation, notes, PDFs, and specialised collections where source traceability matters.

Cephalon is particularly useful with models fine-tuned for specialised knowledge domains, tasks, writing styles, programming conventions, academic subjects, specialised knowledge bases, or creative work.

- **Local-first operation** keeps Qwen3.5 4B on this device by default. EmbeddingGemma 2 Text 270M and Jina Reranker v3.5 retrieve and rank passages locally. Optional chat providers include your own llama.cpp server, OpenAI and compatible APIs.

I built this originally for running LLM inference on a large corpus of scientific and technical papers. I improved the architecture by incorporating the following RAG techniques:

- **Hybrid retrieval:** Semantic search finds passages with similar meaning, while SQLite FTS5 finds exact terms. Cephalon keeps the result sets independent, combines their ranks, and preserves strong candidates from either path.
- **Full-set reranking:** Jina v3.5 scores the complete fused candidate set. Cephalon then selects the final context without discarding a useful passage too early.
- **Hierarchical context assembly:** Cephalon retrieves precise child chunks first, then adds bounded sibling or parent context when it improves completeness. The original child remains the citation anchor. Source: [HiChunk](https://arxiv.org/abs/2509.11552).
- **Layout-aware PDF evidence:** Text can be expanded to related headings, captions, tables, figures, and cross-page continuations. This avoids treating every block as unrelated. Based on: [LAD-RAG: Layout-Aware Dynamic RAG framework](https://arxiv.org/abs/2510.07233).
- **Coverage-aware evidence control:** Cephalon breaks a question into concrete evidence needs and selects sources that cover them. When Thorough mode is selected, it can run one targeted follow-up search for missing evidence. Source: [S2G-RAG](https://arxiv.org/abs/2604.23783).
- **Verified answers:** Cited claims are checked for missing support, contradictions, negation errors, and incorrect numbers or units. Thorough mode can audit the draft and repair it once. Source: [OpenScholar](https://arxiv.org/abs/2411.14199) and [RAGChecker](https://arxiv.org/abs/2408.08067).
- **Structured table reasoning:** PDF, CSV, and XLSX tables retain row, column, cell, and location data. Cephalon can run bounded lookups, filters, comparisons, and arithmetic, then cite and recheck the exact cells used. Source: [T-RAG](https://arxiv.org/abs/2203.16714) and [T²-RAGBench](https://arxiv.org/abs/2506.12071).
- **Exact provenance and retrieval traces:** Citations point to stable source chunks with page, layout, bounding-box, table-cell, and asset details when available. The Sources and Trace views show what was retrieved, reranked, selected, and verified.

![Cephalon showing a table, inline equation and page citations for a synthetic research question](docs/screenshots/workspace.png)

Press **Ctrl+P** to search the workspace. The [research guide](docs/rag/research-workspace.md) shows how to compare studies, check a citation against a PDF and recover a report draft. The examples use synthetic data.

## What it does

- Compares up to ten selected papers in [Research mode](docs/rag/adaptive-research.md), checks for missing evidence and flags differences in study conditions.
- Opens [PDF passages and figures](docs/rag/pdf-recovery.md) and can send a confirmed crop to a local vision model. The reading stays separate from cited evidence.
- Collects quotes and cited answers in an editable [Markdown research report](docs/rag/research-workspace.md) and exports BibTeX for reference managers.
- Imports common office, text, data, and PDF files into a searchable local library.
- Preserves useful PDF provenance, including pages, layout, tables, captions, and bounding boxes when available.
- Combines semantic and keyword search, then shows sources and retrieval diagnostics alongside answers.
- Validates evidence and claim coverage before presenting citations.
- Keeps chat generation separate from document retrieval, so you stay in control of the chat GGUF and llama.cpp server.
- Provides a focused desktop workflow: library, chat, sources, trace, health, evaluations, settings, and local model management.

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

## Quick start

The desktop app supports Windows and Linux. You can open the workspace and inspect saved material before installing models. The commands use PowerShell. See [retrieval operations](docs/rag/operations.md) for the current model setup.

1. Install Rust via rustup and Python 3.14. The workspace pins Rust 1.100.1.

2. Install Cephalon dependencies:

   ```powershell
   py -3.14 -m venv .venv
   .\.venv\Scripts\python.exe scripts\setup_python.py
   ```

3. Install the pinned chat model and runtime, then follow [retrieval setup](docs/rag/operations.md#retrieval-setup) for EmbeddingGemma and Jina.

   ```powershell
   .\.venv\Scripts\python.exe scripts\setup_retrieval_models.py qwen
   .\.venv\Scripts\python.exe scripts\setup_retrieval_models.py llama
   ```

4. Run `cargo run` from the repository root. Choose **Start Qwen** in the workspace. Use **Settings → Model → Stop Qwen** to release its memory while keeping your library open.

5. Import [the example support policy](docs/demo-files/support-policy.md) and ask “What is the target for P2 when a model fails to load?” The answer should cite the row containing **1 business day**. Open **Sources** to check the excerpt. Current PDF citations can also open the page and highlight a matching region. If upgrading, choose **Reindex stale** to rebuild older chunks with intact Markdown rows.

For a repeatable check with installed models and an isolated temporary database, run `.\.venv\Scripts\python.exe scripts\smoke_qwen.py`.

## Everyday use

For the best results:

1. Import the documents that should be treated as your reference set.
2. Reindex after installing or changing the retrieval models, or after changing the chunking configuration or document collection.
3. Ask focused questions when source precision matters. Request citations when the wording must be auditable.
4. Use **Sources** or the source drawer to jump from an answer to the exact document chunk and provenance. Open **Trace** to examine the retrieval process.
5. Treat weak or unsupported results as a prompt to refine the question or inspect the retrieved evidence rather than as a confident answer.

Saved conversations remain on your computer and are used only as searchable chat history and optional conversation context, not as model training data.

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

Common configuration overrides:

| Variable                               | Purpose                                         | Default                   |
| -------------------------------------- | ----------------------------------------------- | ------------------------- |
| `CEPHALON_DATA_DIR`                    | Database, indexes, assets, and application data | `~/cephalon-data`         |
| `CEPHALON_MODEL_DIR`                   | Model directory                       | `<data directory>/models` |
| `CEPHALON_CHAT_PORT` | Managed chat port | `8080` |
| `CEPHALON_LLAMA_SERVER_URL` | Opt into an external chat server on first launch | Unset |
| `CEPHALON_LLAMA_SERVER_CONTEXT_TOKENS` | Chat model context limit override               | Detected when available   |
| `CEPHALON_EMBEDDER_DEVICE`             | llama.cpp device selection, e.g. `Vulkan0`     | Auto-selected GPU         |
| `CEPHALON_EMBEDDER_GPU_LAYERS`         | Embedding layers offloaded to GPU; 0 for CPU  | `99`                      |
| `CEPHALON_EMBEDDER_LLAMA_SERVER_BIN`   | Shared Qwen and embedding executable  | data/runtimes/llama-b11456-vulkan/llama-server |
| `CEPHALON_RERANKER_PYTHON_BIN`         | Isolated Jina NumPy/tokenizers executable       | `runtimes/jina35-python`         |
| `CEPHALON_RERANKER_LLAMA_EMBEDDING_BIN` | Pinned PR #26286 Vulkan helper | Versioned Jina runtime |
| `CEPHALON_RERANKER_DEVICE` | Vulkan device for Jina | `Vulkan0` |
| `CEPHALON_RERANKER_GPU_LAYERS` | Jina GPU offload layers | `99` |
| `CEPHALON_RERANKER_MAX_CONTEXT_TOKENS` | Maximum listwise prompt tokens | `32768` |

Set environment variables before launching Cephalon. For example:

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
| Run only the Python backend             | `py -3.14 python\main.py`                          |
| Check the native GPUI Kit application   | `cargo check`                                       |
| Build the native release                | `cargo build --release`                             |
| Build the packaged desktop directory    | `py -3.14 scripts\build_release.py`                |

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

Run the complete validation suite before packaging or submitting substantial changes:

```powershell
.\.venv\Scripts\python.exe -m pytest python -q
cargo fmt --check
cargo check --locked
cargo test --locked
```

## License

Cephalon’s source code is available under the [MIT License](LICENSE). Retrieval-model files remain subject to their respective licenses described above.
