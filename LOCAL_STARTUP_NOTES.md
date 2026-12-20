# First launch

From the extracted release folder, run `cephalon-launch.cmd` on Windows or `./cephalon-launch.sh` on Linux. Cephalon opens with the library, saved chats and keyword search available even before you install a model. Files, settings and indexes default to `~/cephalon-data`.

| Component | Default loopback port | Owner |
| --- | --- | --- |
| Qwen3.5 4B Q5_K_M chat | 8080 | Cephalon, on request |
| EmbeddingGemma 2 text, Q8_0 | 8090 | Cephalon |
| Jina reranker v3.5 worker | 8091 | Cephalon |
| Local Cephalon API | 8765 | Cephalon |

## Scientific research

Qwen text chat is the default. See [optional local models](docs/rag/operations.md#optional-local-models) for AstaBrief 8B and Qwen Vision. Both are separate downloads. Choose **Settings → Index → Reindex stale** after this upgrade to recover PDF line locations and figure links. For a comparison, select 2–10 current papers and use [Research mode](docs/rag/research-workspace.md). Check all OCR measurements against the original scan.

## Install and start Qwen

Qwen3.5 4B Q5_K_M is the default local chat model. It uses about 3.15 GB of disk space for weights, plus the llama.cpp runtime. From the extracted directory, use a Python 3.14 environment to run the installer. These commands download the pinned files and verify them. If you already installed the b11456 runtime for embedding, you can skip the last command.

```sh
python -m pip install -r requirements-setup.txt
python scripts/setup_retrieval_models.py qwen
python scripts/setup_retrieval_models.py llama
```

If you have the pinned files locally, follow the [offline installation steps](docs/rag/operations.md#install-local-qwen). Open **Settings → Model → Local Qwen**, choose **Check installation** if shown, then **Start Qwen**. The model loads on demand with an 8,192-token context and reasoning disabled. The context includes the question, chat history, evidence and answer.

## Set up document retrieval

Follow the [retrieval setup guide](docs/rag/operations.md#retrieval-setup) for EmbeddingGemma and Jina. They run separately from Qwen. The isolated Jina worker needs `uv`. Building its pinned runtime also requires Git, CMake, a C++ toolchain and the Vulkan SDK.

Restart Cephalon after installing retrieval runtimes. Check each component under **Settings → Index** before importing a folder. If Jina fails, keyword search remains available and hybrid search can continue with reduced ranking quality. Use **Reindex stale** to check file hashes and update changed files.

## Use your own chat server

Choose **Settings → Model → External server**, enter your llama.cpp endpoint and context limit, select **Save external endpoint**, then **Connect**. A remote server receives the text you send for inference. Review its address before confirming. To switch back, select **Local Qwen → Reset to recommended Qwen**. Switching chat models does not require reindexing.

## Use a cloud model

Choose **Settings → Model → Cloud API**. Select **OpenAI** or **Compatible API**, enter a model ID and review the destination. Select **Review and enter key…**, enter your provider API key, then choose **Allow and save → Connect**. Enter the key again after restarting Cephalon.

The provider can charge for requests and receives your questions, history, filenames and selected excerpts, including in private chats. Search stays local. See [Cloud chat](docs/rag/operations.md#cloud-chat) for requirements and troubleshooting.

## Local data

Archive hides a conversation and its memories until restored. Delete removes the conversation and associated retrieval records, queues cleanup of its vectors and removes feedback linked to its messages. A regenerated branch has an independent copy of earlier messages. External exports and backups remain independent. Private sessions skip chat history storage, memory writes, diagnostics and query caches. An inference server can still log the requests it receives.
