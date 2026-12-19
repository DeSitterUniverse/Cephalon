# First launch

Open Cephalon and choose Settings. The library, saved chats and keyword search work without a chat server. Model downloads are explicit. The packaged backend runs from the application directory. Files, settings and indexes default to `~/cephalon-data`.

| Component | Default loopback port | Owner |
| --- | --- | --- |
| Chat generation via llama.cpp | 8080 | The user starts the chat server |
| EmbeddingGemma 2 text, Q8_0 | 8090 | Cephalon |
| Jina reranker v3.5 worker | 8091 | Cephalon |
| Local Cephalon API | 8765 | Cephalon |

## Set up retrieval

The release includes [the operations guide](docs/rag/operations.md), installer and worker. From the extracted directory, use a Python 3.14 environment for the installer. Install `uv` for the isolated worker. The pinned Jina runtime also requires Git, CMake, a C++ toolchain and the Vulkan SDK. Check the model licenses before downloading.

```sh
python -m pip install -r requirements-setup.txt
python scripts/setup_retrieval_models.py --help
```

Follow the platform instructions in the guide. Restart Cephalon after installing runtimes. Check each component in Settings before importing a folder. If the reranker fails, keyword search remains available and hybrid search can continue with reduced ranking quality. Use **Reindex stale** to check file hashes and update changed files.

## Connect a chat server

Run a compatible llama.cpp server bound to loopback, select its URL and context limit in Settings and connect. The context must fit both the evidence and the answer. For a first run try 8,192 tokens. The chat model is independent of the embedding and reranking models. Changing chat models does not require reindexing.

## Local data

Archive hides a conversation and its memories until restored. Delete removes the conversation and associated retrieval records, queues cleanup of its vectors and removes feedback linked to its messages. A regenerated branch has an independent copy of earlier messages. External exports and backups remain independent. Private sessions skip chat history storage, memory writes, diagnostics and query caches. An inference server can still log the requests it receives.
