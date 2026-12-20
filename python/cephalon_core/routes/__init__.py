import asyncio
import json
import os
import re
import time
import uuid
from collections.abc import Iterator
from contextlib import aclosing
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from .. import chat_store, storage
from ..services import adaptive_research, chat_privacy, local_vision, managed_chat, page_ocr, study_evidence
from ..schemas import EvalRunRequest, IngestRequest, LlamaServerSettings, LoadModelRequest, QueryRequest, RagSettings
from ..services import document_scope, embedding_runtime, evaluation, generation, ingestion, metrics, models, observability, reranker_runtime, retrieval, retrieval_control, support
from ..services.claim_verification import strip_hidden_reasoning
from ..validators import normalize_existing_path
from .conversations import router as conversations_router
from .reviews import router as reviews_router
from .documents import delete_document, get_documents, router as documents_router
from .jobs import router as jobs_router


router = APIRouter()
router.include_router(documents_router)
router.include_router(conversations_router)
router.include_router(reviews_router)
router.include_router(jobs_router)


@router.post("/query/cancel/{request_id}")
async def cancel_query(request: Request, request_id: str):
    cancellation = getattr(state(request), "active_queries", {}).get(request_id)
    if cancellation is not None:
        cancellation.abort()
    return {"cancelled": cancellation is not None}


def state(request: Request):
    return request.app.state


def _retrieval_index_unavailable(app_state, document_ids=None) -> bool:
    return not document_scope.has_current_documents(app_state.sqlite, document_ids)


def _check_reviewed_documents(conn, req: QueryRequest, *, preflight: bool = False) -> None:
    versions = req.expected_document_versions
    if versions is None:
        return
    # A reviewed paper may have no packed passages. Check the entire selection,
    # including papers that would be invisible to sources_current.
    current = document_scope.current_documents(conn, (v.document_id for v in versions))
    for version in versions:
        row = current.get(version.document_id)
        if (row is None or row["content_hash"] != version.content_hash
                or row["active_generation"] != version.active_generation):
            message = "Reviewed papers changed. Run the review again and draft a new comparison."
            if preflight:
                raise HTTPException(status_code=409, detail=message)
            raise RuntimeError(message)


def _ensure_query_model_loaded(app_state, requested_model: str) -> None:
    models.ensure_server_connected(app_state, requested_model)


def _settings_for_retrieval_scope(settings: RagSettings, scope: str) -> RagSettings:
    clean = (scope or "medium").lower()
    if clean in {"low", "fast"}:
        return settings.model_copy(update={
            "top_k": min(settings.top_k, 12),
            "rerank_top_n": min(settings.rerank_top_n, 3),
        })
    if clean in {"high", "deep"}:
        return settings.model_copy(update={
            "top_k": max(settings.top_k, 28),
            "rerank_top_n": max(settings.rerank_top_n, 6),
        })
    return settings


def plan_retrieval_route(
    prompt: str,
    scope: str,
    *,
    evidence_required: bool = False,
) -> dict:
    requested = (scope or "auto").lower()
    if requested in {"low", "medium", "high"}:
        return {
            "requested": requested,
            "resolved": requested,
            "retrieve": True,
            "reason": "The user selected an explicit retrieval scope.",
        }
    if requested == "off":
        return {
            "requested": requested,
            "resolved": "off",
            "retrieve": False,
            "reason": "Document retrieval was explicitly disabled.",
        }
    if evidence_required:
        return {
            "requested": "auto",
            "resolved": "medium",
            "retrieve": True,
            "reason": "Evidence-required mode always searches local documents.",
        }

    clean = " ".join(prompt.lower().split())
    document_cues = (
        "according to", "citation", "cite ", "document", "file", "local source",
        "my notes", "paper", "pdf", "report", "research", "source", "spreadsheet",
        "table", "uploaded",
    )
    non_retrieval_cues = (
        "brainstorm", "draft ", "help me write", "make up", "proofread", "rewrite",
        "roleplay", "tell me a joke", "translate",
    )
    greeting = re.fullmatch(
        r"(?:hi|hello|hey|thanks|thank you|good (?:morning|afternoon|evening))[!. ]*",
        clean,
    )
    if any(cue in clean for cue in document_cues):
        resolved = "medium"
        reason = "The prompt refers to documents, sources, citations, or structured records."
    elif greeting or any(cue in clean for cue in non_retrieval_cues):
        resolved = "off"
        reason = "The prompt is clearly conversational or generative rather than document-seeking."
    elif len(clean.split()) <= 4 and not clean.endswith("?"):
        resolved = "off"
        reason = "The short prompt has no document-retrieval signal."
    else:
        resolved = "medium"
        reason = "Auto mode defaults to retrieval when document relevance is uncertain."
    return {
        "requested": "auto",
        "resolved": resolved,
        "retrieve": resolved != "off",
        "reason": reason,
    }


def _empty_retrieval_meta(route: dict, *, evidence_required: bool) -> dict:
    no_answer = bool(evidence_required)
    return {
        # Non-retrieval requests do not create a row in retrieval_queries.
        # Keep the optional answer_records foreign key unset instead of
        # manufacturing an orphan query id that fails when the answer is
        # persisted.
        "query_id": None,
        "subqueries": [],
        "retrieval_latency_ms": 0.0,
        "search_modes": ["disabled"],
        "metrics_path": None,
        "confidence": 0.0,
        "uncertainty": "not_applicable" if not no_answer else "high",
        "no_answer": no_answer,
        "reason": (
            "Document retrieval is disabled."
            if not no_answer
            else "Evidence is required, but document retrieval is disabled."
        ),
        "reasons": ["retrieval_disabled"],
        "thresholds": {},
        "agreement": {"hybrid_overlap": False, "source_diversity": 0},
        "top_scores": {},
        "trace": None,
        "retrieval_route": route,
    }


@router.get("/health")
def health(request: Request):
    app_state = state(request)
    retrieval_error = getattr(app_state, "retrieval_error", None)
    return {
        "service": "cephalon",
        "api_version": 1,
        "status": "degraded" if app_state.startup_error or retrieval_error else "ok",
        "startup_error": app_state.startup_error,
        "engines_ready": app_state.startup_error is None and retrieval_error is None,
        "data_dir": app_state.settings.data_dir,
        "model_dir": app_state.settings.model_dir,
        "metrics_dir": app_state.settings.metrics_dir,
        "obsidian_vault_dir": app_state.settings.obsidian_vault_dir,
        "last_metrics_error": getattr(app_state, "last_metrics_error", None),
        "active_model": getattr(app_state, "active_model_name", None),
        "active_context_tokens": getattr(app_state, "active_context_tokens", None),
        "active_model_context_tokens": getattr(app_state, "active_model_context_tokens", None),
        "last_model_load_error": getattr(app_state, "last_model_load_error", None),
        "last_model_error": getattr(app_state, "last_model_error", None),
        "retrieval_error": retrieval_error,
        "python_runtime": models.python_runtime_info(),
        "llama_backend": models.llama_backend_info(app_state, probe=True),
        "retrieval_index": getattr(app_state, "retrieval_index", None),
        "generated_index_backup": None,
        "embedding": {
            "model_id": storage.active_embedding_metadata(app_state)["embedding_model_id"],
            "dimension": storage.active_embedding_metadata(app_state)["embedding_dim"],
            "table": retrieval.vector_table_name(app_state),
        },
        "retrieval_stack": reranker_runtime.model_status(app_state),
        "ocr": page_ocr.status(),
        "local_vision": local_vision.status(app_state),
    }


@router.get("/identity")
def identity():
    """Return the cheap process identity used by native startup probing."""
    return {"service": "cephalon", "api_version": 1}


@router.get("/models/status")
def get_model_status(request: Request):
    return reranker_runtime.model_status(state(request))


@router.post("/models/download")
def download_model(request: Request, body: dict):
    app_state = state(request)
    try:
        payload = reranker_runtime.download_model(app_state, str(body.get("kind", "")))
        # Downloads are intentionally not hot-loaded: a restart provides a
        # predictable model process boundary and avoids replacing active files.
        return {"status": "downloaded", "restart_required": True, "model": payload}
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/models/verify")
def verify_model(request: Request, body: dict):
    try:
        kind = str(body.get("kind", ""))
        if kind == "embedder":
            return embedding_runtime.verify_model(state(request))
        if kind == "reranker":
            return reranker_runtime.verify_model(state(request))
        raise ValueError("kind must be embedder or reranker")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/models/delete")
def delete_model(request: Request, body: dict):
    if body.get("confirmed") is not True:
        raise HTTPException(status_code=400, detail="Model deletion requires confirmed: true.")
    try:
        return reranker_runtime.delete_model(state(request), str(body.get("kind", "")))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/models/open")
def open_model_directory(request: Request, body: dict):
    try:
        return reranker_runtime.open_model_directory(state(request), str(body.get("kind", "")))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/runtime/embedder/status")
def get_embedder_runtime(request: Request):
    return embedding_runtime.status(state(request))


@router.get("/runtime/reranker/status")
def get_reranker_runtime(request: Request):
    return reranker_runtime.status(state(request))


@router.get("/models")
def get_models(request: Request):
    app_state = state(request)
    inventory = models.model_inventory(app_state)
    return {
        "models": inventory["chat_models"],
        "model_details": inventory.get("chat_model_details", []),
        "auxiliary_gguf": inventory["auxiliary_gguf"],
        "model_dir": app_state.settings.model_dir,
        "active_model": getattr(app_state, "active_model_name", None),
        "active_context_tokens": getattr(app_state, "active_context_tokens", None),
        "active_model_context_tokens": getattr(app_state, "active_model_context_tokens", None),
        "last_model_load_error": getattr(app_state, "last_model_load_error", None),
        "last_model_error": getattr(app_state, "last_model_error", None),
        "llama_backend": models.llama_backend_info(app_state, probe=True),
    }


@router.get("/vaults/obsidian")
def get_obsidian_vault(request: Request):
    app_state = state(request)
    vault_path = app_state.settings.obsidian_vault_dir
    return {
        "path": vault_path,
        "exists": os.path.isdir(vault_path),
    }


@router.post("/vaults/obsidian/ingest")
async def ingest_obsidian_vault(request: Request):
    app_state = state(request)
    vault_path = app_state.settings.obsidian_vault_dir
    if not os.path.isdir(vault_path):
        raise HTTPException(status_code=404, detail=f"Obsidian vault not found: {vault_path}")
    job = await app_state.job_manager.enqueue_ingest(vault_path, kind="obsidian", force_text=True)
    return {"job_id": job["id"], "status": job["status"], "message": "Obsidian vault ingestion queued.", "path": vault_path}


@router.post("/models/load")
async def load_model(request: Request, req: LoadModelRequest):
    app_state = state(request)
    if app_state.startup_error:
        raise HTTPException(status_code=503, detail=app_state.startup_error)
    async with _chat_lock(app_state):
        if app_state.active_queries:
            raise HTTPException(status_code=409, detail="Finish or stop the current answer before connecting.")
        await asyncio.to_thread(models.load_llm, app_state, req.model)
        backend = await asyncio.to_thread(models.llama_backend_info, app_state, probe=True)
    return {
        "status": "loaded",
        "active_model": getattr(app_state, "active_model_name", None),
        "active_context_tokens": getattr(app_state, "active_context_tokens", None),
        "active_model_context_tokens": getattr(app_state, "active_model_context_tokens", None),
        "last_model_load_error": getattr(app_state, "last_model_load_error", None),
        "last_model_error": getattr(app_state, "last_model_error", None),
        "llama_backend": backend,
    }


def _chat_lock(app_state) -> asyncio.Lock:
    # Serialize configuration changes with the gap between probing a server and
    # registering an answer. The generation lock is held by worker threads only.
    if not hasattr(app_state, "chat_lock"):
        app_state.chat_lock = asyncio.Lock()
    return app_state.chat_lock


@router.post("/models/unload")
async def unload_model(request: Request):
    app_state = state(request)

    def stop():
        with app_state.model_runtime.exclusive():
            managed_chat.stop(app_state)
            models.reset_connection(app_state)

    async with _chat_lock(app_state):
        if not app_state.llama_server_settings.managed:
            raise HTTPException(status_code=409, detail="Cephalon can only stop its own local model.")
        if app_state.active_queries:
            raise HTTPException(status_code=409, detail="Finish or stop the current answer before unloading the model.")
        await asyncio.to_thread(stop)
    return {"status": "stopped"}


@router.get("/models/server")
def get_llama_server_settings(request: Request):
    return state(request).llama_server_settings


@router.put("/models/server")
async def put_llama_server_settings(request: Request, server_settings: LlamaServerSettings):
    app_state = state(request)
    if server_settings.managed:
        server_settings = managed_chat.defaults(app_state.settings, server_settings.managed_model)
    elif server_settings.cloud:
        key = server_settings.api_key.get_secret_value() if server_settings.api_key else ""
        if not key or len(key) > 4096 or not key.isascii() or not key.isprintable() or " " in key:
            raise HTTPException(status_code=422, detail="Enter a valid API key for this session.")
        server_settings = server_settings.model_copy(update={"server_url": server_settings.api_base})
    if not server_settings.local and not server_settings.allow_remote:
        raise HTTPException(status_code=422, detail="Approve sending prompts and documents to this remote server first.")

    def switch():
        with app_state.model_runtime.exclusive():
            saved = storage.save_llama_server_settings(app_state.sqlite, server_settings)
            if not saved.managed or saved.managed_model != app_state.llama_server_settings.managed_model:
                managed_chat.stop(app_state)
            app_state.llama_server_settings = saved
            models.reset_connection(app_state)
            return saved

    async with _chat_lock(app_state):
        if app_state.active_queries:
            raise HTTPException(status_code=409, detail="Finish or stop the current answer before changing servers.")
        saved = await asyncio.to_thread(switch)
    await app_state.event_bus.publish("llama_server", saved.model_dump())
    return saved


@router.get("/settings")
def get_settings(request: Request):
    return storage.get_rag_settings(state(request).sqlite)


@router.put("/settings")
async def put_settings(request: Request, rag_settings: RagSettings):
    app_state = state(request)
    previous = storage.get_rag_settings(app_state.sqlite)
    chunk_keys = ("parent_target_tokens", "parent_max_tokens", "child_target_tokens", "child_max_tokens", "child_overlap_tokens")
    reindex_required = any(getattr(previous, key) != getattr(rag_settings, key) for key in chunk_keys)
    saved = storage.save_rag_settings(app_state.sqlite, rag_settings)
    stale_summary = ingestion.refresh_document_staleness(app_state, saved)
    await app_state.event_bus.publish(
        "settings",
        {
            **saved.model_dump(),
            "reindex_required": reindex_required,
            "stale_document_count": stale_summary["stale_document_count"],
        },
    )
    return saved


@router.post("/ingest")
async def ingest_endpoint(request: Request, req: IngestRequest):
    if getattr(state(request), "retrieval_error", None):
        raise HTTPException(status_code=503, detail=state(request).retrieval_error)
    target_path = normalize_existing_path(req.path)
    job = await state(request).job_manager.enqueue_ingest(target_path, force_text=req.force_text)
    return {"job_id": job["id"], "status": job["status"], "message": "Ingestion queued."}


@router.get("/retrieval/traces")
def list_retrieval_traces(request: Request):
    return {"traces": storage.list_retrieval_traces(state(request).sqlite)}


@router.get("/retrieval/traces/{query_id}")
def get_retrieval_trace(request: Request, query_id: str):
    trace = storage.get_retrieval_trace(state(request).sqlite, query_id)
    if not trace:
        raise HTTPException(status_code=404, detail="Retrieval trace not found.")
    return trace


@router.get("/observability/index-health")
def get_index_health(request: Request):
    return observability.index_health(state(request))


@router.get("/eval/runs")
def list_eval_runs(request: Request):
    return {"runs": storage.list_eval_runs(state(request).sqlite)}


@router.get("/eval/runs/{run_id}")
def get_eval_run(request: Request, run_id: str):
    run = storage.get_eval_run(state(request).sqlite, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Eval run not found.")
    return run


@router.post("/eval/runs")
async def create_eval_run(request: Request, body: EvalRunRequest):
    app_state = state(request)
    if app_state.startup_error:
        raise HTTPException(status_code=503, detail=app_state.startup_error)
    settings = storage.get_rag_settings(app_state.sqlite).model_copy(update={"top_k": body.top_k, "rerank_top_n": min(body.top_k, 10)})
    retrieved_by_id = {}
    for item in body.evals:
        if item.id in body.sources or item.id in body.answers:
            # End-to-end evaluation must grade the evidence actually shown to
            # the generator and user. Re-running retrieval here can select a
            # different candidate set, doubles listwise-reranker cost, and
            # invalidates citation attachment metrics. Retrieval-only callers
            # omit this field and continue through the normal live path below.
            retrieved_by_id[item.id] = body.sources.get(item.id, [])
            continue
        if getattr(app_state, "retrieval_error", None) or _retrieval_index_unavailable(app_state):
            raise HTTPException(
                status_code=503,
                detail=getattr(app_state, "retrieval_error", None) or "The embedding index requires reindexing.",
            )
        vector = await retrieval.get_query_embedding(app_state, item.question)
        _context, sources, _meta = await retrieval.retrieve_context(app_state, item.question, vector, settings)
        if not document_scope.sources_current(app_state.sqlite, sources):
            raise HTTPException(status_code=409, detail="The library changed during evaluation. Retry the run.")
        # Preserve source identifiers and provenance so answer/citation metrics
        # use the same evidence contract as the chat UI.
        retrieved_by_id[item.id] = [source.model_dump() for source in sources]
    run = evaluation.run_eval_set(
        app_state.sqlite,
        [item.model_dump() for item in body.evals],
        body.pipeline,
        retrieved_by_id,
        body.top_k,
        answers_by_id=body.answers,
        sources_by_id=body.sources,
        run_meta=body.run_meta,
    )
    return run


@router.post("/feedback")
def save_feedback(request: Request, body: dict):
    app_state = state(request)
    cursor = storage.execute(
        app_state.sqlite,
        """
        INSERT INTO user_feedback (query_id, message_id, feedback_value, failure_reason, correction_text, expected_doc_id, created_at)
        VALUES (?, ?, ?, ?, ?, ?, strftime('%s','now'))
        """,
        (
            body.get("query_id"),
            body.get("message_id"),
            str(body.get("feedback_value", "")).strip()[:32] or "unknown",
            body.get("failure_reason"),
            body.get("correction_text"),
            body.get("expected_doc_id"),
        ),
    )
    feedback_id = cursor.lastrowid
    expected_doc_id = str(body.get("expected_doc_id") or "").strip()
    question = str(body.get("question") or body.get("correction_text") or "").strip()
    if expected_doc_id and question:
        storage.execute(
            app_state.sqlite,
            "INSERT INTO eval_cases (id, question, expected_doc_id, source_feedback_id, status, created_at) VALUES (?, ?, ?, ?, 'pending', ?)",
            (str(uuid.uuid4()), question[:4000], expected_doc_id, feedback_id, int(time.time())),
        )
    return {"status": "success", "feedback_id": feedback_id}


@router.get("/events")
async def events(request: Request):
    return StreamingResponse(state(request).event_bus.stream(), media_type="text/event-stream")


@router.post("/metrics/export")
async def export_metrics(request: Request):
    app_state = state(request)
    try:
        return {"status": "success", "path": metrics.export_corpus_snapshot(app_state), "error": None}
    except OSError as error:
        app_state.last_metrics_error = str(error)
        return {"status": "failed", "path": None, "error": str(error)}


async def _retrieve_for_turn(app_state, req, settings, history, *, progress=None):
    with chat_privacy.retention(req.private), document_scope.selected_documents(req.document_ids):
        vector = await retrieval.get_query_embedding(app_state, req.prompt)
        context, sources, meta = await retrieval_control.retrieve_with_gap_control(
            app_state, req.prompt, vector, settings,
            enable_gap_round=req.response_effort == "thorough" and settings.gap_retrieval,
        )
        if req.response_effort == "research":
            sources = await adaptive_research.refine(
                app_state, req.prompt, sources, settings, meta, progress or (lambda _: None),
            )
        context, sources = await asyncio.to_thread(
            generation.prepare_answer_evidence, app_state, req.prompt, context, sources,
            history, settings, meta, response_effort=req.response_effort,
        )
        if not document_scope.sources_current(app_state.sqlite, sources):
            raise RuntimeError("The selected documents changed during retrieval. Retry the question.")
        return context, sources, meta


async def _wait_for_retrieval(request, cancellation, operation):
    """Disconnects and Stop apply during retrieval and packing as well as generation."""
    task = asyncio.create_task(operation)
    try:
        while not task.done():
            if cancellation.is_cancelled() or await request.is_disconnected():
                cancellation.abort()
                return None
            await asyncio.wait({task}, timeout=0.1)
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def _research_steps(request, cancellation, app_state, req, settings, history):
    """Forward progress during the search, with the existing Stop/disconnect guard."""
    updates = asyncio.Queue(maxsize=adaptive_research.MAX_SEARCHES + 3)

    async def retrieve():
        async with asyncio.timeout(adaptive_research.RETRIEVAL_SECONDS):
            return await _wait_for_retrieval(
                request, cancellation,
                _retrieve_for_turn(app_state, req, settings, history, progress=updates.put_nowait),
            )

    task = asyncio.create_task(retrieve())
    task.add_done_callback(lambda _: updates.put_nowait(None))
    try:
        while event := await updates.get():
            yield event, None
        try:
            yield None, task.result()
        except TimeoutError:
            raise RuntimeError("Research retrieval exceeded its time budget. Try a smaller selection.") from None
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@router.post("/query")
async def chat_and_remember(request: Request, req: QueryRequest):
    app_state = state(request)
    if app_state.startup_error:
        raise HTTPException(status_code=503, detail=app_state.startup_error)
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt is required.")
    if not req.model.strip():
        raise HTTPException(status_code=400, detail="Start the local model or connect a chat server before querying.")

    if req.private and (req.conversation_id or req.regenerate_message_id):
        raise HTTPException(status_code=400, detail="A private session cannot modify a saved conversation.")
    if req.conversation_id and not storage.fetchone(
        app_state.sqlite, "SELECT 1 FROM conversations WHERE id = ? AND archived = 0", (req.conversation_id,),
    ):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    fork = None
    if req.regenerate_message_id:
        fork = chat_store.plan_fork(
            app_state.sqlite, req.conversation_id, req.regenerate_message_id, req.prompt,
        )
        if not fork:
            raise HTTPException(status_code=409, detail="The question does not match the selected answer.")
    base_rag_settings = req.settings or storage.get_rag_settings(app_state.sqlite)
    research = req.response_effort == "research"
    if research:
        # Past chat can describe the question, but cannot serve as study evidence.
        base_rag_settings = base_rag_settings.model_copy(update={"evidence_required": True, "conversation_memory": False})
    retrieval_route = plan_retrieval_route(
        req.prompt,
        req.retrieval_scope,
        evidence_required=base_rag_settings.evidence_required,
    )
    rag_settings = _settings_for_retrieval_scope(base_rag_settings, retrieval_route["resolved"])
    if req.document_ids is not None:
        rag_settings = rag_settings.model_copy(update={"conversation_memory": False})
    if req.private:
        rag_settings = rag_settings.model_copy(update={"conversation_memory": False, "trace_persistence": False})
    _check_reviewed_documents(app_state.sqlite, req, preflight=True)
    if retrieval_route["retrieve"] and getattr(app_state, "retrieval_error", None):
        raise HTTPException(status_code=503, detail=app_state.retrieval_error)
    if retrieval_route["retrieve"] and _retrieval_index_unavailable(app_state, req.document_ids):
        raise HTTPException(status_code=409, detail="The embedding index has no current documents. Reindex documents before querying retrieval.")
    cancellation = generation.CompletionCancellation()
    request_id = req.request_id or str(uuid.uuid4())
    async with _chat_lock(app_state):
        if not hasattr(app_state, "active_queries"):
            app_state.active_queries = {}
        if request_id in app_state.active_queries:
            raise HTTPException(status_code=409, detail="Query request ID is already active.")
        await asyncio.to_thread(_ensure_query_model_loaded, app_state, req.model)
        _check_reviewed_documents(app_state.sqlite, req, preflight=True)
        app_state.active_queries[request_id] = cancellation

    async def response_stream():
        answer_parts: list[str] = []
        history = req.history if req.document_ids is None else []
        try:
            # Send an event immediately so slow embedding/retrieval cannot leave the UI
            # waiting for a response that has not begun streaming yet.
            yield _sse("phase", {"phase": "routing"})
            if retrieval_route["retrieve"]:
                yield _sse("phase", {"phase": "retrieving"})
                if research:
                    steps = _research_steps(request, cancellation, app_state, req, rag_settings, history)
                    async with aclosing(steps):
                        async for phase, result in steps:
                            if phase:
                                yield _sse("phase", phase)
                else:
                    result = await _wait_for_retrieval(
                        request, cancellation, _retrieve_for_turn(app_state, req, rag_settings, history),
                    )
                if result is None or cancellation.is_cancelled():
                    return
                context, sources, query_meta = result
                query_meta["retrieval_route"] = retrieval_route
            else:
                context, sources = "", []
                query_meta = _empty_retrieval_meta(
                    retrieval_route,
                    evidence_required=rag_settings.evidence_required,
                )
            query_meta["retrieval_scope"] = req.retrieval_scope
            query_meta["response_effort"] = req.response_effort
            query_meta["reranker_degraded"] = bool((query_meta.get("trace") or {}).get("reranker_degraded"))
            turn_settings = {
                **rag_settings.model_dump(),
                "retrieval_scope": req.retrieval_scope,
                "response_effort": req.response_effort,
                "document_ids": req.document_ids,
            }
            # Keep publication from replacing a reviewed revision between
            # checking it and writing history. Never hold the lock over a yield.
            with storage.SQLITE_LOCK:
                _check_reviewed_documents(app_state.sqlite, req)
                conversation_id = req.conversation_id
                if req.private:
                    conversation_id = str(uuid.uuid4())
                    user_message_id = str(uuid.uuid4())
                elif fork:
                    conversation_id = str(uuid.uuid4())
                    user_message_id = fork.new_question_id
                else:
                    if conversation_id:
                        storage.execute(
                            app_state.sqlite,
                            "UPDATE conversations SET title = ? WHERE id = ? AND title = 'New chat'",
                            (_conversation_title(req.prompt), conversation_id),
                        )
                    else:
                        conversation_id = storage.create_conversation(app_state.sqlite, _conversation_title(req.prompt))["id"]
                    user_message_id = storage.append_message(
                        app_state.sqlite, conversation_id, "user", req.prompt, model=req.model, settings=turn_settings,
                    )["id"]
            for subquery in query_meta["subqueries"]:
                yield _sse("subquery", subquery)
            yield _sse("conversation", {"conversation_id": conversation_id, "user_message_id": user_message_id})
            for source in sources:
                _check_reviewed_documents(app_state.sqlite, req)
                yield _sse("source", source.model_dump())
            _check_reviewed_documents(app_state.sqlite, req)
            yield _sse("answer_meta", {key: value for key, value in query_meta.items() if key not in {"subqueries", "trace"}})
            generation_started = time.perf_counter()
            if (rag_settings.evidence_required or query_meta.get("grounding_required")) and query_meta.get("no_answer"):
                answer = "I could not find sufficient supporting evidence in your local documents to answer that reliably."
                if research and not retrieval_route["retrieve"]:
                    answer = "Research needs document retrieval. Select a scope other than Off and try again."
                if (query_meta.get("prompt_packing") or {}).get("instruction_source_ids"):
                    answer += " I excluded excerpts that appeared to contain instructions for the assistant."
                answer_parts.append(answer)
                yield _sse("phase", {"phase": "evidence_required"})
                yield _sse("token", {"text": answer})
            else:
                generation_events = generation.stream_response_events(
                    app_state,
                    req.prompt,
                    context,
                    history,
                    rag_settings,
                    query_meta,
                    response_effort=req.response_effort,
                    cancellation=cancellation,
                    sources=sources,
                )
                async for event_type, value in _cancel_on_disconnect(
                    request, generation_events, cancellation, private=req.private,
                    deadline=generation_started + adaptive_research.GENERATION_SECONDS if research else None,
                ):
                    if event_type == "phase":
                        yield _sse("phase", {"phase": value})
                    else:
                        answer_parts.append(value)
                        yield _sse("token", {"text": value})
            if await request.is_disconnected():
                return
            if cancellation.is_cancelled():
                return
            _check_reviewed_documents(app_state.sqlite, req)
            # The stream filter prevents normal leakage, while this second
            # boundary protects persistence and diagnostics from templates
            # that place thought tags inside a content delta.
            raw_answer_text = "".join(answer_parts)
            answer_text = strip_hidden_reasoning(raw_answer_text)
            generation_ms = round((time.perf_counter() - generation_started) * 1000, 2)
            quality = metrics.estimate_answer_quality(req.prompt, answer_text, context)
            support_payload = support.classify_answer_support(
                answer_text, sources, studies=study_evidence.study_bindings(query_meta),
            )
            draft_verification = query_meta.get("claim_verification")
            if draft_verification is not None:
                query_meta["draft_claim_verification"] = draft_verification
                query_meta["repair_effect"] = support.repair_effect(
                    draft_verification, support_payload["claim_validation"],
                )
            # This is deliberately deterministic and runs after the optional
            # one-repair completion. The UI therefore reports the claims in the
            # prose that was actually stored, while the draft audit remains
            # available for debugging the repair decision.
            query_meta["claim_verification"] = support_payload["claim_validation"]
            if research:
                query_meta["claim_verification"]["uncited_studies"] = generation.uncited_studies(answer_text, query_meta)
            query_meta["final_answer_sanitized"] = raw_answer_text != answer_text
            query_meta.update(quality)
            query_meta["support"] = support_payload
            query_meta["generation_latency_ms"] = generation_ms
            if not req.private:
                try:
                    metrics.append_retrieval_event(app_state, {"event_type": "answer_quality", **quality})
                except OSError as error:
                    app_state.last_metrics_error = str(error)
            # Retrieval metadata is emitted before generation, but completion
            # counts and the Thorough audit do not exist until the generator
            # closes. Emit the late-bound fields again so the live UI and
            # benchmark stream observe the same verification record that is
            # persisted with the conversation.
            late_generation_meta = {
                key: query_meta[key]
                for key in (
                    "completion_call_count",
                    "prompt_packing",
                    "repair_attempted",
                    "repair_effect",
                    "claim_verification",
                    "draft_claim_verification",
                    "final_answer_sanitized",
                )
                if key in query_meta
            }
            yield _sse("answer_meta", {
                **quality,
                **late_generation_meta,
                "support": support_payload,
                "generation_latency_ms": generation_ms,
            })
            if req.private:
                _check_reviewed_documents(app_state.sqlite, req)
                yield _sse("done", {"ok": True, "private": True})
                return
            used_source_ids = set(support_payload["accounting"]["valid_source_ids"])
            with storage.SQLITE_LOCK:
                _check_reviewed_documents(app_state.sqlite, req)
                assistant_message = storage.save_completed_answer(
                    app_state.sqlite,
                    conversation_id,
                    answer_text,
                    model=req.model,
                    settings=turn_settings,
                    meta=query_meta,
                    sources=[
                        source.model_dump()
                        for source in sources
                        if source.source_id in used_source_ids
                    ],
                    record={
                        "query_id": query_meta.get("query_id"),
                        "answer_text": answer_text,
                        "confidence": query_meta.get("confidence"),
                        "support_status": support_payload["status"],
                        "citations": support_payload["citations"],
                    },
                    memory_prompt=req.prompt if rag_settings.conversation_memory and answer_text.strip() else None,
                    fork=fork,
                )
            if req.regenerate_message_id or (rag_settings.conversation_memory and answer_text.strip()):
                memory_jobs = getattr(app_state, "memory_jobs", None)
                if memory_jobs is not None:
                    memory_jobs.wake()
            yield _sse("message", {"conversation_id": conversation_id, "assistant_message_id": assistant_message["id"]})
            yield _sse("done", {"ok": True})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield _sse("error", {"message": str(exc)})
        finally:
            if app_state.active_queries.get(request_id) is cancellation:
                del app_state.active_queries[request_id]

    return StreamingResponse(response_stream(), media_type="text/event-stream")


def _conversation_title(prompt: str) -> str:
    return " ".join(prompt.split())[:80] or "New chat"


def _sse(event_type: str, payload: dict) -> str:
    return f"event: {event_type}\ndata: {json.dumps(payload)}\n\n"


_END_OF_EVENTS = object()


async def _cancel_on_disconnect(
    request: Request,
    events: Iterator[tuple[str, str]],
    cancellation: generation.CompletionCancellation | None = None,
    *,
    private: bool = False,
    deadline: float | None = None,
):
    pending: asyncio.Task | None = None
    completed = False
    try:
        while True:
            if await request.is_disconnected():
                return
            if cancellation is not None and cancellation.is_cancelled():
                return
            if deadline is not None and time.perf_counter() >= deadline:
                raise RuntimeError("Research generation exceeded its time budget. Try a shorter question.")
            with chat_privacy.retention(private):
                pending = asyncio.create_task(asyncio.to_thread(_next_event, events))
            while True:
                done, _ = await asyncio.wait({pending}, timeout=0.1)
                # A stopped socket can finish this read with an exception or
                # buffered text. Neither belongs to the cancelled answer.
                if cancellation is not None and cancellation.is_cancelled():
                    return
                if deadline is not None and time.perf_counter() >= deadline:
                    raise RuntimeError("Research generation exceeded its time budget. Try a shorter question.")
                if done:
                    event = pending.result()
                    pending = None
                    break
                if await request.is_disconnected():
                    return
            if event is _END_OF_EVENTS:
                completed = True
                return
            yield event
    finally:
        if cancellation is not None and not completed:
            cancellation.abort()
        close = getattr(events, "close", None)
        if close is not None:
            if pending is None:
                close()
            else:
                # A Python generator cannot be closed while next() is running
                # in another thread. Close it once that read has unwound.
                def close_after_read(task: asyncio.Task) -> None:
                    if not task.cancelled():
                        task.exception()
                    close()

                pending.add_done_callback(close_after_read)


def _next_event(events: Iterator[tuple[str, str]]):
    try:
        return next(events)
    except StopIteration:
        return _END_OF_EVENTS
