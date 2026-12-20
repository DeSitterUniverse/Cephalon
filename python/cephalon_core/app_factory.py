import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import storage
from .config import Settings, settings
from .events import EventBus
from .local_api import LocalAuthorization, validated_token
from .runtime import ModelRuntime
from .routes import router
from .services.jobs import JobManager
from .services import embedding_runtime, index_publication, ingestion, managed_chat, reranker_runtime, retrieval
from .services.memory_jobs import MemoryJobManager
from .services.collection_review import ReviewManager


def load_architecture_context() -> str:
    try:
        if getattr(sys, "frozen", False):
            base_dir = sys._MEIPASS
        else:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        target = os.path.join(base_dir, "AI_SYSTEM_AWARENESS.md")
        with open(target, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"[Error loading internal architecture specs: {e}]"


def create_app(app_settings: Settings | None = None, *, api_token: str | None = None) -> FastAPI:
    active_settings = app_settings or settings

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        os.makedirs(active_settings.data_dir, exist_ok=True)
        os.makedirs(active_settings.model_dir, exist_ok=True)
        app.state.settings = active_settings
        app.state.architecture_context = load_architecture_context()
        app.state.llm = None
        app.state.model_runtime = ModelRuntime()
        app.state.active_model_name = None
        app.state.active_context_tokens = None
        app.state.active_model_context_tokens = None
        app.state.last_model_load_error = None
        app.state.last_model_error = None
        app.state.active_queries = {}
        app.state.sqlite = storage.connect_sqlite(active_settings)
        app.state.llama_server_settings = storage.get_llama_server_settings(app.state.sqlite, active_settings)
        app.state.lance = storage.connect_lance(active_settings)
        app.state.publication_recovery = index_publication.recover(app.state)
        app.state.startup_error = None
        embedding_runtime.start(app.state)
        reranker_runtime.start(app.state)
        app.state.retrieval_index = retrieval.ensure_retrieval_index(app.state)
        try:
            app.state.index_staleness = ingestion.refresh_document_staleness(app.state)
            app.state.reindex_required = bool(app.state.index_staleness.get("stale_document_count"))
        except Exception as exc:
            app.state.index_staleness = {"error": str(exc)}
            app.state.reindex_required = True
        app.state.event_bus = EventBus(app.state.sqlite)
        app.state.job_manager = JobManager(app.state, app.state.event_bus)
        await app.state.job_manager.start()
        app.state.memory_jobs = MemoryJobManager(app.state)
        await app.state.memory_jobs.start()
        app.state.review_manager = ReviewManager(app.state)
        await app.state.review_manager.start()
        try:
            yield
        finally:
            await app.state.review_manager.stop()
            await app.state.memory_jobs.stop()
            await app.state.job_manager.stop()
            managed_chat.stop(app.state)
            reranker_runtime.stop(app.state)
            embedding_runtime.stop(app.state)
            app.state.sqlite.close()

    app = FastAPI(lifespan=lifespan, title="Cephalon API")

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # The default 422 response includes the rejected input, sometimes the
        # entire settings body. Never reflect credentials back to the desktop.
        if request.method == "PUT" and request.url.path.rstrip("/") == "/models/server":
            return JSONResponse(status_code=422, content={
                "detail": "Check the server address, provider, model ID, context limit and credential.",
            })
        return await request_validation_exception_handler(request, exc)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins,
        allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )
    # Explicit settings support trusted in-process evaluation without a socket.
    # All production entry points use a session token even when none was supplied.
    if api_token is not None or app_settings is None:
        app.add_middleware(LocalAuthorization, token=validated_token(api_token))
    app.include_router(router)
    return app


app = create_app(api_token=os.environ.pop("CEPHALON_API_TOKEN", None))
