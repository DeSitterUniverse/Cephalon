import json
from contextlib import nullcontext
from http.client import HTTPException as HTTPProtocolError
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request

from fastapi import HTTPException

from ..schemas import LlamaServerSettings
from . import managed_chat
from .inference_http import urlopen


SERVER_LOADING_STATUSES = {"loading", "starting", "initializing", "busy"}
MAX_MODEL_CATALOG_BYTES = 4 * 1024 * 1024


def server_settings(app_state) -> LlamaServerSettings:
    configured = getattr(app_state, "llama_server_settings", None)
    if configured is not None:
        return configured
    settings = getattr(app_state, "settings", None)
    if settings is not None:
        return LlamaServerSettings(
            server_url=settings.llama_server_url,
            model_name=settings.llama_server_model,
            context_tokens=settings.llama_server_context_tokens,
        )
    return LlamaServerSettings()


def approved_server(app_state) -> LlamaServerSettings:
    config = server_settings(app_state)
    if not config.local and not config.allow_remote:
        raise RuntimeError("Confirm the remote chat server in Settings before connecting.")
    return config


def server_headers(app_state, config: LlamaServerSettings) -> dict[str, str]:
    if config.cloud:
        if not config.api_key:
            raise RuntimeError("Enter the API key in Chat model settings for this session.")
        return {"Authorization": f"Bearer {config.api_key.get_secret_value()}"}
    return managed_chat.headers(app_state) if config.managed else {}


def cloud_error(status: int) -> str:
    # Remote responses can reflect credentials, excerpts and third-party HTML.
    # Only the numeric status is safe to send to the UI or persist in a trace.
    advice = {
        400: "Check the model, context limit and Chat Completions support.",
        401: "Enter a valid API key in Chat model settings.",
        403: "Check API key permissions and access to the selected model.",
        404: "Check the API base URL and model ID.",
        429: "Check the provider's quota or wait before trying again.",
    }.get(status, "Check the service or try again later.")
    return f"Cloud API returned HTTP {status}. {advice}"


def _connect_cloud(app_state) -> None:
    """An explicit, prompt-free probe. Never generate a billable test answer."""
    config = approved_server(app_state)
    request = Request(f"{config.api_base}/models", headers=server_headers(app_state, config))
    try:
        with urlopen(request, timeout=10) as response:
            body = response.read(MAX_MODEL_CATALOG_BYTES + 1)
            if len(body) > MAX_MODEL_CATALOG_BYTES:
                raise RuntimeError("Cloud API model list exceeded 4 MiB.")
            catalog = json.loads(body)
    except HTTPError as exc:
        exc.close()
        raise RuntimeError(cloud_error(exc.code)) from None
    except (OSError, HTTPProtocolError):
        raise RuntimeError("Could not reach the cloud API. Check the network and server address.") from None
    except ValueError:
        raise RuntimeError("Expected a JSON model list. Check the API base URL.") from None
    entries = catalog.get("data") if isinstance(catalog, dict) else None
    if not isinstance(entries, list):
        raise RuntimeError("The API must return an OpenAI-compatible model list from /models.")
    if not any(isinstance(entry, dict) and entry.get("id") == config.model_name for entry in entries):
        raise RuntimeError("The selected model ID was absent from the API model list. Check spelling and access.")


def _server_request(app_state, path: str, *, timeout: float = 2.0) -> dict:
    config = approved_server(app_state)
    request = Request(f"{config.server_url}{path}", headers=server_headers(app_state, config), method="GET")
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()[:500]
        message = f"llama.cpp server returned HTTP {exc.code}."
        if detail:
            message = f"{message} {detail}"
        raise RuntimeError(message) from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach llama.cpp server at {config.server_url}: {exc.reason}") from exc
    except OSError as exc:
        raise RuntimeError(f"Could not reach llama.cpp server at {config.server_url}: {exc}") from exc
    try:
        parsed = json.loads(body) if body else {}
    except json.JSONDecodeError:
        parsed = {}
    return parsed if isinstance(parsed, dict) else {}


def _model_properties(app_state) -> tuple[str, int | None]:
    configured = server_settings(app_state).model_name
    try:
        props = _server_request(app_state, "/props")
    except RuntimeError:
        return configured, None
    defaults = props.get("default_generation_settings") or {}
    window = defaults.get("n_ctx") or props.get("n_ctx")
    if type(window) is not int or window < 1:
        window = None
    for key in ("model_alias", "model_name", "model", "model_path"):
        value = props.get(key)
        if isinstance(value, str) and value.strip():
            return (Path(value).stem if key == "model_path" else value.strip()), window
    return configured, window


def _clear_active_model(app_state) -> None:
    app_state.active_model_name = None
    app_state.active_context_tokens = None
    app_state.active_model_context_tokens = None


def reset_connection(app_state) -> None:
    """Drop state tied to the previous process or destination."""
    _clear_active_model(app_state)
    app_state.last_model_load_error = None
    app_state.last_model_error = None
    app_state._prompt_token_counter = None


def mark_model_error(app_state, message: str, *, disconnect: bool = False) -> None:
    """Record a model/runtime error without hiding it from the UI.

    Transport failures invalidate the client-side connection. Inference HTTP
    errors and output validation failures do not necessarily mean the server
    is gone, so callers can keep the model connected while showing the error.
    """

    clean = str(message or "Model request failed.").strip()[:1000]
    app_state.last_model_error = clean
    if disconnect:
        _clear_active_model(app_state)
        app_state.last_model_load_error = clean


def clear_model_error(app_state) -> None:
    app_state.last_model_error = None


def _connection_status(
    app_state,
    server_available: bool | None,
    server_status: str = "",
) -> str:
    if server_available is False:
        return "offline"
    normalized_status = server_status.strip().lower()
    if normalized_status in SERVER_LOADING_STATUSES:
        return "connecting"
    if getattr(app_state, "active_model_name", None):
        return "connected"
    if server_available is True:
        return "connecting"
    return "offline"


def llama_backend_info(app_state, *, probe: bool = False) -> dict:
    config = server_settings(app_state)
    info = {
        "provider": f"managed_{config.managed_model}" if config.managed else "external_llama_server",
        "managed": config.managed,
        "backend_label": f"Local {config.model_name}" if config.managed else "External llama.cpp server",
        "server_url": config.server_url,
        "model_name": config.model_name,
        "server_available": None,
        "server_status": None,
        "connection_status": _connection_status(app_state, None),
        "server_error": None,
        "vulkan_available": None,
        "vulkan_required": False,
        "gpu_backend_available": None,
    }
    if config.cloud:
        # Status polling should never contact a provider. The user explicitly
        # connects once, even when the address was saved on a previous run.
        connected = bool(getattr(app_state, "active_model_name", None))
        info.update(
            provider=config.api_format,
            backend_label="OpenAI" if config.api_format == "openai" else "OpenAI-compatible API",
            api_key_set=bool(config.api_key),
            server_available=True if connected else None,
            server_status="ok" if connected else "offline",
            server_error=getattr(app_state, "last_model_load_error", None),
        )
        return info
    if config.managed:
        info.update(managed_chat.status(app_state))
        if info["server_status"] != "ok":
            info["server_available"] = False
            info["connection_status"] = "connecting" if info["server_status"] == "starting" else "offline"
            info["server_error"] = getattr(app_state, "last_model_load_error", None)
            return info
    if probe:
        try:
            health = _server_request(app_state, "/health")
            info["server_available"] = True
            info["server_status"] = str(health.get("status") or "")
            info["loaded_model_name"] = _model_properties(app_state)[0]
        except RuntimeError as exc:
            info["server_available"] = False
            info["server_error"] = str(exc)
    info["connection_status"] = _connection_status(
        app_state,
        info["server_available"],
        str(info.get("server_status") or ""),
    )
    return info


def python_runtime_info() -> dict:
    import sys

    return {"executable": sys.executable, "version": sys.version, "prefix": sys.prefix, "base_prefix": getattr(sys, "base_prefix", sys.prefix)}


def model_inventory(app_state) -> dict:
    config = server_settings(app_state)
    return {"chat_models": [config.model_name], "chat_model_details": [], "auxiliary_gguf": []}


def ensure_server_connected(app_state, requested_model: str = "") -> None:
    config = server_settings(app_state)
    if (config.cloud or config.managed) and requested_model and requested_model != config.model_name:
        raise HTTPException(status_code=409, detail="The selected model changed. Refresh before sending.")
    if config.cloud:
        if not config.api_key or getattr(app_state, "active_model_name", None) != config.model_name:
            raise HTTPException(status_code=409, detail="Connect the cloud API in Chat model settings first.")
        return
    try:
        _server_request(app_state, "/health")
    except RuntimeError as exc:
        mark_model_error(app_state, str(exc), disconnect=True)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    active = getattr(app_state, "active_model_name", None)
    if not active:
        detail = f"Start {config.model_name} before querying." if config.managed else "Connect to the configured external llama.cpp server before querying."
        raise HTTPException(status_code=409, detail=detail)
    # The server owns model loading. The client label is only a connection
    # target, so a model path reported by llama.cpp must not invalidate chat.
    if config.context_tokens and not getattr(app_state, "active_context_tokens", None):
        app_state.active_context_tokens = config.context_tokens


def load_llm(app_state, _model_name: str = "") -> None:
    runtime = getattr(app_state, "model_runtime", None)
    guard = runtime.exclusive() if runtime is not None else nullcontext()
    with guard:
        config = server_settings(app_state)
        if config.cloud and not config.api_key:
            raise HTTPException(status_code=409, detail="Enter the API key in Chat model settings for this session.")
        try:
            if config.managed:
                managed_chat.start(app_state)
            if config.cloud:
                _connect_cloud(app_state)
            else:
                _server_request(app_state, "/health")
        except RuntimeError as exc:
            mark_model_error(app_state, str(exc), disconnect=True)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        app_state.llm = None
        name, actual = (config.model_name, None) if config.cloud else _model_properties(app_state)
        app_state.active_model_name = config.model_name if config.managed else name
        limits = [limit for limit in (actual, config.context_tokens) if limit]
        app_state.active_context_tokens = min(limits) if limits else None
        app_state.active_model_context_tokens = actual or config.context_tokens
        app_state.last_model_load_error = None
        clear_model_error(app_state)
