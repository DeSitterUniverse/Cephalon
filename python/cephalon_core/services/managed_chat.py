"""Lifecycle of Cephalon's optional, on-demand Qwen llama.cpp process."""

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request

from ..config import (
    CHAT_CONTEXT_TOKENS, CHAT_GGUF_BYTES, CHAT_GGUF_REVISION, CHAT_GGUF_SHA256, CHAT_MODEL_FILE, CHAT_MODEL_NAME,
)
from ..schemas import LlamaServerSettings
from .inference_http import urlopen


def defaults(settings) -> LlamaServerSettings:
    return LlamaServerSettings(
        managed=True, model_name=CHAT_MODEL_NAME, context_tokens=CHAT_CONTEXT_TOKENS,
        server_url=f"http://127.0.0.1:{settings.chat_port}",
    )


def _model_path(settings) -> Path:
    return Path(settings.chat_model_dir) / CHAT_MODEL_FILE


def _installed(settings) -> bool:
    try:
        return _model_path(settings).stat().st_size == CHAT_GGUF_BYTES
    except OSError:
        return False


@lru_cache(maxsize=2)
def _digest(path: Path, modified_ns: int, size: int) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify(settings) -> None:
    path = _model_path(settings)
    manifest = path.parent / "cephalon-model-manifest.json"
    if not _installed(settings) or not manifest.is_file():
        raise RuntimeError("Install the default model with python scripts/setup_retrieval_models.py qwen.")
    artifact = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(artifact, dict) or artifact.get("gguf_revision") != CHAT_GGUF_REVISION:
        raise RuntimeError("Qwen manifest does not identify the pinned model. Run setup again.")
    stat = path.stat()
    if _digest(path, stat.st_mtime_ns, stat.st_size) != CHAT_GGUF_SHA256:
        raise RuntimeError("Qwen model checksum mismatch. Reinstall Qwen before connecting.")
    if not Path(settings.embedder_llama_server_bin).is_file():
        raise RuntimeError("Install the pinned llama.cpp runtime with scripts/setup_retrieval_models.py llama.")


def running(state) -> bool:
    process = getattr(state, "chat_process", None)
    return process is not None and process.poll() is None


def headers(state) -> dict[str, str]:
    if not running(state):
        raise RuntimeError("Start Qwen in Settings before asking a question.")
    return {"Authorization": f"Bearer {state.chat_key}"}


def status(state) -> dict:
    installed = _installed(state.settings)
    runtime = Path(state.settings.embedder_llama_server_bin).is_file()
    if not installed or not runtime:
        phase = "missing"
    elif getattr(state, "chat_starting", False):
        phase = "starting"
    elif running(state):
        phase = "ok"
    elif getattr(state, "chat_process", None) is not None or getattr(state, "last_model_load_error", None):
        phase = "error"
    else:
        phase = "stopped"
    return {"model_installed": installed, "runtime_installed": runtime, "server_status": phase}


def command(settings) -> list[str]:
    return [
        settings.embedder_llama_server_bin, "--model", str(_model_path(settings)),
        "--alias", CHAT_MODEL_NAME, "--host", "127.0.0.1", "--port", str(settings.chat_port),
        "--ctx-size", str(CHAT_CONTEXT_TOKENS), "--parallel", "1",
        "--threads", "4", "--batch-size", "256", "--ubatch-size", "128",
        "--fit", "on", "--fit-target", "2048", "--flash-attn", "on",
        "--reasoning", "off", "--no-webui", "--no-context-shift",
        "--cache-ram", "0", "--no-cache-prompt",
    ]


def start(state) -> None:
    """Called under the model lock. Never attach to a service occupying the port."""
    if running(state):
        return
    settings = state.settings
    state.chat_starting = True
    try:
        verify(settings)
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", settings.chat_port))
            except OSError as exc:
                raise RuntimeError(
                    f"Port {settings.chat_port} is busy. Choose External server to use an existing service."
                ) from exc
        environment = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "CEPHALON_"))}
        # A crashed child may leave a counter that holds its old authorization.
        state._prompt_token_counter = None
        state.chat_key = secrets.token_hex(32)
        environment["LLAMA_API_KEY"] = state.chat_key
        process = subprocess.Popen(
            command(settings), env=environment, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        state.chat_process = process
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"Qwen exited during startup (code {process.returncode}). Check available memory and runtime.")
            try:
                request = Request(f"{defaults(settings).server_url}/props", headers=headers(state))
                with urlopen(request, timeout=2) as response:
                    props = json.load(response)
                loaded_path = props.get("model_path") if isinstance(props, dict) else None
                if not isinstance(loaded_path, str) or Path(loaded_path).resolve() != _model_path(settings).resolve():
                    raise RuntimeError("The chat server loaded an unexpected model.")
                return
            except (URLError, TimeoutError, ConnectionError):
                time.sleep(0.25)
        raise RuntimeError("Qwen did not become ready within 120 seconds.")
    except (RuntimeError, OSError, ValueError) as exc:
        stop(state)
        state.last_model_load_error = str(exc)
        raise RuntimeError(str(exc)) from exc
    finally:
        state.chat_starting = False


def stop(state) -> None:
    process = getattr(state, "chat_process", None)
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
    state.chat_process = None
    state.chat_key = None
    state._prompt_token_counter = None
