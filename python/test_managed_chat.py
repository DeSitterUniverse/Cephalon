"""Default model selection, ownership and real HTTP behavior without a model download."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from cephalon_core import storage
from cephalon_core.app_factory import create_app
from cephalon_core.config import CHAT_MODEL_NAME, Settings
from cephalon_core.schemas import LlamaServerSettings
from cephalon_core.services import managed_chat, models


@pytest.fixture
def settings(tmp_path, monkeypatch):
    for name in ("DATA", "MODEL", "METRICS"):
        monkeypatch.setenv(f"CEPHALON_{name}_DIR", str(tmp_path / name))
    monkeypatch.delenv("CEPHALON_LLAMA_SERVER_URL", raising=False)
    monkeypatch.delenv("CEPHALON_LLAMA_SERVER_MODEL", raising=False)
    monkeypatch.setenv("CEPHALON_CHAT_PORT", "28666")
    return Settings()


def test_main_model_opens_without_launching_or_downloading(settings):
    with TestClient(create_app(settings)) as client:
        current = client.get("/models/server").json()
        assert current["managed"] and current["model_name"] == CHAT_MODEL_NAME
        assert current["server_url"] == "http://127.0.0.1:28666"
        assert current["context_tokens"] == 8192
        available = client.get("/models").json()
        assert available["models"] == [CHAT_MODEL_NAME]
        assert available["llama_backend"]["server_status"] == "missing"
        assert not managed_chat.running(client.app.state)
        failed = client.post("/models/load", json={})
        assert failed.status_code == 503
        assert "setup_retrieval_models.py qwen" in failed.json()["detail"]
        assert not managed_chat.running(client.app.state)


def test_external_is_an_explicit_persistent_alternative(settings):
    with TestClient(create_app(settings)) as client:
        external = {"managed": False, "server_url": "http://localhost:1", "model_name": "Other"}
        assert client.put("/models/server", json=external).json()["model_name"] == "Other"
    with TestClient(create_app(settings)) as client:
        assert not client.get("/models/server").json()["managed"]
        assert client.post("/models/unload").status_code == 409
        saved = client.put("/models/server", json={"managed": True, "server_url": "https://other.invalid"})
        assert saved.json() == managed_chat.defaults(settings).model_dump()


def test_stop_is_idle_only_and_preserves_the_default_model(settings):
    with TestClient(create_app(settings)) as client:
        state = client.app.state
        state.active_model_name = CHAT_MODEL_NAME
        state.active_context_tokens = 8192
        state.active_queries["turn"] = object()
        assert client.post("/models/unload").status_code == 409
        assert state.active_model_name == CHAT_MODEL_NAME
        state.active_queries.clear()
        assert client.post("/models/unload").json() == {"status": "stopped"}
        assert state.active_model_name is None and state.active_context_tokens is None
        assert client.get("/models/server").json()["managed"]


def test_preexisting_local_label_does_not_hide_default(settings):
    conn = storage.connect_sqlite(settings)
    try:
        storage.execute(conn, """INSERT INTO app_settings (key, value)
            VALUES ('llama_server', '{"model_name":"Old setting"}')""")
        assert storage.get_llama_server_settings(conn, settings).managed
    finally:
        conn.close()


def test_occupied_port_does_not_adopt_or_terminate_another_server(settings, monkeypatch):
    import socket

    monkeypatch.setattr(managed_chat, "verify", lambda _: None)
    state = SimpleNamespace(settings=settings)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        settings.chat_port = listener.getsockname()[1]
        with pytest.raises(RuntimeError, match="busy"):
            managed_chat.start(state)
        assert not managed_chat.running(state)
        with socket.create_connection(listener.getsockname(), timeout=1):
            pass


def test_external_server_slot_caps_user_override(settings, monkeypatch):
    state = SimpleNamespace(settings=settings, llama_server_settings=LlamaServerSettings(context_tokens=32768))
    props = {"model_alias": "a.b", "default_generation_settings": {"n_ctx": 4096}}
    monkeypatch.setattr(models, "_server_request", lambda _, path: props if path == "/props" else {"status": "ok"})
    models.load_llm(state)
    models.ensure_server_connected(state)
    assert state.active_model_name == "a.b"
    assert state.active_context_tokens == state.active_model_context_tokens == 4096
    assert models.server_headers(state, state.llama_server_settings) == {}
