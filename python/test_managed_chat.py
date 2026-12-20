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

    monkeypatch.setattr(managed_chat, "verify", lambda *_: None)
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


def test_local_specialist_is_opt_in_persistent_and_cannot_reuse_qwen(settings):
    with TestClient(create_app(settings)) as client:
        state = client.app.state
        stopped = []
        state.chat_process = SimpleNamespace(
            poll=lambda: None, terminate=lambda: stopped.append("terminated"), wait=lambda timeout: None,
        )
        state.chat_key = "temporary"
        state.active_model_name = CHAT_MODEL_NAME
        selected = {"managed": True, "managed_model": "astabrief", "server_url": "https://remote.invalid"}
        state.active_queries["reading"] = object()
        assert client.put("/models/server", json=selected).status_code == 409
        assert not stopped
        state.active_queries.clear()
        result = client.put("/models/server", json=selected).raise_for_status().json()
        assert result == managed_chat.defaults(settings, "astabrief").model_dump()
        assert result["server_url"] == "http://127.0.0.1:28666"
        assert state.active_model_name is None and state.chat_key is None
        assert stopped == ["terminated"] and not managed_chat.running(state)
        missing = client.post("/models/load", json={})
        assert missing.status_code == 503 and "setup_retrieval_models.py astabrief" in missing.json()["detail"]
    with TestClient(create_app(settings)) as client:
        assert client.get("/models/server").json() == result
        info = client.get("/models").json()
        assert info["llama_backend"]["provider"] == "managed_astabrief"
        assert info["models"] == ["AstaBrief 8B Q4_K_M"]
        assert client.put("/models/server", json={"managed_model": "astabrief"}).status_code == 422
        assert client.put("/models/server", json={"managed": True, "managed_model": "other"}).status_code == 422
        reset = client.put("/models/server", json={"managed": True})
        assert reset.json() == managed_chat.defaults(settings).model_dump()


def test_vision_projector_is_loaded_only_when_selected(settings):
    with TestClient(create_app(settings)) as client:
        selected = client.put("/models/server", json={"managed": True, "managed_model": "qwen_vision"})
        assert selected.raise_for_status().json()["model_name"] == CHAT_MODEL_NAME + " + Vision"
        assert not client.get("/health").json()["local_vision"]["configured"]
        missing = client.post("/models/load", json={})
        assert missing.status_code == 503 and "setup_retrieval_models.py qwen-vision" in missing.json()["detail"]
        args = managed_chat.command(settings, "qwen_vision")
        assert args[args.index("--mmproj") + 1].endswith("mmproj-F16.gguf")
        assert "--mmproj" not in managed_chat.command(settings)
        assert "--mmproj" not in managed_chat.command(settings, "astabrief")


def test_stale_managed_selection_cannot_label_a_new_models_answer(settings, monkeypatch):
    from fastapi import HTTPException

    config = managed_chat.defaults(settings, "astabrief")
    state = SimpleNamespace(settings=settings, llama_server_settings=config, active_model_name=config.model_name)
    monkeypatch.setattr(models, "_server_request", lambda *_: pytest.fail("stale client contacted the model"))
    with pytest.raises(HTTPException) as error:
        models.ensure_server_connected(state, CHAT_MODEL_NAME)
    assert error.value.status_code == 409
