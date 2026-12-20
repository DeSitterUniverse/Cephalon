"""The same authorization boundary protects streams and ordinary requests."""
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest
from pydantic import ValidationError

from cephalon_core.app_factory import create_app
from cephalon_core.config import Settings
from cephalon_core.schemas import LlamaServerSettings
from cephalon_core.services import models


def test_api_auth_covers_streams_and_non_streaming_routes(tmp_path, monkeypatch):
    monkeypatch.setenv("CEPHALON_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CEPHALON_MODEL_DIR", str(tmp_path / "models"))
    token = "x" * 64
    with TestClient(create_app(Settings(), api_token=token)) as client:
        assert client.get("/identity").json()["service"] == "cephalon"
        for path in ("/documents", "/events", "/health", "/conversations", "/openapi.json"):
            response = client.get(path, headers={"Authorization": "Bearer wrong"})
            assert response.status_code == 401
            assert token not in response.text
        assert client.post("/query", json={}).status_code == 401
        client.headers["Authorization"] = f"Bearer {token}"
        assert client.get("/conversations").status_code == 200
        remote = {"server_url": "https://remote.example.test:8080"}
        assert client.put("/models/server", json=remote).status_code == 422
        assert client.get("/models/server").json()["server_url"] != remote["server_url"]
        assert client.put("/models/server", json={**remote, "allow_remote": True}).status_code == 200


@pytest.mark.parametrize("value", [
    "http://name:password@localhost:8080", "http://localhost:8080/?q=x", "http://localhost:0",
    "file:///tmp/log", "http://bad host", "https://localhost#fragment",
])
def test_server_rejects_ambiguous_addresses(value):
    with pytest.raises(ValidationError):
        LlamaServerSettings(server_url=value)


def test_saved_remote_settings_require_consent_before_probe(monkeypatch):
    state = SimpleNamespace(llama_server_settings=LlamaServerSettings(server_url="https://remote.example.test"))
    monkeypatch.setattr(models, "urlopen", lambda *_args, **_kwargs: pytest.fail("unapproved probe"))
    assert models.llama_backend_info(state, probe=True)["server_available"] is False
    for address in ("http://[::1]:8000", "http://localhost:8000", "http://127.0.0.1:8000"):
        assert LlamaServerSettings(server_url=address).local
