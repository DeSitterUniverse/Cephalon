"""The evaluation API must never invent evidence for a captured response."""

from fastapi.testclient import TestClient

from cephalon_core.app_factory import create_app
from cephalon_core.config import Settings


def test_offline_answer_scoring_does_not_substitute_fresh_retrieval(tmp_path, monkeypatch):
    monkeypatch.setenv("CEPHALON_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CEPHALON_MODEL_DIR", str(tmp_path / "models"))
    with TestClient(create_app(Settings())) as client:
        response = client.post("/eval/runs", json={
            "evals": [{"id": "one", "question": "Who?", "expected_doc_ids": ["gold"]}],
            "answers": {"one": "Anne [[src:S1]]"},
        })
        assert response.status_code == 200
        aggregate = response.json()["aggregate"]
        assert aggregate["citation_source_recall"] == 0
        assert aggregate["invalid_citation_rate"] == 1
        assert client.post("/eval/runs", json={
            "evals": [{"id": "live", "question": "Who?"}],
        }).status_code == 503
