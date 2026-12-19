"""Use small local stand-ins to test the Qwen installer without downloading weights."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import build_release
from scripts import setup_retrieval_models as installer


PAYLOAD = b"GGUF synthetic Qwen fixture"
CHECKSUM = hashlib.sha256(PAYLOAD).hexdigest()


@pytest.fixture
def install(tmp_path, monkeypatch):
    destination = tmp_path / "model root" / "qwen3.5-4b-q5_k_m"
    monkeypatch.setattr(installer.settings, "chat_model_dir", str(destination))
    monkeypatch.setattr(installer, "CHAT_GGUF_BYTES", len(PAYLOAD))
    monkeypatch.setattr(installer, "CHAT_GGUF_SHA256", CHECKSUM)
    monkeypatch.setattr(installer, "hf_hub_download", lambda *_a, **_kw: pytest.fail("Unexpected network request"))

    def run(*options):
        monkeypatch.setattr(sys, "argv", ["setup_retrieval_models.py", "qwen", *map(str, options)])
        installer.main()

    return run, destination


def test_local_install_respects_default_model_dir_and_rechecks_bytes_without_rewriting(install, tmp_path, monkeypatch):
    run, destination = install
    source = tmp_path / "existing file.gguf"
    source.write_bytes(PAYLOAD)
    run("--from-file", source)
    model = destination / installer.CHAT_MODEL_FILE
    manifest = destination / installer.MANIFEST_FILE
    assert source.read_bytes() == model.read_bytes() == PAYLOAD and not source.samefile(model)
    metadata = json.loads(manifest.read_bytes())
    assert metadata["model_id"] == installer.CHAT_MODEL_NAME
    assert metadata["repo"] == metadata["gguf_repo"] == installer.CHAT_GGUF_REPO
    assert metadata["revision"] == metadata["gguf_revision"] == installer.CHAT_GGUF_REVISION
    assert metadata["files"] == {installer.CHAT_MODEL_FILE: CHECKSUM}
    assert metadata["size_bytes"] == len(PAYLOAD)
    with monkeypatch.context() as patch:
        patch.setattr(installer.os, "replace", lambda *_a: pytest.fail("Valid install was rewritten"))
        patch.setattr(installer.shutil, "disk_usage", lambda *_a: pytest.fail("Unnecessary staging space check"))
        run()
    # Equal size alone is insufficient. A fresh copy can repair a corrupted target.
    model.write_bytes(b"x" * len(PAYLOAD))
    run("--from-file", source)
    assert model.read_bytes() == PAYLOAD


def test_pinned_download_stages_on_destination_volume_and_can_recover_missing_manifest(install, tmp_path, monkeypatch):
    run, default = install
    destination = tmp_path / "custom"
    model = destination / installer.CHAT_MODEL_FILE
    manifest = destination / installer.MANIFEST_FILE

    def download(repo, name, *, revision, local_dir):
        assert repo == installer.CHAT_GGUF_REPO and revision == installer.CHAT_GGUF_REVISION
        assert name == installer.CHAT_MODEL_FILE
        assert Path(local_dir).parent == destination and not model.exists() and not manifest.exists()
        staged = Path(local_dir) / name
        staged.write_bytes(PAYLOAD)
        return str(staged)

    with monkeypatch.context() as patch:
        patch.setattr(installer, "hf_hub_download", download)
        run("--model-dir", destination)
    assert not default.exists()
    assert model.read_bytes() == PAYLOAD and set(destination.iterdir()) == {model, manifest}
    expected = manifest.read_bytes()
    manifest.unlink()
    run("--model-dir", destination)
    assert manifest.read_bytes() == expected


@pytest.mark.parametrize(("payload", "error"), [(b"partial", "bytes"), (b"x" * len(PAYLOAD), "SHA-256")])
def test_wrong_local_size_or_hash_preserves_prior_files(install, tmp_path, payload, error):
    run, destination = install
    destination.mkdir(parents=True)
    model = destination / installer.CHAT_MODEL_FILE
    manifest = destination / installer.MANIFEST_FILE
    model.write_bytes(b"previous model")
    manifest.write_bytes(b"{}")
    source = tmp_path / "candidate.gguf"
    source.write_bytes(payload)
    with pytest.raises(RuntimeError, match=error):
        run("--from-file", source)
    assert model.read_bytes() == b"previous model" and manifest.read_bytes() == b"{}"
    assert set(destination.iterdir()) == {model, manifest}


def test_download_failure_or_tampering_leaves_nothing_published(install, monkeypatch):
    run, destination = install

    def interrupted(_repo, filename, *, local_dir, **_kwargs):
        (Path(local_dir) / filename).write_bytes(b"partial")
        raise OSError("Transfer interrupted")

    monkeypatch.setattr(installer, "hf_hub_download", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        run()
    assert not list(destination.iterdir())

    def wrong_hash(_repo, filename, *, local_dir, **_kwargs):
        path = Path(local_dir) / filename
        path.write_bytes(b"x" * len(PAYLOAD))
        return str(path)

    monkeypatch.setattr(installer, "hf_hub_download", wrong_hash)
    with pytest.raises(RuntimeError, match="SHA-256"):
        run()
    assert not list(destination.iterdir())


def test_rejects_insufficient_space_or_unrelated_manifest_before_downloading(install, monkeypatch):
    run, destination = install
    monkeypatch.setattr(installer.shutil, "disk_usage", lambda path: SimpleNamespace(free=1))
    with pytest.raises(RuntimeError, match="Insufficient free space"):
        run()
    assert not list(destination.iterdir())
    manifest = destination / installer.MANIFEST_FILE
    manifest.write_text('{"model_id":"other"}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="different model"):
        run()
    assert json.loads(manifest.read_bytes()) == {"model_id": "other"}


def test_portable_release_can_use_local_command_without_hub_or_backend_dependencies(tmp_path):
    package = tmp_path / "portable"
    build_release.include_setup_tools(package)
    env = {**os.environ, "CEPHALON_MODEL_DIR": str(tmp_path / "models")}
    command = [sys.executable, "-I", "-S", "scripts/setup_retrieval_models.py", "qwen", "--help"]
    result = subprocess.run(command, cwd=package, capture_output=True, text=True, check=True, env=env)
    assert "--from-file" in result.stdout and "--model-dir" in result.stdout
    assert "qwen3.5-4b-q5_k_m" in "".join(result.stdout.split())
    assert not (tmp_path / "models").exists()
    invalid = tmp_path / "truncated.gguf"
    invalid.write_bytes(PAYLOAD)
    result = subprocess.run(
        [*command[:-1], "--from-file", str(invalid)], cwd=package, capture_output=True, text=True, env=env,
    )
    assert result.returncode != 0
    assert "Expected a local" in result.stderr and "Traceback" not in result.stderr
    assert not list((tmp_path / "models").rglob("*.gguf"))


def test_shared_runtime_command_defaults_to_configured_data_directory(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(installer.settings, "data_dir", str(tmp_path / "data"))
    monkeypatch.setattr(installer, "setup_llama", lambda args: calls.append(args.runtime_dir))
    monkeypatch.setattr(sys, "argv", ["setup_retrieval_models.py", "llama"])
    installer.main()
    monkeypatch.setattr(sys, "argv", ["setup_retrieval_models.py", "llama", "--runtime-dir", str(tmp_path / "override")])
    installer.main()
    assert calls == [
        tmp_path / "data" / "runtimes" / f"llama-{installer.EMBEDDING_LLAMA_RELEASE}-vulkan",
        tmp_path / "override",
    ]
