"""Authenticated, version-bound PDF previews with a real PDFium subprocess."""

import hashlib
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import threading
import uuid

from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject
import pytest

from cephalon_core import storage
from cephalon_core.app_factory import create_app
from cephalon_core.config import Settings
from cephalon_core.services import local_vision, parser_worker, pdf_parser, pdf_preview


TOKEN = "preview-session-" + "a" * 32
AUTH = {"Authorization": f"Bearer {TOKEN}"}
GENERATION = "b" * 32
DOC_ID = str(uuid.uuid4())
ROUTE = f"/documents/{DOC_ID}/page-preview"
VISION_ROUTE = f"/documents/{DOC_ID}/read-region"


def make_pdf(path: Path, *, width=240, height=300, pages=2, rotation=0, cropped=False):
    writer = PdfWriter()
    for i in range(pages):
        page = writer.add_blank_page(width=width, height=height)
        if i == 0:
            continue
        if rotation:
            page.rotate(rotation)
        if cropped:
            page.cropbox.lower_left = (10, 20)
        # A black mark near the upper left in page coordinates. PDF drawing
        # commands use the opposite vertical direction from pdfplumber boxes.
        content = DecodedStreamObject()
        content.set_data(f"0 0 0 rg 40 {height - 44} 25 10 re f".encode())
        page.replace_contents(content)
    writer.write(path)


def register(db, path, *, generation=GENERATION):
    version = hashlib.sha256(path.read_bytes()).hexdigest()
    storage.execute(db, """
        INSERT INTO documents (id, path, content_hash, active_generation, status, type, chunk_count, stale_embedding)
        VALUES (?, ?, ?, ?, 'ready', 'file', 1, 0)
    """, (DOC_ID, str(path), version, generation))
    storage.execute(db, "INSERT INTO chunks (id, doc_id, text) VALUES ('chunk', ?, 'hint')", (DOC_ID,))
    return {
        "document_version": version, "index_generation": generation, "page_number": 2,
        "bounding_box": [30, 30, 140, 54],
    }


@pytest.fixture
def reader(library_dirs):
    settings = Settings()
    app = create_app(settings, api_token=TOKEN)
    # Only the sidecar's authenticated document routes need to be exercised.
    app.state.sqlite = storage.connect_sqlite(settings)
    client = TestClient(app)
    try:
        yield client
    finally:
        client.close()
        app.state.sqlite.close()


@pytest.fixture
def citation(reader, tmp_path):
    path = tmp_path / "paper.PDF"
    make_pdf(path)
    return path, register(reader.app.state.sqlite, path)


@pytest.fixture
def inline_renderer(monkeypatch):
    # Exercise the same PDFium renderer for geometry and race cases. Full
    # preview, crop, malformed input and timeout tests keep the process boundary.
    def render(request, *, timeout, max_bytes):
        return pdf_preview.render_worker(request["path"], request["page_preview"], crop_only=request["crop_only"])

    monkeypatch.setattr(parser_worker, "run", render)


def test_authentic_highlight_is_translucent_and_uses_page_coordinates(reader, citation, tmp_path):
    _, body = citation
    [document] = reader.get("/documents", headers=AUTH).raise_for_status().json()["documents"]
    assert document["active_generation"] == body["index_generation"]
    assert reader.post(ROUTE, json=body).status_code == 401
    assert reader.post(ROUTE, json=body, headers={"Authorization": "Bearer wrong"}).status_code == 401
    files_before = set(tmp_path.rglob("*"))
    changes_before = reader.app.state.sqlite.total_changes
    result = reader.post(ROUTE, json=body, headers=AUTH)
    assert result.status_code == 200, result.text if not result.is_success else ""
    assert result.headers["content-type"] == "image/png"
    assert result.headers["cache-control"] == "no-store"
    assert result.headers["x-region-highlighted"] == "true"
    assert result.headers["x-region-bounds"] == "57,57,283,111"
    assert result.headers["x-page-count"] == "2"
    assert 0 < len(result.content) <= 8 * 1024 * 1024
    with Image.open(io.BytesIO(result.content)) as image:
        assert image.format == "PNG" and image.size == (480, 600)
        assert image.getpixel((90, 75))[0] < 90  # The black mark remains legible.
        red, green, blue = image.getpixel((160, 75))
        assert red > green > blue and blue > 160  # Light tint on white.
        assert image.getpixel((58, 75))[2] < 90  # Strong border outside the mark.
        assert image.getpixel((160, 525)) == (255, 255, 255)
    plain = reader.post(ROUTE, json={**body, "bounding_box": None, "page_number": 1}, headers=AUTH)
    assert plain.status_code == 200 and plain.headers["x-region-highlighted"] == "false"
    assert "x-region-bounds" not in plain.headers
    assert plain.headers["x-page-count"] == "2"
    with Image.open(io.BytesIO(plain.content)) as image:
        assert image.getpixel((90, 75)) == (255, 255, 255)
    assert reader.app.state.sqlite.total_changes == changes_before
    assert set(tmp_path.rglob("*")) == files_before


def test_large_page_is_scaled_with_matching_box_in_legacy_generation(reader, tmp_path, inline_renderer):
    path = tmp_path / "large.pdf"
    make_pdf(path, width=1200, height=2000)
    body = register(reader.app.state.sqlite, path, generation=None)
    wrong = {**body, "index_generation": GENERATION}
    assert reader.post(ROUTE, json=wrong, headers=AUTH).status_code == 409
    result = reader.post(ROUTE, json=body, headers=AUTH)
    assert result.status_code == 200 and result.headers["x-region-highlighted"] == "true"
    with Image.open(io.BytesIO(result.content)) as image:
        assert max(image.size) <= pdf_preview.MAX_EDGE <= 4096
        assert image.getpixel((int(45 * image.width / 1200), int(39 * image.height / 2000)))[0] < 90
        assert image.getpixel((int(100 * image.width / 1200), int(39 * image.height / 2000)))[2] < 240


@pytest.mark.parametrize("options", [{"rotation": 90}, {"cropped": True}])
def test_ambiguous_page_frame_returns_unmarked_page(reader, tmp_path, options, inline_renderer):
    path = tmp_path / "rotated.pdf"
    make_pdf(path, **options)
    body = register(reader.app.state.sqlite, path)
    result = reader.post(ROUTE, json=body, headers=AUTH)
    assert result.status_code == 200 and result.headers["x-region-highlighted"] == "false"
    with Image.open(io.BytesIO(result.content)) as image:
        assert all(r == g == b for _, (r, g, b) in image.getcolors(1024))


def test_version_generation_status_and_deletion_are_checked_before_launch(reader, citation, monkeypatch):
    _, body = citation
    monkeypatch.setattr(parser_worker, "run", lambda *_a, **_kw: pytest.fail("Ineligible PDF reached the worker"))
    for mismatch in ({"document_version": "c" * 64}, {"index_generation": None}, {"index_generation": "c" * 32}):
        assert reader.post(ROUTE, json={**body, **mismatch}, headers=AUTH).status_code == 409
    db = reader.app.state.sqlite
    for stale, status, count in [(1, "ready", 1), (0, "ingesting", 1), (0, "ready", 0)]:
        storage.execute(db, "UPDATE documents SET stale_embedding = ?, status = ?, chunk_count = ? WHERE id = ?",
                        (stale, status, count, DOC_ID))
        assert reader.post(ROUTE, json=body, headers=AUTH).status_code == 409
    storage.execute(db, "DELETE FROM documents WHERE id = ?", (DOC_ID,))
    assert reader.post(ROUTE, json=body, headers=AUTH).status_code == 409


def test_same_size_same_timestamp_edit_and_missing_pdf_are_conflicts(reader, citation):
    path, body = citation
    info = path.stat()
    path.write_bytes(path.read_bytes().replace(b"0 0 0 rg", b"0 1 0 rg"))
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    assert path.stat().st_size == info.st_size
    assert reader.post(ROUTE, json=body, headers=AUTH).status_code == 409
    path.unlink()
    assert reader.post(ROUTE, json=body, headers=AUTH).status_code == 409


@pytest.mark.parametrize("change", ["edit", "reindex", "delete"])
def test_conflict_after_render_never_leaks_old_preview(reader, citation, inline_renderer, monkeypatch, change):
    path, body = citation
    render = parser_worker.run

    def interleave(*args, **kwargs):
        response = render(*args, **kwargs)
        assert response.startswith(b"\x89PNG", pdf_preview._PREVIEW_HEADER.size)
        if change == "edit":
            path.write_bytes(path.read_bytes().replace(b"0 0 0 rg", b"1 0 0 rg"))
        elif change == "reindex":
            storage.execute(reader.app.state.sqlite, "UPDATE documents SET active_generation = ? WHERE id = ?",
                            ("e" * 32, DOC_ID))
        else:
            storage.execute(reader.app.state.sqlite, "DELETE FROM documents WHERE id = ?", (DOC_ID,))
        return response

    monkeypatch.setattr(parser_worker, "run", interleave)
    result = reader.post(ROUTE, json=body, headers=AUTH)
    assert result.status_code == 409 and b"PNG" not in result.content


@pytest.mark.parametrize("count", [0, 1, pdf_parser.MAX_PAGES + 1])
def test_snapshot_count_must_cover_the_requested_page(reader, citation, monkeypatch, count):
    _, body = citation
    invalid = pdf_preview._PREVIEW_HEADER.pack(count, 0, 0, 0, 0) + pdf_preview._PNG
    monkeypatch.setattr(parser_worker, "run", lambda *_a, **_kw: invalid)
    result = reader.post(ROUTE, json=body, headers=AUTH)
    assert result.status_code == 422 and "x-page-count" not in result.headers


def test_bad_coordinates_missing_generation_and_caller_paths_are_refused(reader, citation, inline_renderer):
    path, body = citation
    for invalid in (
        {"page_number": True}, {"page_number": 0}, {"page_number": 3}, {"page_number": pdf_parser.MAX_PAGES + 1},
        {"bounding_box": [-1, 0, 1, 1]}, {"bounding_box": [20, 10, 1, 30]}, {"bounding_box": [1, 2, 3]},
        {"bounding_box": [1, 1, 241, 20]}, {"bounding_box": ["1", 1, 2, 2]}, {"path": str(path)},
    ):
        assert reader.post(ROUTE, json={**body, **invalid}, headers=AUTH).status_code == 422, invalid
    body.pop("index_generation")
    assert reader.post(ROUTE, json=body, headers=AUTH).status_code == 422


@pytest.mark.parametrize("kind", ["too_wide", "too_many_pages", "invalid", "other_type"])
def test_unsupported_documents_do_not_return_paths_or_pdf_bytes(reader, tmp_path, kind):
    path = tmp_path / ("private.txt" if kind == "other_type" else "private.pdf")
    if kind == "too_wide":
        make_pdf(path, width=pdf_parser.MAX_PAGE_POINTS + 1)
    elif kind == "too_many_pages":
        make_pdf(path, pages=pdf_parser.MAX_PAGES + 1)
    else:
        path.write_bytes(b"private content")
    result = reader.post(ROUTE, json=register(reader.app.state.sqlite, path), headers=AUTH)
    assert result.status_code == 422
    assert "private" not in result.text and str(path) not in result.text


def test_timeout_size_and_concurrency_limits_release_workers(reader, citation, monkeypatch):
    _, body = citation
    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(pdf_preview, "_SLOTS", slots)
    with slots:
        assert reader.post(ROUTE, json=body, headers=AUTH).status_code == 429
    with monkeypatch.context() as patch:
        patch.setattr(pdf_preview, "TIMEOUT_SECONDS", 0.001)
        assert reader.post(ROUTE, json=body, headers=AUTH).status_code == 504
    with monkeypatch.context() as patch:
        patch.setattr(pdf_preview, "MAX_PNG_BYTES", 12)
        assert reader.post(ROUTE, json=body, headers=AUTH).status_code == 422
    assert reader.post(ROUTE, json=body, headers=AUTH).status_code == 200


@pytest.fixture
def vision(monkeypatch):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers, body))
            self.send_response(self.server.result_code)
            if self.server.result_code == 307:
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/redirect")
            self.end_headers()
            self.wfile.write(self.server.output)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.requests = requests
        server.result_code = 200
        server.output = json.dumps({"choices": [{"message": {
            "role": "assistant", "content": "<think>hidden</think>A dark rectangle.",
        }, "finish_reason": "stop"}]}).encode()
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        monkeypatch.setenv("CEPHALON_VISION_PORT", str(server.server_port))
        monkeypatch.setenv("CEPHALON_VISION_MODEL", "vision-test")
        # A local request may not inherit a proxy or a cloud API key.
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("NO_PROXY", "")
        monkeypatch.setenv("OPENAI_API_KEY", "not-for-local-vision")
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def _confirmed(body, vision):
    return {**body, "confirm_local": True, "expected_model": "vision-test", "expected_port": vision.server_port}


def test_local_vision_roundtrip_sends_only_the_verified_crop_and_is_transient(reader, citation, vision):
    path, body = citation
    assert local_vision.status() == {"configured": True, "port": vision.server_port, "model": "vision-test"}
    assert not vision.requests
    before = reader.app.state.sqlite.total_changes
    result = reader.post(VISION_ROUTE, headers=AUTH, json=_confirmed(body, vision))
    assert result.status_code == 200, result.text
    assert result.headers["cache-control"] == "no-store"
    assert reader.app.state.sqlite.total_changes == before
    (endpoint, headers, sent), = vision.requests
    assert endpoint == "/v1/chat/completions" and "Authorization" not in headers
    assert path.name not in str(sent) and body["document_version"] not in str(sent)
    assert sent["model"] == "vision-test" and not sent["stream"]
    system, user = sent["messages"]
    assert system["role"] == "system" and user["role"] == "user"
    text, image = user["content"]
    assert text["type"] == "text" and image["type"] == "image_url"
    raw = image["image_url"]["url"]
    png = base64.b64decode(raw.removeprefix("data:image/png;base64,"), validate=True)
    with Image.open(io.BytesIO(png)) as crop:
        assert crop.size == (220, 48)
        assert crop.getpixel((35, 15)) == (0, 0, 0)
        assert all(r == g == b for _, (r, g, b) in crop.getcolors(1024))
    assert result.json() == {
        "verified": False, "model": "vision-test", "page_number": 2, "bounding_box": body["bounding_box"],
        "interpretation": "A dark rectangle.", "image_sha256": hashlib.sha256(png).hexdigest(),
    }


def test_local_vision_requires_auth_opt_in_and_matching_configuration(reader, citation, vision, monkeypatch):
    _, body = citation
    confirmed = _confirmed(body, vision)
    assert reader.post(VISION_ROUTE, json=confirmed).status_code == 401
    monkeypatch.setattr(parser_worker, "run", lambda *_a, **_kw: pytest.fail("Unexpected render"))
    for update in ({"bounding_box": None}, {"confirm_local": "true"}, {"confirm_local": 1},
                   {"url": "https://example.invalid"}, {"question": "a" * 501}):
        assert reader.post(VISION_ROUTE, headers=AUTH, json={**confirmed, **update}).status_code == 422
    for update in ({"confirm_local": False}, {"expected_model": "different"}, {"expected_port": 2345}):
        assert reader.post(VISION_ROUTE, headers=AUTH, json={**confirmed, **update}).status_code == 503
    with local_vision._SLOT:
        assert reader.post(VISION_ROUTE, headers=AUTH, json=confirmed).status_code == 429
    for invalid in ("", "http://outside", "54321/path", "127.0.0.1:8080", "99999", "443"):
        monkeypatch.setenv("CEPHALON_VISION_PORT", invalid)
        assert not local_vision.status()["configured"]
        assert reader.post(VISION_ROUTE, headers=AUTH, json=confirmed).status_code == 503
    assert not vision.requests


@pytest.mark.parametrize("changes,box", [
    ({"rotation": 90}, [30, 30, 140, 54]),
    ({"cropped": True}, [30, 30, 140, 54]),
    ({}, [10, 10, 11, 42]),
    ({}, [0, 0, 240, 300]),
    ({}, [10, 10, 248, 42]),
])
def test_local_vision_never_substitutes_the_full_page(reader, tmp_path, changes, box, vision, inline_renderer):
    path = tmp_path / "scope.pdf"
    make_pdf(path, **changes)
    body = _confirmed(register(reader.app.state.sqlite, path), vision)
    result = reader.post(VISION_ROUTE, headers=AUTH, json={**body, "bounding_box": box})
    assert result.status_code == 422 and not vision.requests


def test_local_vision_rechecks_current_source_after_inference(reader, citation, vision, monkeypatch, inline_renderer):
    path, body = citation

    def replace_file(*_args):
        path.write_bytes(b"replaced")
        return "Prior statement."

    monkeypatch.setattr(local_vision, "_completion", replace_file)
    result = reader.post(VISION_ROUTE, headers=AUTH, json=_confirmed(body, vision))
    assert result.status_code == 409 and "Prior statement" not in result.text


def test_local_vision_rejects_redirects_overflow_invalid_data_and_fabricated_citations(vision):
    vision.result_code = 307
    with pytest.raises(local_vision.VisionFailed):
        local_vision._completion(vision.server_port, "vision-test", b"crop", "")
    assert len(vision.requests) == 1
    vision.result_code = 200
    for output in [b"invalid", b"x" * (local_vision.MAX_RESPONSE_BYTES + 100), b'{"choices":[]}',
                   b'{"choices":[{"message":{"content":"Use [[src:S1]]"}}]}',
                   b'{"choices":[{"message":{"content":"<think>unfinished"}}]}',
                   b'{"choices":[{"message":{"content":"Partial"},"finish_reason":"length"}]}']:
        vision.output = output
        with pytest.raises(local_vision.VisionFailed):
            local_vision._completion(vision.server_port, "vision-test", b"crop", "")


def test_managed_visual_read_requires_live_process_and_idle_model_lane(reader, citation, vision, inline_renderer):
    from types import SimpleNamespace
    from cephalon_core.runtime import ModelRuntime
    from cephalon_core.services import managed_chat

    state = reader.app.state
    state.settings = Settings()
    state.settings.chat_port = vision.server_port
    state.model_runtime = ModelRuntime()
    state.llama_server_settings = managed_chat.defaults(state.settings, "qwen_vision")
    state.active_model_name = state.llama_server_settings.model_name
    state.chat_key = "fixture-key"
    state.chat_process = SimpleNamespace(poll=lambda: None)
    _, body = citation
    confirmed = {**_confirmed(body, vision), "expected_model": state.active_model_name}
    assert local_vision.status(state)["model"] == state.active_model_name
    with state.model_runtime.exclusive():
        assert reader.post(VISION_ROUTE, json=confirmed, headers=AUTH).status_code == 429
    assert not vision.requests
    result = reader.post(VISION_ROUTE, json=confirmed, headers=AUTH).raise_for_status()
    assert not result.json()["verified"] and state.chat_key not in result.text
    assert len(vision.requests) == 1 and vision.requests[0][1]["Authorization"] == "Bearer fixture-key"
    state.chat_process = None
    assert not local_vision.status(state)["configured"]
    assert reader.post(VISION_ROUTE, json=confirmed, headers=AUTH).status_code == 503
    assert len(vision.requests) == 1
