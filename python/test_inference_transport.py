"""Cancellation must also interrupt a server still evaluating the prompt."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from types import SimpleNamespace

from cephalon_core.schemas import LlamaServerSettings, RagSettings
from cephalon_core.services import generation


def test_stop_interrupts_prefill_before_response_headers():
    started = threading.Event()
    release = threading.Event()
    failures = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            started.set()
            release.wait(5)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        state = SimpleNamespace(llama_server_settings=LlamaServerSettings(server_url=f"http://127.0.0.1:{server.server_port}"))
        cancellation = generation.CompletionCancellation()

        def run():
            try:
                list(generation._stream_server_completion(state, [], RagSettings(), cancellation))
            except RuntimeError as exc:
                failures.append(str(exc))

        reader = threading.Thread(target=run, daemon=True)
        try:
            reader.start()
            assert started.wait(2)
            cancellation.abort()
            reader.join(1)
            assert not reader.is_alive()
            assert failures == ["Generation cancelled."]
            assert not getattr(state, "last_model_error", None)
        finally:
            release.set()
            server.shutdown()
