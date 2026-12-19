"""Run complex file parsers in a disposable process with a bounded lifetime.

The child has no connection to the index. Only a validated JSON document can
cross the pipe. No input, extracted text or images are written to a staging file.
"""

from collections.abc import Callable
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

from pydantic import TypeAdapter

from . import documents, parser_limits


TIMEOUT_SECONDS = 180
MAX_RESULT_BYTES = 128 * 1024 * 1024
DOCUMENT = TypeAdapter(documents.ExtractedDocument)


def parse(path: str, cancelled: Callable[[], bool] | None = None) -> documents.ExtractedDocument:
    frozen = getattr(sys, "frozen", False)
    args = ["--parse-document"] if frozen else ["-m", "cephalon_core.services.parser_worker"]
    cwd = None if frozen else Path(__file__).resolve().parents[2]
    payload = json.dumps({"path": os.path.abspath(path)}).encode()
    with subprocess.Popen(
        [sys.executable, *args], cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as child:
        done = threading.Event()

        def stop_on_cancel():
            while not done.wait(0.1):
                if cancelled():
                    child.kill()
                    return

        monitor = threading.Thread(target=stop_on_cancel, daemon=True) if cancelled is not None else None
        if monitor:
            monitor.start()
        try:
            output, _ = child.communicate(payload, timeout=TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired as exc:
            child.kill()
            child.communicate()
            raise ValueError(f"Document parsing exceeded {TIMEOUT_SECONDS} seconds.") from exc
        finally:
            done.set()
            if monitor:
                monitor.join()
    if cancelled and cancelled():
        raise ValueError("Document parsing cancelled.")
    if child.returncode or not output or len(output) > MAX_RESULT_BYTES:
        raise ValueError("The document parser stopped without a usable result.")
    if output.startswith(b'{"error":'):
        raise ValueError(json.loads(output)["error"])
    extracted = DOCUMENT.validate_json(output)
    extracted.tables = [block.structured_table for block in extracted.blocks if block.structured_table is not None]
    return extracted


def main() -> int:
    try:
        path = json.load(sys.stdin)["path"]
        if os.path.splitext(path)[1].lower() not in parser_limits.ISOLATED_FORMATS:
            raise ValueError("Unsupported parser format.")
        parser_limits.check_source(path)
        extracted = documents._extract_document(path)
        # Tables are already attached to their source blocks.
        output = DOCUMENT.dump_json(extracted, exclude={"tables"})
        if len(output) > MAX_RESULT_BYTES:
            raise ValueError("Extracted document exceeds the import size limit.")
    except Exception as exc:
        output = json.dumps({"error": (str(exc) or type(exc).__name__)[:500]}).encode()
    sys.stdout.buffer.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
