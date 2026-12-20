"""Verify a frozen Cephalon backend and child parser with an empty offline profile."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import socket
import struct
import subprocess
import tempfile
import time

import httpx
import openpyxl
from PIL import Image
from pypdf import PdfWriter


def verify(engine: Path) -> None:
    engine = engine.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="cephalon-package-") as directory:
        root = Path(directory)
        token = secrets.token_hex(32)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        env = {key: value for key, value in os.environ.items() if not key.startswith("CEPHALON_")}
        env.update(
            CEPHALON_HOST="127.0.0.1", CEPHALON_PORT=str(port), CEPHALON_API_TOKEN=token,
            CEPHALON_DATA_DIR=str(root), CEPHALON_MODEL_DIR=str(root / "models"),
            CEPHALON_METRICS_DIR=str(root / "metrics"), CEPHALON_OBSIDIAN_VAULT_DIR=str(root / "vault"),
            CEPHALON_LLAMA_SERVER_URL="http://127.0.0.1:1",
        )
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with subprocess.Popen([engine], cwd=root, env=env, creationflags=flags) as server:
            try:
                with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=5) as client:
                    for _ in range(200):
                        if server.poll() is not None:
                            raise RuntimeError(f"Backend exited with {server.returncode}")
                        try:
                            if client.get("/identity").raise_for_status().json()["service"] == "cephalon":
                                break
                        except httpx.ConnectError:
                            time.sleep(0.25)
                    else:
                        raise TimeoutError("Empty-profile backend did not start")
                    if client.get("/documents").status_code != 401:
                        raise RuntimeError("The bundled API did not enforce authorization")
                    client.headers["Authorization"] = f"Bearer {token}"
                    health = client.get("/health").raise_for_status().json()
                    if health["status"] != "degraded" or health["startup_error"]:
                        raise RuntimeError("An empty library must be usable without inference")
                    for path in ("/settings", "/jobs", "/reviews", "/documents/search?q=hello", "/privacy/storage"):
                        client.get(path).raise_for_status()
            finally:
                if server.poll() is None:
                    server.terminate()
                server.wait(timeout=15)

        sheet = openpyxl.Workbook()
        sheet.active.append(["Region", "Count"])
        sheet.active.append(["North", 23])
        path = root / "sample.xlsx"
        sheet.save(path)
        parsed = subprocess.run(
            [engine, "--parse-document"], env=env, cwd=root, creationflags=flags, check=True,
            input=json.dumps({"path": str(path)}).encode(), stdout=subprocess.PIPE, timeout=60,
        )
        payload = json.loads(parsed.stdout)
        if "error" in payload or "North" not in json.dumps(payload):
            raise RuntimeError(f"Frozen Office parser failed: {payload.get('error', 'missing content')}")
        pdf = root / "preview.pdf"
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=300)
        writer.add_blank_page(width=200, height=300)
        writer.write(pdf)
        request = {
            "path": str(pdf),
            "page_preview": {
                "document_version": hashlib.sha256(pdf.read_bytes()).hexdigest(),
                "index_generation": None, "page_number": 1, "bounding_box": [20, 40, 120, 60],
            },
        }
        preview = subprocess.run(
            [engine, "--parse-document"], env=env, cwd=root, creationflags=flags, check=True,
            input=json.dumps(request).encode(), stdout=subprocess.PIPE, timeout=60,
        )
        expected = struct.pack(">5H", 2, 37, 77, 243, 123)
        if not preview.stdout.startswith(expected + b"\x89PNG") or len(preview.stdout) > 8 * 1024 * 1024 + len(expected):
            raise RuntimeError("Frozen PDF preview returned the wrong page count, highlight or PNG.")
        with Image.open(io.BytesIO(preview.stdout[len(expected):])) as image:
            image.verify()
    print("Verified offline startup, authentication, library APIs, XLSX parsing and PDF previews.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    verify(parser.parse_args().engine)
