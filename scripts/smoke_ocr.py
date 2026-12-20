"""Exercise real local Tesseract, PDF import and keyword retrieval in a temporary profile.

Run with a trusted Tesseract installation, English training data and the TSV
configuration. For a portable engine, pass --tesseract PATH --tessdata DIR.
The only substitute is a constant embedding so no model server or GPU is used.
"""

import argparse
import asyncio
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch


LINE = "Quartz calibration measured 42 grams."
DPI = 180


def _fixture(path):
    from PIL import Image, ImageDraw, ImageFont

    with Image.new("RGB", (1300, 460), color="white") as image:
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=48)
        position = (120, 180)
        draw.text(position, LINE, fill="black", font=font)
        bounds = draw.textbbox(position, LINE, font=font)
        image.save(path, format="PDF", resolution=DPI, quality=95)
    return [edge * 72 / DPI for edge in bounds]


def _smoke(root):
    from cephalon_core import storage
    from cephalon_core.config import EMBEDDING_DIMENSION, Settings
    from cephalon_core.schemas import RagSettings
    from cephalon_core.services import documents, embedding_runtime, ingestion, page_ocr, retrieval

    binary = page_ocr._executable()
    version = subprocess.run(
        [binary, "--version"], capture_output=True, timeout=10, check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ).stdout.decode().splitlines()[0]
    path = root / "scan.pdf"
    expected_box = _fixture(path)
    with patch.dict(os.environ, CEPHALON_OCR="0"):
        native = documents.extract_document(str(path))
    if native.text.strip() or not any("OCR is disabled" in warning for warning in native.warnings):
        raise RuntimeError("The generated scan did not exercise the OCR-disabled path.")

    def offline_embeddings(state, role, texts):
        return [[1.0] + [0.0] * (EMBEDDING_DIMENSION - 1) for _ in texts]

    settings = Settings()
    with closing(storage.connect_sqlite(settings)) as sqlite, closing(storage.connect_lance(settings)) as lance:
        state = SimpleNamespace(settings=settings, sqlite=sqlite, lance=lance, embedder=object())
        with patch.object(embedding_runtime, "embed", offline_embeddings):
            result = asyncio.run(ingestion.process_single_file(state, str(path), RagSettings()))
        if result["status"] != "ready":
            raise RuntimeError(f"OCR import failed: {result.get('error', result['status'])}")

    # Reopen the catalog to exclude results held only in memory.
    with closing(storage.connect_sqlite(settings)) as sqlite:
        hits = retrieval.keyword_search(SimpleNamespace(sqlite=sqlite), "Quartz 42 grams")
    if len(hits) != 1 or hits[0].snippet != LINE:
        raise RuntimeError(f"Expected the exact generated sentence after keyword search. Hits: {len(hits)}")
    hit = hits[0]
    if hit.doc_id != result["doc_id"] or hit.document_version != hashlib.sha256(path.read_bytes()).hexdigest():
        raise RuntimeError("The search hit does not identify the imported PDF version.")
    regions = hit.provenance.get("ocr_regions", [])
    if hit.page_number != 1 or hit.block_type != "ocr" or len(regions) != 1:
        raise RuntimeError("The hydrated source lost its OCR location.")
    region = regions[0]
    if not (
        region["engine"] == "tesseract" and region["page_number"] == 1
        and region["coordinate_system"] == "pdf_page" and region["element_id"] in hit.element_ids
        and region["parser_version"] == ingestion.parser_version_for_path(str(path))
        and len(bytes.fromhex(region["page_sha256"])) == 32 and 0.6 <= region["confidence"] <= 1.0
    ):
        raise RuntimeError("Missing or unreliable OCR provenance for the clean fixture.")
    box = region["bounding_box"]
    if tuple(box) != hit.bounding_box or any(abs(a - b) > 4 for a, b in zip(box, expected_box, strict=True)):
        raise RuntimeError(f"Incorrect PDF coordinates. Expected within 4 points of {expected_box}, found {box}.")
    return {
        "engine": version, "native_text_chars": len(native.text), "keyword_hit": hit.snippet,
        "page": hit.page_number, "confidence": region["confidence"], "dpi": region["dpi"],
        "pdf_box": box, "expected_pdf_box": expected_box, "parser": region["parser_version"],
        "reopened_catalog": True, "embeddings": "constant offline test vectors",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tesseract", type=Path, help="Local Tesseract executable, otherwise use Cephalon discovery")
    parser.add_argument("--tessdata", type=Path, help="Directory containing eng.traineddata and configs/tsv")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    with tempfile.TemporaryDirectory(prefix="cephalon-ocr-") as directory:
        env = {
            "CEPHALON_DATA_DIR": directory, "CEPHALON_OCR": "1", "OMP_THREAD_LIMIT": "1",
            "CUDA_VISIBLE_DEVICES": "-1", "PYTHONDONTWRITEBYTECODE": "1",
        }
        if args.tesseract:
            env["CEPHALON_TESSERACT_BIN"] = str(args.tesseract.resolve(strict=True))
        if args.tessdata:
            env["TESSDATA_PREFIX"] = str(args.tessdata.resolve(strict=True))
        with patch.dict(os.environ, env):
            print(json.dumps(_smoke(Path(directory)), indent=2))


if __name__ == "__main__":
    main()
