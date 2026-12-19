"""Optional, local Tesseract fallback for a page without usable native text."""

import csv
import hashlib
import io
import math
import os
import shutil
import subprocess


PROFILE = "tesseract-tsv-v1"
MAX_PAGES = 64
MAX_PIXELS = 12_000_000
MAX_SIDE = 4800
TIMEOUT_SECONDS = 20


def enabled() -> bool:
    return os.environ.get("CEPHALON_OCR", "").strip() == "1"


def _executable() -> str:
    path = os.environ.get("CEPHALON_TESSERACT_BIN") or shutil.which("tesseract")
    if not path or not os.path.isabs(path) or not os.path.isfile(path) or (os.name == "nt" and not path.lower().endswith(".exe")):
        raise ValueError("Local Tesseract unavailable. Set CEPHALON_TESSERACT_BIN to its full executable path.")
    return path


def status() -> dict:
    """Report configuration only. A health poll never starts an OCR process."""
    state, message = "disabled", None
    if enabled():
        try:
            available = os.access(_executable(), os.X_OK)
        except (OSError, ValueError):
            available = False
        state = "configured" if available else "unavailable"
        if not available:
            message = "Set CEPHALON_TESSERACT_BIN to the full path of a local Tesseract executable."
    return {"status": state, "message": message, "max_pages": MAX_PAGES}


def _recognize_png(binary: str, png: bytes) -> str:
    try:
        result = subprocess.run(
            [binary, "stdin", "stdout", "tsv"], input=png, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=TIMEOUT_SECONDS, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Local OCR timed out.") from exc
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("Local OCR failed. Check Tesseract and its language data.") from exc
    if len(result.stdout) > 4 * 1024 * 1024:
        raise ValueError("Local OCR produced too much text for this page.")
    return result.stdout.decode("utf-8")


def recognize(page, page_number: int, parser_version: str) -> list:
    from .pdf_parser import DocumentBlock

    binary = _executable()
    width, height = float(page.width), float(page.height)
    dpi = int(min(180, 72 * MAX_SIDE / max(width, height), 72 * math.sqrt(MAX_PIXELS / (width * height))))
    if dpi < 1:
        raise ValueError("Page dimensions exceed the OCR pixel limit.")
    with page.to_image(resolution=dpi, antialias=True).original as image:
        pixels_x, pixels_y = image.size
        if pixels_x * pixels_y > MAX_PIXELS or max(pixels_x, pixels_y) > MAX_SIDE:
            raise ValueError("Rendered page exceeds the OCR pixel limit.")
        with io.BytesIO() as buffer:
            image.save(buffer, format="PNG")
            png = buffer.getvalue()
    text = _recognize_png(binary, png)
    digest = hashlib.sha256(png).hexdigest()
    groups = {}
    for row in csv.DictReader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] != "5" or not (word := (row["text"] or "").strip()):
            continue
        confidence = float(row["conf"])
        x, y, w, h = (int(row[name]) for name in ("left", "top", "width", "height"))
        if not 0 <= confidence <= 100 or min(w, h) <= 0 or min(x, y) < 0 or x + w > pixels_x or y + h > pixels_y:
            continue
        key = (row["block_num"], row["par_num"], row["line_num"])
        groups.setdefault(key, []).append((word, confidence, x, y, x + w, y + h))

    blocks = []
    for words in groups.values():
        box = (
            min(item[2] for item in words) * width / pixels_x, min(item[3] for item in words) * height / pixels_y,
            max(item[4] for item in words) * width / pixels_x, max(item[5] for item in words) * height / pixels_y,
        )
        blocks.append(DocumentBlock(
            text=" ".join(item[0] for item in words), page_number=page_number,
            block_type="ocr", bounding_box=tuple(round(value, 3) for value in box),
            provenance={"ocr": {
                "engine": "tesseract", "parser_version": parser_version, "page_sha256": digest, "dpi": dpi,
                "coordinate_system": "pdf_page", "confidence": round(sum(item[1] for item in words) / (100 * len(words)), 4),
            }},
        ))
    return blocks
