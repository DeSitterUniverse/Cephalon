"""Bounded local Tesseract fallback for pages and uncovered scanned regions."""

import csv
import hashlib
import io
import math
import os
import shutil
import subprocess


PROFILE = "tesseract-tsv-v2"
MAX_PAGES = 64
MAX_PIXELS = 12_000_000
MAX_SIDE = 4800
TIMEOUT_SECONDS = 20
MAX_REGIONS = 4
MIN_REGION_FRACTION = 0.15
Box = tuple[float, float, float, float]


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


def uncovered_regions(page, blocks) -> list[Box]:
    """Find large raster panels with no overlapping native text or table.

    A running header can otherwise turn an entire scanned article into a
    perfectly 'readable' one-line page. Skip ambiguous coordinate systems.
    """
    from .pdf_parser import MAX_PAGE_IMAGES

    width, height = float(page.width), float(page.height)
    frame = (0, 0, width, height)
    if (getattr(page, "rotation", 0) or getattr(page, "bbox", None) != frame
            or getattr(page, "cropbox", None) not in (None, frame)
            or any(block.bounding_box is None for block in blocks)):
        return []
    images = getattr(page, "images", ())
    if len(images) > MAX_PAGE_IMAGES:
        return []
    candidates = []
    for image in images:
        try:
            left, top, right, bottom = (float(image[k]) for k in ("x0", "top", "x1", "bottom"))
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            continue
        area = (right - left) * (bottom - top)
        if area < width * height * MIN_REGION_FRACTION:
            continue
        if any(x0 < right and y0 < bottom and left < x1 and top < y1
               for x0, y0, x1, y1 in (block.bounding_box for block in blocks)):
            continue
        candidates.append((area, (left, top, right, bottom)))
    return [box for _, box in sorted(candidates, reverse=True)[:MAX_REGIONS]]


def recognize(page, page_number: int, parser_version: str, *, regions: list[Box] | None = None) -> list:
    from .pdf_parser import DocumentBlock

    if regions is not None and not regions:
        return []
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
            if regions:
                from PIL import Image

                # Mask once for the whole page, regardless of region count, so
                # the timeout, pixel budget and line coordinates remain valid.
                with Image.new("RGB", image.size, "white") as canvas:
                    for left, top, right, bottom in regions:
                        area = (int(left * pixels_x / width), int(top * pixels_y / height),
                                math.ceil(right * pixels_x / width), math.ceil(bottom * pixels_y / height))
                        with image.crop(area) as crop:
                            canvas.paste(crop, area)
                    canvas.save(buffer, format="PNG")
            else:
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
        region = next((r for r in regions or () if r[0] <= box[0] and r[1] <= box[1]
                       and box[2] <= r[2] and box[3] <= r[3]), None)
        if regions and region is None:
            continue
        blocks.append(DocumentBlock(
            text=" ".join(item[0] for item in words), page_number=page_number,
            block_type="ocr", bounding_box=tuple(round(value, 3) for value in box),
            provenance={"ocr": {
                "engine": "tesseract", "parser_version": parser_version, "page_sha256": digest, "dpi": dpi,
                "coordinate_system": "pdf_page", "confidence": round(sum(item[1] for item in words) / (100 * len(words)), 4),
                **({"image_box": region} if region else {}),
            }},
        ))
    return blocks
