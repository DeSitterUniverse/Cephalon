"""Transient PDF page previews tied to an indexed citation."""

from contextlib import closing
import hashlib
import io
import math
import os
from pathlib import Path
import stat
import struct
import threading
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field, StrictFloat

from . import parser_limits, parser_worker, pdf_parser


MAX_PNG_BYTES = 8 * 1024 * 1024
MAX_EDGE = 1600
TIMEOUT_SECONDS = 15
_SLOTS = threading.BoundedSemaphore(2)
_PNG = b"\x89PNG\r\n\x1a\n"
_PREVIEW_HEADER = struct.Struct(">5H")  # snapshot page count and four pixel bounds
_NO_HIGHLIGHT = (0, 0, 0, 0)
_CHANGED = b"changed"


class PagePreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_version: str = Field(min_length=1, max_length=64)
    index_generation: str | None = Field(max_length=64)
    page_number: int = Field(strict=True, ge=1, le=pdf_parser.MAX_PAGES)
    bounding_box: tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat] | None = None


class RenderedPreview(NamedTuple):
    png: bytes
    bounds: tuple[int, int, int, int] | None
    page_count: int


class SourceChanged(Exception):
    pass


class PreviewBusy(Exception):
    pass


def _current_path(conn, doc_id: str, request: PagePreviewRequest) -> Path:
    from . import document_scope

    document = document_scope.current_documents(conn, [doc_id]).get(doc_id)
    if (not document or document["content_hash"] != request.document_version
            or document["active_generation"] != request.index_generation):
        raise SourceChanged
    path = Path(document["path"])
    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDFs can be previewed.")
    return path


def _file_size(path: Path) -> int:
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= parser_limits.MAX_SOURCE_BYTES:
        raise SourceChanged
    return info.st_size


def _verify_current_bytes(path: Path, expected: str) -> None:
    """Detect edits during rendering, including same-size edits with preserved mtime."""
    try:
        remaining = _file_size(path)
        digest = hashlib.sha256()
        with path.open("rb") as source:
            while remaining:
                block = source.read(min(remaining, 1024 * 1024))
                if not block:
                    raise SourceChanged
                digest.update(block)
                remaining -= len(block)
            if source.read(1) or digest.hexdigest() != expected:
                raise SourceChanged
    except OSError as exc:
        raise SourceChanged from exc


def recheck(conn, doc_id: str, request: PagePreviewRequest) -> None:
    """Detect a replacement while a local reader was interpreting a crop."""
    path = _current_path(conn, doc_id, request)
    _verify_current_bytes(path, request.document_version)
    if _current_path(conn, doc_id, request) != path:
        raise SourceChanged


def preview(
    conn, doc_id: str, request: PagePreviewRequest, *, crop_only: bool = False,
) -> RenderedPreview:
    path = _current_path(conn, doc_id, request)
    if crop_only and not request.bounding_box:
        raise ValueError("A crop requires an explicit region.")
    if request.bounding_box:
        left, top, right, bottom = request.bounding_box
        if not (0 <= left < right <= pdf_parser.MAX_PAGE_POINTS and 0 <= top < bottom <= pdf_parser.MAX_PAGE_POINTS):
            raise ValueError("Invalid page coordinates.")
    if not _SLOTS.acquire(blocking=False):
        raise PreviewBusy
    try:
        result = parser_worker.run(
            {"path": os.fspath(path.absolute()), "page_preview": request.model_dump(), "crop_only": crop_only},
            timeout=TIMEOUT_SECONDS, max_bytes=MAX_PNG_BYTES + _PREVIEW_HEADER.size,
        )
        if result == _CHANGED:
            raise SourceChanged
        png = result[_PREVIEW_HEADER.size:]
        if len(png) > MAX_PNG_BYTES or not png.startswith(_PNG):
            raise ValueError("Invalid page preview.")
        page_count, x0, y0, x1, y1 = _PREVIEW_HEADER.unpack_from(result)
        if not request.page_number <= page_count <= pdf_parser.MAX_PAGES:
            raise ValueError("Invalid preview page count.")
        bounds = x0, y0, x1, y1
        if crop_only:
            if (len(png) < 24 or png[12:16] != b"IHDR" or x1 - x0 < 8 or y1 - y0 < 8
                    or struct.unpack_from(">II", png, 16) != (x1 - x0, y1 - y0)):
                raise ValueError("The selected region cannot be mapped reliably.")
        if bounds != _NO_HIGHLIGHT:
            if not request.bounding_box or not (x0 < x1 < MAX_EDGE and y0 < y1 < MAX_EDGE):
                raise ValueError("Invalid highlight bounds.")
        _verify_current_bytes(path, request.document_version)
        if _current_path(conn, doc_id, request) != path:
            raise SourceChanged
        return RenderedPreview(png, bounds if bounds != _NO_HIGHLIGHT else None, page_count)
    finally:
        _SLOTS.release()


def _region(page, box, size, *, crop_only: bool = False):
    """Map pdfplumber's top-left points only for an unambiguous page frame."""
    if not box or page.get_rotation() != 0:
        return None
    width, height = page.get_size()
    media = page.get_mediabox(fallback_ok=False)
    if media != (0, 0, width, height) or page.get_bbox() != media or page.get_cropbox() != media:
        return None
    left, top, right, bottom = box
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Region outside the page.")
    sx, sy = size[0] / width, size[1] / height
    if crop_only:
        # Round inward. Unlike the highlighted preview, the local model must
        # never receive padding from the surrounding document.
        x0, y0 = math.ceil(left * sx), math.ceil(top * sy)
        x1, y1 = math.floor(right * sx), math.floor(bottom * sy)
        if x1 - x0 < 8 or y1 - y0 < 8 or (x1 - x0, y1 - y0) == size:
            raise ValueError("Select a distinct, readable region.")
        return x0, y0, x1, y1
    if (right - left) * sx < 1 or (bottom - top) * sy < 1:
        return None
    return (
        max(0, math.floor(left * sx) - 3), max(0, math.floor(top * sy) - 3),
        min(size[0] - 1, math.ceil(right * sx) + 3), min(size[1] - 1, math.ceil(bottom * sy) + 3),
    )


def render_worker(path: str, payload: dict, *, crop_only: bool = False) -> bytes:
    """Return the page count and pixel bounds from the same snapshot as the PNG."""
    from PIL import ImageDraw
    import pypdfium2

    request = PagePreviewRequest.model_validate(payload)
    source = Path(path)
    if source.suffix.lower() != ".pdf":
        raise ValueError("Expected PDF input.")
    try:
        size = _file_size(source)
        with source.open("rb") as stream:
            data = stream.read(size + 1)
    except (OSError, SourceChanged):
        return _CHANGED
    if len(data) != size or hashlib.sha256(data).hexdigest() != request.document_version:
        return _CHANGED
    # Render the verified snapshot. Opening the path again here could display
    # a replacement file under an earlier citation.
    with pypdfium2.PdfDocument(data) as document:
        page_count = len(document)
        if not request.page_number <= page_count <= pdf_parser.MAX_PAGES:
            raise ValueError("Unsupported page count or index.")
        with closing(document.get_page(request.page_number - 1)) as page:
            width, height = page.get_size()
            if not all(0 < d <= pdf_parser.MAX_PAGE_POINTS for d in (width, height)):
                raise ValueError("Unsupported page dimensions.")
            scale = min(2.0, (MAX_EDGE - 1) / max(width, height))
            with closing(page.render(scale=scale, limit_image_cache=True, may_draw_forms=False)) as bitmap:
                with bitmap.to_pil() as image:
                    if max(image.size) > MAX_EDGE:
                        raise ValueError("Image exceeds the preview limit.")
                    region = _region(page, request.bounding_box, image.size, crop_only=crop_only)
                    if crop_only:
                        if not region:
                            raise ValueError("Ambiguous page frame.")
                        with image.crop(region) as cropped:
                            return _encode(cropped, region, page_count)
                    if region:
                        ImageDraw.Draw(image, "RGBA").rectangle(
                            region, fill=(255, 207, 32, 52), outline=(202, 95, 4, 220), width=2,
                        )
                    return _encode(image, region, page_count)


def _encode(image, region, page_count: int) -> bytes:
    with io.BytesIO() as output:
        image.save(output, format="PNG")
        if output.tell() > MAX_PNG_BYTES:
            raise ValueError("PNG exceeds the preview limit.")
        return _PREVIEW_HEADER.pack(page_count, *(region or _NO_HIGHLIGHT)) + output.getvalue()
