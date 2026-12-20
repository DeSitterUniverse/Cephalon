from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
from itertools import pairwise
import math
import os
import re
import statistics
from typing import Any
import unicodedata

import pdfplumber
from pydantic import ConfigDict, with_config
from pypdf import PdfReader

from . import page_ocr, parser_limits
from .table_models import StructuredTable, build_table


PARSER_VERSION = "cephalon-pdf-regions-2026-12"
MAX_PAGES = 2000
MAX_PAGE_POINTS = 14_400
MAX_PAGE_WORDS = 25_000
MAX_PAGE_TABLES = 100
MAX_PAGE_IMAGES = 100
MAX_IMAGE_COUNT = 1024
MAX_IMAGE_PIXELS = 32_000_000
MAX_TOTAL_IMAGE_BYTES = 48 * 1024 * 1024
MAX_PAGE_TEXT_CHARS = 64_000
MAX_DOCUMENT_PAGE_TEXT_CHARS = 4_000_000
_LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"})
TABLE_SETTINGS = {
    "vertical_strategy": "lines",
    "horizontal_strategy": "lines",
    "snap_tolerance": 3,
    "join_tolerance": 3,
    "intersection_tolerance": 4,
}


@dataclass
class DocumentBlock:
    text: str
    page_number: int
    block_type: str = "paragraph"
    heading_path: list[str] = field(default_factory=list)
    bounding_box: tuple[float, float, float, float] | None = None
    block_index: int = 0
    heading_level: int | None = None
    font_size: float | None = None
    element_id: str | None = None
    asset_ids: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    structured_table: StructuredTable | None = None

    @property
    def section_heading(self) -> str | None:
        return self.heading_path[-1] if self.heading_path else None


@with_config(ConfigDict(ser_json_bytes="base64", val_json_bytes="base64"))
@dataclass
class PdfAsset:
    asset_id: str
    page_number: int
    bounding_box: tuple[float, float, float, float] | None
    data: bytes = field(repr=False)
    extension: str = ".bin"
    mime_type: str = "application/octet-stream"
    sha256: str = ""
    caption: str | None = None
    width: int | None = None
    height: int | None = None
    pdf_object_id: int | None = None


@dataclass
class ParsedPdf:
    text: str
    blocks: list[DocumentBlock]
    page_count: int
    assets: list[PdfAsset] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    parser_version: str = PARSER_VERSION
    tables: list[StructuredTable] = field(default_factory=list)
    page_texts: dict[int, str] = field(default_factory=dict)


@dataclass
class _Line:
    text: str
    x0: float
    top: float
    x1: float
    bottom: float
    font_size: float
    bold: bool
    column: int = 0


def parser_version() -> str:
    return f"{PARSER_VERSION}+{page_ocr.PROFILE}" if page_ocr.enabled() else PARSER_VERSION


class _LayoutLimit(ValueError):
    pass


def parse_pdf(path: str) -> ParsedPdf:
    if os.path.isfile(path):
        parser_limits.check_source(path)
    warnings: list[str] = []
    blocks: list[DocumentBlock] = []
    page_texts: dict[int, str] = {}
    version = parser_version()
    ocr_pages = 0
    text_size = 0
    # Compatibility folding changes superscripts and subscripts into ordinary
    # digits. Keep those distinctions in the layout-aware, citable blocks.
    with pdfplumber.open(path, unicode_norm="NFC") as pdf:
        page_count = len(pdf.pages)
        if page_count > MAX_PAGES:
            raise ValueError(f"PDF exceeds the {MAX_PAGES} page limit.")
        for page in pdf.pages:
            if not all(math.isfinite(float(d)) and 0 < float(d) <= MAX_PAGE_POINTS for d in (page.width, page.height)):
                raise ValueError("PDF page dimensions exceed the supported range.")
        heights = {i: float(page.height) for i, page in enumerate(pdf.pages, 1)}
        assets_by_page, asset_warnings = _extract_embedded_images(path, page_texts)
        warnings.extend(asset_warnings)
        for page_number, page in enumerate(pdf.pages, start=1):
            try:
                page_blocks = _parse_page(page, page_number, warnings)
            except _LayoutLimit:
                raise
            except Exception as exc:
                warnings.append(f"Page {page_number}: layout parsing failed ({exc}).")
                try:
                    fallback = (page.extract_text(layout=True) or page.extract_text() or "").strip().replace("\x00", "\ufffd")
                except Exception:
                    fallback = ""
                page_blocks = [
                    DocumentBlock(
                        text=fallback,
                        page_number=page_number,
                        bounding_box=(0.0, 0.0, float(page.width), float(page.height)),
                        provenance={"fallback": True},
                    )
                ] if fallback else []
            page_blocks, attempted = _recover_page(
                page, page_number, page_blocks, page_texts.get(page_number), warnings,
                version=version, ocr_budget=ocr_pages < page_ocr.MAX_PAGES,
            )
            ocr_pages += int(attempted)
            text_size += sum(len(block.text) for block in page_blocks)
            if text_size > parser_limits.MAX_TEXT_BYTES:
                raise ValueError("Extracted PDF text exceeds the import limit.")
            blocks.extend(page_blocks)
            _position_page_assets(assets_by_page.get(page_number, []), page)
            page.close()

    _mark_repeated_marginalia(blocks, heights)
    _assign_heading_paths(blocks)
    searchable = [
        block
        for block in blocks
        if block.block_type not in {"header", "footer"} and block.text.strip()
    ]
    for index, block in enumerate(searchable):
        block.block_index = index
        block.element_id = _element_id(block)
        block.provenance["element_id"] = block.element_id
    _link_continuations(searchable, heights)
    assets = [asset for page_assets in assets_by_page.values() for asset in page_assets]
    _associate_asset_captions(searchable, assets)
    text = "\n\n".join(block.text.strip() for block in searchable)
    return ParsedPdf(
        text=text,
        blocks=searchable,
        page_count=page_count,
        assets=assets,
        warnings=warnings,
        parser_version=version,
        tables=[block.structured_table for block in searchable if block.structured_table is not None],
        page_texts=page_texts,
    )


def _damaged(text: str) -> bool:
    return 20 * (text.count("\ufffd") + text.count("(cid:") + text.count("\x00")) > len(text)


def _recover_page(
    page, number: int, blocks: list[DocumentBlock], alternative: str | None, warnings: list[str],
    *, version: str, ocr_budget: bool,
) -> tuple[list[DocumentBlock], bool]:
    """Return useful evidence and charge one page for any OCR attempt, even a failed one."""
    native = " ".join(block.text for block in blocks).strip()
    regions = []
    if not native or _damaged(native):
        if alternative:
            warnings.append(f"Page {number}: recovered native text without layout coordinates.")
            return [DocumentBlock(alternative, number, provenance={"fallback": "pypdf"})], False
        reason = "native text appears damaged" if native else "no native text was found"
        blocks = [block for block in blocks if not _damaged(block.text)]
        if not page_ocr.enabled():
            warnings.append(f"Page {number}: {reason}. OCR is disabled.")
            return blocks, False
    else:
        if not page_ocr.enabled():
            return blocks, False
        try:
            regions = page_ocr.uncovered_regions(page, blocks)
        except Exception:
            warnings.append(f"Page {number}: could not inspect embedded images for OCR.")
            return blocks, False
        if not regions:
            return blocks, False
        reason = "a scanned region has no native text"
    if not ocr_budget:
        warnings.append(f"Page {number}: {reason}. OCR page limit reached.")
        return blocks, False
    try:
        recognized = page_ocr.recognize(page, number, version, regions=regions or None)
    except Exception as exc:
        warnings.append(f"Page {number}: {reason}. OCR unavailable ({exc}).")
        return blocks, True
    if not recognized:
        warnings.append(f"Page {number}: OCR found no readable text.")
        return blocks, True
    if regions:
        _insert_ocr_regions(blocks, recognized)
    else:
        blocks = recognized
    low = any(block.provenance["ocr"]["confidence"] < 0.6 for block in recognized)
    warnings.append(
        f"Page {number}: {reason}. Used local OCR."
        + (" Verify low-confidence lines against the original." if low else "")
    )
    return blocks, True


def _insert_ocr_regions(blocks: list[DocumentBlock], recognized: list[DocumentBlock]) -> None:
    """Insert panels in place without re-sorting native columns or tables."""
    groups: dict[tuple, list[DocumentBlock]] = {}
    for line in recognized:
        groups.setdefault(line.provenance["ocr"]["image_box"], []).append(line)
    for (left, _, right, bottom), lines in sorted(groups.items(), key=lambda item: item[0][1]):
        position = next((i for i, block in enumerate(blocks)
                         if block.bounding_box and block.bounding_box[1] >= bottom
                         and block.bounding_box[0] < right and left < block.bounding_box[2]), len(blocks))
        blocks[position:position] = lines


def _link_continuations(blocks: list[DocumentBlock], heights: dict[int, float]) -> None:
    """Relate visibly interrupted prose, keeping each page independently citable."""
    for left, right in pairwise(blocks):
        if (left.block_type != "paragraph" or right.block_type != "paragraph"
                or not left.bounding_box or not right.bounding_box or left.heading_path != right.heading_path
                or not right.text[:1].islower() or left.text.endswith((".", "!", "?", ":", ";"))):
            continue
        if left.page_number + 1 == right.page_number:
            if (left.bounding_box[3] < 0.75 * heights[left.page_number]
                    or right.bounding_box[1] > 0.25 * heights[right.page_number]):
                continue
        elif (left.page_number != right.page_number or not left.provenance.get("column")
              or right.provenance.get("column") != left.provenance["column"] + 1
              or left.bounding_box[3] < right.bounding_box[1]):
            continue
        left.provenance["continues_to"] = right.element_id
        right.provenance["continues_from"] = left.element_id


def _extract_embedded_images(
    path: str, page_texts: dict[int, str],
) -> tuple[dict[int, list[PdfAsset]], list[str]]:
    assets_by_page: dict[int, list[PdfAsset]] = {}
    warnings: list[str] = []
    try:
        reader = PdfReader(path)
    except Exception as exc:
        return assets_by_page, [f"Embedded image extraction failed ({exc})."]

    if len(reader.pages) > MAX_PAGES:
        raise ValueError(f"PDF exceeds the {MAX_PAGES} page limit.")
    count = total_bytes = text_chars = 0
    for page_number, page in enumerate(reader.pages, start=1):
        # Keep an independent, bounded page reading. A broken text stream
        # cannot prevent extraction of images or subsequent pages.
        if text_chars < MAX_DOCUMENT_PAGE_TEXT_CHARS:
            try:
                raw = page.extract_text() or ""
                # A malformed font map can return UTF-16 code units, including
                # half of a mathematical symbol. Recombine valid pairs before
                # applying offsets. Never invent a reading for an orphan.
                if re.search(r"[\ud800-\udfff]", raw):
                    raw = raw.encode("utf-16-le", "surrogatepass").decode("utf-16-le")
                # SQLite substr() stops at NUL. Preserve the missing glyph's
                # position instead of discarding the rest or joining numbers.
                if "\x00" in raw:
                    raw = raw.replace("\x00", "\ufffd")
                    warnings.append(f"Page {page_number}: unknown glyphs in the secondary text layer.")
                limit = min(MAX_PAGE_TEXT_CHARS, MAX_DOCUMENT_PAGE_TEXT_CHARS - text_chars)
                text = " ".join(unicodedata.normalize("NFC", raw).translate(_LIGATURES).split())[:limit]
                if text and not _damaged(text):
                    page_texts[page_number] = text
                    text_chars += len(text)
            except UnicodeError:
                warnings.append(f"Page {page_number}: invalid Unicode in the secondary text layer. Layer omitted.")
            except Exception:
                pass
        if total_bytes > MAX_TOTAL_IMAGE_BYTES:
            continue
        page_assets: list[PdfAsset] = []
        try:
            images = page.images
            size = len(images)
        except Exception as exc:
            warnings.append(f"Page {page_number}: embedded image enumeration failed ({exc}).")
            continue
        if size > MAX_PAGE_IMAGES or count + size > MAX_IMAGE_COUNT:
            warnings.append(f"Page {page_number}: image limit reached. Embedded images omitted.")
            continue
        count += size
        for image_index in range(size):
            try:
                image = images[image_index]
                data = bytes(image.data)
                total_bytes += len(data)
                if total_bytes > MAX_TOTAL_IMAGE_BYTES:
                    warnings.append("PDF image size limit reached. Remaining embedded images omitted.")
                    break
                digest = hashlib.sha256(data).hexdigest()
                extension = os.path.splitext(str(getattr(image, "name", "")))[1].lower()
                if not re.fullmatch(r"\.[a-z0-9]{1,8}", extension):
                    extension = ".bin"
                pil_image = getattr(image, "image", None)
                width, height = getattr(pil_image, "size", (None, None))
                if width and height and int(width) * int(height) > MAX_IMAGE_PIXELS:
                    warnings.append(f"Page {page_number}: oversized image omitted.")
                    continue
                page_assets.append(PdfAsset(
                    asset_id=f"p{page_number}-img-{digest[:20]}",
                    page_number=page_number,
                    bounding_box=None,
                    data=data,
                    extension=extension,
                    mime_type=_image_mime_type(extension),
                    sha256=digest,
                    width=int(width) if width is not None else None,
                    height=int(height) if height is not None else None,
                    pdf_object_id=getattr(getattr(image, "indirect_reference", None), "idnum", None),
                ))
            except Exception as exc:
                warnings.append(
                    f"Page {page_number}: embedded image {image_index + 1} could not be extracted ({exc})."
                )
        if page_assets:
            assets_by_page[page_number] = page_assets
    return assets_by_page, warnings


def _position_page_assets(assets: list[PdfAsset], page) -> None:
    """Align the two readers by PDF object identity, never by image order."""
    if not assets:
        return
    layout_images = getattr(page, "images", []) or []
    if not layout_images or len(layout_images) > MAX_PAGE_IMAGES:
        return
    counts = Counter(asset.asset_id for asset in assets)
    for asset in assets:
        if counts[asset.asset_id] != 1:
            continue
        matches = [layout for layout in layout_images if asset.pdf_object_id is not None
                   and getattr(layout.get("stream"), "objid", None) == asset.pdf_object_id]
        if not matches and asset.pdf_object_id is None and len(layout_images) == len(assets) == 1:
            matches = layout_images
        if len(matches) != 1:
            continue
        layout = matches[0]
        if asset.width and asset.height and layout.get("srcsize") and layout["srcsize"] != (asset.width, asset.height):
            continue
        try:
            left, top, right, bottom = (
                round(float(layout[key]), 3)
                for key in ("x0", "top", "x1", "bottom")
            )
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= left < right <= page.width and 0 <= top < bottom <= page.height:
            asset.bounding_box = (left, top, right, bottom)


def _associate_asset_captions(blocks: list[DocumentBlock], assets: list[PdfAsset]) -> None:
    if not assets:
        return
    per_page: dict[int, list[DocumentBlock]] = defaultdict(list)
    by_figure: dict[str, list[DocumentBlock]] = defaultdict(list)
    for block in blocks:
        if block.bounding_box:
            per_page[block.page_number].append(block)
        if block.block_type == "caption" and (match := _FIGURE.match(block.text)):
            by_figure[match[1]].append(block)
    for asset in assets:
        if not asset.bounding_box:
            continue
        nearby = [block for block in per_page[asset.page_number] if _boxes_near(block.bounding_box, asset.bounding_box)]
        candidates = [block for block in nearby if block.block_type == "caption" and _FIGURE.match(block.text)]
        candidates.sort(key=lambda block: (
            min(abs(block.bounding_box[1] - asset.bounding_box[3]), abs(block.bounding_box[3] - asset.bounding_box[1])),
            abs(block.bounding_box[0] - asset.bounding_box[0]),
        ))
        if candidates:
            caption = candidates[0]
            asset.caption = caption.text
            caption.asset_ids.append(asset.asset_id)
            caption.provenance["asset_ids"] = list(caption.asset_ids)
        for block in nearby:
            if block.block_type not in {"caption", "table"} and asset.asset_id not in block.asset_ids:
                block.asset_ids.append(asset.asset_id)
                block.provenance["asset_ids"] = list(block.asset_ids)

    # A reference may be on a different page from its figure. Only resolve an
    # unambiguous local number in a nearby section.
    for block in blocks:
        if (block.block_type != "paragraph" or not by_figure
                or re.search(r"\b(?:references|bibliography)\b", block.section_heading or "", re.I)):
            continue
        for match in _FIGURE.finditer(block.text):
            references = by_figure.get(match[1], [])
            if len(references) != 1 or abs(references[0].page_number - block.page_number) > 1:
                continue
            for asset_id in references[0].asset_ids:
                if asset_id not in block.asset_ids:
                    block.asset_ids.append(asset_id)
        if block.asset_ids:
            block.provenance["asset_ids"] = list(block.asset_ids)


_FIGURE = re.compile(r"\b(?:figure|fig\.)\s+(\d+)\b(?!\.\d)", re.IGNORECASE)


def _boxes_near(
    block_box: tuple[float, float, float, float],
    asset_box: tuple[float, float, float, float],
) -> bool:
    horizontal_overlap = min(block_box[2], asset_box[2]) - max(block_box[0], asset_box[0])
    vertical_gap = min(abs(block_box[1] - asset_box[3]), abs(asset_box[1] - block_box[3]))
    return horizontal_overlap > 0 and vertical_gap <= 72


def _element_id(block: DocumentBlock) -> str:
    payload = "|".join([
        str(block.page_number),
        block.block_type,
        ",".join(str(value) for value in block.bounding_box or ()),
        block.text.strip(),
    ])
    return f"el-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:24]}"


def _image_mime_type(extension: str) -> str:
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".jp2": "image/jp2",
        ".tif": "image/tiff",
        ".tiff": "image/tiff",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }.get(extension, "application/octet-stream")


def _parse_page(page, page_number: int, warnings: list[str]) -> list[DocumentBlock]:
    # Some generators paint a second copy of each glyph for synthetic bold.
    # Remove only coincident glyphs, keeping repeated words elsewhere intact.
    if hasattr(page, "filter"):
        seen = set()

        def keep(obj):
            if obj["object_type"] != "char":
                return True
            key = (obj["text"], round(obj["x0"], 1), round(obj["top"], 1), round(obj["size"], 1))
            if key in seen:
                return False
            seen.add(key)
            return True

        page = page.filter(keep)
    table_blocks, table_boxes = _extract_tables(page, page_number, warnings)
    words = page.extract_words(
        x_tolerance=2,
        y_tolerance=3,
        keep_blank_chars=False,
        use_text_flow=False,
        extra_attrs=["fontname", "size"],
    )
    if len(words) > MAX_PAGE_WORDS:
        raise _LayoutLimit(f"Page {page_number} exceeds the PDF word limit.")
    words = [
        word
        for word in words
        if str(word.get("text") or "").strip()
        and not any(_inside_bbox(word, bbox) for bbox in table_boxes)
    ]
    for word in words:
        word["text"] = word["text"].replace("\x00", "\ufffd")
    rows = _word_rows(words)
    borderless_blocks, consumed = _extract_borderless_tables(rows, page_number, len(table_blocks))
    table_blocks.extend(borderless_blocks)
    lines = _words_to_lines(rows, consumed)
    body_size = _body_font_size(lines)
    ordered_lines = _reading_order(lines, table_blocks, float(page.width))
    return _lines_to_blocks(
        ordered_lines,
        page_number=page_number,
        page_width=float(page.width),
        page_height=float(page.height),
        body_size=body_size,
    )


def _extract_tables(page, page_number: int, warnings: list[str]) -> tuple[list[DocumentBlock], list[tuple[float, float, float, float]]]:
    blocks: list[DocumentBlock] = []
    boxes: list[tuple[float, float, float, float]] = []
    try:
        tables = page.find_tables(TABLE_SETTINGS)
    except Exception as exc:
        warnings.append(f"Page {page_number}: table detection failed ({exc}).")
        return blocks, boxes

    if len(tables) > MAX_PAGE_TABLES:
        raise _LayoutLimit(f"Page {page_number} exceeds the PDF table limit.")
    for table_index, table in enumerate(tables):
        rows = table.extract() or []
        normalized_rows = [
            [_clean_cell(cell) for cell in row]
            for row in rows
            if row and any(_clean_cell(cell) for cell in row)
        ]
        if len(normalized_rows) < 2:
            continue
        width = max(len(row) for row in normalized_rows)
        normalized_rows = [row + [""] * (width - len(row)) for row in normalized_rows]
        text = "\n".join(" | ".join(row).rstrip() for row in normalized_rows).strip()
        if not text:
            continue
        bbox = tuple(round(float(value), 3) for value in table.bbox)
        boxes.append(bbox)
        blocks.append(
            DocumentBlock(
                text=text,
                page_number=page_number,
                block_type="table",
                bounding_box=bbox,
                provenance={
                    "table_index": table_index,
                    "row_count": len(normalized_rows),
                    "column_count": width,
                    "table_settings": "lines",
                },
                structured_table=build_table(
                    normalized_rows,
                    source_type="pdf",
                    table_index=table_index,
                    page_number=page_number,
                    bounding_box=bbox,
                    cell_boxes=_line_table_cell_boxes(table, len(normalized_rows), width),
                    provenance={"table_settings": "lines", "coordinate_system": "pdf_page"},
                ),
            )
        )
    return blocks, boxes


def _clean_cell(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").replace("\x00", "\ufffd")).strip()


def _inside_bbox(word: dict[str, Any], bbox: tuple[float, float, float, float]) -> bool:
    center_x = (float(word["x0"]) + float(word["x1"])) / 2
    center_y = (float(word["top"]) + float(word["bottom"])) / 2
    return bbox[0] <= center_x <= bbox[2] and bbox[1] <= center_y <= bbox[3]


def _word_rows(words: list[dict[str, Any]], tolerance: float = 3.0) -> list[list[dict[str, Any]]]:
    rows: list[list[dict[str, Any]]] = []
    for word in sorted(words, key=lambda item: (float(item["top"]), float(item["x0"]))):
        top = float(word["top"])
        if not rows or top - float(rows[-1][0]["top"]) > tolerance:
            rows.append([])
        rows[-1].append(word)
    for row in rows:
        row.sort(key=lambda item: float(item["x0"]))
    return _attach_scripts(rows)


_SUPERSCRIPT = str.maketrans("0123456789+-−", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻")
_SUBSCRIPT = str.maketrans("0123456789+-−", "₀₁₂₃₄₅₆₇₈₉₊₋₋")


def _attach_scripts(rows):
    """Preserve raised exponents and lowered chemical indices on the base line."""
    placed = [[] for _ in rows]
    for index, row in enumerate(rows):
        for word in row:
            target = index
            if re.fullmatch(r"[+−-]?[0-9]{1,5}|[+−-]", word["text"]):
                for candidate in (index, index - 1, index + 1):
                    if not 0 <= candidate < len(rows):
                        continue
                    nearby = rows[candidate]
                    pos = bisect_left(nearby, word["x0"], key=lambda part: part["x0"])
                    if not pos:
                        continue
                    base = nearby[pos - 1]
                    size = base.get("size") or 0
                    if not size or not 0 < word.get("size", 0) < size * 0.85:
                        continue
                    gap = word["x0"] - base["x1"]
                    shift = (word["top"] + word["bottom"] - base["top"] - base["bottom"]) / 2
                    if -1 <= gap <= 1.5 and size * 0.2 < abs(shift) < size * 0.8:
                        mapping = _SUPERSCRIPT if shift < 0 else _SUBSCRIPT
                        word = {**word, "text": word["text"].translate(mapping), "script": True}
                        target = candidate
                        break
            placed[target].append(word)
    return [sorted(row, key=lambda word: word["x0"]) for row in placed if row]


def _split_word_row(row: list[dict[str, Any]], *, prose: bool = False) -> list[list[dict[str, Any]]]:
    sizes = [float(item.get("size") or 0) for item in row if float(item.get("size") or 0) > 0]
    size = statistics.median(sizes) if sizes else 10.0
    gap_threshold = max(8.0, size) if prose else max(24.0, size * 2.4)
    cells: list[list[dict[str, Any]]] = []
    for word in row:
        if cells and float(word["x0"]) - float(cells[-1][-1]["x1"]) > gap_threshold:
            cells.append([])
        if not cells:
            cells.append([])
        cells[-1].append(word)
    return cells


def _extract_borderless_tables(
    rows: list[list[dict[str, Any]]],
    page_number: int,
    first_index: int,
) -> tuple[list[DocumentBlock], set[int]]:
    groups: list[list[list[list[dict[str, Any]]]]] = []
    current: list[list[list[dict[str, Any]]]] = []
    previous_top: float | None = None
    for row in rows:
        cells = _split_word_row(row)
        top = min(float(word["top"]) for word in row)
        aligned = (
            current
            and len(cells) == len(current[-1])
            and all(
                abs(float(cell[0]["x0"]) - float(previous[0]["x0"])) <= 16
                for cell, previous in zip(cells, current[-1], strict=True)
            )
            and previous_top is not None
            and top - previous_top <= 32
        )
        if current and not aligned:
            groups.append(current)
            current = []
        if 2 <= len(cells) <= 12:
            current.append(cells)
        previous_top = top
    if current:
        groups.append(current)

    blocks: list[DocumentBlock] = []
    consumed: set[int] = set()
    for group in groups:
        if len(group) < 2:
            continue
        text_rows = [
            [_join_words([str(word["text"]) for word in cell]) for cell in row]
            for row in group
        ]
        cell_lengths = [len(cell) for row in text_rows for cell in row if cell]
        # Two aligned prose columns are not a table. Require a consistent
        # data column rather than an arbitrary digit anywhere in each row.
        numeric_column = any(
            all(re.match(r"^[+−(<>=~$-]*\d", cell) and len(cell.split()) <= 3 for cell in column)
            for column in zip(*text_rows[1:])
        )
        if (
            not cell_lengths
            or statistics.median(cell_lengths) > 32
            or (not numeric_column and (len(text_rows[0]) == 2 or statistics.median(cell_lengths) > 20))
        ):
            continue
        flat_words = [word for row in group for cell in row for word in cell]
        bbox = (
            round(min(float(word["x0"]) for word in flat_words), 3),
            round(min(float(word["top"]) for word in flat_words), 3),
            round(max(float(word["x1"]) for word in flat_words), 3),
            round(max(float(word["bottom"]) for word in flat_words), 3),
        )
        table_index = first_index + len(blocks)
        if table_index >= MAX_PAGE_TABLES:
            raise _LayoutLimit(f"Page {page_number} exceeds the PDF table limit.")
        consumed.update(map(id, flat_words))
        blocks.append(DocumentBlock(
            text="\n".join(" | ".join(row) for row in text_rows),
            page_number=page_number,
            block_type="table",
            bounding_box=bbox,
            provenance={
                "table_index": table_index,
                "row_count": len(text_rows),
                "column_count": len(text_rows[0]),
                "table_settings": "text_alignment",
            },
            structured_table=build_table(
                text_rows,
                source_type="pdf",
                table_index=table_index,
                page_number=page_number,
                bounding_box=bbox,
                provenance={"table_settings": "text_alignment", "coordinate_system": "pdf_page"},
                cell_boxes=[
                    [
                        (
                            round(min(float(word["x0"]) for word in cell), 3),
                            round(min(float(word["top"]) for word in cell), 3),
                            round(max(float(word["x1"]) for word in cell), 3),
                            round(max(float(word["bottom"]) for word in cell), 3),
                        ) if cell else None
                        for cell in row
                    ]
                    for row in group
                ],
            ),
        ))
    return blocks, consumed


def _line_table_cell_boxes(table, row_count: int, column_count: int):
    """Return pdfplumber cell boxes when its table geometry exposes them."""
    table_rows = getattr(table, "rows", None)
    if not table_rows:
        return None
    result = []
    for row in list(table_rows)[:row_count]:
        cells = list(getattr(row, "cells", []) or [])[:column_count]
        result.append([
            tuple(round(float(value), 3) for value in cell) if cell is not None else None
            for cell in cells
        ] + [None] * max(0, column_count - len(cells)))
    return result + [[None] * column_count for _ in range(max(0, row_count - len(result)))]


def _words_to_lines(rows, consumed: set[int]) -> list[_Line]:
    lines: list[_Line] = []
    for row in rows:
        for segment in _split_word_row([word for word in row if id(word) not in consumed], prose=True):
            parts = []
            for i, word in enumerate(segment):
                # extract_words splits at font changes even within one word.
                if i and (word.get("script") or abs(word["x0"] - segment[i-1]["x1"]) < 0.6):
                    parts[-1] += word["text"]
                else:
                    parts.append(word["text"])
            text = _join_words(parts)
            if not text:
                continue
            sizes = [float(item.get("size") or 0) for item in segment if float(item.get("size") or 0) > 0]
            fonts = " ".join(str(item.get("fontname") or "") for item in segment).lower()
            lines.append(
                _Line(
                    text=text,
                    x0=min(float(item["x0"]) for item in segment),
                    top=min(float(item["top"]) for item in segment),
                    x1=max(float(item["x1"]) for item in segment),
                    bottom=max(float(item["bottom"]) for item in segment),
                    font_size=statistics.median(sizes) if sizes else 0.0,
                    bold="bold" in fonts or "black" in fonts or "semibold" in fonts,
                )
            )
    return lines


def _join_words(words: list[str]) -> str:
    text = " ".join(word.strip() for word in words if word.strip())
    return re.sub(r"\s+([,.;:!?%)\]])", r"\1", text).strip()


def _body_font_size(lines: list[_Line]) -> float:
    sizes = [
        round(line.font_size, 1)
        for line in lines
        if line.font_size > 0 and len(line.text) >= 20
    ]
    return Counter(sizes).most_common(1)[0][0] if sizes else 10.0


def _column_cuts(lines: list[_Line], width: float) -> list[float]:
    """Find repeated, vertically overlapping line starts across a clear gutter."""
    starts = Counter(
        round(line.x0 / 4) * 4 for line in lines
        if width * 0.2 <= line.x0 <= width * 0.8 and len(line.text) >= 4
    )
    cuts = []
    # Bound work even when a diagram contains thousands of short labels.
    for start, count in starts.most_common(16):
        if count < 2 or any(abs(start - cut) < width * 0.18 for cut in cuts):
            continue
        cut = start - 5
        right = [line for line in lines if abs(line.x0 - start) <= 3 and len(line.text) >= 4]
        top = min(line.top for line in right)
        bottom = max(line.bottom for line in right)
        left = [
            line for line in lines if line.x1 <= cut and line.bottom > top and line.top < bottom
            and len(line.text) >= 4 and line.x0 < cut - width * 0.12
        ]
        if len(left) < 2:
            continue
        # A paragraph indent or a centred formula is not a new column.
        crossing = sum(
            line.x0 < cut < line.x1 and top <= line.top < bottom for line in lines
        )
        if crossing < min(len(left), len(right)):
            cuts.append(cut)
    return sorted(cuts)


def _reading_order(
    lines: list[_Line], tables: list[DocumentBlock], page_width: float,
) -> list[_Line | DocumentBlock]:
    """Order prose and tables together, restarting columns at spanning material."""
    cuts = _column_cuts(lines, page_width)

    def box(item):
        if isinstance(item, _Line):
            return item.x0, item.top, item.x1, item.bottom
        return item.bounding_box

    ordered = []
    columns = [[] for _ in range(len(cuts) + 1)]

    def flush():
        for column in columns:
            ordered.extend(column)
            column.clear()

    lowest = 0.0
    for item in sorted([*lines, *tables], key=lambda value: (box(value)[1], box(value)[0])):
        left, top, right, bottom = box(item)
        if top - lowest > 48:
            flush()
        lowest = max(lowest, bottom)
        if any(left < cut < right for cut in cuts):
            flush()
            ordered.append(item)
            continue
        index = sum(left >= cut for cut in cuts)
        if isinstance(item, _Line) and cuts:
            item.column = index + 1
        columns[index].append(item)
    flush()
    return ordered


def _lines_to_blocks(
    lines: list[_Line | DocumentBlock],
    *,
    page_number: int,
    page_width: float,
    page_height: float,
    body_size: float,
) -> list[DocumentBlock]:
    blocks: list[DocumentBlock] = []
    current: list[_Line] = []
    current_type = "paragraph"

    def flush() -> None:
        nonlocal current
        if not current:
            return
        text, regions = _join_lines(current)
        bbox = (
            min(line.x0 for line in current),
            min(line.top for line in current),
            max(line.x1 for line in current),
            max(line.bottom for line in current),
        )
        font_size = statistics.median(
            [line.font_size for line in current if line.font_size > 0]
        ) if any(line.font_size > 0 for line in current) else None
        heading_level = _heading_level(current[0], body_size) if current_type in {"title", "heading"} else None
        blocks.append(
            DocumentBlock(
                text=text,
                page_number=page_number,
                block_type=current_type,
                bounding_box=tuple(round(value, 3) for value in bbox),
                heading_level=heading_level,
                font_size=font_size,
                provenance={"column": current[0].column, "line_count": len(current), "line_regions": regions},
            )
        )
        current = []

    previous: _Line | None = None
    for line in lines:
        if isinstance(line, DocumentBlock):
            flush()
            blocks.append(line)
            previous = None
            continue
        block_type = _line_type(
            line,
            page_number=page_number,
            page_width=page_width,
            page_height=page_height,
            body_size=body_size,
        )
        gap = line.top - previous.bottom if previous is not None else 0
        continuation = previous and (
            line.text[:1].islower() or not previous.text.endswith((".", "!", "?", ":"))
        )
        # A wrapped caption belongs to its figure, but proximity alone must
        # never absorb the following paragraph or the next caption.
        if (current and current_type == "caption" and block_type == "paragraph" and continuation
                and line.column == previous.column and abs(line.x0 - previous.x0) <= body_size * 2
                and abs(line.font_size - previous.font_size) <= 0.5 and -2 <= gap <= body_size * 0.7):
            block_type = "caption"
        elif block_type == "caption":
            flush()
        spacing = max(7.0, body_size * (1.35 if continuation else 0.9))
        incompatible = (
            current
            and (
                block_type != current_type
                or line.column != current[-1].column
                or gap > spacing
                or (gap >= 0 and not continuation and line.x0 > current[-1].x0 + body_size)
                or block_type in {"title", "heading", "list_item", "footnote"}
            )
        )
        if incompatible:
            flush()
        if not current:
            current_type = block_type
        current.append(line)
        if block_type in {"title", "heading", "list_item", "footnote"}:
            flush()
        previous = line
    flush()
    return blocks


def _line_type(
    line: _Line,
    *,
    page_number: int,
    page_width: float,
    page_height: float,
    body_size: float,
) -> str:
    clean = line.text.strip()
    if re.match(r"^(?:figure|fig\.|table)\s+\d+[.:]?", clean, flags=re.IGNORECASE):
        return "caption"
    if re.match(r"^(?:[-*•‣▪]|\(?\d+[.)]|[A-Za-z][.)])\s+", clean):
        return "list_item"
    if line.top >= page_height * 0.88 and line.font_size and line.font_size < body_size * 0.9:
        return "footnote"
    level = _heading_level(line, body_size)
    if level is not None:
        if page_number == 1 and level == 1 and line.x1 - line.x0 >= page_width * 0.35:
            return "title"
        return "heading"
    return "paragraph"


def _heading_level(line: _Line, body_size: float) -> int | None:
    clean = line.text.strip()
    if len(clean) > 180 or clean.endswith((".", ";", ",")):
        return None
    numbered = re.match(r"^(\d+(?:\.\d+){0,3})\s+\S", clean)
    if numbered and (line.bold or line.font_size > body_size or clean[numbered.end() - 1].isupper()):
        return min(4, numbered.group(1).count(".") + 1)
    ratio = line.font_size / body_size if body_size and line.font_size else 1.0
    heading_shape = (
        clean.isupper()
        or clean.istitle()
        or bool(re.match(r"^(?:abstract|introduction|methods?|results?|discussion|conclusions?|references)$", clean, re.IGNORECASE))
    )
    if ratio >= 1.45:
        return 1
    if ratio >= 1.22 and (line.bold or heading_shape):
        return 2
    if ratio >= 1.08 and line.bold and heading_shape:
        return 3
    return None


def _join_lines(lines: list[_Line]) -> tuple[str, list[tuple]]:
    """Resolve line wraps and retain the exact half-open range of every line."""
    pieces = []
    regions = []
    offset = 0
    for i, line in enumerate(lines):
        text = line.text.strip()
        following = lines[i + 1].text.lstrip() if i + 1 < len(lines) else ""
        separator = " " if following and not text.endswith("\u00ad") else ""
        if text.endswith("-") and following[:1].isalpha():
            stem = text.split()[-1][:-1]
            # Preserve visible compounds, symbols, acronyms and numeric ranges.
            compound = (
                not stem.isalpha() or len(stem) < 2 or stem.isupper() or following[0].isupper()
                or stem.casefold() in {"well", "self", "non", "cross", "real", "multi", "high", "low", "long", "short"}
                or re.match(r"^(?:based|specific|level|order|term|scale|dimensional|wise)\b", following)
            )
            if stem:
                text = text if compound else text[:-1]
                separator = ""
        text = text.replace("\u00ad", "")
        if text:
            box = tuple(round(v, 3) for v in (line.x0, line.top, line.x1, line.bottom))
            regions.append((offset, offset + len(text), *box))
            pieces.extend((text, separator))
            offset += len(text) + len(separator)
    return "".join(pieces).rstrip(), regions


def _mark_repeated_marginalia(blocks: list[DocumentBlock], heights: dict[int, float]) -> None:
    if len(heights) < 2:
        return
    candidates: dict[tuple[str, str], list[DocumentBlock]] = {}
    for block in blocks:
        if (not block.bounding_box or len(block.text) > 180 or block.block_type in {"table", "caption"}
                or block.provenance.get("line_count", 1) > 2):
            continue
        height = heights[block.page_number]
        if block.bounding_box[3] <= height * 0.1:
            side = "header"
        elif block.bounding_box[1] >= height * 0.9:
            side = "footer"
        else:
            continue
        # Normalize a running page number, never every value in body text.
        key = re.sub(r"\s+", " ", block.text.casefold()).strip()
        key = re.sub(r"^\d+\b|\b\d+(?:\s*(?:of|/)\s*\d+)?$", "#", key)
        if key:
            candidates.setdefault((side, key), []).append(block)
    threshold = max(2, (len(heights) + 1) // 2)
    for (side, _), repeated in candidates.items():
        if len({block.page_number for block in repeated}) >= threshold:
            for block in repeated:
                block.block_type = side


def _assign_heading_paths(blocks: list[DocumentBlock]) -> None:
    stack: list[tuple[int, str]] = []
    for block in blocks:
        if block.block_type in {"title", "heading"}:
            level = block.heading_level or (1 if block.block_type == "title" else 2)
            stack = [(existing_level, text) for existing_level, text in stack if existing_level < level]
            stack.append((level, block.text.strip()))
            block.heading_path = [text for _, text in stack]
        elif block.block_type not in {"header", "footer"}:
            block.heading_path = [text for _, text in stack]
