"""Resolve highlights from indexed line ranges without guessing text offsets."""

from collections.abc import Iterable
import json

from . import pdf_parser


Box = tuple[float, float, float, float]
Line = tuple[int, int, Box]
MAX_PAGE_CHUNKS = 128
MAX_PAGE_LINES = 512


def _box(value) -> Box | None:
    if not isinstance(value, list) or len(value) != 4 or any(type(v) not in (int, float) for v in value):
        return None
    left, top, right, bottom = value
    if 0 <= left < right <= pdf_parser.MAX_PAGE_POINTS and 0 <= top < bottom <= pdf_parser.MAX_PAGE_POINTS:
        return left, top, right, bottom
    return None


def page_region(row) -> Box | None:
    """A chunk spanning multiple pages has no single reliable rectangle."""
    page = row["page_number"]
    if not row["bounding_box"] or not page or page < 1 or row["page_end"] not in (None, page):
        return None
    try:
        return _box(json.loads(row["bounding_box"]))
    except (TypeError, ValueError, RecursionError):
        return None


def _lines(row) -> list[Line] | None:
    """None means legacy or non-prose. Reject corrupt arrays as a whole."""
    try:
        provenance = json.loads(row["provenance_json"] or "{}")
    except (TypeError, ValueError, RecursionError):
        return []
    if not isinstance(provenance, dict) or "line_regions" not in provenance:
        return None
    regions = provenance["line_regions"]
    frame = page_region(row)
    if not frame or not isinstance(regions, list) or len(regions) > MAX_PAGE_LINES:
        return []
    lines = []
    previous = 0
    for region in regions:
        if not isinstance(region, list) or len(region) != 6:
            return []
        start, end = region[:2]
        if type(start) is not int or type(end) is not int or not previous <= start < end <= len(row["text"]):
            return []
        box = _box(region[2:])
        if not box or not (frame[0] <= box[0] < box[2] <= frame[2] and frame[1] <= box[1] < box[3] <= frame[3]):
            return []
        lines.append((start, end, box))
        previous = end
    return lines


def _covered_region(text: str, start: int, end: int, lines: Iterable[Line]) -> Box | None:
    """Require unambiguous coverage of every non-space character in the quote."""
    boxes = []
    cursor = start
    for lo, hi, box in lines:
        if lo >= end or hi <= start:
            continue
        if (boxes and lo < cursor) or text[cursor:lo].strip():
            return None
        if boxes:
            # Keep adjacent runs on one printed line (often a change of
            # font). A diagonal jump between columns or a jump back up the
            # page would enclose unrelated paragraphs.
            prev = boxes[-1]
            disjoint = box[0] >= prev[2] or box[2] <= prev[0]
            if box[1] < prev[1] - 2 or (disjoint and box[1] >= prev[3]):
                return None
        boxes.append(box)
        cursor = hi
    if not boxes or text[cursor:end].strip():
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def chunk_region(row, start: int, end: int) -> Box | None:
    lines = _lines(row)
    return page_region(row) if lines is None else _covered_region(row["text"], start, end, lines)


def passage_region(page: str, start: int, end: int, rows) -> Box | None:
    """Relate two independent text layers only through verbatim, unique lines.

    A duplicate across overlapping chunks is safe only at the same location.
    Matching never removes spaces between digits, guesses a sign or borrows a
    region from the anchor that first led retrieval to this document.
    """
    if len(rows) > MAX_PAGE_CHUNKS:
        return None
    matches = set()
    count = 0
    for row in rows:
        for lo, hi, box in _lines(row) or ():
            count += 1
            if count > MAX_PAGE_LINES:
                return None
            line = row["text"][lo:hi].replace("\n", " ")
            if len(line) < 8:
                continue
            at = page.find(line)
            if at < 0 or at >= end or at + len(line) <= start or page.find(line, at + 1) >= 0:
                continue
            matches.add((at, at + len(line), box))
    return _covered_region(page, start, end, sorted(matches))
