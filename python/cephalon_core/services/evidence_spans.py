"""Map an answer-local source to exact ranges of the published input.

Offsets are half-open Unicode character indexes. One rendered source may
include a sibling, caption or table continuation. A repeated or transformed
passage is recorded as ambiguous or unresolved instead of guessing an origin.
"""

import hashlib
import json
from typing import Any

from .. import storage
from ..schemas import SourceChunk
from . import document_scope, pdf_evidence, pdf_parser


def page_region(row) -> tuple[float, float, float, float] | None:
    """A chunk spanning multiple pages has no single reliable rectangle."""
    page = row["page_number"]
    if not row["bounding_box"] or not page or page < 1 or row["page_end"] not in (None, page):
        return None
    try:
        box = json.loads(row["bounding_box"])
    except (TypeError, ValueError):
        return None
    if not isinstance(box, list) or len(box) != 4 or any(type(v) not in (int, float) for v in box):
        return None
    left, top, right, bottom = box
    if 0 <= left < right <= pdf_parser.MAX_PAGE_POINTS and 0 <= top < bottom <= pdf_parser.MAX_PAGE_POINTS:
        return left, top, right, bottom
    return None


def _origin_ids(source: SourceChunk) -> tuple[str, ...]:
    assembly = source.context_assembly
    return tuple(dict.fromkeys([
        source.chunk_id, *assembly.get("expanded_chunk_ids", []), *assembly.get("layout_chunk_ids", []),
    ]))


def _published_chunks(conn, sources: list[SourceChunk]) -> dict[str, dict]:
    ids = list(dict.fromkeys(
        item for source in sources if source.document_version and not source.table_id and source.source_kind != "page_text"
        for item in _origin_ids(source)
    ))
    if not ids or conn is None:
        return {}
    predicate, params = document_scope.current_filter()
    placeholders = ",".join("?" for _ in ids)
    rows = storage.fetchall(
        conn, f"""SELECT c.id, c.doc_id, c.text, c.page_number, c.page_end, c.bounding_box, c.block_type, c.parser_version,
                         documents.content_hash, documents.active_generation
                  FROM chunks AS c JOIN documents ON c.doc_id = documents.id
                  WHERE c.id IN ({placeholders}) AND {predicate}""",
        (*ids, *params),
    )
    return {row["id"]: dict(row) for row in rows}


def _locator(text: str, chunks: list[dict]) -> dict[str, Any]:
    candidates = []
    for chunk in chunks:
        at = chunk["text"].find(text)
        if at < 0:
            continue
        if candidates or chunk["text"].find(text, at + 1) >= 0:
            return {"resolution": "ambiguous"}
        candidates.append({
            "resolution": "exact", "chunk_id": chunk["id"], "start": at, "end": at + len(text),
            "page_number": chunk["page_number"], "block_type": chunk["block_type"],
            "parser_version": chunk["parser_version"], "bounding_box": page_region(chunk),
        })
    return candidates[0] if candidates else {"resolution": "unresolved"}


def _ranges(conn, source: SourceChunk, chunks: list[dict]):
    text = source.evidence_text
    if source.source_kind == "page_text":
        yield 0, len(text), pdf_evidence.locator(conn, source)
        return
    if source.table_id and source.cells:
        yield 0, len(text), {
            "resolution": "typed", "chunk_id": source.chunk_id, "table_id": source.table_id,
            "page_number": source.page_number, "sheet_name": source.sheet_name, "operation": source.table_operation,
            "cell_refs": source.cell_refs, "operand_refs": source.verification_cell_refs, "header_refs": source.header_refs,
        }
        return
    direct = _locator(text, chunks)
    if direct["resolution"] == "exact" or not chunks or "\n" not in text:
        yield 0, len(text), direct
        return
    # Compression joins independently selected sentences with a newline.
    # Retain a bounded record even for a long, line-oriented table or code.
    start = 0
    for index, line in enumerate(text.splitlines(keepends=True)):
        if index >= 63:
            yield start, len(text), _locator(text[start:], chunks)
            break
        body = line.rstrip("\r\n")
        if body:
            yield start, start + len(body), _locator(body, chunks)
        start += len(line)


def bind_visible_evidence(conn, sources: list[SourceChunk]) -> None:
    """Annotate request-local copies with stable IDs without copying source text."""
    published = _published_chunks(conn, sources)
    for source in sources:
        chunks = [
            published[key] for key in _origin_ids(source)
            if key in published and published[key]["doc_id"] == source.doc_id
            and published[key]["content_hash"] == source.document_version
            and published[key]["active_generation"] == source.provenance.get("index_generation")
        ]
        spans = []
        for start, end, locator in _ranges(conn, source, chunks):
            identity = {
                "doc_id": source.doc_id, "document_version": source.document_version, **locator,
                "text_sha256": hashlib.sha256(source.evidence_text[start:end].encode("utf-8")).hexdigest(),
            }
            if locator["resolution"] in {"unresolved", "ambiguous"}:
                identity["anchor_chunk_id"] = source.chunk_id
            digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
            spans.append({
                **identity, "id": digest, "evidence_start": start, "evidence_end": end,
            })
        source.provenance = {**source.provenance, "evidence_spans": spans}
