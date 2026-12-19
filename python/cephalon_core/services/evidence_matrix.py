"""Extract a bounded matrix of verbatim, document-specific evidence."""

import csv
import io
import json
import re
import time

from .. import storage
from ..schemas import SourceChunk
from . import document_scope, evidence_spans, pdf_parser
from .evidence_ledger import EVIDENCE_NEED_PATTERNS, LEDGER_STOPWORDS, REFERENCE_ONLY_RE


COLUMNS = {"method": "Methods", "result": "Findings", "limitation": "Limitations"}
INITIAL_LIMIT = 24
FOLLOWUP_LIMIT = 12
FOLLOWUP_SECONDS = 20
MAX_EXCERPT_CHARS = 1200
SEARCH_TERMS = {
    "method": ("method", "approach", "pipeline", "algorithm", "we used", "we use", "procedure"),
    "result": ("result", "achiev", "outperform", "show", "we found", "improv", "measured"),
    "limitation": ("limit", "challeng", "fail", "cannot", "drawback", "caveat", "weakness"),
}
TOPIC_STOPWORDS = LEDGER_STOPWORDS | {
    "method", "methods", "result", "results", "finding", "findings", "limitations", "limitation", "compare",
    "studies", "address", "across", "papers", "summarize", "summary", "research", "their", "each", "these",
}
REFERENCES = re.compile(r"^(?:references?|bibliography|works cited|literature cited)\s*[:.]?", re.I)
FIRST_PERSON = re.compile(r"\b(?:we|our|this (?:work|study|trial|method)|the authors)\b", re.I)
ABSENCE = re.compile(
    r"\b(?:no|without)\s+(?:\w+\s+){0,2}(?:results?|methods?|findings?|limitations?)\b|"
    r"\b(?:results?|methods?|findings?|limitations?)\s+(?:were |are )?(?:not|unavailable|unknown)\b",
    re.I,
)
NEGATION = re.compile(r"\b(?:not|no|never)\b", re.I)
NUMBER = re.compile(r"(?<!\w)-?\d+(?:\.\d+)?")


def _passages(conn, document: dict, *, gaps: list[str] | None = None, after: int = -1):
    """Read indexed fragments from one published file, excluding memory.

    One follow-up searches past the first page of passages for unresolved
    columns. Restrict by the indexed document ID before searching its text.
    """
    predicate, args = document_scope.current_filter()
    where = ""
    extra = []
    limit = INITIAL_LIMIT
    if gaps:
        terms = [term for gap in gaps for term in SEARCH_TERMS[gap]]
        where = "AND c.chunk_index > ? AND (" + " OR ".join("c.text LIKE ?" for _ in terms) + ")"
        extra = [after, *(f"%{term}%" for term in terms)]
        limit = FOLLOWUP_LIMIT
    return storage.fetchall(
        conn, f"""SELECT c.id, c.text, c.page_number, c.page_end, c.bounding_box,
                         c.block_type, c.section_heading, c.chunk_index
                  FROM chunks AS c JOIN documents ON documents.id = c.doc_id
                  WHERE c.doc_id = ? AND documents.content_hash = ?
                    AND documents.active_generation IS ? AND {predicate} {where}
                  ORDER BY c.chunk_index, c.id LIMIT ?""",
        (document["id"], document["content_hash"], document["active_generation"], *args, *extra, limit),
    )


def _page_region(row) -> tuple[float, float, float, float] | None:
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


def _focus(question: str) -> set[str]:
    return {
        word.casefold() for word in re.findall(r"[\w-]+", question)
        if word.casefold() not in TOPIC_STOPWORDS and (len(word) >= 3 or any(c.isdigit() for c in word))
    }


def _collect(rows, focus: set[str], candidates: dict, columns, retrieval_round: int) -> None:
    for row in rows:
        heading = row["section_heading"] or ""
        if REFERENCES.match(heading) or REFERENCE_ONLY_RE.match(row["text"]):
            continue
        if row["block_type"] in {"heading", "header", "footer", "reference", "bibliography"}:
            continue
        for raw in re.split(r"(?<=[.!?])\s+|\n+", row["text"]):
            sentence = raw.strip()
            if REFERENCES.match(sentence):
                break
            if len(sentence) > MAX_EXCERPT_CHARS or sentence.endswith("?") or len(sentence.split()) < 7:
                continue
            if ABSENCE.search(sentence):
                continue
            if re.search(r"\bet al\.|\bdoi[:\s]|https?://", sentence, re.I) and not FIRST_PERSON.search(sentence):
                continue
            terms = set(re.findall(r"[\w-]+", (heading + " " + sentence).casefold()))
            overlap = len(focus & terms)
            if focus and not overlap:
                continue
            for column in columns:
                marker = EVIDENCE_NEED_PATTERNS[column]
                if not marker.search(sentence) and not (column == "result" and re.search(r"\bwe found\b", sentence, re.I)):
                    continue
                quality = (
                    overlap, bool(marker.search(heading)), bool(FIRST_PERSON.search(sentence)),
                    column == "result" and bool(NUMBER.search(sentence)),
                )
                candidates[column].append((quality, row, sentence, retrieval_round))


def _disagree(left: str, right: str) -> bool:
    """Flag strictly parallel sentences with differing values or polarity."""
    def key(text):
        return " ".join(NEGATION.sub("", NUMBER.sub("#", text.casefold())).split())

    return key(left) == key(right) and (
        NUMBER.findall(left) != NUMBER.findall(right) or bool(NEGATION.search(left)) != bool(NEGATION.search(right))
    )


def review_document(conn, document: dict, position: int, question: str) -> dict:
    candidates = {key: [] for key in COLUMNS}
    focus = _focus(question)
    initial = _passages(conn, document)
    _collect(initial, focus, candidates, COLUMNS, 0)
    gaps = [key for key, matches in candidates.items() if not matches]
    followup = {"attempted": False, "targets": gaps, "candidates": 0}
    if gaps and len(initial) == INITIAL_LIMIT:
        started = time.monotonic()
        followup.update(attempted=True)
        extra = _passages(conn, document, gaps=gaps, after=initial[-1]["chunk_index"])
        followup["candidates"] = len(extra)
        proposed = {gap: [] for gap in gaps}
        _collect(extra, focus, proposed, gaps, 1)
        if time.monotonic() - started >= FOLLOWUP_SECONDS:
            followup["status"] = "timeout"
        else:
            candidates.update(proposed)
            followup["status"] = "completed"

    name = document["display_name"] or re.split(r"[\\/]", document["path"])[-1]
    sources: dict[tuple, SourceChunk] = {}
    cells = {}
    for column, matches in candidates.items():
        selected = []
        if matches:
            ranked = sorted(matches, key=lambda m: m[0], reverse=True)
            selected.append(ranked[0])
            conflict = next((m for m in ranked[1:] if _disagree(ranked[0][2], m[2])), None)
            if conflict:
                selected.append(conflict)
        evidence = []
        for _, row, excerpt, retrieval_round in selected:
            key = (row["id"], excerpt)
            if key not in sources:
                rank = position * len(COLUMNS) * 2 + len(sources) + 1
                sources[key] = SourceChunk(
                    rank=rank, source_id=f"S{rank}", doc_id=document["id"], doc_name=name,
                    document_version=document["content_hash"], chunk_id=row["id"], score=0,
                    snippet=excerpt, evidence_text=excerpt, source_kind="text",
                    page_number=row["page_number"], page_end=row["page_end"], bounding_box=_page_region(row),
                    provenance={"index_generation": document["active_generation"]},
                    section_heading=row["section_heading"],
                    block_type=row["block_type"], retrieval_round=retrieval_round,
                )
            evidence.append(sources[key])
        cells[column] = {
            "status": "conflicting" if len(evidence) > 1 else "sufficient" if evidence else "missing",
            "evidence": evidence,
        }

    evidence_spans.bind_visible_evidence(conn, list(sources.values()))
    for cell in cells.values():
        cell["evidence"] = [source.model_dump(exclude_none=True, exclude_defaults=True) for source in cell["evidence"]]
    return {
        "doc_id": document["id"], "doc_name": name, "document_version": document["content_hash"],
        "index_generation": document["active_generation"],
        "cells": cells, "followup": followup, "initial_candidates": len(initial),
    }


def _csv_field(text: str) -> str:
    # Quoting alone does not stop spreadsheet clients interpreting formulas.
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def _markdown(text: str) -> str:
    clean = " ".join(text.splitlines())
    return re.sub(r"([\\|*_\[\]<>!])", r"\\\1", clean)


def export(review: dict, format: str) -> str:
    """Export self-contained quotations and coordinates, including open gaps."""
    stream = io.StringIO()
    writer = csv.writer(stream)
    if format == "csv":
        writer.writerow(["Document", "Document ID", "Version", "Topic", "Status", "Citation", "Page", "Chunk", "Excerpt"])
    else:
        stream.write("# Evidence review\n\n")
        if review["question"]:
            stream.write(_markdown(review["question"]) + "\n\n")
        stream.write(f"Reviewed {review['completed']} of {review['total']} files. Missing topics may need manual review.\n\n")
    for row in review["rows"]:
        if format == "markdown":
            stream.write(f"## {_markdown(row['doc_name'])}\n\n")
            stream.write(f"Document {_markdown(row['doc_id'])} · Version {_markdown(row['document_version'])}\n\n")
        for key, title in COLUMNS.items():
            cell = row["cells"][key]
            if format == "markdown":
                stream.write(f"### {title} ({cell['status']})\n\n")
            for source in cell["evidence"] or [{}]:
                fields = [
                    row["doc_name"], row["doc_id"], row["document_version"], title, cell["status"],
                    source.get("source_id", ""), str(source.get("page_number", "")),
                    source.get("chunk_id", ""), source.get("evidence_text", ""),
                ]
                if format == "csv":
                    writer.writerow([_csv_field(text) for text in fields])
                elif source:
                    page = f" · Page {fields[6]}" if fields[6] else ""
                    stream.write(f"> {_markdown(fields[8])}\n\n{fields[5]}{page} · Chunk {_markdown(fields[7])}\n\n")
                else:
                    stream.write("No qualifying excerpt found.\n\n")
    return stream.getvalue()
