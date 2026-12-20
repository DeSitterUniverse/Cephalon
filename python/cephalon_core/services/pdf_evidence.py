"""Recover contiguous passages from the second reading of an already selected PDF.

A page passage has its own source label and offsets. It cannot inherit the
anchor's match score, parent chunk, or highlight rectangle.
"""

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator
import re

from .. import storage
from ..schemas import SourceAsset, SourceChunk
from . import document_scope, evidence_ledger as ledger
from . import pdf_parser, pdf_regions, section_overview
from .table_retrieval import MAX_REQUESTED_UNIT_CANDIDATES, unit_passages


MAX_DOCUMENTS = 4
MAX_PAGES = 64
MAX_PAGE_CHARS = 8192
MAX_PASSAGE = 2048
WORD = re.compile(r"\w{3,}")
SENTENCE_END = re.compile(r"""[.!?]["'’”)]?(?=\s|$)""")
ABBREVIATION = re.compile(r"\b(?:figs?|eqs?|refs?|no|vol|e\.g|i\.e|et al)\.$", re.I)
ABSTRACT = re.compile(r"\babstract\b[\s:—.-]*", re.IGNORECASE)
SECTION = re.compile(r"\s+(?:key\s*words?|index terms|(?:1[.]?|I[.])\s+introduction|introduction)\b", re.IGNORECASE)
REFERENCES = re.compile(r"(?:^|[.?]\s+)(?:\d+\.?\s+)?(?:references|bibliography)\b", re.IGNORECASE)
VISUAL_LABEL = re.compile(r"\b(fig(?:ure)?|table)\.?\s*(S?\d+(?:\.\d+)?[a-z]?)\b", re.I)
OVERVIEW = re.compile(r"\b(?:central|primary|main|key|overview|contributions?|synthesi[sz]e|summari[sz]e)\b", re.I)
AUTHORS = re.compile(r"\b(?:we|our|this (?:paper|study|work))\b", re.I)


def _terms(value: str) -> set[str]:
    return set(WORD.findall(value.casefold())) - ledger.LEDGER_STOPWORDS


def _sentence_ends(text: str) -> list[int]:
    ends = []
    for match in SENTENCE_END.finditer(text):
        if match.end() > MAX_PAGE_CHARS:
            break
        if match[0] == ".":
            before = text[max(0, match.start() - 12):match.end()]
            if ABBREVIATION.search(before):
                continue
            # Keep spaced scientific decimals such as "0 . 25" inseparable.
            if re.search(r"\d\s*\.$", before) and re.match(r"\s+\d", text[match.end():match.end() + 12]):
                continue
        ends.append(match.end())
    return ends


def _visual_labels(text: str) -> Iterator[tuple[int, tuple[str, str]]]:
    for match in VISUAL_LABEL.finditer(text):
        yield match.start(), ("table" if match[1].lower() == "table" else "figure", match[2].lower())


def _passages(text: str, label: tuple[str, str] | None = None) -> Iterator[tuple[int, str, bool]]:
    """Try an intact abstract, then overlapping windows at sentence boundaries."""
    if references := REFERENCES.search(text):
        text = text[:references.start() + 1].rstrip()
    # Compute boundaries once with a real lookahead, even at the page read
    # limit. A regex endpos at the decimal point in 9.81 would manufacture
    # an end of sentence. Never resume inside a long sentence or signed value.
    ends = _sentence_ends(text)
    if label:
        labels = list(_visual_labels(text))
        for i, (at, current) in enumerate(labels):
            if current != label:
                continue
            previous = bisect_right(ends, at)
            start = ends[previous - 1] if previous else 0
            while start < at and text[start].isspace():
                start += 1
            # Stop before the next figure/table. A figure number in another
            # caption cannot support this request merely by sharing its page.
            next_label = labels[i + 1][0] if i + 1 < len(labels) else len(text)
            last = bisect_right(ends, min(next_label, start + MAX_PASSAGE))
            if last > previous:
                yield start, text[start:ends[last - 1]], False
        return
    if (match := ABSTRACT.search(text)) and match.start() < 3000:
        start = match.start()
        boundary = SECTION.search(text, match.end())
        last = bisect_right(ends, start + MAX_PASSAGE)
        if boundary and boundary.start() <= start + MAX_PASSAGE:
            yield start, text[start:boundary.start()], True
        elif last and ends[last - 1] > match.end():
            yield start, text[start:ends[last - 1]], True

    start = first = 0
    while first < len(ends):
        last = bisect_right(ends, start + MAX_PASSAGE, lo=first)
        if last > first:
            yield start, text[start:ends[last - 1]], False
            if last == len(ends):
                break
            middle = bisect_left(ends, start + MAX_PASSAGE // 2, lo=first, hi=last)
            first = min(middle, last - 1)
        start = ends[first]
        first += 1
        while start < len(text) and text[start].isspace():
            start += 1


def _pages(conn, source: SourceChunk, anchors: list[SourceChunk] | None = None):
    predicate, params = document_scope.current_filter()
    preferred = sorted({s.page_number for s in (anchors or [source]) if s.page_number})[:MAX_PAGES]
    places = ",".join("?" for _ in preferred) or "NULL"
    return storage.fetchall(
        conn, f"""SELECT p.page_number, substr(p.text, 1, ?) AS text, documents.path
                  FROM pdf_page_texts p JOIN documents ON documents.id = p.doc_id
                  WHERE p.doc_id = ? AND documents.content_hash = ? AND documents.active_generation = ?
                    AND lower(documents.path) LIKE '%.pdf' AND {predicate}
                  ORDER BY p.page_number = ? DESC, p.page_number IN ({places}) DESC, p.page_number LIMIT ?""",
        (MAX_PAGE_CHARS + 12, source.doc_id, source.document_version, source.provenance["index_generation"],
         *params, source.page_number, *preferred, MAX_PAGES),
    )


def _best_passage(rows, query: str, requirement: dict, anchors: list[SourceChunk], unsafe: Callable[[str], bool]):
    terms = _terms(query)
    labels = {label for _, label in _visual_labels(query)}
    label = next(iter(labels)) if len(labels) == 1 else None
    overview = OVERVIEW.search(query) and not labels
    needs = [ledger.EVIDENCE_NEED_PATTERNS[key] for key in requirement.get("evidence_need", [])
             if key in ledger.EVIDENCE_NEED_PATTERNS]
    pages = {source.page_number for source in anchors}
    known_texts = [source.evidence_text if source.evidence_text is not None else source.snippet for source in anchors]
    best = None
    best_score = 0
    for row in rows:
        if unsafe(row["text"]):
            continue
        if section := requirement.get("requested_section"):
            passage = section_overview.excerpt(row["text"], section)
            if passage and passage[0] + len(passage[1]) <= MAX_PAGE_CHARS:
                start, text = passage
                if any(text in known for known in known_texts):
                    return None
                return row, start, text
            continue
        for start, text, abstract in _passages(row["text"], label):
            if len(text) < (45 if label else 90) or ledger.REFERENCE_ONLY_RE.search(text):
                continue
            hits = len(terms & _terms(text))
            if not needs and not label and (not terms or hits < min(2, len(terms))):
                continue
            if any(text in known for known in known_texts):
                continue
            coverage = sum(bool(pattern.search(text)) for pattern in needs)
            if needs and (not coverage or not ledger.is_qualifying_evidence(text)):
                continue
            # Overview requests benefit from the authors' intact summary.
            # A direct fact lookup must stand on its own query-term match.
            score = hits + 3 * coverage + (4 if abstract and needs else 0)
            score += 0.25 * (row["page_number"] in pages)
            if label:
                score += 2 if VISUAL_LABEL.match(text) else 1
            if needs and overview and row["page_number"] <= 2 and AUTHORS.search(text):
                # Journals often print the authors' summary without an
                # Abstract heading. This is only a ranking cue for ordinary
                # overview questions, never proof of a requested section.
                score += 2
            if score > best_score:
                best = row, start, text
                best_score = score
    return best


def _page_source(anchor: SourceChunk, row, start: int, text: str, *, rank: int, source_id: int) -> SourceChunk:
    number = row["page_number"]
    return SourceChunk(
        rank=rank, source_id=f"S{source_id}",
        doc_id=anchor.doc_id, doc_name=anchor.doc_name, document_version=anchor.document_version,
        chunk_id=f"{anchor.doc_id}:page:{number}", source_kind="page_text", block_type="page_text",
        page_number=number, page_end=number, score=0, snippet=text[:500], evidence_text=text,
        provenance={"document_path": row["path"], "index_generation": anchor.provenance["index_generation"],
                    "page_start": start},
    )


def _linked_figure(conn, source: SourceChunk) -> SourceAsset | None:
    """Require one same-page placement and its exact caption in the visible passage."""
    text = source.evidence_text or ""
    labels = {label for _, label in _visual_labels(text) if label[0] == "figure"}
    if len(labels) != 1:
        return None
    predicate, params = document_scope.current_filter()
    rows = storage.fetchall(
        conn, f"""SELECT a.id, a.page_number, a.page_number AS page_end, a.bounding_box,
                         a.caption, a.mime_type, a.width, a.height
                  FROM document_assets a JOIN documents ON documents.id = a.doc_id
                  WHERE a.doc_id = ? AND a.page_number = ? AND documents.content_hash = ?
                    AND documents.active_generation = ? AND a.caption IS NOT NULL AND {predicate}
                  LIMIT ?""",
        (source.doc_id, source.page_number, source.document_version, source.provenance["index_generation"],
         *params, pdf_parser.MAX_PAGE_IMAGES + 1),
    )
    if len(rows) > pdf_parser.MAX_PAGE_IMAGES:
        return None
    label, = labels
    matching = [row for row in rows if next(_visual_labels(row["caption"]), None) == (0, label)]
    if len(matching) != 1:
        return None
    image = matching[0]
    box = pdf_regions.page_region(image)
    if not box or not image["mime_type"].startswith("image/") or text.count(image["caption"]) != 1:
        return None
    return SourceAsset(
        asset_id=image["id"], page_number=image["page_number"], bounding_box=box,
        caption=image["caption"], mime_type=image["mime_type"], width=image["width"], height=image["height"],
        url=f"/documents/{source.doc_id}/assets/{image['id']}",
    )


def _reading_key(value: str) -> str:
    # Keep case, sign and uncertainty. The two micro characters denote the same prefix.
    return "".join(value.split()).replace("μ", "µ").replace("−", "-")


def extra_measurements(
    conn, prompt: str, anchor: SourceChunk, known: list[str], *, next_id: int, slots: int,
    unsafe: Callable[[str], bool],
) -> list[SourceChunk]:
    """Recover additional readings from a single, already scoped PDF."""
    remaining = MAX_REQUESTED_UNIT_CANDIDATES - len(known)
    if not conn or not anchor.document_version or not anchor.provenance.get("index_generation"):
        return []
    if remaining <= 0 or slots <= 0:
        return []
    seen = {_reading_key(v) for v in known}
    output = []
    for row in _pages(conn, anchor):
        text = row["text"]
        if unsafe(text):
            continue
        if reference := REFERENCES.search(text):
            text = text[:reference.start() + 1].rstrip()
        for start, passage, values in unit_passages(prompt, text, set(), max_end=MAX_PAGE_CHARS):
            added = []
            for value in values:
                key = _reading_key(value)
                if key not in seen and len(added) < remaining:
                    added.append(value)
                    seen.add(key)
            if not added:
                continue
            index = next_id + len(output)
            source = _page_source(anchor, row, start, passage, rank=index, source_id=index)
            source.provenance["requested_unit_candidates"] = added
            output.append(source)
            remaining -= len(added)
            if not remaining or len(output) == slots:
                return output
    return output


def supplements(
    conn, prompt: str, sources: list[SourceChunk], requirements: list[dict], *, next_id: int,
    unsafe: Callable[[str], bool],
) -> list[SourceChunk]:
    if conn is None or not sources or any(s.table_id or s.table_operation for s in sources):
        return []
    named = [r for r in requirements if r.get("named_document")]
    query = ledger.TARGET_CLAUSE.sub(" ", prompt)
    for item in named:
        for title in [item["requested_title"], *item.get("excluded_titles", [])]:
            query = re.sub(re.escape(title), " ", query, flags=re.IGNORECASE)
    documents: dict[str, list[SourceChunk]] = {}
    for source in sources:
        if (source.page_number and source.document_version and source.provenance.get("index_generation")
                and source.source_kind != "page_text" and source.doc_id != "core_memory"):
            documents.setdefault(source.doc_id, []).append(source)
    output = []
    next_rank = max(source.rank for source in sources) + 1
    searched = 0
    for anchors in documents.values():
        anchor = anchors[0]
        requirement = next((r for r in named if ledger.document_identity_matches(r, anchor)), {})
        if not named and (section := section_overview.requested(query)):
            requirement = {"requested_section": section}
        if named and (not requirement or requirement.get("requested_unit")):
            continue
        if searched >= MAX_DOCUMENTS:
            break
        searched += 1
        match = _best_passage(_pages(conn, anchor, anchors), query, requirement, anchors, unsafe)
        if not match:
            continue
        row, start, text = match
        source = _page_source(
            anchor, row, start, text, rank=next_rank + len(output), source_id=next_id + len(output),
        )
        if figure := _linked_figure(conn, source):
            source.assets = [figure]
            source.provenance["asset_ids"] = [figure.asset_id]
        output.append(source)
    return output


def locator(conn, source: SourceChunk) -> dict:
    """Recheck the exact packed text against the current scoped publication."""
    unresolved = {"resolution": "unresolved"}
    start = source.provenance.get("page_start")
    if conn is None or type(start) is not int or start < 0 or not source.evidence_text:
        return unresolved
    predicate, params = document_scope.current_filter()
    scope = (source.doc_id, source.page_number, source.document_version, source.provenance.get("index_generation"), *params)
    row = storage.fetchone(
        conn, f"""SELECT p.text, documents.parser_version
                  FROM pdf_page_texts p JOIN documents ON documents.id = p.doc_id
                  WHERE p.doc_id = ? AND p.page_number = ? AND documents.content_hash = ?
                    AND documents.active_generation = ? AND {predicate}""",
        scope,
    )
    end = start + len(source.evidence_text)
    if not row or row["text"][start:end] != source.evidence_text:
        return unresolved
    rows = storage.fetchall(
        conn, f"""SELECT c.text, c.page_number, c.page_end, c.bounding_box, c.provenance_json
                  FROM chunks c JOIN documents ON documents.id = c.doc_id
                  WHERE c.doc_id = ? AND c.page_number = ? AND documents.content_hash = ?
                    AND documents.active_generation = ? AND {predicate} LIMIT ?""",
        (*scope, pdf_regions.MAX_PAGE_CHUNKS + 1),
    )
    return {
        "resolution": "exact", "chunk_id": source.chunk_id, "start": start, "end": end,
        "bounding_box": pdf_regions.passage_region(row["text"], start, end, rows),
        "page_number": source.page_number, "block_type": "page_text", "parser_version": row["parser_version"],
    }
