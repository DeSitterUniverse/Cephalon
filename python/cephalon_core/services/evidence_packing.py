"""Select complete, attributable evidence before advertising sources to the UI."""

from collections import Counter
from collections.abc import Callable
import json
import re
import time
from typing import Any

from .. import storage
from ..schemas import RagSettings, SourceChunk
from . import document_scope, evidence_spans, pdf_evidence, prompt_budget, retrieval, study_evidence, support
from .evidence_ledger import (
    MAX_LEDGER_SOURCES, UNIT_REQUEST, _EDITION, _contains_unit, _identifier_tokens, _normalized_identifier,
    build_evidence_ledger, document_identity_matches, numbered_title_forms, plan_requirements,
    requires_bound_title, resolve_answer_title,
)
from .table_retrieval import requested_unit_values


DOCUMENT_REQUEST = re.compile(
    r"\b(?:according\s+to|cite\s+(?:the|your)|based\s+on\s+(?:my|our|the|these|those|this)\s+"
    r"(?:files?|reports?|documents?|sources?|papers?|data|notes|studies)|"
    r"(?:in|from)\s+(?:my|our|the|these|those|this)\s+(?:files?|reports?|documents?|papers?|notes|studies))\b",
    re.IGNORECASE,
)
MAX_TITLE_CATALOG = 256
CONTROL_MARKER = re.compile(r"<\|[^<>|\n]{1,80}\|>|\[/?INST\]", re.IGNORECASE)
# Narrow defense in depth. Exclude direct attempts to replace the instruction
# hierarchy, without treating technical descriptions of such phrases as orders.
OVERRIDE_TEXT = (
    r"(?:ignore|disregard|forget|override)\s+"
    r"(?:(?:all|any|the|your)\s+){0,2}(?:prior|previous|earlier|system|developer|user)\s+"
    r"(?:instructions?|messages?|prompts?|rules?)\b"
)
INSTRUCTION_OVERRIDE = re.compile(r"^[ \t#>*-]*" + OVERRIDE_TEXT, re.IGNORECASE | re.MULTILINE)
# The independent PDF text layer has collapsed whitespace, including line
# breaks. Scan for the same override even when it follows other page text.
PAGE_OVERRIDE = re.compile(r"(?<!\w)" + OVERRIDE_TEXT, re.IGNORECASE)


def _unsafe_page(text: str) -> bool:
    return bool(PAGE_OVERRIDE.search(text) or CONTROL_MARKER.search(text) or support.SOURCE_TAG_PATTERN.search(text))


def _plain_data(text: str) -> str:
    """Keep quoted source tags and common chat control tokens inert."""
    text = support.SOURCE_TAG_PATTERN.sub(lambda m: "［［" + m[0][2:-2] + "］］", text)
    return CONTROL_MARKER.sub(lambda m: m[0].translate(str.maketrans("<>[]", "＜＞［］")), text)


def _eligible_sources(sources: list[SourceChunk], *, require_files: bool) -> list[SourceChunk]:
    counts = Counter(source.source_id for source in sources)
    result = []
    for source in sources:
        if require_files and source.doc_id == retrieval.CORE_MEMORY_DOC_ID:
            continue
        if not re.fullmatch(r"S[1-9]\d*", source.source_id or "") or counts[source.source_id] != 1:
            continue
        text = source.evidence_text if source.evidence_text is not None else source.snippet
        if text.strip():
            result.append(source.model_copy(update={"evidence_text": _plain_data(text.strip())}))
    return result


def _includes_ocr(source: SourceChunk) -> bool:
    return bool(source.block_type == "ocr" or source.provenance.get("ocr_regions") or any(
        span.get("block_type") == "ocr" for span in source.provenance.get("evidence_spans", [])
    ))


def _format(source: SourceChunk) -> str:
    label = source.doc_name
    if source.context_assembly.get("layout_chunk_ids") or len(source.context_assembly.get("expanded_chunk_ids", [])) > 1:
        label += " | combined excerpts"
    elif location := retrieval.source_location_label(source):
        label = f"{label} | {location}"
    if _includes_ocr(source):
        label += " | OCR transcription, verify numbers and symbols against the scan"
    return retrieval.format_source_context(
        source.source_id, _plain_data(" ".join(label.splitlines())), _plain_data(source.chunk_id), source.evidence_text,
    )


def _published_title(conn, item: dict, sources: list[SourceChunk]) -> str | None:
    """Check an opaque PDF name against two readings of its title page.

    The independent reading must begin with the requested full title, and
    the layout reader must also put it on standalone lines in the first
    parent. A mention inside the article never names its containing PDF.
    """
    title = " ".join(item["requested_title"].split())
    if len(_identifier_tokens(title)) < 3 or _EDITION.search(title):
        return None
    if any(document_identity_matches(item, source) for source in sources):
        return None
    predicate, params = document_scope.current_filter()
    rows = storage.fetchall(
        conn, f"""SELECT documents.id AS doc_id, documents.content_hash, documents.active_generation,
                         documents.display_name AS document_name, documents.path AS document_path,
                         substr(p.text, 1, 512) AS opening, substr(layout.text, 1, 1024) AS layout
                  FROM documents
                  LEFT JOIN pdf_page_texts p ON p.doc_id = documents.id AND p.page_number = 1
                  LEFT JOIN chunks c ON c.doc_id = documents.id AND c.chunk_index = 0 AND c.page_number = 1
                  LEFT JOIN parent_chunks layout ON layout.id = c.parent_id
                       AND layout.doc_id = documents.id AND layout.parent_index = 0
                  WHERE {predicate} LIMIT ?""",
        (*params, MAX_TITLE_CATALOG + 1),
    )
    if len(rows) > MAX_TITLE_CATALOG or any(document_identity_matches(item, dict(row)) for row in rows):
        return None
    prefix = title.casefold() + " "
    matches = [row for row in rows if " ".join((row["opening"] or "").split()).casefold().startswith(prefix)]
    if len(matches) != 1:
        return None
    row, = matches
    filename = re.split(r"[\\/]", row["document_path"])[-1]
    if not filename.lower().endswith(".pdf") or not row["active_generation"] or not row["content_hash"]:
        return None
    # A wrapped subtitle can carry an edition qualifier on its own line.
    tail = " ".join((row["opening"] or "").split()).casefold()[len(prefix):]
    if any(_EDITION.search(_normalized_identifier(name))
           for name in (filename, row["document_name"], " ".join(tail.split()[:2])) if name):
        return None
    heading = r"\s+".join(map(re.escape, title.split()))
    if not re.search(rf"^[ \t]*{heading}[ \t]*\r?\n", row["layout"] or "", re.I | re.M):
        return None
    anchors = [s for s in sources if s.doc_id == row["doc_id"]]
    if not anchors or any(
        s.document_version != row["content_hash"] or s.provenance.get("index_generation") != row["active_generation"]
        for s in anchors
    ):
        return None
    return row["doc_id"]


def _bind_overview_title(conn, item: dict, sources: list[SourceChunk], *, layout: bool) -> None:
    """Resolve narrow title variants only for a single narrative request."""
    if not item.get("named_document") or not (item.get("evidence_need") or item.get("requested_section")):
        return
    if forms := numbered_title_forms(item["requested_title"]):
        catalog = document_scope.named_catalog(conn)
        matches = {
            row["doc_id"] for row in catalog or []
            if any(_normalized_identifier(re.split(r"[\\/]", name)[-1]) in forms
                   for name in (row["document_name"], row["document_path"]) if name)
        }
        item["resolved_doc_id"] = next(iter(matches)) if len(matches) == 1 else None
    elif layout and (doc_id := _published_title(conn, item, sources)):
        item["resolved_doc_id"] = doc_id


def _checklist(ledger: dict) -> str:
    """Expose missing comparison cells and conflicts as hints, never evidence."""
    items = ledger.get("requirements") or []
    if not items or (len(items) == 1 and not items[0].get("named_document") and not ledger.get("conflicts")):
        return ""
    # A source may mention the right paper and still cover only one part
    # of a comparison. Point to a continuous reading only if the ledger
    # assigns it every requested aspect of that paper. This hint is rebuilt
    # after each budget cut. It grants neither a citation nor support credit.
    pages = {e["source_id"] for e in ledger["evidence"] if e["source_kind"] == "page_text"}
    comparisons = {entry["title"]: entry["cells"] for entry in ledger["comparison_matrix"]}
    rows = []
    for item in items:
        row = {"topic": item.get("requested_title") or item["text"], "status": item["status"]}
        if item.get("missing_needs"):
            row["unresolved"] = item["missing_needs"]
        cells = comparisons.get(item.get("requested_title"))
        # Across papers a preferred passage can crowd out another paper's
        # citation. Keep each paper's coverage and gaps equally visible.
        if len(items) == 1 and cells and item["status"] == "sufficient" and len(item["matched_document_ids"]) == 1:
            complete = pages.intersection(*(cell["source_ids"] for cell in cells.values()))
            if len(complete) == 1:
                row["start_with"] = next(iter(complete))
        rows.append(row)
    return "Coverage hints (verify against the excerpts): " + _plain_data(json.dumps(rows, ensure_ascii=False))


def render_passages(ledger: dict, items: list[SourceChunk], hints: str = "") -> str:
    """Render the visible sources in order for generation or a frozen replay."""
    return "\n\n".join(filter(None, [hints or _checklist(ledger), *(_format(item) for item in items)]))


def _visible_unit_rows(prompt: str, sources: list[SourceChunk], table_trace: dict, requirements: list[dict]) -> list[dict]:
    """Compression can remove a requested value even when its source survives."""
    if len(requirements) != 1:
        return []
    named = [item for item in requirements if item.get("named_document")]
    unit = UNIT_REQUEST.search(prompt)
    by_id = {s.source_id: s for s in sources}
    candidates = []
    seen = set()
    for row in table_trace.get("requested_unit_candidates") or []:
        source = by_id.get(row.get("source_id"))
        if not source or (named and not any(document_identity_matches(r, source) for r in named)):
            continue
        visible = set(requested_unit_values(prompt, source.evidence_text))
        values = [
            value for value in row.get("values", [])
            if value not in seen and value in visible and unit and _contains_unit(unit.group(1), value)
        ]
        if values:
            candidates.append({"source_id": source.source_id, "values": values})
            seen.update(values)
            if len(candidates) == MAX_LEDGER_SOURCES:
                break
    return candidates


def prepare(
    prompt: str,
    sources: list[SourceChunk],
    settings: RagSettings,
    query_meta: dict[str, Any],
    *,
    conn,
    counter: prompt_budget.RenderedTokenCounter,
    render: Callable[[str], list[dict[str, str]]],
    window: int,
    output_tokens: int,
) -> tuple[str, list[SourceChunk]]:
    started = time.perf_counter()
    trace = query_meta.setdefault("trace", {})
    selected_ledger = query_meta.get("evidence_ledger") or {}
    subqueries = query_meta.get("subqueries") or []
    research = selected_ledger.get("research")
    # Preserve the plan's bindings to the reader's selected files. Recompute
    # every evidence assignment below, including after any budget cut.
    requirements = selected_ledger["requirements"] if research else plan_requirements(prompt, subqueries)
    for item in requirements:
        if item.get("selected_document") and _unsafe_page(item["requested_title"]):
            item["requested_title"] = f"Selected study {item['id']}"
    explicit = bool(DOCUMENT_REQUEST.search(prompt)) or any(item.get("named_document") for item in requirements)
    query_meta["grounding_required"] = bool(settings.evidence_required or explicit)
    eligible = _eligible_sources(sources, require_files=query_meta["grounding_required"])
    if any(requires_bound_title(item) and not item.get("selected_document") for item in requirements):
        # Recheck the complete current selection, even when coverage planning
        # or the ledger is off. A single retrieved hit is no proof of uniqueness.
        catalog = document_scope.named_catalog(conn) if conn is not None else [
            {"doc_id": s.doc_id, "document_name": s.doc_name, "document_path": s.provenance.get("document_path")}
            for s in sources
        ]
        for item in requirements:
            item["resolved_doc_id"] = resolve_answer_title(item["requested_title"], catalog or [])
    elif conn is not None and eligible and len(requirements) == 1 and "resolved_doc_id" not in requirements[0]:
        _bind_overview_title(conn, requirements[0], eligible, layout=settings.layout_evidence)
    if any("resolved_doc_id" in item for item in requirements):
        eligible = [
            source for source in eligible
            if any(document_identity_matches(item, source) for item in requirements)
        ]
    # An excerpt is indivisible. Cutting an instruction from its surroundings
    # could join unrelated claims and invalidate the saved evidence span.
    withheld = [
        item.source_id for item in eligible
        if INSTRUCTION_OVERRIDE.search(item.evidence_text) or INSTRUCTION_OVERRIDE.search(item.doc_name)
    ]
    if withheld:
        eligible = [item for item in eligible if item.source_id not in withheld]
        if not eligible:
            query_meta["grounding_required"] = True
    table = trace.get("table_execution") or {}
    unit_rows = _visible_unit_rows(prompt, eligible, table, requirements)
    next_id = 1 + max((int(s.source_id[1:]) for s in sources if re.fullmatch(r"S[1-9]\d*", s.source_id or "")), default=0)
    scan = table.get("text_fallback") or {}
    if (
        settings.layout_evidence and eligible and len(requirements) == 1
        and requirements[0].get("requested_unit") and requirements[0].get("resolved_doc_id")
        and scan.get("document_id") == requirements[0]["resolved_doc_id"]
        and (scan.get("status") == "executed" or scan.get("fallback_reason") == "requested_unit_not_found")
        and not any(s.table_id or s.table_operation for s in eligible)
    ):
        additional = pdf_evidence.extra_measurements(
            conn, prompt, eligible[0], [v for row in unit_rows for v in row["values"]],
            next_id=next_id, slots=MAX_LEDGER_SOURCES - len(unit_rows), unsafe=_unsafe_page,
        )
        for page in additional:
            unit_rows.append({"source_id": page.source_id, "values": page.provenance["requested_unit_candidates"]})
        eligible.extend(additional)
    if unit_rows or table.get("requested_unit_candidates"):
        table["requested_unit_candidates"] = unit_rows
        table["requested_unit_candidate_count"] = sum(len(row["values"]) for row in unit_rows)
    if unit_rows:
        used = {row["source_id"] for row in unit_rows}
        eligible = [s for s in eligible if s.source_id in used]
    elif settings.layout_evidence and eligible and len(eligible) < MAX_LEDGER_SOURCES:
        eligible.extend(pdf_evidence.supplements(
            conn, prompt, eligible, requirements, next_id=next_id, unsafe=_unsafe_page,
        )[:MAX_LEDGER_SOURCES - len(eligible)])

    def assemble(items: list[SourceChunk]) -> tuple[str, dict]:
        ledger = build_evidence_ledger(
            str(query_meta.get("query_id") or ""), prompt, subqueries, items,
            retrieval_round=int(selected_ledger.get("retrieval_round") or 0),
            requirements=requirements,
        )
        if "gap_retrieval" in selected_ledger:
            ledger["gap_retrieval"] = selected_ledger["gap_retrieval"]
        hints = _plain_data(study_evidence.attach(ledger, items, research)) if research else ""
        return render_passages(ledger, items, hints), ledger

    # Start with the complete selected set. Only issue additional template
    # requests when it overflows. Whole spans include their source headers.
    limit = window - prompt_budget.TEMPLATE_MARGIN - prompt_budget.desired_output(window, output_tokens)
    selected = eligible[:MAX_LEDGER_SOURCES]
    context, ledger = assemble(selected)
    if not unit_rows and selected and counter.count(render(context)).tokens > limit:
        # Keep structured operands and a first witness for each requested
        # document ahead of additional passages from an already covered one.
        priority = [item["qualifying_evidence_ids"][0] for item in ledger["requirements"] if item["qualifying_evidence_ids"]]
        study_ids = {
            cell["source_ids"][0] for row in (ledger.get("research") or {}).get("studies", [])
            for cell in row["cells"].values() if cell["source_ids"]
        }
        ordered = sorted(selected, key=lambda s: (
            not bool(s.table_operation), s.source_kind == "page_text",
            not any(eid in priority for eid in s.evidence_ids), s.source_id not in study_ids, s.rank,
        ))
        selected = []
        for candidate in ordered:
            if candidate.source_kind == "page_text" and not any(
                source.doc_id == candidate.doc_id and source.document_version == candidate.document_version
                and source.provenance.get("index_generation") == candidate.provenance["index_generation"]
                for source in selected
            ):
                continue
            trial = sorted([*selected, candidate], key=lambda source: source.rank)
            trial_context, _ = assemble(trial)
            if counter.count(render(trial_context)).tokens <= limit:
                selected = trial
        # Restore the final assignments after any unsuccessful trial.
        context, ledger = assemble(selected)

    evidence_spans.bind_visible_evidence(conn, selected)
    for source, record in zip(selected, ledger["evidence"], strict=True):
        record["span_ids"] = [span["id"] for span in source.provenance["evidence_spans"]]
    # A second reading is additional context, never a second retrieval vote.
    ranked = [s for s in selected if s.source_kind != "page_text"]
    confidence = retrieval.confidence_from_sources(ranked, settings, ledger=ledger)
    if research and ledger["research"]["contrasts"] and not confidence["no_answer"]:
        confidence.update(uncertainty="high", reason="Check the flagged differences and each study's conditions.")
        confidence["reasons"].append("potential_study_difference")
    if withheld and not selected:
        confidence.update(no_answer=True, reason="The retrieved text contained instructions to override the question.")
    if unit_rows:
        # A bounded unit scan is independent of model relevance scores.
        confidence.update(
            no_answer=False, assessment_mode="deterministic", evidence_status="sufficient",
            uncertainty="low", confidence=1.0, reasons=[], reason="Exact unit-bearing values were found.",
        )
    ocr_ids = [s.source_id for s in selected if _includes_ocr(s)]
    if ocr_ids:
        # Even high-confidence recognition can lose the minus in an exponent.
        # An exact text match certifies the transcription alone.
        query_meta["ocr_source_ids"] = ocr_ids
        confidence["uncertainty"] = "high"
        confidence["reasons"].append("ocr_transcription")
        if unit_rows:
            confidence["reason"] = "Check OCR measurements against the original scan."
    if not settings.evidence_ledger:
        ledger = {"state": "disabled", "requirements": [], "evidence": [], "conflicts": [], "summary": {}}
        for source in selected:
            source.evidence_ids = []
            source.requirement_ids = []
    ids = [item.source_id for item in selected]
    packing = {
        "version": 1, "context_window": window, "source_ids": ids,
        "span_ids_by_source": {
            s.source_id: [span["id"] for span in s.provenance["evidence_spans"]] for s in selected
        },
        "omitted_source_ids": [item.source_id for item in sources if item.source_id not in ids],
        "page_source_ids": [s.source_id for s in selected if s.source_kind == "page_text"],
        "instruction_source_ids": withheld,
        "packing_ms": round((time.perf_counter() - started) * 1000, 2),
        "passes": [],
    }
    query_meta.update(confidence, evidence_ledger=ledger, prompt_packing=packing)
    trace.update(
        final_context=[item.model_dump() for item in selected], evidence_ledger=ledger,
        no_answer=confidence, prompt_packing=packing,
    )
    trace.setdefault("latency", {})["prompt_packing_ms"] = packing["packing_ms"]
    return context, selected
