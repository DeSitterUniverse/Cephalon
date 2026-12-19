"""Deterministic retrieval and answer metrics for Cephalon RAG evaluations.

The benchmark deliberately avoids using the answer model as its sole judge.
Human-authored evidence targets, lexical requirements, numeric assertions, and
citation tags produce repeatable primary scores. Model-based semantic judging
can be recorded separately by the benchmark runner, but it never replaces these
metrics or controls whether a stacked PR passes its regression gate.
"""

from __future__ import annotations

import math
import re
import time
import uuid
from collections import Counter, defaultdict
from typing import Any, Iterable

from .. import storage
from ..schemas import SourceChunk
from .claim_verification import SOURCE_TAG_PATTERN, strip_hidden_reasoning, verify_answer_claims
from .support import SOURCE_LIKE_PATTERN
from .table_models import measurement_pattern

METRICS_VERSION = 2

CITATION_PATTERN = re.compile(r"\[\[src:([A-Za-z0-9_-]+)\]\]", re.IGNORECASE)
NUMBER_PATTERN = re.compile(
    r"(?<![\w.])[-+]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?"
)
REFUSAL_MARKERS = (
    "insufficient evidence",
    "could not find sufficient supporting evidence",
    "not enough evidence",
    "cannot determine",
    "can't determine",
    "not provided in the sources",
)
REFUSAL_PREFIXES = (
    "the retrieved documents do not contain",
    "the provided documents do not contain",
    "the retrieved sources do not contain",
    "the provided sources do not contain",
    "none of the retrieved sources reference",
    "none of the provided sources reference",
    "none of the indexed sources reference",
    "i was unable to find",
    "i've reviewed all the provided sources, and none",
)


def retrieval_metrics(
    *,
    expected_doc_ids: list[str],
    expected_chunk_ids: list[str],
    retrieved: list[dict[str, Any]],
    k: int,
) -> dict[str, float]:
    """Score a ranked retrieval window against document or chunk targets.

    Chunk targets take precedence when present because they are the more
    specific evidence label. nDCG uses binary relevance and therefore remains
    interpretable across cases with different numbers of gold targets.
    """

    window = retrieved[:k]
    expected_docs = {str(value) for value in expected_doc_ids if str(value)}
    expected_chunks = {str(value) for value in expected_chunk_ids if str(value)}
    retrieved_docs = [str(item.get("doc_id", "")) for item in window]
    retrieved_chunks = [str(item.get("chunk_id") or item.get("id") or "") for item in window]

    doc_hits = len(expected_docs.intersection(retrieved_docs))
    chunk_hits = len(expected_chunks.intersection(retrieved_chunks))
    target_ids = expected_chunks or expected_docs
    ranked_ids = retrieved_chunks if expected_chunks else retrieved_docs
    # A gold document can contribute several retrieved child chunks. Counting
    # every child as a separate hit lets recall and nDCG exceed 1.0 and rewards
    # redundant context. Credit each labelled target once, at its best rank;
    # later occurrences remain in the precision denominator as redundancy.
    credited_targets: set[str] = set()
    relevance = []
    for value in ranked_ids:
        is_new_target = value in target_ids and value not in credited_targets
        relevance.append(1 if is_new_target else 0)
        if is_new_target:
            credited_targets.add(value)

    reciprocal_rank = 0.0
    for idx, relevant in enumerate(relevance, start=1):
        if relevant:
            reciprocal_rank = 1.0 / idx
            break

    relevant_result_count = sum(relevance)
    return {
        "recall_at_k": _ratio(relevant_result_count, len(target_ids)),
        "precision_at_k": _ratio(relevant_result_count, len(window)),
        "mrr": round(reciprocal_rank, 6),
        "ndcg_at_k": _ndcg(relevance, min(len(target_ids), k)),
        "expected_doc_hit_rate": _ratio(doc_hits, len(expected_docs)),
        "expected_chunk_hit_rate": _ratio(chunk_hits, len(expected_chunks)),
    }


def legacy_answer_metrics(
    *,
    item: dict[str, Any],
    answer: str,
    sources: list[dict[str, Any]],
) -> dict[str, float]:
    """Reproduce the v1 grader exclusively for historical comparisons."""

    clean_answer = str(answer or "").strip()
    answer_lower = clean_answer.casefold()
    requirements = item.get("requirements", [])
    matched_requirements = sum(1 for requirement in requirements if _requirement_matches(requirement, answer_lower))
    accepted_answers = [str(value).casefold() for value in item.get("accepted_answers", []) if str(value).strip()]
    accepted_match = not accepted_answers or any(value in answer_lower for value in accepted_answers)
    expected_refusal = bool(item.get("expected_refusal"))
    refused = any(marker in answer_lower for marker in REFUSAL_MARKERS) or answer_lower.startswith(REFUSAL_PREFIXES)
    if expected_refusal:
        accepted_match = refused

    numeric_assertions = item.get("numeric_assertions", [])
    numeric_hits = sum(1 for assertion in numeric_assertions if _numeric_assertion_matches(assertion, clean_answer))

    cited_source_ids = {match.group(1).upper() for match in CITATION_PATTERN.finditer(clean_answer)}
    available_source_ids = {
        str(source.get("source_id", "")).upper()
        for source in sources
        if str(source.get("source_id", "")).strip()
    }
    valid_citations = cited_source_ids.intersection(available_source_ids)
    invalid_citations = cited_source_ids.difference(available_source_ids)
    source_doc_ids = {
        str(source.get("doc_id", ""))
        for source in sources
        if str(source.get("doc_id", "")).strip()
    }
    expected_doc_ids = {str(value) for value in item.get("expected_doc_ids", []) if str(value)}
    expected_sources = sum(1 for doc_id in expected_doc_ids if doc_id in source_doc_ids)
    source_by_id = {
        str(source.get("source_id", "")).upper(): source
        for source in sources
        if str(source.get("source_id", "")).strip()
    }
    cited_cell_refs = {
        str(cell_ref)
        for source_id in valid_citations
        for cell_ref in source_by_id[source_id].get("cell_refs", [])
        if str(cell_ref)
    }
    gold_cell_refs = {
        str(cell_ref)
        for evidence in item.get("gold_evidence", [])
        if evidence.get("source_kind") in {"table", "cell"}
        for cell_ref in evidence.get("cell_refs", [])
        if str(cell_ref)
    }

    # Metrics with no applicable denominator are omitted instead of emitted as
    # zero. Otherwise, for example, 104 non-numeric cases would dilute the 16
    # numeric cases and make their accuracy impossible to interpret.
    metrics = {
        "correct_refusal": 1.0 if refused == expected_refusal else 0.0,
        "over_refusal": 1.0 if refused and not expected_refusal else 0.0,
    }
    if requirements:
        metrics["requirement_coverage"] = _ratio(matched_requirements, len(requirements))
    if accepted_answers:
        metrics["accepted_answer_match"] = 1.0 if accepted_match else 0.0
    if numeric_assertions:
        metrics["numeric_accuracy"] = _ratio(numeric_hits, len(numeric_assertions))
    if cited_source_ids:
        metrics["citation_precision"] = _ratio(len(valid_citations), len(cited_source_ids))
        metrics["invalid_citation_rate"] = _ratio(len(invalid_citations), len(cited_source_ids))
    if expected_doc_ids:
        metrics["citation_source_recall"] = _ratio(expected_sources, len(expected_doc_ids))
    if gold_cell_refs:
        cell_hits = cited_cell_refs.intersection(gold_cell_refs)
        metrics["cell_citation_precision"] = _ratio(len(cell_hits), len(cited_cell_refs))
        metrics["cell_citation_recall"] = _ratio(len(cell_hits), len(gold_cell_refs))
    return metrics


def _version(source: dict[str, Any]) -> str:
    provenance = source.get("provenance") or {}
    return str(source.get("document_version") or provenance.get("document_version")
               or source.get("content_hash") or provenance.get("content_hash") or "")


def _cell_keys(source: dict[str, Any]) -> set[tuple[str, str, str, str]]:
    """Addresses repeat across files, versions and even two tables on one page."""
    return {
        (str(source.get("doc_id") or ""), _version(source), str(source.get("table_id") or ""), str(ref))
        for ref in source.get("cell_refs") or [] if ref
    }


def _matches_identity(source: dict[str, Any], target: dict[str, Any]) -> bool:
    for key in ("doc_id", "table_id"):
        if target.get(key) is not None and source.get(key) != target[key]:
            return False
    if _version(target) and _version(source) != _version(target):
        return False
    if target.get("asset_id") and not any(
        asset.get("asset_id") == target["asset_id"] for asset in source.get("assets") or []
    ):
        return False
    if target.get("cell_refs") and not _cell_keys(target).intersection(_cell_keys(source)):
        return False
    return True


def _matches_target(source: dict[str, Any], target: dict[str, Any]) -> bool:
    if not _matches_identity(source, target):
        return False
    text = _source_text(source)
    spans = (source.get("provenance") or {}).get("evidence_spans") or []
    if target.get("chunk_id") or target.get("page_number") is not None:
        # A sibling's words cannot qualify the retrieval anchor, or vice versa.
        locations = spans or [source]
        matches = [
            span for span in locations if all(
                target.get(key) is None or span.get(key) == target[key] for key in ("chunk_id", "page_number")
            )
        ]
        if not matches:
            return False
        text = "\n".join(
            text[span.get("evidence_start", 0):span.get("evidence_end")] for span in matches
        )
    return all(str(term).casefold() in text.casefold() for term in target.get("text_contains") or [])


_LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"})
_DISCRETIONARY_HYPHEN = re.compile(r"(?<=[^\W\d_])\u00ad\s*(?=[^\W\d_])")
_NEGATION = re.compile(r"(?:\b(?:not|no|never|without)|n['’]t)$", re.IGNORECASE)


def _layout_text(text: str) -> str:
    """Normalize only presentation. NFKC and case folding can change SI units and exponents."""
    text = _DISCRETIONARY_HYPHEN.sub("", text.translate(_LIGATURES))
    return " ".join(text.split())


def _contains_literal(text: str, term: str) -> bool:
    if not term:
        return False
    starts_number = re.match(r"[+−\-]?(?:\d|\.\d)", term)
    has_number = any(ch.isdigit() for ch in term)
    # Bound the outside edges as well as preserving the exact interior.
    # A substring of "−7 ms", "1.7 m", or "7 m/s" is not a literal "7 m".
    for match in re.finditer(re.escape(term), text):
        start, end = match.span()
        before = text[max(0, start - 16):start]
        after = text[end:end + 4]
        if (term[0].isalnum() or starts_number) and re.search(r"[\w\-−]$", before):
            continue
        if term[-1].isalnum() and re.match(r"[\w⁻⁺]", after):
            continue
        if _NEGATION.search(before.rstrip()):
            continue
        if starts_number and re.search(r"(?:[+−±\-] ?|\d,|\.)$", before):
            continue
        if term[-1].isdigit() and re.match(r"[.,]\d", after):
            continue
        if has_number and re.match(r" ?[/^·⋅⁻⁺]", after):
            continue
        return True
    return False


def _matches_literal(source: dict[str, Any], target: dict[str, Any]) -> bool:
    """Find all requested terms together in one cited, correctly located span."""
    if not target.get("text_contains"):
        return _matches_target(source, target)
    if not _matches_identity(source, target):
        return False
    terms = [_layout_text(str(term)) for term in target["text_contains"]]
    text = _source_text(source)
    spans = (source.get("provenance") or {}).get("evidence_spans") or []
    for span in spans or [source]:
        if any(target.get(key) is not None and span.get(key) != target[key] for key in ("chunk_id", "page_number")):
            continue
        if spans:
            if span.get("resolution") not in (None, "exact", "typed"):
                continue
            if span.get("doc_id") is not None and span["doc_id"] != source.get("doc_id"):
                continue
            if _version(span) and _version(span) != _version(source):
                continue
            start, end = span.get("evidence_start"), span.get("evidence_end")
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
                continue
            # Slice before normalization so a ligature expansion never shifts a location.
            excerpt = text[start:end]
        else:
            excerpt = text
        normalized = _layout_text(excerpt)
        if all(_contains_literal(normalized, term) for term in terms):
            return True
    return False


def _literal_diagnostics(cited, targets, tag_count) -> dict[str, float]:
    """Parallel diagnostic on cases with text labels. Never used for the v2 pass.

    Precision and recall retain v2 denominators, including non-text targets
    in mixed cases. Recovery counts only text targets that failed v2 and
    now align, divided by all labelled text targets. There is no partial
    credit for matching a subset of a single target's terms.
    """
    text_count = sum(bool(t.get("text_contains")) for t in targets)
    if not text_count:
        return {}
    aligned_sources = set()
    aligned_targets = recovered = 0
    for target in targets:
        matched = {idx for idx, source in enumerate(cited) if _matches_literal(source, target)}
        if not matched:
            continue
        aligned_sources.update(matched)
        aligned_targets += 1
        if target.get("text_contains") and not any(_matches_target(s, target) for s in cited):
            recovered += 1
    return {
        "citation_literal_precision": _ratio(len(aligned_sources), tag_count),
        "citation_literal_recall": _ratio(aligned_targets, len(targets)),
        "citation_layout_recovery": _ratio(recovered, text_count),
    }


def _source_text(source: dict[str, Any]) -> str:
    if source.get("evidence_text") is not None:
        return str(source["evidence_text"])
    return str(source.get("snippet") or source.get("text") or "")


def _claim_source(source: dict[str, Any]) -> SourceChunk:
    """Accept the compact benchmark payload as well as full streamed records."""
    return SourceChunk.model_validate({
        "rank": 0, "doc_id": "", "doc_name": "", "score": 0, "chunk_id": "",
        "snippet": _source_text(source), **source,
    })


def _numeric_match(assertion: dict[str, Any], text: str) -> bool:
    expected = float(assertion["expected_value"])
    tolerance = max(0.0, float(assertion.get("tolerance", 0)))
    unit = str(assertion.get("unit") or "").strip()
    pattern = measurement_pattern(unit) if unit else NUMBER_PATTERN
    # A PDF can separate a minus from its operand with a thin space. An
    # ASCII hyphen followed by a space can instead be a Markdown bullet.
    text = re.sub(r"−[^\S\r\n]*(?=\d|\.\d)", "-", text)
    for match in pattern.finditer(text):
        if match.start() and text[match.start() - 1] in "-+−":
            continue
        value = match.group(1) if unit else match.group()
        if abs(float(value.replace(",", "")) - expected) <= tolerance:
            return True
    return False


def answer_metrics(
    *, item: dict[str, Any], answer: str, sources: list[dict[str, Any]],
) -> dict[str, float]:
    """Score v2 using only cited, model-visible evidence and labelled targets.

    Unknown labels are excluded from aggregates. A labelled question with an
    empty response or missing citations is a failure, not an excluded case.
    """
    visible = strip_hidden_reasoning(answer)
    text = SOURCE_TAG_PATTERN.sub("", visible).strip()
    folded = text.casefold()
    refused = any(marker in folded for marker in REFUSAL_MARKERS) or folded.startswith(REFUSAL_PREFIXES)
    expected_refusal = bool(item.get("expected_refusal"))
    metrics: dict[str, float] = {}
    if expected_refusal:
        metrics["correct_refusal"] = float(refused)
    else:
        metrics["over_refusal"] = float(refused)
    requirements = item.get("requirements") or []
    accepted = [str(value).strip().casefold() for value in item.get("accepted_answers") or [] if str(value).strip()]
    assertions = item.get("numeric_assertions") or []
    if requirements:
        metrics["requirement_coverage"] = _ratio(
            sum(_requirement_matches(r, folded) for r in requirements), len(requirements),
        )
    if accepted:
        metrics["accepted_answer_match"] = float(
            refused if expected_refusal else any(re.search(rf"(?<!\w){re.escape(a)}(?!\w)", folded) for a in accepted)
        )
    if assertions:
        metrics["numeric_accuracy"] = _ratio(sum(_numeric_match(a, text) for a in assertions), len(assertions))

    ids = {match.group(1).upper() for match in SOURCE_TAG_PATTERN.finditer(visible)}
    malformed = sum(SOURCE_TAG_PATTERN.fullmatch(m.group()) is None for m in SOURCE_LIKE_PATTERN.finditer(visible))
    counts = Counter(str(s.get("source_id") or "").upper() for s in sources)
    cited = [
        s for s in sources
        if (sid := str(s.get("source_id") or "").upper()) in ids and counts[sid] == 1
        and (s.get("evidence_text") is None or _source_text(s).strip())
    ]
    tag_count = len(ids) + malformed
    if tag_count:
        metrics["citation_id_validity"] = _ratio(len(cited), tag_count)
        metrics["citation_precision"] = metrics["citation_id_validity"]  # Historical runner alias.
        metrics["invalid_citation_rate"] = _ratio(tag_count - len(cited), tag_count)

    gold = item.get("gold_evidence") or []
    docs = set(item.get("expected_doc_ids") or []) or {g["doc_id"] for g in gold if g.get("doc_id")}
    chunks = set(item.get("expected_chunk_ids") or [])
    if docs:
        versions = {doc: {_version(g) for g in gold if g.get("doc_id") == doc and _version(g)} for doc in docs}
        hits = {s["doc_id"] for s in cited if s.get("doc_id") in docs
                and (not versions[s["doc_id"]] or _version(s) in versions[s["doc_id"]])}
        metrics["citation_source_recall"] = _ratio(len(hits), len(docs))
    if chunks:
        metrics["citation_chunk_recall"] = _ratio(
            sum(any(_matches_target(s, {"chunk_id": chunk}) for s in cited) for chunk in chunks), len(chunks),
        )

    targets = gold or [{"chunk_id": c} for c in chunks] or [{"doc_id": d} for d in docs]
    labelled = all(any(t.get(k) for k in ("doc_id", "chunk_id", "table_id", "asset_id", "text_contains")) for t in targets)
    gold_cells = {key for t in gold for key in _cell_keys(t)}
    if gold_cells or any(t.get("source_kind") == "cell" for t in gold):
        scoped = bool(gold_cells) and all(all(key) for key in gold_cells)
        metrics["cell_citation_scorable"] = float(scoped)
        labelled = labelled and scoped
        if scoped:
            cited_cells = {key for s in cited for key in _cell_keys(s)}
            matching = gold_cells.intersection(cited_cells)
            metrics["cell_citation_precision"] = _ratio(len(matching), len(cited_cells))
            metrics["cell_citation_recall"] = _ratio(len(matching), len(gold_cells))
    if targets and labelled:
        metrics["citation_evidence_precision"] = _ratio(
            sum(any(_matches_target(s, t) for t in targets) for s in cited), tag_count,
        )
        metrics["citation_evidence_recall"] = _ratio(
            sum(any(_matches_target(s, t) for s in cited) for t in targets), len(targets),
        )
        metrics.update(_literal_diagnostics(cited, targets, tag_count))

    # Correct source identity is necessary but does not prove that the claim
    # is supported. A wrong number in a compound claim vetoes the joint pass.
    if not expected_refusal and (targets or tag_count or sources):
        audit = verify_answer_claims(visible, [_claim_source(s) for s in cited])
        claims = audit["claims"]
        metrics["claim_audit_complete"] = float(not audit["truncated"])
        if tag_count:
            attached = defaultdict(list)
            for claim in claims:
                for sid, status in claim["source_support"].items():
                    attached[sid].append(status)
            metrics["citation_support_precision"] = _ratio(
                sum(all(status == "supported" for status in statuses) for statuses in attached.values()),
                tag_count,
            )
        supported = sum(c["entailment_status"] == "entailed" for c in claims)
        cited_claims = sum(bool(c["source_ids"]) for c in claims)
        metrics["claim_support_precision"] = _ratio(supported, cited_claims)
        metrics["citation_completeness"] = _ratio(supported, len(claims))

    scorable = labelled and bool(expected_refusal or requirements or accepted or assertions)
    metrics["scorable"] = float(scorable)
    if scorable:
        checks = [
            metrics[name] == 1 for name in (
                "accepted_answer_match", "requirement_coverage", "numeric_accuracy", "citation_id_validity",
                "citation_source_recall", "citation_chunk_recall", "citation_evidence_precision",
                "citation_evidence_recall", "cell_citation_precision", "cell_citation_recall",
                "claim_support_precision", "citation_completeness", "claim_audit_complete", "citation_support_precision",
            ) if name in metrics
        ]
        metrics["end_to_end_pass"] = float(bool(text) and refused == expected_refusal and all(checks))
    return metrics


def run_eval_set(
    conn,
    eval_items: list[dict[str, Any]],
    pipeline: str,
    retrieved_by_id: dict[str, list[dict[str, Any]]],
    k: int,
    *,
    answers_by_id: dict[str, str] | None = None,
    sources_by_id: dict[str, list[dict[str, Any]]] | None = None,
    run_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist an evaluation while preserving the legacy retrieval-only API."""

    run_id = str(uuid.uuid4())
    started = int(time.time())
    answers_by_id = answers_by_id or {}
    sources_by_id = sources_by_id if sources_by_id is not None else retrieved_by_id
    rows = []
    legacy_metrics = {}
    for item in eval_items:
        item_id = str(item["id"])
        metrics = retrieval_metrics(
            expected_doc_ids=[str(value) for value in item.get("expected_doc_ids", [])],
            expected_chunk_ids=[str(value) for value in item.get("expected_chunk_ids", [])],
            retrieved=retrieved_by_id.get(item_id, []),
            k=k,
        )
        if item_id in answers_by_id:
            legacy_metrics[item_id] = legacy_answer_metrics(
                item=item, answer=answers_by_id[item_id], sources=sources_by_id.get(item_id, []),
            )
            metrics.update(
                answer_metrics(
                    item=item,
                    answer=answers_by_id[item_id],
                    sources=sources_by_id.get(item_id, []),
                )
            )
        rows.append(
            {
                "eval_id": item_id,
                "question": item.get("question", ""),
                "case": item,
                "answer": answers_by_id.get(item_id),
                "metrics": metrics,
            }
        )

    metric_names = sorted({name for row in rows for name in row["metrics"]})
    aggregate = {name: _avg(row["metrics"][name] for row in rows if name in row["metrics"]) for name in metric_names}
    aggregate["case_count"] = len(rows)
    aggregate["metric_counts"] = dict(Counter(name for row in rows for name in row["metrics"]))
    aggregate["domain_breakdown"] = _grouped_metrics(rows, "domain")
    aggregate["category_breakdown"] = _grouped_metrics(rows, "category")
    storage.save_eval_run(
        conn,
        {
            "id": run_id,
            "pipeline": pipeline,
            "top_k": k,
            "created_at": started,
            "aggregate": aggregate,
            "meta": {**(run_meta or {}), "metrics_version": METRICS_VERSION, "legacy_metrics_by_id": legacy_metrics},
            "results": rows,
        },
    )
    return storage.get_eval_run(conn, run_id)


def _requirement_matches(requirement: dict[str, Any], answer_lower: str) -> bool:
    terms = [str(value).casefold() for value in requirement.get("required_terms", []) if str(value).strip()]
    if not terms:
        return False
    matches = [term in answer_lower for term in terms]
    return any(matches) if requirement.get("match_mode") == "any" else all(matches)


def _numeric_assertion_matches(assertion: dict[str, Any], answer: str) -> bool:
    expected = float(assertion["expected_value"])
    tolerance = max(0.0, float(assertion.get("tolerance", 0.0)))
    unit = str(assertion.get("unit") or "").strip().casefold()
    if unit and unit not in answer.casefold():
        return False
    for match in NUMBER_PATTERN.finditer(answer):
        try:
            observed = float(match.group(0).replace(",", ""))
        except ValueError:
            continue
        if abs(observed - expected) <= tolerance:
            return True
    return False


def _ndcg(relevance: list[int], ideal_relevant_count: int) -> float:
    if ideal_relevant_count <= 0:
        return 0.0
    dcg = sum(value / math.log2(index + 2) for index, value in enumerate(relevance))
    ideal = sum(1.0 / math.log2(index + 2) for index in range(ideal_relevant_count))
    return round(dcg / ideal, 6) if ideal else 0.0


def _grouped_metrics(rows: list[dict[str, Any]], field: str) -> dict[str, dict[str, float]]:
    groups: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in rows:
        key = str(row.get("case", {}).get(field) or "unspecified")
        groups[key].append(row["metrics"])
    result: dict[str, dict[str, float]] = {}
    for key, metrics_rows in sorted(groups.items()):
        names = sorted({name for metrics in metrics_rows for name in metrics})
        result[key] = {
            name: _avg(metrics[name] for metrics in metrics_rows if name in metrics)
            for name in names
        }
        result[key]["case_count"] = len(metrics_rows)
    return result


def _ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round(max(0.0, min(1.0, numerator / denominator)), 6)


def _avg(values: Iterable[float]) -> float:
    materialized = list(values)
    if not materialized:
        return 0.0
    return round(sum(materialized) / len(materialized), 6)
