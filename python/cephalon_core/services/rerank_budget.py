"""Opt-in candidate reduction before listwise reranking."""

from collections import Counter
from typing import Any

from . import lexical
from .evidence_ledger import document_identity_matches


def shortlist(
    prompt: str, rows: list[dict], requirements: list[dict], *, limit: int | None, final_count: int,
) -> tuple[list[dict], dict[str, Any]]:
    """Preserve listwise order and every protected passage, even above the target.

    Input is deduplicated, with dense anchors first and then fused score order.
    The cap only applies to unreserved slots. Never shrink the final context
    quota or remove the last candidate from a source or subquery.
    """
    count = len(rows)
    sources = {row.get("doc_id") for row in rows}
    metadata = {
        "candidate_limit": limit, "fused_count": count, "submitted_count": count,
        "source_count": len(sources), "omitted_count": 0, "protected_count": 0,
        "protected_by_reason": {}, "over_limit": limit is not None and count > limit,
    }
    if limit is None or count <= max(limit, final_count):
        return rows, metadata
    patterns = lexical.protected_literals(prompt)
    if patterns is None:
        metadata["protected_by_reason"] = {"literal_overflow": count}
        metadata["protected_count"] = count
        return rows, metadata
    named = [req for req in requirements if req.get("named_document")]
    seen_sources, seen_queries, protected = set(), set(), set()
    reasons = Counter()
    for index, row in enumerate(rows):
        guards = []
        if row.get("dense_rank") == 1:
            guards.append("dense_anchor")
        if row.get("lexical_rank") == 1:
            guards.append("lexical_anchor")
        if any(pattern.search(row.get("text", "")) for pattern in patterns):
            guards.append("literal")
        if any(document_identity_matches(req, row) for req in named):
            guards.append("named_document")
        if row.get("doc_id") not in seen_sources:
            guards.append("source")
            seen_sources.add(row.get("doc_id"))
        queries = set(row.get("subquery_ids") or ())
        if queries - seen_queries:
            guards.append("subquery")
            seen_queries.update(queries)
        if guards:
            protected.add(index)
            reasons.update(guards)

    open_slots = max(limit, final_count) - len(protected)
    kept = []
    for index, row in enumerate(rows):
        if index in protected:
            kept.append(row)
        elif open_slots > 0:
            kept.append(row)
            open_slots -= 1
    metadata.update(
        protected_count=len(protected), protected_by_reason=dict(reasons), submitted_count=len(kept),
        omitted_count=count - len(kept), over_limit=len(kept) > limit,
    )
    return kept, metadata
