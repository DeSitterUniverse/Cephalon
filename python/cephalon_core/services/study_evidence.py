"""Project a research request's actual evidence into a study comparison.

Rows are search aids, never support verdicts. Rebuild them after every
selection change so a missing or rejected passage cannot become a citation.
"""

from decimal import Decimal
from itertools import combinations, islice
import json
import re

from ..schemas import SourceChunk
from . import document_scope
from .evidence_ledger import (
    DISPUTE, MAX_CONFLICT_COMPARISONS, MAX_EVIDENCE_PER_REQUIREMENT, MAX_RESEARCH_STUDIES,
    REFERENCE_ONLY_RE, UNIT_REQUEST, document_identity_matches, plan_requirements,
    requested_evidence_needs, requires_bound_title, resolve_answer_title, resolve_title,
)


COMPARISON = re.compile(
    r"\b(?:compar\w*|contrast\w*|synthesi[sz]\w*|"
    r"across (?:the |these |selected )*(?:studies|papers|documents|reports))\b", re.I,
)
CONDITION = re.compile(
    r"\b(?:conditions?|population|cohort|participants?|subjects?|patients?|datasets?|"
    r"sample size|test set|control group|baseline|randomi[sz]ed|temperature|follow[- ]up|n\s*=\s*\d+)\b",
    re.I,
)
# Compare only explicit, like-labelled quantities on the same axis. Preserve
# case-sensitive units and signs. "50 ms" and "20 ms" can describe different
# outcomes on the same page and do not by themselves establish a difference.
MEASURE = re.compile(
    r"(?i:\b(accuracy|recall|precision|latency|duration|throughput|response time|"
    r"survival|mortality|prevalence|incidence|yield|temperature|error rate)\b)"
    r"(?i:\s*(?:was|is|of|reached|averaged|=|:))?\s*"
    r"([−+-]?\d{1,15}(?:\.\d{1,12})?)\s*(%|ms|s|min|h|°C|K|Hz|kHz|g|kg|mg|mm|cm|m)"
    r"(?![\w/^·⋅])",
)
EFFECT = re.compile(
    r"\b(?:(did not|failed to|does not|never|didn['’]t|doesn['’]t)\s+)?(?:significantly\s+)?"
    r"(improve|reduce|increase|decrease)(?:d|s)?\s+"
    r"(?:(?:the|mean|average)\s+)?([\w-]{4,})\b", re.I,
)
SAMPLE = re.compile(r"(?<![\w.,−+-])([1-9]\d{0,8})\s+(participants|patients|subjects|samples)\b", re.I)
MAX_CONTRASTS = 6


def requirements_for(conn, prompt: str, subqueries: list[dict]) -> list[dict]:
    """Prefer explicit titles, then a small, explicitly selected comparison set.

    Resolve inside the active document selection before a search is ever
    narrowed to one study. Never infer a named set from the whole library.
    """
    requirements = plan_requirements(prompt, subqueries, research=True)
    named = [row for row in requirements if row["named_document"]]
    if not named:
        comparison = COMPARISON.search(prompt) or DISPUTE.search(prompt)
        if conn is None or not document_scope.is_restricted() or UNIT_REQUEST.search(prompt) or not comparison:
            return requirements
        catalog = document_scope.named_catalog(conn, limit=MAX_RESEARCH_STUDIES)
        if catalog is None:
            # A comparison over a larger selection remains a general scoped
            # search. Never let the first ten filenames stand for the whole set.
            return [{**item, "study_limit": True} for item in requirements]
        if not catalog:
            return requirements
        needs = requested_evidence_needs(prompt) or ["result"]
        ordered = sorted(catalog, key=lambda d: (d["document_name"] or "", d["doc_id"]))
        return [
            {
                "id": f"R{idx}", "named_document": True, "subquery_id": "",
                "requested_title": (doc["document_name"] or f"Selected paper {idx}")[:240],
                "resolved_doc_id": doc["doc_id"], "selected_document": True,
                "text": prompt, "evidence_need": needs,
            }
            for idx, doc in enumerate(ordered, start=1)
        ]
    if conn is not None:
        catalog = document_scope.named_catalog(conn)
        for row in named:
            strict = requires_bound_title(row)
            if catalog is None:
                row["catalog_limit"] = True
                row["resolved_doc_id"] = None
                continue
            resolve = resolve_answer_title if strict else resolve_title
            doc_id = resolve(row["requested_title"], catalog)
            if doc_id or strict:
                row["resolved_doc_id"] = doc_id
                continue
            # A short citation may fit several editions. Never bind a row to
            # the first search hit or merge evidence across matching files.
            # Leave unmatched names open for the independent PDF title check.
            matches = {d["doc_id"] for d in catalog if document_identity_matches(row, d)}
            if matches:
                row["resolved_doc_id"] = next(iter(matches)) if len(matches) == 1 else None
    return requirements


def text_of(source: SourceChunk) -> str:
    return (source.evidence_text if source.evidence_text is not None else source.snippet).strip()


def has_conditions(text: str) -> bool:
    return bool((CONDITION.search(text) or SAMPLE.search(text))
                and not REFERENCE_ONLY_RE.search(text) and len(text.split()) >= 8)


def _cell(ids: list[str]) -> dict:
    return {"status": "located" if ids else "missing", "source_ids": ids[:MAX_EVIDENCE_PER_REQUIREMENT]}


def study_bindings(meta: dict | None) -> dict[str, str]:
    """Only unambiguous names from the final study map can veto an attribution."""
    ledger = (meta or {}).get("evidence_ledger") or {}
    if not ledger.get("research"):
        return {}
    documents: dict[str, set[str]] = {}
    for item in ledger["requirements"]:
        if not item.get("named_document") or item.get("catalog_limit"):
            continue
        # The explicit identity survives pruning. Missing passages cannot
        # transfer a study's results to a similar passage from another paper.
        if resolved := item.get("resolved_doc_id"):
            ids = {resolved}
        elif "resolved_doc_id" not in item and item.get("qualifying_evidence_ids"):
            ids = set(item["matched_document_ids"])
        else:
            continue
        title = " ".join(item["requested_title"].casefold().split())
        stem = re.sub(r"\.(?:pdf|md|txt)$", "", title)
        for alias in {title, stem}:
            documents.setdefault(alias, set()).update(ids)
    return {name: next(iter(ids)) for name, ids in documents.items() if len(ids) == 1}


def study_rows(ledger: dict, sources: list[SourceChunk]) -> list[dict]:
    """Resolve the ledger's comparison cells to *visible* source IDs only."""
    named = [row for row in ledger["requirements"] if row["named_document"]]
    comparison = iter(ledger["comparison_matrix"])
    by_id = {e["id"]: e["source_id"] for e in ledger["evidence"]}
    rows = []
    for item in named:
        if item["evidence_need"]:
            cells = {need: _cell(cell["source_ids"]) for need, cell in next(comparison)["cells"].items()}
        else:
            cells = {"fact": _cell([by_id[eid] for eid in item["qualifying_evidence_ids"]])}
        if len(named) > 1 or CONDITION.search(ledger["query"]):
            cells["conditions"] = _cell([
                source.source_id for source in sources
                if has_conditions(text_of(source)) and document_identity_matches(item, source)
                and sum(document_identity_matches(r, source) for r in named) == 1
            ])
        rows.append({"requirement_id": item["id"], "title": item["requested_title"], "cells": cells})
    return rows


def _signals(text: str) -> dict:
    # Ambiguous readings within a passage are never treated as a single result.
    quantities = {}
    effects = {}
    for label, value, unit in MEASURE.findall(text):
        quantities.setdefault((label.lower(), unit), set()).add(Decimal(value.replace("−", "-")))
    for negation, change, outcome in EFFECT.findall(text):
        effects.setdefault((change.lower(), outcome.lower()), set()).add(bool(negation))
    samples = {(count, kind.lower()) for count, kind in SAMPLE.findall(text)}
    return {"quantity": quantities, "effect": effects, "samples": samples}


def _difference(left: dict, right: dict) -> str | None:
    for kind in ("quantity", "effect"):
        for label, values in left[kind].items():
            other = right[kind].get(label)
            if len(values) == 1 and other and len(other) == 1 and other != values:
                if kind == "effect":
                    return "Check opposing statements about the same outcome."
                return f"Check different reported values for {label[0]} ({label[1]})."
    return None


def _conditions(left: dict, right: dict, count: int) -> str:
    if len(left["samples"]) == len(right["samples"]) == 1:
        (n, kind), = left["samples"]
        (other, other_kind), = right["samples"]
        if kind == other_kind and n != other:
            return f"The studies report different counts of {kind}. Check which groups were measured."
    return (
        "Neither study has conditions in the selected evidence.",
        "Conditions found for only one study.",
        "Compare both studies’ conditions before inferring a conflict.",
    )[count]


def contrasts(rows: list[dict], sources: list[SourceChunk]) -> list[dict]:
    """Surface potential differences even when studies have separate requirements."""
    titles = {}
    conditions = set()
    for row in rows:
        ids = {sid for cell in row["cells"].values() for sid in cell["source_ids"]}
        for sid in ids:
            titles[sid] = row["requirement_id"]
        if row["cells"].get("conditions", {}).get("source_ids"):
            conditions.add(row["requirement_id"])
    candidates = [s for s in sources if s.source_id in titles]
    signals = {s.source_id: _signals(text_of(s)[:2000]) for s in candidates}
    seen = set()
    found = []
    for left, right in islice(combinations(candidates, 2), MAX_CONFLICT_COMPARISONS):
        ids = [left.source_id, right.source_id]
        pair = frozenset(titles[sid] for sid in ids)
        if left.doc_id == right.doc_id or len(pair) != 2 or pair in seen:
            continue
        reason = _difference(signals[ids[0]], signals[ids[1]])
        if reason:
            count = len(pair & conditions)
            found.append({
                "source_ids": ids, "reason": reason,
                "conditions": _conditions(signals[ids[0]], signals[ids[1]], count),
            })
            seen.add(pair)
            if len(found) == MAX_CONTRASTS:
                break
    return found


def attach(ledger: dict, sources: list[SourceChunk], trace: dict) -> str:
    """Keep the same study IDs in the model's navigation hints and the reader."""
    rows = study_rows(ledger, sources)
    differences = contrasts(rows, sources)
    ledger["research"] = {**trace, "studies": rows, "contrasts": differences}
    if trace["status"] == "complete":
        complete = all(r["status"] == "sufficient" for r in ledger["requirements"])
        gaps = any(cell["status"] == "missing" for row in rows for cell in row["cells"].values())
        ledger["research"]["status"] = "complete" if complete and not gaps else "unresolved"
    if any(item.get("study_limit") for item in ledger["requirements"]):
        ledger["research"]["status"] = "study_limit"
        return (
            f"The requested set exceeds the {MAX_RESEARCH_STUDIES}-study comparison limit. "
            "Describe only the supplied evidence and state that this is a partial comparison."
        )
    if not rows:
        return ""
    hints = [
        {"study": row["title"], **{k: v["source_ids"] for k, v in row["cells"].items()}}
        for row in rows
    ]
    return "Candidate passages by study (verify in excerpts, [] means missing): " + json.dumps(
        {"studies": hints, "check_differences": differences}, ensure_ascii=False, separators=(",", ":"),
    )
