"""Plan a bounded sequence of local searches from the observed evidence gaps."""

import asyncio
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from http.client import HTTPException
import json
import re
import time

from ..schemas import RagSettings, SourceChunk
from . import document_scope, retrieval, study_evidence
from .evidence_ledger import (
    DISPUTE, EVIDENCE_NEED_PATTERNS, LEDGER_STOPWORDS, MAX_LEDGER_SOURCES, MAX_RESEARCH_STUDIES, QUOTED_TARGET_RE,
    build_evidence_ledger, document_identity_matches, named_evidence_score,
)
from .prompt_budget import estimate_tokens
from .retrieval_control import represented_chunk_ids


MAX_SEARCHES = 4
MAX_ADDITIONS = 8
MAX_PER_SEARCH = 2
MAX_EXTRA_TOKENS = 2400
MAX_SEARCH_WIDTH = 12
SEARCH_SECONDS = 45.0
RETRIEVAL_SECONDS = 120.0
GENERATION_SECONDS = 300.0
HINTS = {
    "conditions": "experimental conditions dataset cohort sample size baseline",
    "limitation": "limitations caveats drawbacks failures",
    "result": "measured results findings observations",
    "method": "experimental methods approach procedure",
    "contribution": "contribution proposed novel approach",
    "counterevidence": "negative results failed replication limitations contrary evidence",
    "fact": "supporting evidence measured results",
}


@dataclass(frozen=True)
class Search:
    requirement: dict
    aspect: str
    query: str

    @property
    def scope(self) -> str | None:
        return self.requirement.get("resolved_doc_id")


def _terms(text: str, length: int) -> str:
    # One intent per search. A title containing "and" or "versus" must
    # not trigger nested subquery expansion in the ordinary retriever.
    terms = re.findall(r"[\wµμ]+", text.casefold())
    return " ".join(dict.fromkeys(
        word for word in terms if word not in LEDGER_STOPWORDS and word not in {"also", "compare"}
    ))[:length].strip()


def _searches(ledger: dict, sources: list[SourceChunk]) -> Iterator[Search]:
    """Replan after each round, favoring missing studies over extra details."""
    requirements = {item["id"]: item for item in ledger["requirements"]}
    for item in requirements.values():
        if not item["named_document"] and item["status"] != "sufficient":
            aspect = "counterevidence" if item["status"] == "conflicting" else "fact"
            yield Search(item, aspect, f"{_terms(item['text'], 220)} {HINTS[aspect]}")
    rows = study_evidence.study_rows(ledger, sources)
    if not rows:
        return
    topic = _terms(QUOTED_TARGET_RE.sub(" ", ledger["query"]), 150)
    check_counter = bool(DISPUTE.search(topic) or study_evidence.contrasts(rows, sources))
    pending = []
    for row in rows:
        item = requirements[row["requirement_id"]]
        if "resolved_doc_id" in item and not item["resolved_doc_id"]:
            continue
        title = "" if item.get("resolved_doc_id") else _terms(row["title"], 140)
        for order, (aspect, cell) in enumerate(row["cells"].items()):
            if cell["source_ids"] or aspect not in HINTS:
                continue
            priority = 0 if item["status"] == "missing" else 1
            if aspect == "conditions":
                priority = 2
            query = " ".join(filter(None, [title, topic, HINTS[aspect]]))
            # Give the other studies a turn before retrying another aspect
            # of the same missing paper.
            pending.append((priority, order, Search(item, aspect, query)))
        if check_counter and item["qualifying_evidence_ids"]:
            query = " ".join(filter(None, [title, topic, HINTS["counterevidence"]]))
            pending.append((3, 0, Search(item, "counterevidence", query)))
    yield from (search for _, _, search in sorted(pending, key=lambda row: row[:2]))


def _matches(search: Search, source: SourceChunk) -> bool:
    item = search.requirement
    text = study_evidence.text_of(source)
    if not text or source.doc_id == retrieval.CORE_MEMORY_DOC_ID or not document_identity_matches(item, source):
        return False
    if search.aspect == "conditions":
        return study_evidence.has_conditions(text)
    if not item["named_document"]:
        return True
    if search.aspect == "counterevidence":
        return bool(named_evidence_score(item, text) and re.search(
            r"\b(?:no|not|never|failed|unlike|contrary|however|disagree\w*)\b", text, re.I,
        ))
    marker = EVIDENCE_NEED_PATTERNS.get(search.aspect)
    return bool(named_evidence_score(item, text) and (marker is None or marker.search(text)))


def _admit(
    search: Search, step: int, sources: list[SourceChunk], candidates: list[SourceChunk],
    slots: int, token_budget: int,
) -> tuple[list[SourceChunk], int]:
    added = []
    cost = 0
    seen = represented_chunk_ids(sources)
    next_id = 1 + max((int(s.source_id[1:]) for s in sources if re.fullmatch(r"S\d+", s.source_id or "")), default=0)
    for candidate in candidates:
        if len(added) >= min(slots, MAX_PER_SEARCH):
            break
        represented = represented_chunk_ids([candidate])
        if represented & seen or not _matches(search, candidate):
            continue
        source_id = f"S{next_id}"
        block = retrieval.format_source_context(
            source_id, candidate.doc_name, candidate.chunk_id, study_evidence.text_of(candidate),
        )
        tokens = estimate_tokens("\n\n" + block)
        if cost + tokens > token_budget:
            continue
        added.append(candidate.model_copy(update={
            "source_id": source_id, "rank": len(sources) + len(added) + 1,
            "retrieval_round": step, "triggering_gap": search.requirement["id"],
        }))
        cost += tokens
        next_id += 1
        seen.update(represented)
    return added, cost


async def refine(
    app_state, prompt: str, sources: list[SourceChunk], settings: RagSettings, meta: dict,
    progress: Callable[[dict], None],
) -> list[SourceChunk]:
    """Run after initial retrieval, before whole-passage prompt packing.

    The only input to generated queries is the user's own question and a
    fixed vocabulary. Metadata may narrow a query, never widen its scope.
    """
    if not settings.evidence_ledger:
        return sources
    started = time.perf_counter()
    progress({"phase": "research_planning"})
    subqueries = meta.get("subqueries") or []
    requirements = await asyncio.to_thread(
        study_evidence.requirements_for, getattr(app_state, "sqlite", None), prompt, subqueries,
    )
    trace = meta.setdefault("trace", {})
    rounds = []
    limit = min(MAX_EXTRA_TOKENS, settings.parent_max_tokens * MAX_SEARCHES)
    spent = 0
    combined = list(sources)
    attempted = {(None, _terms(prompt, 400))}
    focused = settings.model_copy(update={
        "top_k": min(settings.top_k, MAX_SEARCH_WIDTH),
        "rerank_top_n": min(settings.top_k, MAX_SEARCH_WIDTH),
        "conversation_memory": False, "trace_persistence": False,
    })
    deadline = started + SEARCH_SECONDS
    while True:
        ledger = build_evidence_ledger(
            str(meta.get("query_id") or ""), prompt, subqueries, combined,
            retrieval_round=len(rounds), requirements=requirements,
        )
        if not settings.gap_retrieval:
            status = "followups_disabled"
            break
        if any(item.get("study_limit") for item in requirements):
            status = "study_limit"
            break
        if any(item.get("requested_unit") for item in requirements) or any(s.table_operation for s in sources):
            status = "structured"
            break
        search = next((
            s for s in _searches(ledger, combined) if (s.scope, _terms(s.query, 400)) not in attempted
        ), None)
        if search is None:
            # Final packing will recheck completeness against the actual
            # passages sent to the model, including any PDF supplements.
            status = "complete"
            break
        slots = min(MAX_ADDITIONS + len(sources), MAX_LEDGER_SOURCES) - len(combined)
        if len(rounds) >= MAX_SEARCHES or slots <= 0 or spent >= limit:
            status = "budget"
            break
        step = len(rounds) + 1
        attempted.add((search.scope, _terms(search.query, 400)))
        progress({
            "phase": "research_searching", "round": step, "limit": MAX_SEARCHES,
            "target": f"{search.requirement.get('requested_title', '')[:80]} {search.aspect}".strip(),
        })
        record = {
            "round": step, "requirement_id": search.requirement["id"],
            "aspect": search.aspect, "query": search.query, "added_source_count": 0,
        }
        rounds.append(record)
        before = time.perf_counter()
        try:
            if before >= deadline:
                raise TimeoutError
            async with asyncio.timeout(deadline - before):
                with document_scope.selected_documents([search.scope]) if search.scope else nullcontext():
                    vector = await retrieval.get_query_embedding(app_state, search.query)
                    if time.perf_counter() >= deadline:
                        raise TimeoutError
                    _, candidates, info = await retrieval.retrieve_context(app_state, search.query, vector, focused)
                if (info.get("trace") or {}).get("reranker_degraded"):
                    trace["reranker_degraded"] = True
                additions, cost = _admit(search, step, combined, candidates, slots, limit - spent)
                if time.perf_counter() >= deadline:
                    raise TimeoutError
        except TimeoutError:
            record["status"] = status = "timeout"
            break
        except (OSError, RuntimeError, HTTPException, json.JSONDecodeError, UnicodeDecodeError) as exc:
            # A failed optional search cannot invalidate already usable evidence.
            # The ordinary current-document check still runs on the final set.
            record["status"] = status = "unavailable"
            record["error_type"] = type(exc).__name__
            break
        finally:
            record["latency_ms"] = round(1000 * (time.perf_counter() - before), 2)
        combined.extend(additions)
        spent += cost
        record.update(
            status="added" if additions else "no_new_evidence",
            candidate_count=len(candidates), added_source_count=len(additions), added_tokens=cost,
        )
    elapsed = round(1000 * (time.perf_counter() - started), 2)
    ledger["research"] = {
        "status": status, "rounds": rounds, "latency_ms": elapsed, "added_tokens": spent,
        "limits": {
            "max_searches": MAX_SEARCHES, "max_added_sources": MAX_ADDITIONS, "search_seconds": SEARCH_SECONDS,
            "max_studies": MAX_RESEARCH_STUDIES, "retrieval_seconds": RETRIEVAL_SECONDS, "extra_tokens": limit,
            "max_completion_calls": 3, "generation_seconds": GENERATION_SECONDS,
        },
    }
    meta["evidence_ledger"] = ledger
    meta["retrieval_latency_ms"] = round(float(meta.get("retrieval_latency_ms") or 0) + elapsed, 2)
    meta.setdefault("search_modes", []).append("research")
    trace["retrieval_mode"] = "+".join(filter(None, [trace.get("retrieval_mode"), "research"]))
    trace.setdefault("latency", {}).update(research_ms=elapsed, total_ms=meta["retrieval_latency_ms"])
    progress({"phase": "research_synthesis"})
    return combined
