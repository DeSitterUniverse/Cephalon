import asyncio
import hashlib
import json
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import storage
from ..config import EMBEDDING_DIMENSION, EMBEDDING_MODEL_ID, EMBEDDING_MODEL_REVISION, RERANKER_LLAMA_CPP_REVISION, RERANKER_MODEL_ID, RERANKER_PRECISION, RERANKER_REVISION, RERANKER_SCORE_TYPE, RERANKER_WORKER_SHA256, embedding_config_hash
from ..schemas import RagSettings, SourceChunk
from . import chat_privacy, conversation_memory, document_scope, lexical, metrics, rerank_budget
from . import observability, study_evidence
from . import embedding_runtime, reranker_runtime
from .context_assembly import assemble_hierarchical_context
from .layout_expansion import expand_layout_evidence
from .evidence_ledger import (
    build_evidence_ledger,
    document_identity_matches,
    named_evidence_score,
    plan_requirements,
    requires_bound_title,
    resolve_answer_title,
    resolve_title,
)
from .claim_verification import strip_hidden_reasoning
from .coverage_selection import select_coverage_aware_results
from .table_retrieval import (
    MAX_REQUESTED_UNIT_CANDIDATES,
    document_unit_sources,
    execute_exact_year_route,
    execute_table_route,
    requested_unit_values,
)

RRF_K = 60
CORE_MEMORY_DOC_ID = "core_memory"
EMBEDDING_CACHE_LIMIT = 128
EMBEDDING_INFERENCE_BATCH_SIZE = 16
# A scientific benchmark or focused research session readily exceeds 96
# distinct questions. Each entry retains only indexes and scores. 256
# entries remain a low-single-digit-megabyte hard bound even at the maximum
# fused-candidate window.  The larger working set also prevents sequential
# workloads just over the old limit from cyclically evicting every cache hit
# and repeatedly paying reranker model startup.
RERANK_CACHE_LIMIT = 256
_RERANK_CACHE_LOCK = threading.Lock()
RERANK_TEXT_LIMIT = 700
CONTEXT_REQUIREMENT_COVERAGE = 0.34
# Compression bonuses are intentionally smaller than lexical relevance (whose
# range is 0..1). They break close ties in favor of coverage and scientifically
# fragile evidence without allowing a numeric or structured but irrelevant
# block to dominate. The 320-block cap bounds the O(output * candidates) loop.
COMPRESSION_CANDIDATE_LIMIT = 320
COMPRESSION_REQUIREMENT_WEIGHT = 0.45
COMPRESSION_NEW_SOURCE_BONUS = 0.20
COMPRESSION_REDUNDANCY_PENALTY = 0.28
COMPRESSION_DUPLICATE_THRESHOLD = 0.75
STRUCTURED_PRESERVATION_BONUS = 0.12
NUMERIC_PRESERVATION_BONUS = 0.08
NEGATION_PRESERVATION_BONUS = 0.08
DEFINITION_PRESERVATION_BONUS = 0.06
MEMORY_ONLY_REQUEST = re.compile(r"\b(?:past|previous|earlier)\s+(?:conversation|chat)\s+only\b", re.IGNORECASE)
MEMORY_PREFERRED_REQUEST = re.compile(
    r"\b(?:past|previous|earlier)\s+(?:conversation|chat)\b|\b(?:we\s+(?:just\s+)?discuss(?:ed)?|remember)\b",
    re.IGNORECASE,
)
QUERY_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "best", "for", "from", "how", "i", "in", "is", "it",
    "amount", "day", "me", "my", "of", "on", "or", "show", "the", "to", "what", "when", "which", "with",
}


@dataclass
class CompressionSource:
    source_id: str
    text: str
    rank: int
    score: float
    doc_id: str | None = None
    doc_name: str | None = None


def vector_table_name(app_state=None) -> str:
    return storage.active_vector_table_name(app_state)


def ensure_retrieval_index(app_state) -> dict[str, Any]:
    table_name = vector_table_name(app_state)
    try:
        storage.ensure_chunks_fts(app_state.sqlite)
        lexical_available = True
        lexical_error = None
    except Exception as exc:
        lexical_available = False
        lexical_error = str(exc)

    dense_available = table_name in app_state.lance.list_tables().tables
    app_state.retrieval_index = {
        "mode": "sqlite_fts5_rrf",
        "dense_available": dense_available,
        "lexical_available": lexical_available,
        "table": table_name,
        "error": lexical_error,
    }
    return app_state.retrieval_index


def ensure_vector_table(app_state, rows: list[dict[str, Any]]):
    table_name = vector_table_name(app_state)
    if table_name in app_state.lance.list_tables().tables:
        table = app_state.lance.open_table(table_name)
        if not _vector_table_has_current_schema(table):
            raise RuntimeError("Incompatible vector table. Preserve this index and rebuild in a new data directory.")
        if rows:
            table.add(rows)
    else:
        table = app_state.lance.create_table(table_name, data=rows, schema=storage.vector_schema(getattr(app_state, "embedding_dim", EMBEDDING_DIMENSION)))
    ensure_retrieval_index(app_state)
    return table


def _vector_table_has_current_schema(table) -> bool:
    try:
        schema = table.schema
        names = set(schema.names if hasattr(schema, "names") else schema.to_arrow_schema().names)
    except Exception:
        return True
    return {"parent_id", "source_kind", "embedding_model_id", "embedding_dim", "chunk_length"} <= names


async def get_query_embedding(app_state, text: str) -> list[float]:
    return (await asyncio.to_thread(_get_embeddings_sync, app_state, "query", [text]))[0]


async def get_document_embedding(app_state, text: str) -> list[float]:
    return (await asyncio.to_thread(_get_embeddings_sync, app_state, "document", [text]))[0]


async def get_document_embeddings(app_state, texts: list[str]) -> list[list[float]]:
    return await asyncio.to_thread(_get_embeddings_sync, app_state, "document", texts)


def _get_embeddings_sync(app_state, role: str, texts: list[str]) -> list[list[float]]:
    if getattr(app_state, "retrieval_error", None):
        raise RuntimeError(app_state.retrieval_error)
    if not texts:
        return []

    cache: OrderedDict[str, list[float]] = OrderedDict() if chat_privacy.private() else getattr(app_state, "embedding_cache", None)
    if cache is None:
        cache = OrderedDict()
        app_state.embedding_cache = cache

    normalized_texts = [" ".join(text.strip().split()) for text in texts]
    model_id = getattr(app_state, "embedding_model_id", EMBEDDING_MODEL_ID)
    dimension = getattr(app_state, "embedding_dim", EMBEDDING_DIMENSION)
    cache_keys = [hashlib.sha256(f"{model_id}\0{EMBEDDING_MODEL_REVISION}\0{embedding_config_hash()}\0{dimension}\0{role}\0{text}".encode("utf-8")).hexdigest() for text in normalized_texts]
    vectors: list[list[float] | None] = [None] * len(texts)
    missing_indices: dict[str, list[int]] = {}
    missing_texts: list[str] = []
    for index, cache_key in enumerate(cache_keys):
        if cache_key in cache:
            cache.move_to_end(cache_key)
            vectors[index] = list(cache[cache_key])
        else:
            if cache_key not in missing_indices:
                missing_texts.append(normalized_texts[index])
                missing_indices[cache_key] = []
            missing_indices[cache_key].append(index)

    if missing_texts:
        configured_batch_size = getattr(app_state, "embedding_batch_size", EMBEDDING_INFERENCE_BATCH_SIZE)
        try:
            batch_size = max(1, int(configured_batch_size))
        except (TypeError, ValueError):
            batch_size = EMBEDDING_INFERENCE_BATCH_SIZE
        embedded = []
        for start in range(0, len(missing_texts), batch_size):
            batch = missing_texts[start:start + batch_size]
            try:
                embedded.extend(_run_embedding_batch(app_state, role, batch))
            except Exception:
                if len(batch) == 1:
                    raise
                embedded.extend(_run_embedding_batch(app_state, role, [text])[0] for text in batch)
        for (cache_key, indices), vector in zip(missing_indices.items(), embedded, strict=True):
            cache[cache_key] = vector
            cache.move_to_end(cache_key)
            for index in indices:
                vectors[index] = vector
        while len(cache) > EMBEDDING_CACHE_LIMIT:
            cache.popitem(last=False)

    return [list(vector) for vector in vectors if vector is not None]


def _run_embedding_batch(app_state, role: str, texts: list[str]) -> list[list[float]]:
    # Normalize defensively after the worker's official pooling pipeline.
    vectors = embedding_runtime.embed(app_state, role, texts)
    normalized = []
    for vector in vectors:
        array = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(array)
        if not np.isfinite(norm) or not norm:
            raise RuntimeError("Embedder returned a non-finite or zero embedding.")
        array = array / norm
        if array.size != EMBEDDING_DIMENSION:
            raise RuntimeError(f"Embedder returned {array.size} dimensions; expected fixed {EMBEDDING_DIMENSION}.")
        normalized.append(array.tolist())
    return normalized


async def save_permanent_memory(app_state, conversation_id: str, message_id: str, user_prompt: str, answer_text: str) -> None:
    """Persist a compact, searchable local memory for a completed conversation turn."""
    memory_id = f"mem_{message_id}"
    if storage.fetchone(app_state.sqlite, "SELECT 1 FROM conversation_memory WHERE id = ?", (memory_id,)):
        return
    # Reasoning traces are neither user-facing answers nor useful semantic
    # memory. The shared sanitizer also handles an unclosed thought block.
    clean_answer = strip_hidden_reasoning(answer_text)
    if not clean_answer.strip():
        return
    memory_text = (
        f"[Past Conversation Context]\nUser: {user_prompt.strip()[:1600]}\n"
        f"Assistant: {clean_answer[:3200]}"
    )
    vector = await get_document_embedding(app_state, memory_text)
    lance_data = [{
        "vector": vector,
        "id": memory_id,
        "doc_id": "core_memory",
        "text": memory_text,
        "chunk_index": -1,
        "parent_id": None,
        "source_kind": "memory",
        **storage.active_embedding_metadata(app_state),
        "chunk_length": len(memory_text),
    }]
    await asyncio.to_thread(conversation_memory.publish, app_state, conversation_id, message_id, lance_data[0])


def _rank_by_prior(prompt: str, results: list[dict], worker_ms: float) -> list[dict]:
    for row in results:
        score = _retrieval_prior_score(prompt, row)
        row.update(
            rerank_score=None, reranker_raw_score=None, listwise_rank=None, score=score, final_score=score,
            rerank_source="fallback", rerank_worker_ms=worker_ms,
        )
    return sorted(results, key=lambda row: row["score"], reverse=True)


def rerank(app_state, prompt: str, results: list[dict]) -> list[dict]:
    if not results:
        return []
    cache_key = _rerank_cache_key(prompt, results, getattr(app_state, "settings", None))
    with _RERANK_CACHE_LOCK:
        cache = OrderedDict() if chat_privacy.private() else getattr(app_state, "rerank_cache", None)
        if cache is None:
            cache = OrderedDict()
            app_state.rerank_cache = cache
        cached_scores = cache.get(cache_key)
        if cached_scores is not None:
            cache.move_to_end(cache_key)
    if cached_scores is not None and len(cached_scores) == len(results):
        listwise_results = cached_scores
        origin, worker_ms = "cache", 0.0
    else:
        documents = [_rerank_text(res.get("text", "")) for res in results]
        worker_started = time.perf_counter()
        try:
            listwise_results = reranker_runtime.rerank(app_state, prompt, documents)
        except RuntimeError as exc:
            # Retrieval remains useful through its separately preserved dense
            # and FTS5/RRF stages when the isolated worker is unavailable.
            runtime_status = getattr(app_state, "reranker_runtime_status", None)
            if runtime_status is None:
                runtime_status = {}
                app_state.reranker_runtime_status = runtime_status
            runtime_status["last_failure"] = str(exc)
            runtime_status["status"] = "error"
            return _rank_by_prior(prompt, results, round((time.perf_counter() - worker_started) * 1000, 3))
        origin, worker_ms = "worker", round((time.perf_counter() - worker_started) * 1000, 3)
        with _RERANK_CACHE_LOCK:
            cache[cache_key] = listwise_results
            cache.move_to_end(cache_key)
            while len(cache) > RERANK_CACHE_LIMIT:
                cache.popitem(last=False)
        # Replaying scores provides no evidence that a failed worker recovered.
        runtime_status = getattr(app_state, "reranker_runtime_status", None)
        if isinstance(runtime_status, dict):
            runtime_status["status"] = "running"
            runtime_status["last_failure"] = None
    by_index = {int(item["index"]): item for item in listwise_results}
    for listwise_rank, item in enumerate(listwise_results, start=1):
        input_index = int(item["index"])
        if input_index not in by_index or not 0 <= input_index < len(results):
            raise RuntimeError("Reranker returned an invalid candidate index.")
        res = results[input_index]
        res["rerank_source"] = origin
        res["rerank_worker_ms"] = worker_ms
        raw_score = float(item["score"])
        res["reranker_raw_score"] = raw_score
        res["listwise_rank"] = listwise_rank
        res["rerank_score"] = raw_score
        res["retrieval_prior_score"] = _retrieval_prior_score(prompt, res)
        # Preserve Jina's raw cosine separately from the fused retrieval score.
        res["score"] = round(0.75 * raw_score + 0.25 * res["retrieval_prior_score"], 6)
        res["final_score"] = res["score"]
    return sorted(results, key=lambda x: (x["score"], -int(x.get("listwise_rank") or 10**9)), reverse=True)


def _rerank_text(text: str) -> str:
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= RERANK_TEXT_LIMIT:
        return cleaned
    return cleaned[:RERANK_TEXT_LIMIT]


def _rerank_cache_key(prompt: str, results: list[dict], settings=None) -> str:
    candidate_key = "|".join(f"{res.get('id')}:{hashlib.sha256(str(res.get('text', '')).encode('utf-8')).hexdigest()[:16]}" for res in results)
    runtime_key = (getattr(settings, "reranker_max_context_tokens", 32768), getattr(settings, "reranker_device", "Vulkan0"), getattr(settings, "reranker_gpu_layers", 99))
    return hashlib.sha256(f"{RERANKER_MODEL_ID}\0{RERANKER_REVISION}\0{RERANKER_SCORE_TYPE}\0{RERANKER_PRECISION}\0{RERANKER_LLAMA_CPP_REVISION}\0{RERANKER_WORKER_SHA256}\0{runtime_key}\0{prompt}::{candidate_key}".encode("utf-8")).hexdigest()


def _select_relevant_results(ranked: list[dict], limit: int) -> list[dict]:
    if not ranked:
        return []
    window = ranked[:limit]
    trusted_doc_ids = {result["doc_id"] for result in window if result.get("lexical_rank") is not None}
    if not trusted_doc_ids:
        return window

    threshold = max(0.75, float(window[0].get("score", 0.0)) * 0.2)
    selected: list[dict] = []
    for result in ranked:
        if len(selected) >= limit:
            break
        score = float(result.get("score", 0.0))
        if (
            result.get("lexical_rank") is not None
            or result.get("doc_id") in trusted_doc_ids
            or score >= threshold
        ):
            selected.append(result)
    return selected


def _memory_request_mode(prompt: str) -> tuple[bool, bool]:
    """Return (memory_only, memory_preferred) for explicit conversation references."""
    memory_only = bool(MEMORY_ONLY_REQUEST.search(prompt))
    return memory_only, memory_only or bool(MEMORY_PREFERRED_REQUEST.search(prompt))


def _retrieval_prior_score(prompt: str, result: dict) -> float:
    prior = 0.0
    if result.get("lexical_rank") is not None:
        prior += max(0.5, 3.0 - 0.12 * (int(result["lexical_rank"]) - 1))
    if result.get("dense_rank") is not None:
        prior += max(0.05, 0.8 - 0.03 * (int(result["dense_rank"]) - 1))

    important_terms = [
        term for term in re.findall(r"[\w]+", prompt.lower(), flags=re.UNICODE)
        if len(term) >= 3 and term not in QUERY_STOPWORDS
    ]
    if important_terms:
        text = result.get("text", "").lower()
        overlap = sum(1 for term in set(important_terms) if term in text)
        prior += min(1.0, overlap * 0.25)
    return round(prior, 6)


def plan_subqueries(prompt: str) -> list[dict[str, str]]:
    clean = " ".join(prompt.strip().split())
    parts = [p.strip(" ,;") for p in re.split(r"\b(?:and|also|versus|vs\.?|compare)\b|[?;]", clean, flags=re.I) if p.strip(" ,;")]
    # A short fragment such as "2027" is not an independent retrieval
    # question.  Likewise, output/citation instructions describe how to
    # answer, not what evidence to retrieve.  Searching for either dilutes
    # the candidate pool for multi-part factual questions.
    useful_parts = []
    for part in parts:
        lowered = part.lower()
        if re.match(r"^(?:cite|include|use|answer|respond|format)\b", lowered):
            continue
        terms = [
            term for term in re.findall(r"[\w]+", lowered, flags=re.UNICODE)
            if len(term) >= 3 and term not in QUERY_STOPWORDS
        ]
        if len(terms) >= 2:
            useful_parts.append(part)
    if len(parts) <= 1:
        return [{"id": "q1", "text": clean}]
    if len(useful_parts) <= 1:
        return [{"id": "q0", "text": clean}]
    # Keep the complete question as the primary retrieval intent. Decomposed
    # parts improve recall but must not erase comparison/relationship context.
    return [{"id": "q0", "text": clean}] + [{"id": f"q{idx}", "text": part} for idx, part in enumerate(useful_parts[:5], start=1)]


def hydrate_sources(app_state, results: list[dict], subquery_id: str | None = None, start_rank: int = 1) -> list[SourceChunk]:
    if not results:
        return []
    doc_ids = list({res["doc_id"] for res in results if res["doc_id"] != "core_memory"})
    current = document_scope.current_documents(app_state.sqlite, doc_ids)
    results = [
        res for res in results
        if (res["doc_id"] == CORE_MEMORY_DOC_ID and not document_scope.is_restricted())
        or (res["doc_id"] in current
            and ("document_version" not in res or res["document_version"] == current[res["doc_id"]]["content_hash"])
            and ("active_generation" not in res or res["active_generation"] == current[res["doc_id"]]["active_generation"]))
    ]
    doc_ids = list(current)
    chunk_ids = [res["id"] for res in results if res.get("doc_id") != "core_memory"]
    provenance_map: dict[tuple[str, str], dict[str, Any]] = {}
    asset_map: dict[tuple[str, str], dict[str, Any]] = {}
    if doc_ids:
        placeholders = ",".join("?" * len(doc_ids))
        asset_rows = storage.fetchall(
            app_state.sqlite,
            f"""
            SELECT id, doc_id, page_number, bounding_box, mime_type, caption,
                   width, height
            FROM document_assets
            WHERE doc_id IN ({placeholders})
            """,
            tuple(doc_ids),
        )
        for row in asset_rows:
            bbox = _json_metadata(row["bounding_box"], None)
            asset_map[(row["doc_id"], row["id"])] = {
                "asset_id": row["id"],
                "page_number": row["page_number"],
                "bounding_box": tuple(bbox) if isinstance(bbox, list) and len(bbox) == 4 else None,
                "mime_type": row["mime_type"],
                "caption": row["caption"],
                "width": row["width"],
                "height": row["height"],
                "url": f"/documents/{row['doc_id']}/assets/{row['id']}",
            }
    if chunk_ids:
        placeholders = ",".join("?" * len(chunk_ids))
        rows = storage.fetchall(
            app_state.sqlite,
            f"""
            SELECT id, doc_id, block_type, section_heading, heading_path, page_number,
                   page_end, block_index, bounding_box, provenance_json
            FROM chunks
            WHERE id IN ({placeholders})
            """,
            tuple(chunk_ids),
        )
        for row in rows:
            heading_path = _json_metadata(row["heading_path"], [])
            bounding_box = _json_metadata(row["bounding_box"], None)
            provenance = _json_metadata(row["provenance_json"], {})
            provenance_map[(row["doc_id"], row["id"])] = {
                "block_type": row["block_type"],
                "section_heading": row["section_heading"],
                "heading_path": heading_path if isinstance(heading_path, list) else [],
                "page_number": row["page_number"],
                "page_end": row["page_end"],
                "block_index": row["block_index"],
                "bounding_box": tuple(bounding_box) if isinstance(bounding_box, list) and len(bounding_box) == 4 else None,
                "element_ids": provenance.get("element_ids", []) if isinstance(provenance, dict) else [],
                "provenance": provenance if isinstance(provenance, dict) else {},
            }

    sources: list[SourceChunk] = []
    for res in results:
        doc_id = res["doc_id"]
        document = current.get(doc_id)
        doc_name = (document["display_name"] or os.path.basename(document["path"])) if document else "Core Memory"
        text = res["text"].strip()
        rank = start_rank + len(sources)
        source_id = f"S{rank}"
        provenance = provenance_map.get((doc_id, res["id"]), {})
        if document and not provenance:
            continue
        source_provenance = provenance.get("provenance", {})
        if isinstance(source_provenance, dict) and document and document["path"]:
            provenance = {
                **provenance,
                "provenance": {
                    **source_provenance,
                    "document_path": document["path"],
                    "index_generation": document["active_generation"],
                },
            }
        source_asset_ids = provenance.get("provenance", {}).get("asset_ids", [])
        source_assets = [
            asset_map[(doc_id, asset_id)]
            for asset_id in source_asset_ids
            if (doc_id, asset_id) in asset_map
        ]
        sources.append(SourceChunk(
            rank=rank,
            source_id=source_id,
            doc_id=doc_id,
            document_version=document["content_hash"] if document else None,
            doc_name=doc_name,
            chunk_id=res["id"],
            parent_id=res.get("parent_id"),
            source_kind=res.get("source_kind"),
            score=float(res.get("score", 0)),
            final_score=float(res["final_score"]) if res.get("final_score") is not None else float(res.get("score", 0)),
            vector_score=res.get("vector_score") if res.get("vector_score") is not None else _distance_to_score(res.get("_distance")),
            rerank_score=float(res["rerank_score"]) if res.get("rerank_score") is not None else None,
            reranker_raw_score=float(res["reranker_raw_score"]) if res.get("reranker_raw_score") is not None else None,
            listwise_rank=int(res["listwise_rank"]) if res.get("listwise_rank") is not None else None,
            lexical_score=float(res["lexical_score"]) if res.get("lexical_score") is not None else None,
            fusion_score=float(res["fusion_score"]) if res.get("fusion_score") is not None else None,
            snippet=text[:500],
            subquery_id=subquery_id or ",".join(res.get("subquery_ids", [])) or None,
            context_selection=res.get("context_selection", {}),
            assets=source_assets,
            **provenance,
        ))
    return sources


def _attach_document_identities(app_state, results: list[dict[str, Any]]) -> None:
    """Attach display names before A6 selection can reserve named documents."""

    doc_ids = sorted({str(row.get("doc_id")) for row in results if row.get("doc_id") and row.get("doc_id") != CORE_MEMORY_DOC_ID})
    names: dict[str, str] = {CORE_MEMORY_DOC_ID: "Core Memory"}
    if doc_ids:
        placeholders = ",".join("?" * len(doc_ids))
        rows = storage.fetchall(
            app_state.sqlite,
            f"SELECT id, path, display_name FROM documents WHERE id IN ({placeholders})",
            tuple(doc_ids),
        )
        names.update({
            str(row["id"]): str(row["display_name"] or os.path.basename(row["path"]))
            for row in rows
        })
        paths = {str(row["id"]): str(row["path"] or "") for row in rows}
    else:
        paths = {}
    for result in results:
        result["document_name"] = names.get(str(result.get("doc_id")), "Unknown")
        result["document_path"] = paths.get(str(result.get("doc_id")), "")


def _recover_named_passages(
    app_state, prompt: str, query_vector: list[float], rows: list[dict], requirements: list[dict],
) -> tuple[list[dict], dict[str, Any]]:
    """Give a uniquely identified, missing paper a bounded chance at reranking.

    Reuse the original query embedding. Local ranks are not global dense
    anchors. Current versions are checked by the same searches as the main pass.
    """
    named = [r for r in requirements if r.get("named_document")]
    stats = {"searched": 0, "added": 0}
    if not named:
        return [], stats
    documents = document_scope.named_catalog(app_state.sqlite)
    if documents is None:
        return [], {**stats, "skipped": "catalog_limit"}
    added = []
    seen = {row["id"] for row in rows}
    for requirement in named:
        resolver = resolve_answer_title if requires_bound_title(requirement) else resolve_title
        target = resolver(requirement["requested_title"], documents)
        if not target:
            continue
        requirement["resolved_doc_id"] = target
        if any(
            row["doc_id"] == target and named_evidence_score(requirement, row["text"])
            for row in rows
        ):
            continue
        stats["searched"] += 1
        with document_scope.selected_documents([target]):
            dense = _dense_search(app_state, vector_table_name(app_state), query_vector, 16)
            # The title has already served its purpose. Do not let its many
            # words obscure a short symbol or the question within that file.
            unit = requirement.get("requested_unit")
            search = unit or requirement.get("fact_query") or prompt
            lexical_rows = _lexical_search(app_state, search, 8, keyword=bool(unit))
        candidates = _fuse_rrf(dense, lexical_rows, 24)
        qualifying = [
            (named_evidence_score(requirement, row["text"]), row)
            for row in candidates if row["id"] not in seen
        ]
        qualifying.sort(key=lambda pair: pair[0], reverse=True)
        for score, row in qualifying[:2]:
            if not score:
                break
            row["subquery_ids"] = [f"named-{requirement['id']}"]
            seen.add(row["id"])
            added.append(row)
    stats["added"] = len(added)
    if added:
        _attach_document_identities(app_state, added)
    return added, stats


def _json_metadata(value: str | None, default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return default


def source_location_label(source: SourceChunk | None) -> str:
    if source is None:
        return ""
    details: list[str] = []
    if source.page_number is not None:
        page_label = str(source.page_number)
        if source.page_end is not None and source.page_end != source.page_number:
            page_label = f"{page_label}-{source.page_end}"
        details.append(f"page {page_label}")
    if source.section_heading:
        details.append(source.section_heading)
    if source.block_type and source.block_type != "paragraph":
        details.append(source.block_type)
    return " | ".join(details)


def _merge_candidates(target: dict[str, dict], results: list[dict], subquery_id: str) -> None:
    for result in results:
        chunk_id = result["id"]
        existing = target.get(chunk_id)
        if existing is None:
            merged = dict(result)
            merged["subquery_ids"] = [subquery_id]
            target[chunk_id] = merged
            continue
        if subquery_id not in existing["subquery_ids"]:
            existing["subquery_ids"].append(subquery_id)
        # A candidate can arrive through different subqueries with different
        # RRF scores.  Preserve its best original retrieval ranks even when a
        # later result replaces the score-bearing row, so that a top dense hit
        # remains eligible for the context safety net below.
        best_ranks = {
            field: min(
                value for value in (existing.get(field), result.get(field))
                if value is not None
            )
            for field in ("dense_rank", "lexical_rank", "summary_rank")
            if any(value is not None for value in (existing.get(field), result.get(field)))
        }
        # RRF scores are comparable across these equally configured searches.
        if float(result.get("score", 0)) > float(existing.get("score", 0)):
            subqueries = existing["subquery_ids"]
            existing.clear()
            existing.update(dict(result))
            existing["subquery_ids"] = subqueries
        existing.update(best_ranks)


async def _search_once(app_state, prompt: str, query_vector: list[float], settings: RagSettings) -> tuple[list[dict], str, dict[str, Any]]:
    table_name = vector_table_name(app_state)
    index = getattr(app_state, "retrieval_index", None) or {}
    latency: dict[str, float] = {}

    async def timed(stage, operation, *args):
        started = time.perf_counter()
        rows = await asyncio.to_thread(operation, app_state, *args)
        latency[stage] = round((time.perf_counter() - started) * 1000, 2)
        return rows

    # Migrations and the startup probe own schema creation. These reads are
    # independent and share the request's document selection via to_thread.
    summary_results, dense_results, lexical_results = await asyncio.gather(
        timed("summary_ms", _summary_dense_search, table_name, query_vector, max(4, settings.top_k // 3)),
        timed("vector_ms", _dense_search, table_name, query_vector, settings.top_k),
        timed("bm25_ms", _lexical_search, prompt, settings.top_k),
    )
    summary_parent_rank = {
        result["parent_id"]: rank
        for rank, result in enumerate(summary_results, start=1)
        if result.get("parent_id")
    }
    _apply_summary_parent_boost(dense_results, summary_parent_rank)
    _apply_summary_parent_boost(lexical_results, summary_parent_rank)
    stage_started = time.perf_counter()
    fused = _fuse_rrf(dense_results, lexical_results, settings.top_k)
    latency["fusion_ms"] = round((time.perf_counter() - stage_started) * 1000, 2)
    modes = []
    if summary_results:
        modes.append("summary_dense")
    if dense_results:
        modes.append("dense")
    if lexical_results:
        modes.append("sqlite_fts5")
    if not index.get("lexical_available", True):
        modes.append("lexical_unavailable")
    trace = {
        "summary_candidates": [_trace_candidate(row, rank) for rank, row in enumerate(summary_results, start=1)],
        "vector_candidates": [_trace_candidate(row, rank) for rank, row in enumerate(dense_results, start=1)],
        "bm25_candidates": [_trace_candidate(row, rank) for rank, row in enumerate(lexical_results, start=1)],
        "fused_candidates": [_trace_candidate(row, rank) for rank, row in enumerate(fused, start=1)],
        "latency": latency,
    }
    return fused, "+".join(modes) if modes else "empty", trace


def _document_vectors(app_state, table_name: str, query_vector: list[float], limit: int, kind: str) -> list[dict]:
    """Refill after stale, deleted, and unpublished rows without a fixed over-fetch cap."""
    if limit <= 0 or table_name not in app_state.lance.list_tables().tables:
        return []
    table = app_state.lance.open_table(table_name)
    where = document_scope.vector_filter(kind)
    results = []
    seen = set()
    offset = 0
    page_size = max(32, limit)
    while len(results) < limit:
        query = table.search(query_vector, vector_column_name="vector")
        if hasattr(query, "where"):
            query = query.where(where, prefilter=True)
        if hasattr(query, "offset"):
            page = query.offset(offset).limit(page_size).to_list()
        else:
            page = query.limit(offset + page_size).to_list()[offset:]
        rows = [
            row for row in page
            if row.get("source_kind", "child") == kind and row.get("doc_id") != CORE_MEMORY_DOC_ID
        ]
        for item in document_scope.current_vectors(app_state.sqlite, rows, kind):
            if item["id"] in seen or (kind == "summary" and not item["parent_id"]):
                continue
            results.append(item)
            seen.add(item["id"])
            if len(results) == limit:
                break
        if len(page) < page_size:
            break
        offset += len(page)
        page_size = min(page_size * 2, 512)
    return results


def _summary_dense_search(app_state, table_name: str, query_vector: list[float], limit: int) -> list[dict]:
    summaries = _document_vectors(app_state, table_name, query_vector, limit, "summary")
    for rank, row in enumerate(summaries, start=1):
        row["summary_rank"] = rank
    return summaries


def _apply_summary_parent_boost(results: list[dict], summary_parent_rank: dict[str, int]) -> None:
    for result in results:
        parent_id = result.get("parent_id")
        if parent_id in summary_parent_rank:
            result["summary_rank"] = summary_parent_rank[parent_id]


def _dense_search(app_state, table_name: str, query_vector: list[float], limit: int) -> list[dict]:
    results = _document_vectors(app_state, table_name, query_vector, limit, "child")
    for rank, item in enumerate(results, start=1):
        item["dense_rank"] = rank
        item["vector_score"] = _distance_to_score(item.get("_distance"))
    return results


def _memory_dense_search(app_state, table_name: str, query_vector: list[float], limit: int = 2) -> list[dict]:
    if table_name not in app_state.lance.list_tables().tables:
        return []
    table = app_state.lance.open_table(table_name)
    try:
        query = table.search(query_vector, vector_column_name="vector")
    except TypeError:
        query = table.search(query_vector)
    if hasattr(query, "where"):
        query = query.where("source_kind = 'memory'")
    rows = [row for row in query.limit(max(32, limit * 8)).to_list() if row.get("source_kind") == "memory"]
    results = []
    for rank, row in enumerate(conversation_memory.visible(app_state.sqlite, rows), start=1):
        if rank > limit:
            break
        item = dict(row)
        item["dense_rank"] = rank
        item["vector_score"] = _distance_to_score(item.get("_distance"))
        item["score"] = float(item["vector_score"] or 0.0)
        results.append(item)
    return results


def keyword_search(app_state, prompt: str, limit: int = 20) -> list[SourceChunk]:
    """Search current local texts with no model or conversation memory access."""
    rows = _lexical_search(app_state, prompt, max(0, min(limit, 100)), keyword=True)
    return hydrate_sources(app_state, rows)


def _lexical_search(app_state, prompt: str, limit: int, *, keyword: bool = False) -> list[dict]:
    if limit <= 0 or not (getattr(app_state, "retrieval_index", None) or {}).get("lexical_available", True):
        return []
    query = lexical.compile_query(prompt, QUERY_STOPWORDS, keyword=keyword)
    if query.expression == '""':
        return []
    current, params = document_scope.current_filter()
    sql = f"""
        SELECT
            chunks.id,
            chunks.doc_id,
            documents.content_hash AS document_version,
            documents.active_generation,
            chunks.chunk_index,
            chunks.text,
            chunks.parent_id,
            chunks.chunk_length,
            chunks.embedding_model_id,
            chunks.embedding_dim,
            bm25(chunks_fts) AS bm25_score
        FROM chunks_fts
        JOIN chunks ON chunks.id = chunks_fts.chunk_id
        JOIN documents ON documents.id = chunks.doc_id
        WHERE chunks_fts MATCH ? AND {current}
        ORDER BY bm25_score, chunks.id
        """
    # Match punctuation on the original text, then limit. FTS5 treats "C++"
    # and "C#" identically and the first page can contain only wrong hits.
    arguments = (query.expression, *params)
    if not query.exact:
        sql += " LIMIT ?"
        arguments = (*arguments, limit)
    results = []
    with storage.SQLITE_LOCK:
        cursor = app_state.sqlite.execute(sql, arguments)
        try:
            for row in cursor:
                if not query.matches(row["text"]):
                    continue
                item = dict(row)
                item["lexical_rank"] = len(results) + 1
                item["lexical_score"] = float(item["bm25_score"])
                item["score"] = -float(item["bm25_score"])
                results.append(item)
                if len(results) == limit:
                    break
        finally:
            cursor.close()
    return results


def _fts_query(prompt: str) -> str:
    return lexical.compile_query(prompt, QUERY_STOPWORDS, keyword=False).expression


def _fuse_rrf(dense_results: list[dict], lexical_results: list[dict], limit: int) -> list[dict]:
    fused: dict[str, dict] = {}
    for result in dense_results:
        chunk_id = result["id"]
        entry = fused.setdefault(chunk_id, dict(result))
        entry["dense_rank"] = result["dense_rank"]
        entry["vector_score"] = result.get("vector_score")
        entry["fusion_score"] = entry.get("fusion_score", 0.0) + 1.0 / (RRF_K + result["dense_rank"])
    for result in lexical_results:
        chunk_id = result["id"]
        entry = fused.setdefault(chunk_id, dict(result))
        entry["lexical_rank"] = result["lexical_rank"]
        entry["lexical_score"] = result.get("lexical_score")
        entry["fusion_score"] = entry.get("fusion_score", 0.0) + 1.0 / (RRF_K + result["lexical_rank"])
    for entry in fused.values():
        if entry.get("summary_rank") is not None:
            entry["fusion_score"] = entry.get("fusion_score", 0.0) + 1.0 / (RRF_K + int(entry["summary_rank"]))
        entry["score"] = float(entry.get("fusion_score", 0.0))
    return sorted(fused.values(), key=lambda item: item["score"], reverse=True)[:limit]


def _distance_to_score(distance: Any) -> float | None:
    if distance is None:
        return None
    try:
        return 1.0 / (1.0 + float(distance))
    except Exception:
        return None


def split_sentences(text: str) -> list[str]:
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text)
        if sentence.strip()
    ]


def split_context_blocks(text: str) -> list[tuple[str, str]]:
    """Keep tables, code, and lists intact instead of slicing them as prose."""
    blocks: list[tuple[str, str]] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        clean = block.strip()
        if not clean:
            continue
        lines = [line.rstrip() for line in clean.splitlines() if line.strip()]
        structured = clean.startswith("```") or any("\t" in line or "|" in line for line in lines) or all(
            re.match(r"\s*(?:[-*•]|\d+[.)])\s+", line) for line in lines
        )
        if structured:
            blocks.append(("structured", clean))
        else:
            blocks.extend(("prose", sentence) for sentence in split_sentences(clean))
    return blocks


def format_source_context(source_id: str, doc_name: str, chunk_id: str, text: str) -> str:
    return f"[[src:{source_id}]] Source: {doc_name} | Chunk: {chunk_id}\n{text.strip()}"


def _term_set(text: str) -> set[str]:
    return {
        term
        for term in re.findall(r"[\w]+", text.lower(), flags=re.UNICODE)
        if len(term) >= 3 and term not in QUERY_STOPWORDS
    }


def _sentence_relevance(query_terms: set[str], sentence: str) -> float:
    sentence_terms = _term_set(sentence)
    if not query_terms or not sentence_terms:
        return 0.0
    return len(query_terms & sentence_terms) / len(query_terms | sentence_terms)


def compress_context(
    query: str,
    sources: list[CompressionSource],
    max_sentences: int = 10,
    requirements: list[dict[str, Any]] | None = None,
    coverage_aware: bool = True,
) -> tuple[str, dict[str, Any], dict[str, str]]:
    if not coverage_aware:
        return _compress_context_legacy(query, sources, max_sentences)
    query_terms = _term_set(query)
    requirements = requirements or []
    requirement_terms = {
        item["id"]: _term_set(item["text"]) for item in requirements if not item.get("named_document")
    }
    named_requirements = [item for item in requirements if item.get("named_document")]
    # In a comparison, two studies often describe the same protocol in
    # almost identical language. Lexical overlap across studies must not
    # erase a different measurement (or an independent replication).
    comparison = bool(len(named_requirements) > 1 or study_evidence.COMPARISON.search(query)
                      or study_evidence.DISPUTE.search(query))
    candidates: list[dict[str, Any]] = []
    for source in sources:
        for block_type, text in split_context_blocks(source.text):
            block_terms = _term_set(text)
            relevance = len(query_terms & block_terms) / max(1, len(query_terms | block_terms))
            requirement_coverage = {
                requirement_id: len(terms & block_terms) / len(terms) if terms else 0.0
                for requirement_id, terms in requirement_terms.items()
            }
            for requirement in named_requirements:
                requirement_coverage[requirement["id"]] = (
                    named_evidence_score(requirement, text)
                    if document_identity_matches(requirement, {"doc_id": source.doc_id, "doc_name": source.doc_name})
                    else 0.0
                )
            preservation_bonus = _preservation_bonus(block_type, text)
            if comparison and (measure := study_evidence.MEASURE.search(text)):
                if _term_set(measure.group(1)) & query_terms:
                    preservation_bonus += NUMERIC_PRESERVATION_BONUS
            candidates.append({
                "ordinal": len(candidates),
                "source_id": source.source_id,
                "sentence": text,
                "terms": block_terms,
                "block_type": block_type,
                "rank": source.rank,
                "score": relevance + (source.score * 0.08) + (1.0 / max(source.rank, 1) * 0.04) + preservation_bonus,
                "doc_id": source.doc_id,
                "overlap_group": source.doc_id if comparison else None,
                "doc_name": source.doc_name,
                "relevant": relevance > 0,
                "requirement_coverage": requirement_coverage,
                "preservation_bonus": preservation_bonus,
            })
            if len(candidates) >= COMPRESSION_CANDIDATE_LIMIT:
                break
        if len(candidates) >= COMPRESSION_CANDIDATE_LIMIT:
            break
    candidates.sort(key=lambda item: item["score"], reverse=True)

    kept: list[dict[str, Any]] = []
    seen_terms: dict[str | None, set[str]] = {}
    covered_requirements: set[str] = set()
    represented_sources: set[str] = set()
    remaining = list(candidates)
    reserved_named_requirement_ids: list[str] = []

    # Preserve one substantive sentence from each named document before
    # spending the sentence budget on lexical complementarity. This is a
    # second bounded coverage guard after A6 selection; it protects against a
    # high-scoring generic sentence crowding out a requested study.
    for requirement in named_requirements:
        if len(kept) >= max_sentences:
            break
        matching = [
            candidate for candidate in remaining
            if candidate["requirement_coverage"][requirement["id"]] > 0
        ]
        if not matching:
            continue
        reserved = max(matching, key=lambda item: (item["requirement_coverage"][requirement["id"]], item["score"]))
        kept.append(reserved)
        remaining.remove(reserved)
        terms = reserved["terms"]
        seen_terms.setdefault(reserved["overlap_group"], set()).update(terms)
        represented_sources.add(reserved["source_id"])
        covered_requirements.add(requirement["id"])
        reserved_named_requirement_ids.append(requirement["id"])

    while remaining and len(kept) < max_sentences:
        best = None
        best_value = float("-inf")
        for candidate in remaining:
            terms = candidate["terms"]
            group = seen_terms.get(candidate["overlap_group"])
            overlap = len(terms & group) / max(len(terms), 1) if group else 0.0
            new_requirement = max(
                (
                    coverage
                    for requirement_id, coverage in candidate["requirement_coverage"].items()
                    if requirement_id not in covered_requirements
                ),
                default=0.0,
            )
            source_bonus = COMPRESSION_NEW_SOURCE_BONUS if candidate["source_id"] not in represented_sources else 0.0
            marginal = candidate["score"] + COMPRESSION_REQUIREMENT_WEIGHT * new_requirement + source_bonus - COMPRESSION_REDUNDANCY_PENALTY * overlap
            if marginal > best_value:
                best, best_value = candidate, marginal
        if best is None:
            break
        candidate = best
        terms = candidate["terms"]
        group = seen_terms.setdefault(candidate["overlap_group"], set())
        overlap = len(terms & group) / max(len(terms), 1)
        covers_new = any(
            requirement_id not in covered_requirements
            and coverage >= CONTEXT_REQUIREMENT_COVERAGE
            for requirement_id, coverage in candidate["requirement_coverage"].items()
        )
        represents_new_source = candidate["source_id"] not in represented_sources
        remaining.remove(candidate)
        if overlap > COMPRESSION_DUPLICATE_THRESHOLD and kept and not covers_new and not represents_new_source:
            continue
        kept.append(candidate)
        group.update(terms)
        represented_sources.add(candidate["source_id"])
        covered_requirements.update(
            requirement_id
            for requirement_id, coverage in candidate["requirement_coverage"].items()
            if coverage >= CONTEXT_REQUIREMENT_COVERAGE
        )

    if not kept and candidates:
        kept = candidates[:max_sentences]

    total_sentences = len(candidates)
    relevant_total = sum(1 for item in candidates if item["relevant"])
    # Relevance decides membership. Render the selected sentences in their
    # original order so qualifications and corrections keep their meaning.
    kept.sort(key=lambda item: item["ordinal"])
    compressed = "\n".join(f"[[src:{item['source_id']}]] {item['sentence']}" for item in kept)
    evidence_by_source: dict[str, list[str]] = {}
    for item in kept:
        evidence_by_source.setdefault(item["source_id"], []).append(item["sentence"])
    stats = {
        "input_sentences": total_sentences,
        "kept_sentences": len(kept),
        "relevant_sentence_count": relevant_total,
        "context_relevance": round(relevant_total / total_sentences, 6) if total_sentences else 0.0,
        "requirement_coverage": round(len(covered_requirements) / len(requirements), 6) if requirements else 1.0,
        "covered_requirement_ids": sorted(covered_requirements),
        "reserved_named_requirement_ids": reserved_named_requirement_ids,
        "uncovered_named_requirement_ids": [
            item["id"] for item in named_requirements if item["id"] not in covered_requirements
        ],
        "represented_source_count": len(represented_sources),
        "preserved_structured_blocks": sum(item["block_type"] == "structured" for item in kept),
    }
    return compressed, stats, {
        source_id: "\n".join(evidence)
        for source_id, evidence in evidence_by_source.items()
    }


def _preservation_bonus(block_type: str, text: str) -> float:
    """Favor evidence whose semantics are easily damaged by lexical pruning."""

    bonus = STRUCTURED_PRESERVATION_BONUS if block_type == "structured" else 0.0
    if re.search(r"(?<!\w)-?\d+(?:\.\d+)?\s*(?:%|[a-zA-Zµμ°]+)?", text):
        bonus += NUMERIC_PRESERVATION_BONUS
    if re.search(r"\b(?:no|not|never|without|failed to|did not|does not)\b", text, re.IGNORECASE):
        bonus += NEGATION_PRESERVATION_BONUS
    if re.search(r"\b(?:is defined as|refers to|means|we define)\b", text, re.IGNORECASE):
        bonus += DEFINITION_PRESERVATION_BONUS
    return bonus


def _compress_context_legacy(
    query: str,
    sources: list[CompressionSource],
    max_sentences: int,
) -> tuple[str, dict[str, Any], dict[str, str]]:
    """Provide the pre-A6 relevance/dedup path for instant rollback."""

    query_terms = _term_set(query)
    candidates: list[dict[str, Any]] = []
    for source in sources:
        for block_type, text in split_context_blocks(source.text):
            relevance = _sentence_relevance(query_terms, text)
            candidates.append({
                "source_id": source.source_id,
                "sentence": text,
                "block_type": block_type,
                "rank": source.rank,
                "score": relevance + (source.score * 0.08) + (1.0 / max(source.rank, 1) * 0.04),
                "relevant": relevance > 0,
            })
    candidates.sort(key=lambda item: item["score"], reverse=True)
    kept: list[dict[str, Any]] = []
    seen_terms: set[str] = set()
    for candidate in candidates:
        terms = _term_set(candidate["sentence"])
        overlap = len(terms & seen_terms) / max(len(terms), 1)
        if overlap > COMPRESSION_DUPLICATE_THRESHOLD and kept:
            continue
        kept.append(candidate)
        seen_terms.update(terms)
        if len(kept) >= max_sentences:
            break
    if not kept and candidates:
        kept = candidates[:max_sentences]
    compressed = "\n".join(f"[[src:{item['source_id']}]] {item['sentence']}" for item in kept)
    evidence_by_source: dict[str, list[str]] = {}
    for item in kept:
        evidence_by_source.setdefault(item["source_id"], []).append(item["sentence"])
    relevant_total = sum(1 for item in candidates if item["relevant"])
    return compressed, {
        "input_sentences": len(candidates),
        "kept_sentences": len(kept),
        "relevant_sentence_count": relevant_total,
        "context_relevance": round(relevant_total / len(candidates), 6) if candidates else 0.0,
        "mode": "legacy_relevance",
    }, {key: "\n".join(value) for key, value in evidence_by_source.items()}


def confidence_from_sources(
    sources: list[SourceChunk], settings: RagSettings | None = None, *, ledger: dict[str, Any] | None = None,
) -> dict[str, Any]:
    thresholds = None
    if settings is not None:
        thresholds = {
            "min_confidence": settings.no_answer_min_confidence,
            "min_rerank_score": settings.no_answer_min_rerank_score,
            "min_vector_score": settings.no_answer_min_vector_score,
            "min_source_count": settings.no_answer_min_source_count,
        }
    return observability.no_answer_diagnostics(sources, thresholds, ledger=ledger)


async def retrieve_context(app_state, prompt: str, query_vector: list[float], settings: RagSettings) -> tuple[str, list[SourceChunk], dict[str, Any]]:
    """Retry one overlapping publication, then fail closed instead of mixing versions."""
    try:
        return await _retrieve_current_context(app_state, prompt, query_vector, settings)
    except _IndexChanged:
        return await _retrieve_current_context(app_state, prompt, query_vector, settings)


class _IndexChanged(RuntimeError):
    pass


async def _retrieve_current_context(app_state, prompt: str, query_vector: list[float], settings: RagSettings) -> tuple[str, list[SourceChunk], dict[str, Any]]:
    started = time.perf_counter()
    query_id = str(uuid.uuid4())
    context_chunks: list[str] = []
    memory_context: list[str] = []
    all_sources: list[SourceChunk] = []
    compression_inputs: list[CompressionSource] = []
    search_modes: list[str] = []
    trace: dict[str, Any] = {
        "query_id": query_id,
        "embedding_model_id": EMBEDDING_MODEL_ID,
        "embedding_model_revision": EMBEDDING_MODEL_REVISION,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "reranker_model_id": RERANKER_MODEL_ID,
        "reranker_revision": RERANKER_REVISION,
        "reranker_score_type": RERANKER_SCORE_TYPE,
        "reranker_precision": RERANKER_PRECISION,
        "reranker_llama_cpp_revision": RERANKER_LLAMA_CPP_REVISION,
        "raw_query": prompt,
        "normalized_query": " ".join(prompt.strip().split()),
        "rewritten_query": None,
        "timestamp": int(time.time()),
        "retrieval_mode": "",
        "subqueries": [],
        "summary_candidates": [],
        "vector_candidates": [],
        "memory_candidates": [],
        "bm25_candidates": [],
        "fused_candidates": [],
        "reranked_candidates": [],
        "final_context": [],
        "evidence_ledger": {},
        "table_execution": {},
        "selection": {},
        "unused_candidates": [],
        "latency": {"preprocessing_ms": 0, "rewrite_ms": 0, "vector_ms": 0, "bm25_ms": 0, "fusion_ms": 0, "rerank_ms": 0, "context_ms": 0},
        "no_answer": {},
    }
    subqueries = plan_subqueries(prompt)
    requirements = plan_requirements(prompt, subqueries)
    memory_only, memory_preferred = _memory_request_mode(prompt)
    trace["subqueries"] = subqueries
    table_context, table_sources, table_trace = execute_table_route(app_state, prompt)
    exact_year_context, exact_year_sources, exact_year_trace = execute_exact_year_route(app_state, prompt)
    if exact_year_sources:
        # Exact typed rows are a stronger answer path than approximate chunks:
        # preserve the complete requested records and skip hybrid selection so
        # a nearby country/year cannot crowd them out of model context.
        table_context, table_sources, table_trace = (
            exact_year_context,
            exact_year_sources,
            {**exact_year_trace, "planner_trace": table_trace},
        )
    trace["table_execution"] = table_trace
    document_value_sources, document_value_trace = document_unit_sources(app_state, prompt)
    trace["table_execution"]["text_fallback"] = document_value_trace
    numeric_context, numeric_sources = ([], []) if table_sources else _structured_numeric_analysis_for_query(app_state, prompt)
    if exact_year_sources:
        numeric_context, numeric_sources = exact_year_context, exact_year_sources
    if numeric_context:
        context_chunks.extend(numeric_context)
        all_sources.extend(numeric_sources)
        compression_inputs.extend([
            CompressionSource(
                source_id=source.source_id or f"S{source.rank}",
                text=source.evidence_text or source.snippet,
                rank=source.rank,
                score=source.score,
                doc_id=source.doc_id,
                doc_name=source.doc_name,
            )
            for source in numeric_sources
        ])
        search_modes.append("exact_year_lookup" if exact_year_sources else "numeric_scan")
        trace["reranked_candidates"] = [source.model_dump() for source in numeric_sources]
    else:
        merged_candidates: dict[str, dict] = {}
        table_name = vector_table_name(app_state)
        # Respect the user's per-query memory setting.  Otherwise unrelated
        # remembered conversations can consume a context slot for a document
        # question even when the caller explicitly turned memory off.
        use_memory = settings.conversation_memory and not document_scope.is_restricted()
        memory_results = await asyncio.to_thread(_memory_dense_search, app_state, table_name, query_vector) if use_memory else []
        if memory_results:
            _merge_candidates(merged_candidates, memory_results, "memory")
            trace["memory_candidates"] = [_trace_candidate(row, rank) for rank, row in enumerate(memory_results, start=1)]
            search_modes.append("conversation_memory")

        if not memory_only:
            for subquery in subqueries:
                vector = query_vector if subquery["text"] == prompt else await get_query_embedding(app_state, subquery["text"])
                search_output = await _search_once(app_state, subquery["text"], vector, settings)
                if len(search_output) == 2:
                    results, mode = search_output
                    stage_trace = {"latency": {}}
                else:
                    results, mode, stage_trace = search_output
                search_modes.append(mode)
                _merge_candidates(merged_candidates, results, subquery["id"])
                trace["summary_candidates"].extend(stage_trace.get("summary_candidates", []))
                trace["vector_candidates"].extend(stage_trace.get("vector_candidates", []))
                trace["bm25_candidates"].extend(stage_trace.get("bm25_candidates", []))
                trace["fused_candidates"].extend(stage_trace.get("fused_candidates", []))
                for key in ("summary_ms", "vector_ms", "bm25_ms", "fusion_ms"):
                    trace["latency"][key] = round(trace["latency"].get(key, 0) + stage_trace.get("latency", {}).get(key, 0), 2)

        candidates = sorted(merged_candidates.values(), key=lambda row: float(row.get("score", 0)), reverse=True)
        # Memory requests must not be crowded out before reranking by a larger
        # document corpus.  For an explicit "past conversation only" request,
        # documents are intentionally excluded above; otherwise reserve the
        # leading rerank slot for the best semantic-memory candidate.
        if memory_preferred:
            memory_candidates = [row for row in candidates if row.get("doc_id") == CORE_MEMORY_DOC_ID]
            non_memory_candidates = [row for row in candidates if row.get("doc_id") != CORE_MEMORY_DOC_ID]
            candidates = memory_candidates + non_memory_candidates
        # RRF is excellent for consensus, but a precise dense hit can score
        # below many weaker lexical matches when a question is decomposed.
        # Keep each subquery's top dense result in the rerank window and in the
        # final context as a small recall safety net.
        anchor_ids = {
            row["id"] for row in candidates
            if row.get("doc_id") != CORE_MEMORY_DOC_ID and row.get("dense_rank") == 1
        }
        anchors = [row for row in candidates if row["id"] in anchor_ids]
        non_anchors = [row for row in candidates if row["id"] not in anchor_ids]
        # Candidate reduction is opt-in. Retain the original listwise order.
        rerank_candidates = anchors + non_anchors
        rerank_started = time.perf_counter()
        await asyncio.to_thread(_attach_document_identities, app_state, rerank_candidates)
        if not memory_only and settings.coverage_selection and any(r.get("named_document") for r in requirements):
            recovery_started = time.perf_counter()
            recovered, recovery = await asyncio.to_thread(
                _recover_named_passages, app_state, prompt, query_vector, rerank_candidates, requirements,
            )
            trace["named_recovery"] = recovery
            trace["latency"]["named_recovery_ms"] = round((time.perf_counter() - recovery_started) * 1000, 2)
            if recovered:
                rerank_candidates.extend(recovered)
                search_modes.append("named_recovery")
        shortlist_started = time.perf_counter()
        submitted, budget = rerank_budget.shortlist(
            prompt, rerank_candidates, requirements,
            limit=settings.rerank_candidate_limit, final_count=settings.rerank_top_n,
        )
        trace["rerank_budget"] = budget
        trace["latency"]["rerank_shortlist_ms"] = round((time.perf_counter() - shortlist_started) * 1000, 3)
        all_ranked = await asyncio.to_thread(rerank, app_state, prompt, submitted)
        origin = all_ranked[0].get("rerank_source") if all_ranked else "empty"
        worker_ms = all_ranked[0].get("rerank_worker_ms", 0.0) if all_ranked else 0.0
        trace["rerank_source"] = origin
        trace["latency"]["rerank_worker_ms"] = worker_ms
        if budget["omitted_count"]:
            if origin == "fallback":
                # Pruning only saves worker time. When the worker is down,
                # score the complete pool using the inexpensive retrieval prior.
                all_ranked = _rank_by_prior(prompt, rerank_candidates, worker_ms)
            else:
                submitted_ids = {row["id"] for row in submitted}
                trace["unused_candidates"].extend(
                    {**_trace_candidate(row, rank), "reason": "outside rerank candidate budget"}
                    for rank, row in enumerate(rerank_candidates, start=1) if row["id"] not in submitted_ids
                )
        trace["latency"]["rerank_ms"] = round((time.perf_counter() - rerank_started) * 1000, 2)
        if memory_only:
            reranked = all_ranked[:settings.rerank_top_n]
        else:
            if settings.coverage_selection:
                reranked, selection_meta = select_coverage_aware_results(
                    all_ranked,
                    requirements,
                    settings.rerank_top_n,
                    anchor_ids=anchor_ids,
                )
            else:
                reranked = _select_relevant_results(all_ranked, settings.rerank_top_n)
                selection_meta = {"mode": "legacy_relevance", "selected": [], "covered_requirement_ids": []}
            anchor_ranked = [row for row in all_ranked if row["id"] in anchor_ids]
            if anchor_ranked:
                decision_by_id = {
                    item["chunk_id"]: item for item in selection_meta.get("selected", [])
                }
                anchor_ranked = [
                    {
                        **row,
                        "context_selection": decision_by_id.get(row["id"], {
                            "objective": None,
                            "requirement_coverage": {},
                            "dense_anchor": True,
                            "decision": "forced dense-rank recall anchor",
                        }),
                    }
                    for row in anchor_ranked
                ]
                if settings.coverage_selection:
                    # Named-document reservations are the first priority;
                    # dense anchors follow, then the remaining greedy choices.
                    # This keeps A6's recall safety net without allowing it to
                    # evict a requested paper from a small final context.
                    selected_by_id = {row["id"]: row for row in reranked}
                    reserved_ids = set(selection_meta.get("reserved_named_chunk_ids", []))
                    priority_rows: list[dict[str, Any]] = []
                    seen_priority: set[str] = set()
                    for row in [
                        selected_by_id[item_id]
                        for item_id in selection_meta.get("reserved_named_chunk_ids", [])
                        if item_id in selected_by_id
                    ] + anchor_ranked:
                        if row["id"] in seen_priority:
                            continue
                        if row["id"] not in selected_by_id and row["id"] not in anchor_ids:
                            continue
                        seen_priority.add(row["id"])
                        priority_rows.append(row)
                    reranked = (priority_rows + [
                        row for row in reranked if row["id"] not in seen_priority
                    ])[:settings.rerank_top_n]
                    selection_meta["priority_reserved_named_count"] = len(
                        [row for row in priority_rows if row["id"] in reserved_ids]
                    )
                else:
                    reranked = (anchor_ranked + [
                        row for row in reranked if row["id"] not in anchor_ids
                    ])[:settings.rerank_top_n]
            if memory_preferred:
                memory_ranked = [row for row in all_ranked if row.get("doc_id") == CORE_MEMORY_DOC_ID]
                if memory_ranked:
                    # An explicit reference to prior chat is stronger evidence
                    # of intent than a generic document tie-breaker.
                    reranked = (memory_ranked[:1] + [
                        row for row in reranked if row.get("id") != memory_ranked[0].get("id")
                    ])[:settings.rerank_top_n]
            trace["selection"] = selection_meta
        selected_ids = {item["id"] for item in reranked}
        trace["reranked_candidates"] = [_trace_candidate(row, rank) for rank, row in enumerate(all_ranked, start=1)]
        trace["unused_candidates"].extend([
            {**_trace_candidate(row, rank), "reason": "below final context cutoff"}
            for rank, row in enumerate(all_ranked, start=1)
            if row["id"] not in selected_ids
        ][: max(settings.top_k, 10)])
        context_started = time.perf_counter()
        # The library may have changed while waiting on the GPU. Discard
        # this pass before loading any new text at a reused chunk ordinal.
        versions = [row for row in reranked if "document_version" in row]
        current = document_scope.current_documents(app_state.sqlite, (row["doc_id"] for row in versions))
        if any(
            row["doc_id"] not in current
            or current[row["doc_id"]]["content_hash"] != row["document_version"]
            or current[row["doc_id"]]["active_generation"] != row.get("active_generation")
            for row in versions
        ):
            raise _IndexChanged("The library changed while reranking. Retry the query.")
        assemblies = assemble_hierarchical_context(
            app_state.sqlite,
            reranked,
            parent_max_tokens=settings.parent_max_tokens,
            enable_merge=settings.hierarchical_context,
        )
        layout_expansions = expand_layout_evidence(app_state.sqlite, prompt, assemblies) if settings.layout_evidence else {}
        assembled_results = [assembly.result for assembly in assemblies]
        all_sources = hydrate_sources(app_state, assembled_results)
        source_by_chunk = {source.chunk_id: source for source in all_sources}
        for assembly in assemblies:
            res = assembly.result
            source = source_by_chunk.get(res["id"])
            if source is None:
                if "document_version" in res:
                    raise _IndexChanged("A selected passage is no longer indexed. Retry the query.")
                continue
            if res["doc_id"] == CORE_MEMORY_DOC_ID:
                memory_context.append(format_source_context(source.source_id or "S1", "Past conversation", res["id"], res["text"]))
                context_chunks.append(memory_context[-1])
                source.evidence_text = res["text"].strip()
                continue
            label = source.doc_name if source else "Unknown"
            if location := source_location_label(source):
                label = f"{label} | {location}"
            source_id = source.source_id if source and source.source_id else f"S{len(all_sources) + 1}"
            layout_expansion = layout_expansions.get(assembly.anchor_id)
            context_text = assembly.text
            if layout_expansion:
                context_text = "\n\n".join((context_text, *layout_expansion.text_blocks))
            if source:
                source.context_assembly = assembly.trace_payload()
                if layout_expansion:
                    source.context_assembly.update(layout_expansion.trace_payload())
            context_chunks.append(format_source_context(source_id, label, res["id"], context_text))
            # A top dense anchor remains exact unless sibling evidence earned
            # an explicit bounded expansion. This preserves the recall safety
            # net without reverting to unconditional full-parent injection.
            compression_text = res["text"] if res["id"] in anchor_ids and assembly.context_kind == "child" else context_text
            compression_inputs.append(CompressionSource(
                source_id=source_id,
                text=compression_text,
                rank=source.rank if source else 99,
                score=source.score if source else 0.0,
                doc_id=source.doc_id if source else None,
                doc_name=source.doc_name if source else None,
            ))
        trace["latency"]["context_ms"] = round((time.perf_counter() - context_started) * 1000, 2)

        # Lookup-style table evidence is additive to hybrid retrieval. It can
        # surface exact cells without suppressing nearby prose when several
        # values share a unit or header and deterministic selection is unsafe.
        for source in table_sources:
            source.rank = len(all_sources) + 1
            source.source_id = f"S{source.rank}"
            all_sources.append(source)
            evidence = source.evidence_text or source.snippet
            context_chunks.append(format_source_context(
                source.source_id,
                f"{source.doc_name} | structured table evidence",
                source.chunk_id,
                evidence,
            ))
            compression_inputs.append(CompressionSource(
                source_id=source.source_id,
                text=evidence,
                rank=source.rank,
                score=source.score,
                doc_id=source.doc_id,
                doc_name=source.doc_name,
            ))
        if table_sources:
            search_modes.append("table_execution")

        # A named-document unit scan is a bounded text fallback. Each match is
        # still cited through its original chunk; it is additive and never
        # replaces either typed-table output or ordinary hybrid retrieval.
        for source in document_value_sources:
            source.rank = len(all_sources) + 1
            source.source_id = f"S{source.rank}"
            all_sources.append(source)
            evidence = source.evidence_text or source.snippet
            context_chunks.append(format_source_context(
                source.source_id,
                f"{source.doc_name} | named-document text evidence",
                source.chunk_id,
                evidence,
            ))
            compression_inputs.append(CompressionSource(
                source_id=source.source_id,
                text=evidence,
                rank=source.rank,
                score=source.score,
                doc_id=source.doc_id,
                doc_name=source.doc_name,
            ))
        if document_value_sources:
            search_modes.append("named_document_unit_scan")

        requested_candidates = []
        remaining_candidates = MAX_REQUESTED_UNIT_CANDIDATES
        table_source_ids = {source.source_id for source in table_sources}
        scanned_values = {s.source_id: s.provenance["requested_unit_candidates"] for s in document_value_sources}
        candidate_inputs = sorted(
            enumerate(compression_inputs),
            key=lambda pair: (
                0 if pair[1].source_id in scanned_values
                else 1 if pair[1].source_id in table_source_ids
                else 2,
                pair[0],
            ),
        )
        for _, item in candidate_inputs:
            if remaining_candidates <= 0:
                break
            values = (scanned_values.get(item.source_id) or requested_unit_values(prompt, item.text))[:remaining_candidates]
            if not values:
                continue
            remaining_candidates -= len(values)
            requested_candidates.append({"source_id": item.source_id, "values": values})
        trace["table_execution"]["requested_unit_candidates"] = requested_candidates
        trace["table_execution"]["requested_unit_candidate_count"] = sum(
            len(item["values"]) for item in requested_candidates
        )

    if compression_inputs:
        compressed_context, compression_stats, evidence_by_source = compress_context(
            prompt,
            compression_inputs,
            max_sentences=max(6, settings.rerank_top_n * 3, len(requirements)),
            requirements=requirements,
            coverage_aware=settings.coverage_selection,
        )
        if compressed_context:
            context_chunks = memory_context + [compressed_context]
            for source in all_sources:
                # The bounded scan already selected an original passage
                # around the measurement. Compression can split its decimal.
                if source.doc_id != CORE_MEMORY_DOC_ID and not source.provenance.get("document_unit_scan"):
                    # An explicit empty string means compression omitted this
                    # source. None would permit consumers to reuse its snippet.
                    source.evidence_text = evidence_by_source.get(source.source_id or "", "")
    else:
        compression_stats = {"input_sentences": 0, "kept_sentences": 0, "context_relevance": 0.0}

    if not document_scope.sources_current(app_state.sqlite, all_sources):
        raise _IndexChanged("The library changed while assembling evidence. Retry the query.")
    ledger = (
        build_evidence_ledger(query_id, prompt, subqueries, all_sources, requirements=requirements)
        if settings.evidence_ledger
        else {"ledger_id": query_id, "state": "disabled", "retrieval_round": 0, "requirements": [], "evidence": [], "conflicts": [], "summary": {}}
    )
    if not chat_privacy.private():
        _mark_sources_retrieved(app_state, all_sources)
    confidence = confidence_from_sources(all_sources, settings, ledger=ledger)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    trace["retrieval_mode"] = "+".join(search_modes) if search_modes else "empty"
    trace["reranker_degraded"] = bool(trace["fused_candidates"] and not any(
        candidate.get("rerank_score") is not None for candidate in trace["reranked_candidates"]
    ))
    trace["final_context"] = [source.model_dump() for source in all_sources]
    trace["evidence_ledger"] = ledger
    trace["no_answer"] = confidence
    trace["latency"]["total_ms"] = elapsed_ms
    try:
        metrics_path = None if chat_privacy.private() else metrics.append_retrieval_event(app_state, {
            "query_length": len(prompt),
            "subquery_count": len(subqueries),
            "retrieval_latency_ms": elapsed_ms,
            "rerank_source": trace.get("rerank_source"),
            "rerank_budget": trace.get("rerank_budget"),
            "rerank_worker_ms": trace["latency"].get("rerank_worker_ms"),
            "search_modes": search_modes,
            "source_count": len(all_sources),
            "scores": [source.score for source in all_sources],
            "vector_scores": [source.vector_score for source in all_sources if source.vector_score is not None],
            "lexical_scores": [source.lexical_score for source in all_sources if source.lexical_score is not None],
            "fusion_scores": [source.fusion_score for source in all_sources if source.fusion_score is not None],
            "rerank_scores": [source.rerank_score for source in all_sources if source.rerank_score is not None],
            "confidence": confidence["confidence"],
            "no_answer": confidence["no_answer"],
            "context_relevance": compression_stats.get("context_relevance", 0.0),
        })
    except OSError as error:
        metrics_path = None
        app_state.last_metrics_error = str(error)
    meta = {
        **confidence,
        "query_id": query_id,
        "subqueries": subqueries,
        "retrieval_latency_ms": elapsed_ms,
        "search_modes": search_modes,
        "metrics_path": metrics_path,
        "compression": compression_stats,
        "trace": trace,
        "evidence_ledger": ledger,
    }
    return "\n\n".join(context_chunks) if context_chunks else "No relevant memories or documents found.", all_sources, meta


def _trace_candidate(row: dict[str, Any], rank: int) -> dict[str, Any]:
    return {
        "rank": rank,
        "chunk_id": _trace_value(row.get("id") or row.get("chunk_id")),
        "doc_id": _trace_value(row.get("doc_id")),
        "document_version": _trace_value(row.get("document_version")),
        "document_name": _trace_value(row.get("document_name")),
        "document_path": _trace_value(row.get("document_path")),
        "parent_id": _trace_value(row.get("parent_id")),
        "source_kind": _trace_value(row.get("source_kind")),
        "chunk_index": _trace_value(row.get("chunk_index")),
        "score": _trace_value(row.get("score")),
        "final_score": _trace_value(row.get("final_score", row.get("score"))),
        "vector_score": _trace_value(row.get("vector_score")),
        "lexical_score": _trace_value(row.get("lexical_score")),
        "fusion_score": _trace_value(row.get("fusion_score")),
        "rerank_score": _trace_value(row.get("rerank_score")),
        "reranker_raw_score": _trace_value(row.get("reranker_raw_score")),
        "listwise_rank": _trace_value(row.get("listwise_rank")),
        "dense_rank": _trace_value(row.get("dense_rank")),
        "lexical_rank": _trace_value(row.get("lexical_rank")),
        "summary_rank": _trace_value(row.get("summary_rank")),
        "snippet": str(row.get("text", ""))[:500],
    }


def _trace_value(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return str(value)
    return value


def _structured_numeric_analysis_for_query(app_state, prompt: str) -> tuple[list[str], list[SourceChunk]]:
    lowered = prompt.lower()
    if not _looks_like_numeric_record_question(lowered):
        return [], []
    if not any(term in lowered for term in ("heaviest", "highest", "max", "maximum", "most", "largest")):
        return [], []

    current, params = document_scope.current_filter()
    rows = storage.fetchall(
        app_state.sqlite,
        f"""
        SELECT documents.id AS doc_id, documents.content_hash AS document_version,
               documents.active_generation, documents.path, documents.display_name, chunks.id AS chunk_id, chunks.text
        FROM documents
        JOIN chunks ON chunks.doc_id = documents.id
        WHERE {current}
        ORDER BY documents.ingested_at DESC, chunks.chunk_index
        """,
        params,
    )
    best: dict[str, Any] | None = None
    metric = _numeric_record_metric(lowered)
    for row in rows:
        for match in re.finditer(r"(\d{4}[/-]\d{2}[/-]\d{2})\s+(\d+)(?:/(\d+))?", row["text"]):
            first_value = int(match.group(2))
            second_value = int(match.group(3)) if match.group(3) is not None else None
            total_value = first_value + second_value if second_value is not None else first_value
            value = second_value if metric == "second" and second_value is not None else first_value if metric == "first" else total_value
            if best is None or value > best["value"]:
                best = {
                    "date": match.group(1),
                    "first_value": first_value,
                    "second_value": second_value,
                    "total_value": total_value,
                    "value": value,
                    "metric": metric,
                    "doc_id": row["doc_id"],
                    "document_version": row["document_version"],
                    "active_generation": row["active_generation"],
                    "doc_name": row["display_name"] or os.path.basename(row["path"]),
                    "chunk_id": row["chunk_id"],
                }
    if best is None:
        return [], []

    text = (
        f"[Computed Source: {best['doc_name']} | Chunk: {best['chunk_id']}]\n"
        f"Structured numeric analysis over indexed rows: highest {best['metric']} value is on {best['date']} "
        f"with total={best['total_value']}, first={best['first_value']}"
        f"{'' if best['second_value'] is None else f', second={best['second_value']}'}."
    )
    source = SourceChunk(
        rank=1,
        source_id="S1",
        doc_id=best["doc_id"],
        document_version=best["document_version"],
        provenance={"index_generation": best["active_generation"]},
        doc_name=best["doc_name"],
        chunk_id=best["chunk_id"],
        score=1.0,
        snippet=(
            f"Highest {best['metric']}: {best['date']} total={best['total_value']} first={best['first_value']}"
            f"{'' if best['second_value'] is None else f' second={best['second_value']}'}"
        ),
        rerank_score=1.0,
        fusion_score=1.0,
        subquery_id="computed",
    )
    return [text], [source]


def _looks_like_numeric_record_question(lowered_prompt: str) -> bool:
    return bool(re.search(r"\b(?:record|row|date|day|amount|value|data|total|first|second|download(?:ed|s)?|upload(?:ed|s)?)\b", lowered_prompt))


def _numeric_record_metric(lowered_prompt: str) -> str:
    if re.search(r"\b(?:most|highest|max(?:imum)?|largest)\s+(?:\w+\s+){0,2}(?:download(?:ed|s)?|second)\b", lowered_prompt):
        return "second"
    if re.search(r"\b(?:most|highest|max(?:imum)?|largest)\s+(?:\w+\s+){0,2}(?:upload(?:ed|s)?|first)\b", lowered_prompt):
        return "first"
    if re.search(r"\bheaviest\s+(?:download(?:ed|s)?|second)\b", lowered_prompt):
        return "second"
    if re.search(r"\bheaviest\s+(?:upload(?:ed|s)?|first)\b", lowered_prompt):
        return "first"
    return "total"


def _mark_sources_retrieved(app_state, sources: list[SourceChunk]) -> None:
    doc_ids = {source.doc_id for source in sources if source.doc_id != "core_memory"}
    for doc_id in doc_ids:
        storage.execute(
            app_state.sqlite,
            "UPDATE documents SET last_retrieved_at = ?, retrieval_count = COALESCE(retrieval_count, 0) + 1 WHERE id = ?",
            (int(time.time()), doc_id),
        )
