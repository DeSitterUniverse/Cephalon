"""Create a bounded request-scoped ledger from selected retrieval evidence.

Context selection, gap retrieval and answer verification share this ledger.
Only substantive evidence can satisfy a requirement. The same assessment runs
after prompt packing so an omitted span cannot continue to support a claim.

Ordinary turns examine eight requirements. Research can compare ten named
studies within the same twenty-source limit. Requirement/source
assignment is O(r*s), and potential-conflict comparison is hard-capped at 64
pairs. Evidence excerpts are capped at 500 characters so a normal trace stays
well below the 32 KiB operational target.
"""

from __future__ import annotations

import re
from typing import Any
from unicodedata import normalize

from ..schemas import SourceChunk
from . import section_overview
from .table_models import UNIT_SYMBOL, measurement_pattern


MAX_REQUIREMENTS = 8
MAX_RESEARCH_STUDIES = 10
DISPUTE = re.compile(r"\b(?:conflict\w*|disagree\w*|contradict\w*|inconsisten\w*|counterevidence)\b", re.I)
MAX_LEDGER_SOURCES = 20
MAX_EVIDENCE_PER_REQUIREMENT = 4
MAX_CONFLICT_COMPARISONS = 64
MAX_EVIDENCE_CHARS = 500
SUFFICIENT_TERM_COVERAGE = 0.50
PARTIAL_TERM_COVERAGE = 0.12
MIN_QUALIFYING_WORDS = 18

# Named-paper requirements carry a small evidence-need vocabulary rather than
# relying on literal query words.  A paper may say it "introduces" a method or
# "demonstrates" a result without repeating the exact words "contribution" or
# "result".  These bounded patterns keep sufficiency deterministic while
# preventing an identity-matching heading or bibliography fragment from
# becoming evidence for an unrelated need.
EVIDENCE_NEED_PATTERNS = {
    "contribution": re.compile(
        r"\b(?:contribut\w*|introduc\w*|propos\w*|present\w*|develop\w*|"
        r"design\w*|pioneer\w*|novel\w*|framework|approach)\b",
        re.IGNORECASE,
    ),
    "result": re.compile(
        r"\b(?:result\w*|achiev\w*|improv\w*|outperform\w*|demonstrat\w*|"
        r"show\w*|find\w*|measured|measurements?|evaluated|performance|accuracy|"
        r"recall|precision|report\w*|observ\w*|yield\w*|reduc\w*)\b",
        re.IGNORECASE,
    ),
    "method": re.compile(
        r"\b(?:method\w*|approach\w*|pipeline\w*|algorithm\w*|architectur\w*|"
        r"procedure\w*|technique\w*|process\w*|us(?:e|es|ed|ing)|utiliz\w*)\b",
        re.IGNORECASE,
    ),
    "limitation": re.compile(
        r"\b(?:limit\w*|challeng\w*|fail\w*|cannot|without|drawback\w*|"
        r"caveat\w*|weakness\w*|shortcoming\w*|however)\b",
        re.IGNORECASE,
    ),
}

LEDGER_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "the", "to", "was", "were", "what", "when", "which", "who",
    "with", "versus", "vs", "compare", "explain", "describe", "paper", "study", "which", "according",
    "document", "source", "report", "reported", "sources", "file", "please", "about", "your", "local",
    "tell", "provide", "give", "would", "could", "can", "me", "this", "that", "say", "issue",
}
SCOPE_PREFIX = re.compile(r"^\s*according\s+to\s+[^,;?]+[,;]\s*", re.IGNORECASE)
SCOPE_SUFFIX = re.compile(r"\s+according\s+to\s+[^?;]+[?]?\s*$", re.IGNORECASE)
YEAR_OR_ID = re.compile(r"\b(?:\d+|[A-Za-z]+-?\d+)\b")
QUALIFIED_ID = re.compile(r"\b(?:run|trial|lot|sample|batch|group)\s+([A-Z])\b", re.IGNORECASE)
QUALIFIERS = re.compile(
    r"\b(?:oldest|youngest|highest|lowest|maximum|minimum|earliest|latest|median|mean|average)\b", re.IGNORECASE,
)
UNIT_REQUEST = re.compile(rf"\b(?:expressed|measured|given|reported)\s+in\s+({UNIT_SYMBOL})", re.IGNORECASE)
NUMBER_WITH_UNIT_RE = re.compile(r"(?<!\w)(-?\d+(?:\.\d+)?)\s*(%|[a-zA-Zµμ°]+)?")
NEGATION_RE = re.compile(r"\b(?:no|not|never|neither|without|failed to|did not|does not)\b", re.IGNORECASE)
QUOTED_TARGET_RE = re.compile(
    r"“([^”\n]{2,240})”|‘([^’\n]{2,240})’|\"([^\"\n]{2,240})\"|'([^'\n]{2,240})'",
    re.UNICODE,
)
TARGET_CLAUSE = re.compile(
    r"\buse\s+(?:the\s+)?(.{2,240}?)\s+as\s+(?:the\s+)?target(?:\s+(?:paper|study|source|document|report))?\b",
    re.IGNORECASE,
)
_EXCLUDED_SOURCE = re.compile(r"\b(?:rather than|instead of|not)\s+(?:in|by|from)\s+", re.I)
_NEXT_TITLE = re.compile(r"\s*(?:,\s*)?(?:or|and)\s+(?:(?:in|by|from)\s+)?", re.I)
_FILE_EXT = re.compile(r"\.(?:pdf|txt|md|csv|json|xlsx?|tsv|docx?|pptx?)$", re.I)
_EDITION = re.compile(
    r"\b(?:edition|version|revision|revised|updated|draft|pilot|preprint|supplement|appendix|v\d+|part\s+\w+)\b", re.I,
)
_DOCUMENT_PREAMBLE = re.compile(
    r"^\s*(?:among|considering|of|between)\s+(?:[a-z]+\s+){0,5}"
    r"(?:studies|papers|reports|sources|documents),\s*(?=what|which|how)", re.I,
)
EVIDENCE_MARKER_RE = re.compile(
    r"\b(?:introduc\w*|propos\w*|present\w*|develop\w*|contribut\w*|"
    r"achiev\w*|improv\w*|outperform\w*|demonstrat\w*|show\w*|find\w*|"
    r"result\w*|method\w*|approach\w*|experiment\w*|evaluat\w*|"
    r"measur\w*|limit\w*|challeng\w*|fail\w*|cannot|however)\b",
    re.IGNORECASE,
)
REFERENCE_ONLY_RE = re.compile(
    r"^\s*(?:references?|bibliography|doi\s*[:=]|https?://|www\.|arxiv\s*[:=])\b",
    re.IGNORECASE,
)
METADATA_RE = re.compile(
    r"\b(?:doi|email|university|institute|department|received|accepted|copyright|"
    r"vol(?:ume)?|issue|pages?|issn)\b",
    re.IGNORECASE,
)


def build_evidence_ledger(
    query_id: str,
    raw_query: str,
    subqueries: list[dict[str, str]],
    sources: list[SourceChunk],
    *,
    retrieval_round: int = 0,
    requirements: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build and return a compact JSON-compatible evidence ledger.

    A matching subquery ID records where a candidate came from. It never
    grants evidence credit. Named papers are assessed topic by topic.
    Conflict records are conservative diagnostics, not factual judgments: they
    require high lexical similarity plus either opposite negation or differing
    numeric values with the same explicit unit.
    """

    if requirements is None:
        requirements = plan_requirements(raw_query, subqueries)
    evidence: list[dict[str, Any]] = []
    assignments: dict[str, list[dict[str, Any]]] = {item["id"]: [] for item in requirements}
    identities: dict[str, str] = {}
    for index, source in enumerate(sources[:MAX_LEDGER_SOURCES], start=1):
        evidence_id = f"E{index}"
        # ``None`` means no compression pass populated the field; an explicit
        # empty string means the source was selected but no sentence survived
        # into the model-visible context.  Do not resurrect the original
        # snippet in the latter state.
        text = (source.evidence_text if source.evidence_text is not None else source.snippet or "").strip()
        assigned_ids: list[str] = []
        # A file whose name contains several aliases still represents a single
        # study. Prefer the strongest matching title and bind it once.
        if source.doc_id not in identities:
            matches = [r for r in requirements if r.get("named_document") and document_identity_matches(r, source)]
            if matches:
                closest = max(matches, key=lambda r: len(_identifier_tokens(r["requested_title"]) & _identifier_tokens(source.doc_name)))
                identities[source.doc_id] = closest["id"]
        for requirement in requirements:
            named = requirement.get("named_document")
            if not text or (named and identities.get(source.doc_id) != requirement["id"]):
                continue
            structured = bool(source.table_id and source.table_operation and source.cells)
            matched_needs = []
            if named and requirement.get("requested_unit"):
                qualifying = bool(evidence_need_coverage(requirement, text))
                matched_needs = ["value"] if qualifying else []
                score = float(qualifying)
            elif named and requirement.get("fact_query") and not structured:
                score = evidence_need_coverage(requirement, text)
                qualifying = score >= SUFFICIENT_TERM_COVERAGE
            elif named and not structured:
                substantive = is_qualifying_evidence(text)
                matched_needs = [
                    need for need in requirement["evidence_need"]
                    if substantive and EVIDENCE_NEED_PATTERNS[need].search(text)
                ]
                qualifying = bool(matched_needs)
                score = evidence_need_coverage(requirement, text)
            else:
                score = _fact_coverage(raw_query if named else requirement["text"], text)
                if structured and named:
                    matched_needs = [need for need in requirement["evidence_need"] if need == "result"]
                qualifying = score >= SUFFICIENT_TERM_COVERAGE or structured
                if structured:
                    score = 1.0
            if qualifying or score >= PARTIAL_TERM_COVERAGE:
                assignments[requirement["id"]].append({
                    "evidence_id": evidence_id,
                    "source_id": source.source_id,
                    "score": round(score, 6),
                    "qualifying": qualifying,
                    "matched_needs": matched_needs,
                    "structured": structured,
                })
                assigned_ids.append(requirement["id"])
        source.evidence_ids = [evidence_id]
        source.requirement_ids = assigned_ids
        evidence.append({
            "id": evidence_id,
            "source_id": source.source_id,
            "chunk_id": source.chunk_id,
            "doc_id": source.doc_id,
            "document_version": source.document_version,
            "source_kind": source.source_kind or "text",
            "document_name": source.doc_name,
            "requirement_ids": assigned_ids,
            "retrieval_round": source.retrieval_round,
            "span": text[:MAX_EVIDENCE_CHARS],
            "page_number": source.page_number,
            "parent_id": source.parent_id,
            "table_id": source.table_id or source.provenance.get("table_id"),
            "cell_refs": list(source.cell_refs or source.provenance.get("cell_refs") or []),
            "header_refs": list(source.header_refs),
            "table_operation": source.table_operation,
            "operation": source.provenance.get("operation"),
            "status": "supporting" if assigned_ids else "unassigned",
        })

    conflicts = _potential_conflicts(evidence)
    conflicting_requirements = {
        requirement_id
        for conflict in conflicts
        for requirement_id in conflict["requirement_ids"]
    }
    requirement_records: list[dict[str, Any]] = []
    comparison_matrix = []
    for requirement in requirements:
        ranked = sorted(
            assignments[requirement["id"]], key=lambda item: (item["qualifying"], item["score"]), reverse=True,
        )[:MAX_EVIDENCE_PER_REQUIREMENT]
        best = ranked[0]["score"] if ranked else 0.0
        qualifying = [item for item in ranked if item.get("qualifying")]
        needs = requirement.get("evidence_need") or []
        matched = [need for need in needs if any(need in item["matched_needs"] for item in qualifying)]
        if needs:
            cells = {}
            for need in needs:
                supporting = [item for item in qualifying if need in item["matched_needs"]]
                cells[need] = {
                    "status": "sufficient" if supporting else "missing",
                    "source_ids": [item["source_id"] for item in supporting],
                    "evidence_ids": [item["evidence_id"] for item in supporting],
                }
            comparison_matrix.append({"title": requirement["requested_title"], "cells": cells})
        if requirement["id"] in conflicting_requirements:
            status = "conflicting"
        elif qualifying and len(matched) == len(needs):
            status = "sufficient"
        elif ranked:
            status = "partial"
        else:
            status = "missing"
        requirement_records.append({
            **requirement,
            "status": status,
            "matched_needs": matched,
            "missing_needs": [need for need in needs if need not in matched],
            "evidence_ids": [item["evidence_id"] for item in ranked],
            "qualifying_evidence_ids": [item["evidence_id"] for item in qualifying],
            "best_coverage": round(best, 6),
            "matched_document_ids": sorted({
                evidence_item["doc_id"]
                for evidence_item in evidence
                if evidence_item["id"] in {item["evidence_id"] for item in ranked}
                and evidence_item.get("doc_id")
            }),
        })

    counts = {
        status: sum(item["status"] == status for item in requirement_records)
        for status in ("sufficient", "partial", "missing", "conflicting")
    }
    return {
        "ledger_id": query_id,
        "query": raw_query,
        "state": "assessed",
        "retrieval_round": retrieval_round,
        "requirements": requirement_records,
        "comparison_matrix": comparison_matrix,
        "evidence": evidence,
        "conflicts": conflicts,
        "summary": {**counts, "requirement_count": len(requirement_records), "evidence_count": len(evidence)},
        "limits": {
            "max_requirements": MAX_RESEARCH_STUDIES if len(requirements) > MAX_REQUIREMENTS else MAX_REQUIREMENTS,
            "max_sources": MAX_LEDGER_SOURCES,
            "max_evidence_per_requirement": MAX_EVIDENCE_PER_REQUIREMENT,
            "max_conflict_comparisons": MAX_CONFLICT_COMPARISONS,
            "max_evidence_chars": MAX_EVIDENCE_CHARS,
        },
    }


def _without_excluded_titles(query: str) -> tuple[str, list[str]]:
    """Remove quoted source attributions, preserving comparisons of actual facts."""
    parts = []
    excluded = []
    cursor = 0
    for clause in _EXCLUDED_SOURCE.finditer(query):
        if clause.start() < cursor or not QUOTED_TARGET_RE.search(query, 0, clause.start()):
            continue
        title = QUOTED_TARGET_RE.match(query, clause.end())
        if not title:
            continue
        parts.append(query[cursor:clause.start()])
        while title and len(excluded) < MAX_REQUIREMENTS:
            excluded.append(title.group()[1:-1].strip())
            cursor = title.end()
            join = _NEXT_TITLE.match(query, cursor)
            title = QUOTED_TARGET_RE.match(query, join.end()) if join else None
        if len(excluded) >= MAX_REQUIREMENTS:
            break
    return " ".join([*parts, query[cursor:]]), excluded


def _quoted_title(match: re.Match) -> str:
    return match[0][1:-1].strip(" \t\r\n.,;:!?()[]")


def plan_requirements(
    raw_query: str, subqueries: list[dict[str, str]], *, research: bool = False,
) -> list[dict[str, Any]]:
    """Return bounded requirements, giving each explicitly named paper its own slot.

    Quoted titles are treated as document identities, not merely as lexical
    terms.  This prevents one generic paragraph from satisfying several named
    studies and gives the gap controller an exact title to retrieve when a
    selected context omits one of them.
    """

    scoped, excluded = _without_excluded_titles(raw_query)
    dispute = research and DISPUTE.search(QUOTED_TARGET_RE.sub(" ", scoped))
    named_targets = extract_named_document_targets(
        scoped, has_exclusions=bool(excluded), disputed_studies=bool(dispute),
    )
    if named_targets:
        # A title identifies the source, never the fact. In particular, a
        # title containing "results" must not turn a lookup into a synthesis.
        titles = {title.casefold() for title in named_targets}
        question = QUOTED_TARGET_RE.sub(
            lambda match: " " if _quoted_title(match).casefold() in titles else match[0],
            TARGET_CLAUSE.sub(" ", scoped),
        )
        question = " ".join(question.split()).strip(" .;,")
        if excluded:
            question = _DOCUMENT_PREAMBLE.sub("", question)
        section = section_overview.requested(question)
        evidence_need = [] if section else requested_evidence_needs(question)
        if dispute and len(named_targets) > 1 and not section and not evidence_need:
            evidence_need = ["result"]
        # A broad request for a paper's reported finding has no literal
        # topic terms. Never apply this rule to a specific value or entity.
        if not evidence_need and re.search(r"\breport(?:ed|s)?\b", question, re.I) and not (
            _fact_terms(question) - {"author", "specifically", "precisely", "exactly", "report"}
        ):
            evidence_need = ["result"]
        unit = UNIT_REQUEST.search(question)
        limit = MAX_RESEARCH_STUDIES if research else MAX_REQUIREMENTS
        return [
            {
                "id": f"R{index}",
                "subquery_id": "",
                "text": f"{title} {' '.join(evidence_need) or question}",
                "named_document": True,
                "requested_title": title,
                "requested_aliases": document_aliases(title),
                **({"study_limit": True} if research and len(named_targets) > limit else {}),
                **({"excluded_titles": excluded} if excluded else {}),
                **({"requested_section": section} if section else {}),
                "evidence_need": ["value"] if unit else evidence_need,
                **({"requested_unit": unit.group(1)} if unit else {}),
                **({"fact_query": question} if not evidence_need and not unit else {}),
            }
            for index, title in enumerate(named_targets[:limit], start=1)
        ]

    components = [item for item in subqueries if item.get("id") != "q0"]
    if not components:
        components = subqueries[:1] or [{"id": "q1", "text": raw_query}]
    return [
        {
            "id": f"R{index}",
            "subquery_id": str(item.get("id") or f"q{index}"),
            "text": str(item.get("text") or raw_query),
            "named_document": False,
        }
        for index, item in enumerate(components[:MAX_REQUIREMENTS], start=1)
    ]


def extract_named_document_targets(
    raw_query: str, *, has_exclusions: bool = False, disputed_studies: bool = False,
) -> list[str]:
    """Extract explicit quoted paper/study targets in first-use order."""

    # "in A, not in B" is itself a source instruction. A unit lookup can
    # also name a file directly without a noun like "report" or "study".
    unit = UNIT_REQUEST.search(raw_query)
    unit_source = unit and re.search(r"""\b(?:in|from|by|for)\s+["“‘']""", raw_query, re.I)
    if not has_exclusions and not unit_source and not re.search(
        r"\b(?:target|paper|study|studies|reports\b|the\s+report\b|source|document|according\s+to|synthesi[sz]|contribut|"
        r"result|finding|method|approach|performance|limitation|compare)\w*\b",
        raw_query,
        re.IGNORECASE,
    ):
        if not disputed_studies or len(QUOTED_TARGET_RE.findall(raw_query)) < 2:
            return []
    targets: list[str] = []
    # A quoted identifier in the question is not a second document when an
    # explicit target clause already identifies the requested files.
    explicit = list(TARGET_CLAUSE.finditer(raw_query or ""))
    titles = "\n".join(m.group(1) for m in explicit) if explicit else raw_query
    if not explicit and unit and unit_source and unit_source.start() >= unit.end():
        # A quantity before "expressed in <unit> in <file>" may be quoted.
        # Keep every positive title after the source preposition.
        titles = raw_query[unit_source.start():]
    for match in QUOTED_TARGET_RE.finditer(titles or ""):
        value = _quoted_title(match)
        if len(value) < 2 or value.casefold() in {"paper", "study", "source"}:
            continue
        if value.casefold() not in {item.casefold() for item in targets}:
            targets.append(value)
    # Some clients omit quotation marks around a target title. Only accept the
    # tightly delimited ``use ... as the target`` form so ordinary prose is
    # not accidentally promoted into a document requirement.
    if not targets:
        for match in explicit:
            value = match.group(1).strip(" \t\r\n.,;:!?()[]")
            if value and value.casefold() not in {"paper", "study", "source", "document"}:
                targets.append(value)
    return targets


def requested_evidence_needs(raw_query: str) -> list[str]:
    """Map the request to a small, auditable evidence-need vocabulary."""

    lowered = raw_query.casefold()
    needs: list[str] = []
    if re.search(r"contribut|central finding|introduc|propos", lowered):
        needs.append("contribution")
    if re.search(r"result|achiev|performance|finding|improv|outperform", lowered):
        needs.append("result")
    if re.search(r"\b(?:method|approach|pipeline|technique)|\bhow\s+(?:did|do)\s+(?:the authors|they)\b", lowered):
        needs.append("method")
    if re.search(r"limit|challenge|failure|drawback|caveat", lowered):
        needs.append("limitation")
    if not needs and re.search(r"\b(?:compare|contrast|summari[sz]|synthesi[sz]|overview)", lowered):
        return ["contribution", "result", "method", "limitation"]
    return needs


def document_aliases(title: str) -> list[str]:
    """Return conservative aliases for a requested document title."""

    clean = " ".join(str(title or "").split()).strip()
    aliases = [clean]
    prefix = clean.split(":", 1)[0].strip(" -")
    if prefix and prefix.casefold() != clean.casefold():
        aliases.append(prefix)
    return list(dict.fromkeys(alias for alias in aliases if alias))


def requires_bound_title(requirement: dict[str, Any]) -> bool:
    """A shortcut reporting measurements or excluding files needs a unique identity."""
    return bool(requirement.get("named_document") and (
        requirement.get("requested_unit") or requirement.get("excluded_titles")
        or _FILE_EXT.search(requirement.get("requested_title") or "")
    ))


def numbered_title_forms(title: str) -> set[str]:
    """Allow a filename to join a single name and version, e.g. Helios 2."""
    main, _, subtitle = title.partition(":")
    match = re.fullmatch(r"([^\W\d_]{4,})\s*(\d+)", main.strip())
    if not match:
        return set()
    name, number = match.groups()
    stems = {name.casefold() + join + number for join in (" ", "")}
    full = {_normalized_identifier(f"{stem} {subtitle}") for stem in stems}
    return full if _EDITION.search(subtitle) else full | stems


def resolve_answer_title(title: str, documents: list[dict[str, Any]]) -> str | None:
    """Bind a scoped answer more strictly than a search hint.

    Prefer the complete filename, then the exact main title before a
    subtitle. For truncated downloads require a distinctive ordered title
    prefix continuing to the end of a numbered filename. An unordered
    overlap or an extra edition suffix cannot supply a measurement.
    """
    aliases = [_normalized_identifier(value) for value in document_aliases(title)]
    if not aliases or not aliases[0]:
        return None
    full = aliases[0]
    extension = _FILE_EXT.search(title)
    first = full.split()[0]
    ascii_slug = re.sub(r"[^a-z0-9]+", " ", full).strip()
    exact, main, truncated = set(), set(), set()
    for row in documents:
        filename = row.get("document_path") or row.get("document_name") or ""
        if extension and not filename.casefold().endswith(extension.group().casefold()):
            continue
        for name in (row.get("document_name"), row.get("document_path")):
            if not name:
                continue
            key = _normalized_identifier(re.split(r"[\\/]", name)[-1])
            if key == full:
                exact.add(row["doc_id"])
            elif extension:
                continue
            elif key in aliases[1:]:
                if not _EDITION.search(full[len(key):]):
                    main.add(row["doc_id"])
            else:
                # An archive may prepend a collection name and sequence ID.
                start = (" " + key + " ").find(f" {first} ")
                if start <= 0 or not any(ch.isdigit() for ch in key[:start]):
                    continue
                suffix = key[start:]
                if len(_identifier_tokens(suffix)) < 3:
                    continue
                for variant in (full, ascii_slug):
                    if not variant.startswith(suffix):
                        continue
                    # A single missing qualifier can select a different
                    # edition. Do not infer it from the base document.
                    rest = variant[len(suffix):]
                    if not rest or (len(rest.split()) >= 2 and not _EDITION.search(rest)):
                        truncated.add(row["doc_id"])
    matches = exact or (main | truncated)
    return next(iter(matches)) if len(matches) == 1 else None


def document_identity_matches(requirement: dict[str, Any], candidate: SourceChunk | dict[str, Any]) -> bool:
    """Match a named requirement only against document identity metadata.

    Chunk text is deliberately excluded. A citation or bibliography fragment
    can mention another paper, but it cannot turn the containing document into
    that requested paper.
    """

    if not requirement.get("named_document"):
        return True
    aliases = requirement.get("requested_aliases") or document_aliases(str(requirement.get("requested_title") or ""))
    identities = _candidate_identity_strings(candidate)
    normalized_identities = [_normalized_identifier(value) for value in identities]
    if excluded := requirement.get("excluded_titles"):
        requested = _normalized_identifier(requirement["requested_title"])
        # A short title can also be the prefix of a later edition. Prefer
        # the longest complete identity over a shared prefix in either order.
        def matches(name: str) -> bool:
            return bool(name and any(f" {name} " in f" {value} " for value in normalized_identities))

        for value in excluded:
            if extension := _FILE_EXT.search(value):
                if not any(identity.casefold().endswith(extension.group().casefold()) for identity in identities):
                    continue
            name = _normalized_identifier(value)
            if matches(name) and (not matches(requested) or len(requested) <= len(name)):
                return False
    if "resolved_doc_id" in requirement:
        resolved = requirement["resolved_doc_id"]
        doc_id = candidate.get("doc_id") if isinstance(candidate, dict) else candidate.doc_id
        return bool(resolved) and doc_id == resolved
    if requires_bound_title(requirement):
        return any(_normalized_identifier(alias) in normalized_identities for alias in aliases)
    identity_tokens = set().union(*(_identifier_tokens(value) for value in identities)) if identities else set()
    for alias in aliases:
        normalized_alias = _normalized_identifier(alias)
        if normalized_alias and any(f" {normalized_alias} " in f" {value} " for value in normalized_identities):
            return True
        alias_tokens = _identifier_tokens(alias)
        shared = alias_tokens & identity_tokens
        if len(alias_tokens) == 1:
            token = next(iter(alias_tokens), "")
            if len(token) >= 4 and token in identity_tokens:
                return True
        elif len(shared) >= 2:
            # Two distinctive title tokens are enough for truncated corpus
            # filenames such as ``astronomy-02-oq-208-...``.
            return True
    return False


def resolve_title(title: str, documents: list[dict[str, Any]]) -> str | None:
    """Select an unambiguous filename for an extra search within the reader's scope.

    A truncated download name must share several distinctive terms and beat
    competing titles by a clear margin. Never break a tie using row order.
    """
    normalized = _normalized_identifier(title)
    terms = _identifier_tokens(title)
    if not normalized:
        return None
    exact, contained, overlaps = set(), set(), {}
    for row in documents:
        doc_id = row["doc_id"]
        for name in (row["document_name"], row["document_path"]):
            if not name:
                continue
            filename = re.split(r"[\\/]", name)[-1]
            key = _normalized_identifier(filename)
            if key == normalized:
                exact.add(doc_id)
            elif f" {normalized} " in f" {key} ":
                contained.add(doc_id)
            overlap = len(terms & _identifier_tokens(filename))
            overlaps[doc_id] = max(overlaps.get(doc_id, 0), overlap)
    matches = exact or contained
    if matches:
        return next(iter(matches)) if len(matches) == 1 else None
    ranked = sorted(overlaps.items(), key=lambda item: item[1], reverse=True)
    if not ranked or ranked[0][1] < 3 or (len(ranked) > 1 and ranked[0][1] - ranked[1][1] < 2):
        return None
    return ranked[0][0]


def _candidate_identity_strings(candidate: SourceChunk | dict[str, Any]) -> list[str]:
    if isinstance(candidate, dict):
        values: list[str] = [
            str(candidate.get("doc_name") or ""),
            str(candidate.get("document_name") or ""),
            str(candidate.get("document_path") or ""),
            str(candidate.get("doc_id") or ""),
        ]
        provenance = candidate.get("provenance")
    else:
        values = [str(candidate.doc_name or ""), str(candidate.doc_id or "")]
        provenance = candidate.provenance
    if isinstance(provenance, dict):
        for key in ("path", "filename", "display_name", "document_name", "document_path"):
            value = provenance.get(key)
            if isinstance(value, str):
                values.append(value)
    # A directory containing multiple studies does not name any one study.
    return [re.split(r"[\\/]", value)[-1] for value in values if value]


def _normalized_identifier(value: str) -> str:
    clean = normalize("NFKC", str(value or "")).casefold().replace("_", " ")
    clean = _FILE_EXT.sub("", clean)
    return " ".join(re.findall(r"[\wµμ]+", clean, flags=re.UNICODE))


def _identifier_tokens(value: str) -> set[str]:
    return {
        token for token in _normalized_identifier(value).split()
        if len(token) >= 2 and token not in LEDGER_STOPWORDS and token not in {"pdf", "txt", "md"}
    }


def is_qualifying_evidence(text: str) -> bool:
    """Reject short metadata/reference fragments as named-paper evidence.

    This is intentionally conservative. It is a sufficiency gate, not a
    document-ingestion validator: ordinary requirements retain their previous
    lexical behavior, while named-paper coverage needs a substantive paragraph
    with a contribution, result, method, or limitation signal.
    """

    clean = " ".join(str(text or "").split())
    words = re.findall(r"[\wµμ%.-]+", clean, flags=re.UNICODE)
    if len(words) < MIN_QUALIFYING_WORDS:
        return False
    if REFERENCE_ONLY_RE.search(clean):
        return False
    if not re.search(r"[A-Za-z]{3}", clean):
        return False
    # Long reference lists can contain an accidental verb such as
    # "introduces".  Multiple citation-shaped tokens without a sentence-like
    # subject are still bibliography, not substantive paper evidence.
    reference_signals = len(re.findall(r"\b(?:19|20)\d{2}\b|\bet\s+al\.?\b|\bdoi\b|\bpp?\.\b", clean, re.IGNORECASE))
    subject_signal = re.search(r"\b(?:we|our|this|the\s+(?:paper|study|work|authors?))\b", clean, re.IGNORECASE)
    if reference_signals >= 3 and not subject_signal:
        return False
    if METADATA_RE.search(clean) and not EVIDENCE_MARKER_RE.search(clean):
        return False
    return bool(EVIDENCE_MARKER_RE.search(clean))


def evidence_need_coverage(requirement: dict[str, Any], evidence: str) -> float:
    """Return the fraction of named evidence needs supported by a span.

    Document identity is checked by the caller.  This function only answers
    whether the span contains the requested contribution/result/method/
    limitation signal, with bounded synonym patterns.  A qualifying paragraph
    that describes a different aspect of the paper therefore remains partial
    and can still trigger the single bounded gap query.
    """

    if requirement.get("fact_query"):
        return _fact_coverage(requirement["fact_query"], evidence, named=True)
    if requirement.get("requested_unit"):
        return float(_contains_unit(requirement["requested_unit"], _factual_lines(evidence)))
    needs = [str(value).casefold() for value in requirement.get("evidence_need", [])]
    if not needs:
        return 0.0
    matched = sum(
        1
        for need in dict.fromkeys(needs)
        if (pattern := EVIDENCE_NEED_PATTERNS.get(need)) is not None and pattern.search(evidence or "")
    )
    return matched / len(dict.fromkeys(needs))


def named_evidence_score(requirement: dict[str, Any], text: str) -> float:
    """Score a passage for reservation, independently of its retrieval rank."""
    if requirement.get("fact_query") or requirement.get("requested_unit"):
        score = evidence_need_coverage(requirement, text)
        return score if score >= SUFFICIENT_TERM_COVERAGE else 0.0
    return evidence_need_coverage(requirement, text) if is_qualifying_evidence(text) else 0.0


def _terms(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[\wµμ]+", text.lower(), flags=re.UNICODE)
        if len(token) >= 3 and token not in LEDGER_STOPWORDS
    }


def _fact_terms(text: str) -> set[str]:
    terms = set()
    for term in re.findall(r"[\wµμ]+(?:[-.]\w+)*\+*", text.casefold()):
        if term in LEDGER_STOPWORDS or (len(term) < 2 and not term.isdigit()):
            continue
        if len(term) > 4:
            term = re.sub(r"(?:ings?|ed|(?<!s)s)$", "", term)
        if term in {"embedding", "embedder", "embedd"}:
            term = "embed"
        if term in {"rerank", "ranking", "reranker"}:
            term = "rank"
        terms.add(term)
    return terms


def _contains_unit(unit: str, evidence: str) -> bool:
    return measurement_pattern(unit).search(evidence) is not None


def _factual_lines(evidence: str) -> str:
    if REFERENCE_ONLY_RE.search(evidence):
        return ""
    return "\n".join(
        line for line in evidence.splitlines()
        if not line.lstrip().startswith("#") and not line.rstrip(" \"'”").endswith("?")
    )


def _fact_coverage(question: str, evidence: str, *, named: bool = False) -> float:
    """Conservative lexical check, excluding scope labels and question echoes."""
    question = SCOPE_SUFFIX.sub("", SCOPE_PREFIX.sub("", question))
    if section := section_overview.requested(question):
        return float(section_overview.excerpt(evidence, section) is not None)
    # A demo question or heading inside a document cannot answer itself.
    evidence = _factual_lines(evidence)
    required = _fact_terms(question)
    if not required or not evidence.strip():
        return 0.0
    for pattern in (YEAR_OR_ID, QUALIFIED_ID, QUALIFIERS):
        if not {s.casefold() for s in pattern.findall(question)} <= {s.casefold() for s in pattern.findall(evidence)}:
            return 0.0
    for unit in UNIT_REQUEST.findall(question):
        if not _contains_unit(unit, evidence):
            return 0.0
    available = _fact_terms(evidence)
    # A duration in the same unit says nothing about the applicable policy.
    # For example, a response deadline cannot establish a refund deadline.
    topic = required - {"many", "business", "day", "days", "hour", "week", "month", "year", "minute", "second"}
    if topic and not topic.intersection(available):
        return 0.0
    # For a two-term subject, one shared word already hits the 50% cut.
    # A passage reporting helium pressure cannot establish neon pressure.
    if named and len(required) == len(topic) == 2 and not required <= available:
        return 0.0
    if not available.difference(required):
        return 0.0
    return len(required & available) / len(required)


def _potential_conflicts(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    conflicts: list[dict[str, Any]] = []
    comparisons = 0
    for left_index, left in enumerate(evidence):
        for right in evidence[left_index + 1:]:
            if comparisons >= MAX_CONFLICT_COMPARISONS:
                return conflicts
            comparisons += 1
            shared_requirements = sorted(set(left["requirement_ids"]) & set(right["requirement_ids"]))
            if not shared_requirements or left["doc_id"] == right["doc_id"]:
                continue
            left_terms, right_terms = _terms(left["span"]), _terms(right["span"])
            union = left_terms | right_terms
            similarity = len(left_terms & right_terms) / len(union) if union else 0.0
            if similarity < 0.45:
                continue
            reason = _conflict_reason(left["span"], right["span"])
            if reason:
                conflicts.append({
                    "id": f"C{len(conflicts) + 1}",
                    "evidence_ids": [left["id"], right["id"]],
                    "requirement_ids": shared_requirements,
                    "status": "potential",
                    "reason": reason,
                })
    return conflicts


def _conflict_reason(left: str, right: str) -> str | None:
    if bool(NEGATION_RE.search(left)) != bool(NEGATION_RE.search(right)):
        return "highly similar evidence has opposite negation polarity"
    left_values = {(unit.lower(), float(value)) for value, unit in NUMBER_WITH_UNIT_RE.findall(left) if unit}
    right_values = {(unit.lower(), float(value)) for value, unit in NUMBER_WITH_UNIT_RE.findall(right) if unit}
    for unit, left_value in left_values:
        same_unit = [value for candidate_unit, value in right_values if candidate_unit == unit]
        if same_unit and all(abs(left_value - value) > max(1e-9, abs(left_value) * 0.001) for value in same_unit):
            return f"highly similar evidence reports different values with unit {unit}"
    return None
