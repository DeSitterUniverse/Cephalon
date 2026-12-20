"""Verify cited answer claims textually and numerically.

This deterministic verifier is the non-negotiable output boundary beneath the
optional model audit. It assigns one of five entailment states:
``entailed``, ``partially_entailed``, ``unsupported``, ``contradicted``, or
``citation_missing``. Existing support-status aliases are emitted alongside the
new states so stored conversations and older clients remain valid.

Numeric checks preserve values and units, accept direct evidence, and recompute
simple differences, totals, means, and relative percentages. Tolerance is the
larger of 1 percent relative error and 1e-6 absolute error. The verifier never
executes generated code or model-produced expressions.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from ..schemas import SourceChunk
from .citation_tags import CitationStream, expand_citations
from .table_models import HORIZONTAL_SPACE, NEGATIVE_PREFIX, SPACED_DECIMAL, numeric_literal


ENTAILMENT_STATES = {
    "entailed", "partially_entailed", "unsupported", "contradicted", "citation_missing",
}
MAX_VERIFIED_CLAIMS = 32
ENTAILED_TERM_COVERAGE = 0.55
PARTIAL_TERM_COVERAGE = 0.25
CONTRADICTION_TERM_SIMILARITY = 0.45
NUMERIC_RELATIVE_TOLERANCE = 0.01
NUMERIC_ABSOLUTE_TOLERANCE = 1e-6

SOURCE_TAG_PATTERN = re.compile(r"\[\[\s*src\s*:\s*([A-Za-z0-9_-]+)\s*\]\]", re.IGNORECASE)
CLAIM_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+(?!\[\[\s*src\s*:)|\n+", re.IGNORECASE)
THINK_OPEN_PATTERN = re.compile(r"<think\b[^>]*>", re.IGNORECASE)
THINK_CLOSE_PATTERN = re.compile(r"</think\s*>", re.IGNORECASE)
HIDDEN_THINK_BLOCK_PATTERN = re.compile(
    r"<think\b[^>]*>.*?(?:</think\s*>|$)",
    re.IGNORECASE | re.DOTALL,
)
_UNIT_NAME = r"[a-zA-Zµμ°ΩÅ]+"
_SUPERSCRIPT = r"[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+"
_POWER_DIGITS = str.maketrans("⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹", "-+0123456789")
_UNIT_POWER = rf"(?:\^[−+-]?\d+|[−-]?\d+|{_SUPERSCRIPT})"
_UNIT_FACTOR = rf"{_UNIT_NAME}{_UNIT_POWER}?"
_UNIT_PRODUCT = (
    rf"{_UNIT_FACTOR}(?:[ \t]*[/·⋅][ \t]*{_UNIT_FACTOR}"
    rf"|[ \t]+{_UNIT_NAME}{_UNIT_POWER})*"
)


def _number_pattern(decimal_point: str, spacing: str) -> re.Pattern[str]:
    # U+2212 is an explicit mathematical minus even against a variable.
    # Do not start again at the unsigned digits of a signed expression.
    return re.compile(
        rf"((?:{NEGATIVE_PREFIX}|(?<![\w.−+-])(?:[+-][ \t]*)?)"
        rf"(?:(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:{decimal_point}\d+)?|\.\d+)(?:[eE][−+-]?\d+)?)"
        rf"{spacing}*(%|{_UNIT_PRODUCT})?",
    )


NUMBER_RE = _number_pattern(r"\.", r"[ \t]")
# PDF extraction can leave horizontal whitespace around the decimal point.
# Preserve the complete source lexeme for the citation and its audit trail.
_EVIDENCE_NUMBER_RE = _number_pattern(SPACED_DECIMAL, HORIZONTAL_SPACE)
NEGATION_RE = re.compile(r"\b(?:no|not(?!\s+only\b)|never|neither|without|failed to|\w+n['’]t)\b", re.I)
CLAIM_STOPWORDS = {
    "about", "after", "again", "also", "because", "before", "being", "between", "could", "does",
    "from", "have", "into", "more", "most", "other", "should", "than", "that", "their", "there",
    "these", "they", "this", "those", "through", "using", "very", "were", "what", "when", "where",
    "which", "while", "with", "would", "your", "did", "not", "never", "without", "failed",
}
UNIT_ALIASES = {
    "percent": "%",
    "percentage": "%",
    "millisecond": "ms",
    "milliseconds": "ms",
    "msec": "ms",
    "second": "s",
    "seconds": "s",
    "sec": "s",
    "minute": "min",
    "minutes": "min",
    "joule": "j",
    "joules": "j",
    "watt": "w",
    "watts": "w",
    "gram": "g",
    "grams": "g",
    "kilogram": "kg",
    "kilograms": "kg",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "liter": "L",
    "liters": "L",
    "litre": "L",
    "litres": "L",
}
_UNIT_SYMBOL = re.compile(
    r"(?:da|[qryzafpnµμmcdhkMGTPEZYRQ])?"
    r"(?:m|s|g|A|K|mol|cd|rad|sr|Hz|N|Pa|J|W|C|V|F|Ω|S|Wb|T|H|lm|lx|Bq|Gy|Sv|kat|L|l|eV|B|b|cal|bar)"
    r"|min|h|hr|d|kg|rpm|mph|ppm|ppb|ppt|psi|atm|ft|yd|lb|oz|gal|kWh|dB|bpm|bps|px"
)


def _measurement_unit(match: re.Match) -> str:
    """A standalone lowercase word following a count is usually prose."""
    unit = match.group(2) or ""
    if not unit or match.end(1) == match.start(2):
        return unit
    if (unit.casefold() in UNIT_ALIASES or _UNIT_SYMBOL.fullmatch(unit)
            or not unit.isascii() or not unit.isalpha() or unit.isupper() or any(c.isupper() for c in unit[1:])):
        return unit
    return ""


def _evidence_numbers(text: str):
    """Accept spaced decimals only for measurements, never two consecutive counts."""
    for match in _EVIDENCE_NUMBER_RE.finditer(text):
        if ("." in match[1] and not _measurement_unit(match)
                and not text.startswith(("±", "+/-"), match.end())):
            yield from NUMBER_RE.finditer(text, match.start(), match.end())
        else:
            yield match


@dataclass(frozen=True)
class NumericValue:
    """A parsed scalar and normalized unit from claim or evidence text."""

    value: float
    unit: str
    raw: str
    uncertainty: float | None = None


def strip_hidden_reasoning(text: str) -> str:
    """Return only visible answer prose, removing explicit ``<think>`` blocks.

    llama.cpp can expose model reasoning in a separate ``reasoning_content``
    field, but templates that do not parse thoughts may put the same material
    directly in ``message.content``.  An unclosed opening tag is hidden through
    end-of-output; losing an incomplete thought is safer than persisting it as
    an answer.
    """

    clean = str(text or "")
    clean = HIDDEN_THINK_BLOCK_PATTERN.sub("\n", clean)
    return expand_citations(THINK_CLOSE_PATTERN.sub("", clean).strip())


class VisibleAnswerFilter:
    """Incrementally discard explicit thought blocks across SSE deltas.

    Both tags can be split across network chunks.  The small pending buffer
    therefore retains only a possible tag prefix and never buffers a complete
    visible answer.
    """

    _OPEN_TAG = "<think>"
    _CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self._buffer = ""
        self._in_thinking = False
        self._citations = CitationStream()

    def feed(self, text: str) -> str:
        self._buffer += str(text or "")
        emitted: list[str] = []
        while self._buffer:
            if self._in_thinking:
                close = THINK_CLOSE_PATTERN.search(self._buffer)
                if close is None:
                    keep = len(self._CLOSE_TAG) - 1
                    self._buffer = self._buffer[-keep:] if keep else ""
                    break
                self._buffer = self._buffer[close.end():]
                self._in_thinking = False
                continue

            opening = THINK_OPEN_PATTERN.search(self._buffer)
            if opening is not None:
                emitted.append(self._buffer[:opening.start()])
                self._buffer = self._buffer[opening.end():]
                self._in_thinking = True
                continue

            # Keep a possible opening tag, including a split attribute list.
            # Once a tag starts with attributes we already know its body must
            # be hidden, so do not buffer arbitrary amounts of model output.
            start = self._buffer.rfind("<")
            suffix = self._buffer[start:] if start >= 0 else ""
            if re.match(r"<think\b", suffix, re.I) and len(suffix) > 6:
                emitted.append(self._buffer[:start])
                self._buffer = ""
                self._in_thinking = True
            elif suffix and self._OPEN_TAG.startswith(suffix.casefold()):
                emitted.append(self._buffer[:start])
                self._buffer = suffix
            else:
                emitted.append(self._buffer)
                self._buffer = ""
            break
        return self._citations.feed("".join(emitted))

    def finish(self) -> str:
        if self._in_thinking:
            self._buffer = ""
            return self._citations.finish()
        pending = self._buffer
        self._buffer = ""
        if self._OPEN_TAG.startswith(pending.casefold()):
            return self._citations.finish()
        return self._citations.feed(THINK_CLOSE_PATTERN.sub("", pending)) + self._citations.finish()


def _wrong_study(claim: str, cited: list[SourceChunk], studies: dict[str, str] | None) -> bool:
    """Test an explicit, leading attribution, never an incidental mention."""
    if not studies or not cited:
        return False
    text = " ".join(claim.split()).casefold()
    intro = re.match(r"^(?:in|according to) ", text)
    start = (text[intro.end():] if intro else text).lstrip("\"'“‘*_`")
    # Try the literal title first. Only fall back to an optional article
    # when it is not part of a longer study name.
    names = sorted(studies, key=len, reverse=True)
    for subject in dict.fromkeys((start, start.removeprefix("the ").lstrip("\"'“‘*_`"))):
        for name in names:
            if len(name) < 4 or not subject.startswith(name):
                continue
            rest = subject[len(name):].lstrip("\"'”’*_`")
            if (intro and rest.startswith(",")) or re.match(
                r"^(?::|\s+(?:report(?:s|ed)?|found|shows?|showed|observed|measured)\b)", rest,
            ):
                return all(source.doc_id != studies[name] for source in cited)
    return False


def verify_answer_claims(
    answer_text: str, sources: list[SourceChunk], *, studies: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Verify at most 32 answer statements against their cited sources."""

    visible_answer = strip_hidden_reasoning(answer_text)
    source_by_id = {
        source.source_id.upper(): source
        for source in sources
        if source.source_id
    }
    claims: list[dict[str, Any]] = []
    truncated = False
    for statement in _claim_statements(visible_answer):
        clean = statement.strip()
        if not clean or clean.startswith("<think>") or clean.startswith("</think>"):
            continue
        cited_ids = _cited_source_ids(clean)
        claim_text = re.sub(r"^(?:[-*•]\s+|#+\s*)", "", SOURCE_TAG_PATTERN.sub("", clean)).strip(" *#\t")
        claim_terms = _terms(claim_text)
        if len(claim_terms) < 2 and not NUMBER_RE.search(claim_text):
            continue
        if len(claims) >= MAX_VERIFIED_CLAIMS:
            truncated = True
            break
        known_sources = [source_by_id[source_id] for source_id in cited_ids if source_id in source_by_id]
        unknown_ids = [source_id for source_id in cited_ids if source_id not in source_by_id]
        evidence_by_source = {
            source.source_id.upper(): (
                source.evidence_text if source.evidence_text is not None else source.snippet or ""
            )
            for source in known_sources
        }
        coverage_by_source = {
            source_id: _term_coverage(claim_terms, _terms(evidence))
            for source_id, evidence in evidence_by_source.items()
        }
        detached = {
            sid for sid, passage in evidence_by_source.items()
            if _detached_finding(claim_text, passage)
        }
        best_coverage = max((score for sid, score in coverage_by_source.items() if sid not in detached), default=0.0)
        numeric_evidence = _subject_evidence(claim_text, evidence_by_source)
        combined_evidence = "\n".join(numeric_evidence.values())
        numeric = _verify_numbers(claim_text, combined_evidence, known_sources)
        polarity_conflict = _polarity_conflict(claim_text, evidence_by_source)
        wrong_study = _wrong_study(claim_text, known_sources, studies)
        scalar_lookup = _is_scalar_lookup(claim_text) and numeric["status"] == "entailed"

        if not cited_ids:
            entailment = "citation_missing"
            reason = "The claim has no source tag."
        elif unknown_ids:
            entailment = "unsupported"
            reason = "One or more citation tags do not identify supplied evidence."
        elif not all(text.strip() for text in evidence_by_source.values()):
            entailment = "unsupported"
            reason = "One or more sources were excluded from the model-visible evidence."
        elif wrong_study:
            entailment = "unsupported"
            reason = "The named study differs from every document cited for this finding."
        elif numeric["status"] in {"contradicted", "unit_mismatch"}:
            entailment = "contradicted"
            reason = numeric["reason"]
        elif polarity_conflict:
            entailment = "contradicted"
            reason = "A matching statement in the cited evidence has opposite polarity."
        elif numeric["status"] in {"unsupported", "missing_cell", "ambiguous_operation"}:
            entailment = "unsupported"
            reason = numeric["reason"]
        elif detached and len(detached) == len(evidence_by_source):
            entailment = "unsupported"
            reason = "The cited finding is stated about a different subject."
        elif scalar_lookup:
            entailment = "entailed"
            reason = "The stated value and unit match the cited evidence."
        elif best_coverage >= ENTAILED_TERM_COVERAGE:
            entailment = "entailed"
            reason = "The cited evidence contains most material terms and passes deterministic checks."
        elif best_coverage >= PARTIAL_TERM_COVERAGE:
            entailment = "partially_entailed"
            reason = "The cited evidence provides partial textual support."
        else:
            entailment = "unsupported"
            reason = "The cited evidence does not contain enough material support."

        source_support = {}
        for source in known_sources:
            sid = source.source_id.upper()
            status = claim_support_label(entailment)
            if len(known_sources) > 1 and status != "unsupported":
                # The best matching passage cannot vouch for another tag.
                # Recheck numbers locally, even when the terms are identical.
                local = _verify_numbers(claim_text, numeric_evidence[sid], [source])
                numerical_support = local["status"] in {"entailed", "not_applicable"}
                if numeric["status"] == "entailed" and not numerical_support:
                    # An operand can establish a joint result without stating
                    # it alone. Confirm the proof actually needs this excerpt.
                    rest = [s for s in known_sources if s.source_id.upper() != sid]
                    remaining = "\n".join(numeric_evidence[s.source_id.upper()] for s in rest)
                    numerical_support = _verify_numbers(claim_text, remaining, rest)["status"] != "entailed"
                if not numerical_support:
                    status = "unsupported"
                elif not scalar_lookup:
                    if coverage_by_source[sid] < PARTIAL_TERM_COVERAGE:
                        status = "unsupported"
                    elif coverage_by_source[sid] < ENTAILED_TERM_COVERAGE:
                        status = "weak"
            source_support[sid] = "unsupported" if sid in detached else status
        source_support.update({sid: "unsupported" for sid in unknown_ids})
        claims.append({
            "claim_id": f"C{len(claims) + 1}",
            "text": claim_text,
            "source_ids": cited_ids,
            "source_support": source_support,
            "span_ids": [
                span["id"] for source in known_sources
                for span in source.provenance.get("evidence_spans", []) if span.get("id")
            ],
            "invalid_source_ids": unknown_ids + [sid for sid, text in evidence_by_source.items() if not text.strip()],
            "status": claim_support_label(entailment),
            "entailment_status": entailment,
            "reason": reason,
            "coverage": round(best_coverage, 6),
            "coverage_by_source": {key: round(value, 6) for key, value in coverage_by_source.items()},
            "numeric_verification": numeric,
            "negation_conflict": polarity_conflict,  # Existing semantic-audit veto.
            **({"attribution_conflict": True} if wrong_study else {}),
        })

    summary = _summary(claims)
    summary["truncated"] = truncated
    summary["hidden_reasoning_removed"] = visible_answer != str(answer_text or "")
    return summary


def _is_scalar_lookup(claim: str) -> bool:
    """Only the bare scalar or the exact deterministic lookup wrapper qualifies."""
    value = claim.removeprefix("The named document reports ").strip().removesuffix(".").strip(" *\t")
    values = _numeric_values(value)
    return len(values) == 1 and values[0].raw == value


def _summary(claims: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {
        state: sum(claim["entailment_status"] == state for claim in claims)
        for state in sorted(ENTAILMENT_STATES)
    }
    return {
        "method": "deterministic_entailment_and_numeric_v3",
        "claim_count": len(claims),
        "entailed_claim_count": counts["entailed"],
        "partially_entailed_claim_count": counts["partially_entailed"],
        "contradicted_claim_count": counts["contradicted"],
        "citation_missing_claim_count": counts["citation_missing"],
        # Compatibility aliases used by existing support panels and stored
        # answer records. New clients should prefer entailment counts.
        "supported_claim_count": counts["entailed"],
        "weak_claim_count": counts["partially_entailed"],
        "unsupported_claim_count": counts["unsupported"] + counts["contradicted"],
        "uncited_claim_count": counts["citation_missing"],
        "claims": claims,
    }


_EVIDENCE_BOUNDARY = re.compile(r"(?<=[.!?;])\s+|\n+|,\s+(?:whereas|while|but)\s+", re.I)


def _evidence_sentences(text: str):
    """A space after a PDF decimal point must not detach the reading from its subject."""
    if not re.search(rf"\.{HORIZONTAL_SPACE}+\d", text):
        yield from _EVIDENCE_BOUNDARY.split(text)
        return
    decimals = {
        match.start(1) + match[1].index(".") + 1
        for match in _evidence_numbers(text) if "." in match[1]
    }
    start = 0
    for boundary in _EVIDENCE_BOUNDARY.finditer(text):
        if boundary.start() not in decimals:
            yield text[start:boundary.start()]
            start = boundary.end()
    yield text[start:]


def _detached_finding(claim: str, evidence: str) -> bool:
    """Detect a past-tense finding explicitly assigned to another actor.

    A sentence that just mentions the claimed subject cannot vouch for a
    different experiment's result. Leave pronouns and short anaphora alone.
    """
    # Numeric attributions are checked against the specific rows below.
    labels = _subject_terms(claim)[1] if not NUMBER_RE.search(claim) else set()
    if len(labels) == 1 and not labels <= _subject_terms(evidence)[0]:
        return True
    verb = re.search(r"\b\w{3,}ed\b", claim, re.I)
    if not verb or not _EVIDENCE_BOUNDARY.search(evidence):
        return False

    def subject(prefix):
        words = re.sub(r"\b\w+ly\b", "", prefix, flags=re.I)
        return _terms(words) - {"our", "the", "and", "for", "its", "was", "has", "had"}

    actor = subject(claim[:verb.start()])
    outcome = _terms(claim[verb.end():]) - {"the", "and", "for"}
    if not actor or not outcome:
        return False
    predicate = re.compile(rf"\b{re.escape(verb.group())}\b", re.I)
    mentioned = different = False
    for sentence in _evidence_sentences(evidence):
        mentioned |= bool(actor & _terms(sentence))
        match = predicate.search(sentence)
        if not match or not outcome.intersection(_terms(sentence[match.end():])):
            continue
        prefix = sentence[:match.start()].strip()
        other_labels = _subject_terms(prefix)[1] if labels else set()
        if other_labels and labels.isdisjoint(other_labels):
            different = True
            continue
        other = subject(prefix)
        if actor & other or len(other) < 2 or re.match(r"^(?:it|they|this|these|our|we)\b", prefix, re.I):
            return False
        different = True
    return mentioned and different


def _subject_rows(passage: str):
    """Keep Markdown header terms with each row without lending it numbers."""
    if "|" not in passage:
        for sentence in _evidence_sentences(passage):
            yield "", sentence
        return
    lines = passage.splitlines()
    index = 0
    while index < len(lines):
        header = lines[index]
        index += 1
        if "|" in header and index < len(lines):
            cells = lines[index].strip().strip("|").split("|")
            width = len(header.strip().strip("|").split("|"))
            if width >= 2 and len(cells) == width and all(re.fullmatch(r":?-{3,}:?", cell.strip()) for cell in cells):
                index += 1
                while index < len(lines) and len(lines[index].strip().strip("|").split("|")) == width:
                    yield header, lines[index]
                    index += 1
                continue
        for sentence in _evidence_sentences(header):
            yield "", sentence


_LINKING_WORDS = {"the", "was", "are", "has", "had", "and", "for"}
_REPORTING_TERMS = {"measur", "observ", "record", "report"}


def _subject_terms(text: str) -> tuple[set[str], set[str]]:
    """Short labels such as A and P2 are significant, but 7 A is a measurement."""
    prose = NUMBER_RE.sub(lambda m: "" if _measurement_unit(m) else (m.group(2) or ""), text)
    prose = re.sub(r"^A\s+(?=[A-Za-z])", "", prose.strip())
    labels = set(re.findall(r"\b[A-Z]{1,2}\d*\b", prose))
    labels.update(re.findall(r"\b(?i:group|cohort|arm)\s+([A-Z]\w+)\b", prose))
    return labels | (_terms(prose) - _LINKING_WORDS), labels


def _subject_evidence(claim: str, evidence: dict[str, str]) -> dict[str, str]:
    """Require a direct reading to share its subject's sentence or row."""
    values = _numeric_values(claim)
    if not values or _is_scalar_lookup(claim):
        return evidence
    subjects, labels = _subject_terms(claim)
    # Calculations can draw on several rows, sometimes from distinct groups.
    # For one explicitly labelled group, only its rows may supply the operands.
    calculation = len(values) != 1 or re.search(r"\b(?:average|mean|sum|total|difference|differed|gap)\b", claim, re.I)
    if calculation and len(labels) != 1:
        return evidence
    shared = []
    headers = {}
    for sid, passage in evidence.items():
        for header, sentence in _subject_rows(passage):
            # Example questions can restate a subject or suggest a value
            # without asserting it. Only count declarative evidence here.
            if not header and sentence.rstrip(' \t"”’').endswith("?"):
                continue
            if header not in headers:
                headers[header] = subjects & _subject_terms(header)[0]
            hits = headers[header] | (subjects & _subject_terms(sentence)[0])
            if labels <= hits:
                shared.append((sid, sentence, hits))
    selected = {sid: [] for sid in evidence}
    if calculation:
        for sid, sentence, _ in shared:
            selected[sid].append(sentence)
        return {sid: "\n".join(sentences) for sid, sentences in selected.items()}
    required = {term for _, _, hits in shared for term in hits}
    # A count noun is part of the asserted subject. Reducing every
    # "42 <noun>" to a bare scalar must not license a different outcome.
    measurement = NUMBER_RE.search(claim)
    counted = set()
    if measurement.group(2) and not _measurement_unit(measurement):
        counted = subjects & _terms(measurement.group(2))
        required |= counted
    # A neighbouring sentence saying "temperature was measured" must not
    # require a reported latency to repeat "measured". Keep substantive
    # qualifiers and count nouns mandatory, regardless of the claimed value.
    if not any(hits == required and NUMBER_RE.search(sentence) for _, sentence, hits in shared):
        if required - _REPORTING_TERMS - labels:
            required -= _REPORTING_TERMS - counted
    for sid, sentence, hits in shared:
        if required <= hits:
            selected[sid].append(sentence)
    return {sid: "\n".join(sentences) for sid, sentences in selected.items()}


def _verify_numbers(claim: str, evidence: str, sources: list[SourceChunk] | None = None) -> dict[str, Any]:
    claim_values = _numeric_values(claim)
    if not claim_values:
        return _verify_structured_direction(claim, sources or [])
    structured = _verify_structured_numbers(claim, claim_values, sources or [])
    if structured is not None:
        return structured
    evidence_values = _numeric_values(evidence, evidence=True)
    checks: list[dict[str, Any]] = []
    contradicted = False
    unsupported = False
    unit_mismatch = False
    for claim_value in claim_values:
        direct = next((
            value for value in evidence_values
            if _compatible_units(claim_value.unit, value.unit) and _close(claim_value.value, value.value)
            and (claim_value.uncertainty is None or
                 (value.uncertainty is not None and _close(claim_value.uncertainty, value.uncertainty)))
        ), None)
        if direct:
            checks.append({"claim_value": claim_value.raw, "status": "entailed", "method": "direct", "evidence_value": direct.raw})
            continue
        derived = _derived_value(claim, claim_value, evidence_values) if claim_value.uncertainty is None else None
        if derived is not None:
            matches = _close(claim_value.value, derived[0])
            contradicted = contradicted or not matches
            checks.append({
                "claim_value": claim_value.raw,
                "status": "entailed" if matches else "contradicted",
                "method": derived[1],
                "computed_value": round(derived[0], 9),
            })
            continue
        comparable = [value for value in evidence_values if _compatible_units(claim_value.unit, value.unit)]
        if comparable:
            contradicted = True
            checks.append({
                "claim_value": claim_value.raw,
                "status": "contradicted",
                "method": "recomputed_or_direct_mismatch",
                "evidence_values": [value.raw for value in comparable[:8]],
            })
        elif any(_close(claim_value.value, value.value) for value in evidence_values):
            unit_mismatch = True
            checks.append({"claim_value": claim_value.raw, "status": "unit_mismatch", "method": "incompatible_unit"})
        else:
            unsupported = True
            checks.append({"claim_value": claim_value.raw, "status": "unsupported", "method": "no_comparable_evidence"})
    if _direction_conflict(claim, evidence, claim_values):
        contradicted = True
        checks.append({"status": "contradicted", "method": "direction_mismatch"})
    if unit_mismatch:
        return {"status": "unit_mismatch", "reason": "The cited scalar has an incompatible unit.", "checks": checks}
    if contradicted:
        return {"status": "contradicted", "reason": "A numerical claim does not match cited values or deterministic recomputation.", "checks": checks}
    if unsupported:
        return {"status": "unsupported", "reason": "A numerical claim has no comparable cited value.", "checks": checks}
    return {"status": "entailed", "reason": "All numerical claims match cited values or deterministic recomputation.", "checks": checks}


def _verify_structured_numbers(
    claim: str,
    claim_values: list[NumericValue],
    sources: list[SourceChunk],
) -> dict[str, Any] | None:
    structured = [source for source in sources if source.table_id or source.cells or source.table_operation]
    if not structured:
        return None
    if any(value.uncertainty is not None for value in claim_values):
        return _structured_failure("unsupported", "A scalar cell cannot establish the stated uncertainty.")
    operations = {source.table_operation for source in structured if source.table_operation}
    if len(operations) != 1:
        return _structured_failure("ambiguous_operation", "Cited table sources do not identify one operation.")
    operation = next(iter(operations))
    supported = {
        "lookup", "filter", "sort", "group", "min", "max", "sum", "mean",
        "count", "compare", "difference", "percentage",
    }
    if operation not in supported:
        return _structured_failure("ambiguous_operation", "The cited table operation is unsupported or missing.")

    checks: list[dict[str, Any]] = []
    computed: list[tuple[Decimal, str, str]] = []
    for source in structured:
        cell_by_ref = {cell.cell_ref: cell for cell in source.cells}
        required_refs = set(source.cell_refs) | set(source.verification_cell_refs)
        missing = sorted(required_refs - set(cell_by_ref))
        if missing:
            return _structured_failure(
                "missing_cell",
                "One or more cited arithmetic cells are unavailable.",
                missing_cell_refs=missing,
            )
        try:
            values = _structured_operation_values(source, operation, cell_by_ref)
        except ValueError as error:
            status = str(error)
            reason = {
                "unit_mismatch": "Cited cells use incompatible units.",
                "missing_cell": "The operation lacks required cited cells.",
                "ambiguous_operation": "The operation cannot be recomputed unambiguously from cited cells.",
            }.get(status, "The cited operation is unsupported.")
            return _structured_failure(status if status in {"unit_mismatch", "missing_cell", "ambiguous_operation"} else "ambiguous_operation", reason)
        computed.extend(values)

    contradicted = False
    unit_mismatch = False
    for claim_value in claim_values:
        compatible = [item for item in computed if _compatible_units(claim_value.unit, item[1])]
        exact = next((item for item in compatible if _close(claim_value.value, float(item[0]))), None)
        if exact:
            checks.append({
                "claim_value": claim_value.raw,
                "status": "entailed",
                "method": exact[2],
                "computed_value": str(exact[0]),
                "unit": exact[1] or None,
            })
            continue
        same_number = next((item for item in computed if _close(claim_value.value, float(item[0]))), None)
        if same_number and not _compatible_units(claim_value.unit, same_number[1]):
            unit_mismatch = True
            checks.append({
                "claim_value": claim_value.raw,
                "status": "unit_mismatch",
                "method": same_number[2],
                "computed_value": str(same_number[0]),
                "computed_unit": same_number[1] or None,
            })
        else:
            contradicted = True
            checks.append({
                "claim_value": claim_value.raw,
                "status": "contradicted",
                "method": "cited_cell_recomputation",
                "computed_values": [f"{value} {unit}".strip() for value, unit, _ in computed[:24]],
            })
    if operation == "compare":
        stated = next((
            word for word in ("greater", "less", "equal")
            if re.search(rf"\b{word}\b", claim, re.IGNORECASE)
        ), None)
        declared = [str(row.get("value") or "").casefold() for source in structured for row in source.table_result]
        if stated and stated not in declared:
            contradicted = True
            checks.append({"status": "contradicted", "method": "cell_compare", "computed_values": declared})
    if unit_mismatch:
        return {
            "status": "unit_mismatch",
            "reason": "A numerical claim has the right scalar but an incompatible unit.",
            "operation": operation,
            "checks": checks,
        }
    if contradicted:
        return {
            "status": "contradicted",
            "reason": "A numerical claim does not match deterministic cited-cell recomputation.",
            "operation": operation,
            "checks": checks,
        }
    return {
        "status": "entailed",
        "reason": "All numerical claims match deterministic cited-cell recomputation.",
        "operation": operation,
        "checks": checks,
    }


def _structured_operation_values(
    source: SourceChunk,
    operation: str,
    cell_by_ref: dict[str, Any],
) -> list[tuple[Decimal, str, str]]:
    results = source.table_result or []
    if operation in {"lookup", "filter", "sort"}:
        return _cell_values((cell_by_ref[ref] for ref in source.cell_refs), f"cell_{operation}")
    if operation == "group":
        output = _declared_result_values(results, f"table_{operation}")
        if output:
            return output
        return _cell_values(cell_by_ref.values(), f"cell_{operation}")
    if operation == "count":
        refs = source.verification_cell_refs
        if not refs and not results:
            raise ValueError("missing_cell")
        row_count = len({cell_by_ref[ref].row_index for ref in refs}) if refs else int(results[0]["value"])
        return [(Decimal(row_count), "", "cell_count")]

    ordered_refs = []
    if results:
        ordered_refs = list(results[0].get("verification_cell_refs") or results[0].get("cell_refs") or [])
    if not ordered_refs:
        ordered_refs = list(source.verification_cell_refs or source.cell_refs)
    if not ordered_refs or any(ref not in cell_by_ref for ref in ordered_refs):
        raise ValueError("missing_cell")
    operand_cells = [cell_by_ref[ref] for ref in ordered_refs]
    values = _decimal_cells(operand_cells)
    units = {unit for _, unit in values}
    if len(units) != 1:
        raise ValueError("unit_mismatch")
    unit = next(iter(units))
    numbers = [value for value, _ in values]
    if operation == "sum":
        result = sum(numbers, Decimal(0))
    elif operation == "mean":
        result = sum(numbers, Decimal(0)) / Decimal(len(numbers))
    elif operation == "min":
        result = min(numbers)
    elif operation == "max":
        result = max(numbers)
    elif operation == "difference":
        if len(numbers) != 2:
            raise ValueError("ambiguous_operation")
        result = numbers[0] - numbers[1]
    elif operation == "percentage":
        if len(numbers) != 2 or numbers[1] == 0:
            raise ValueError("ambiguous_operation")
        result = (numbers[0] - numbers[1]) / numbers[1] * Decimal(100)
        unit = "%"
    elif operation == "compare":
        return [(value, unit, "cell_compare_operand") for value, unit in values]
    else:
        raise ValueError("ambiguous_operation")
    return [(result, unit, f"cell_{operation}")]


def _declared_result_values(results: list[dict[str, Any]], method: str) -> list[tuple[Decimal, str, str]]:
    output = []
    for row in results:
        if row.get("value") is not None:
            try:
                output.append((Decimal(str(row["value"])), _normalize_unit(str(row.get("unit") or "")), method))
            except InvalidOperation:
                pass
        for raw in row.get("values") or []:
            for value in _numeric_values(str(raw)):
                output.append((Decimal(str(value.value)), value.unit, method))
    return output


def _cell_values(cells, method: str) -> list[tuple[Decimal, str, str]]:
    return [(value, unit, method) for value, unit in _decimal_cells(cells)]


def _decimal_cells(cells) -> list[tuple[Decimal, str]]:
    output = []
    for cell in cells:
        if cell.normalized_value is None:
            continue
        try:
            output.append((Decimal(cell.normalized_value), _normalize_unit(cell.unit or "")))
        except InvalidOperation:
            continue
    if not output:
        raise ValueError("missing_cell")
    return output


def _verify_structured_direction(claim: str, sources: list[SourceChunk]) -> dict[str, Any]:
    structured = [source for source in sources if source.table_operation == "compare"]
    if not structured:
        return {"status": "not_applicable", "checks": []}
    results = [str(row.get("value") or "").casefold() for source in structured for row in source.table_result]
    stated = next((word for word in ("greater", "less", "equal") if re.search(rf"\b{word}\b", claim, re.IGNORECASE)), None)
    if not stated:
        return _structured_failure("ambiguous_operation", "The comparison claim has no supported direction.")
    if stated not in results:
        return {
            "status": "contradicted",
            "reason": "The claimed comparison direction contradicts cited-cell execution.",
            "operation": "compare",
            "checks": [{"status": "contradicted", "method": "cell_compare", "computed_values": results}],
        }
    return {
        "status": "entailed",
        "reason": "The comparison direction matches deterministic cited-cell execution.",
        "operation": "compare",
        "checks": [{"status": "entailed", "method": "cell_compare", "computed_value": stated}],
    }


def _structured_failure(status: str, reason: str, **extra) -> dict[str, Any]:
    return {"status": status, "reason": reason, "checks": [], **extra}


def _direction_conflict(claim: str, evidence_text: str, claim_values: list[NumericValue]) -> bool:
    """Compare ordered endpoints in the relevant sentence, never across readings."""
    lowered = claim.lower()
    expects_decrease = bool(_DECREASE.search(lowered))
    expects_increase = bool(_INCREASE.search(lowered))
    if "improv" in lowered and re.search(r"\b(?:latency|time|error|loss)\b", lowered):
        expects_decrease = True
    if not (expects_increase or expects_decrease):
        return False
    subjects = _without_predicates(claim, (_INCREASE, _DECREASE)) - _REPORTING_TERMS
    for _, sentence in _subject_rows(evidence_text):
        change = re.search(r"\bfrom\s+(.+?)\s+to\s+(.+)", sentence, re.I)
        if not change or (subjects and subjects.isdisjoint(_subject_terms(sentence)[0])):
            continue
        before, after = (_numeric_values(part, evidence=True) for part in change.groups())
        if not before or not after:
            continue
        left, right = before[-1], after[0]
        if not left.unit or left.unit != right.unit:
            continue
        if len(claim_values) == 2:
            if not all(any(_compatible_units(value.unit, endpoint.unit) and _close(value.value, endpoint.value)
                           for endpoint in (left, right)) for value in claim_values):
                continue
        elif not any(value.unit in {left.unit, "%"} for value in claim_values):
            continue
        delta = right.value - left.value
        if (expects_decrease and delta > 0) or (expects_increase and delta < 0):
            return True
    return False


def _derived_value(claim: str, target: NumericValue, evidence: list[NumericValue]) -> tuple[float, str] | None:
    lowered = claim.lower()
    if target.unit == "%":
        groups = _unit_groups([value for value in evidence if value.unit != "%"])
        for values in groups.values():
            if len(values) < 2:
                continue
            left, right = values[0].value, values[1].value
            if abs(left) > NUMERIC_ABSOLUTE_TOLERANCE:
                candidate = abs(left - right) / abs(left) * 100.0
                return candidate, "relative_percent_change"
            if abs(right) > NUMERIC_ABSOLUTE_TOLERANCE:
                candidate = abs(left - right) / abs(right) * 100.0
                return candidate, "relative_percent_change"
    comparable = [value.value for value in evidence if _compatible_units(target.unit, value.unit)]
    if len(comparable) >= 2 and re.search(r"\b(?:difference|differed|gap)\b", lowered):
        return abs(comparable[0] - comparable[1]), "difference"
    if comparable and re.search(r"\b(?:average|mean)\b", lowered):
        return sum(comparable) / len(comparable), "mean"
    if comparable and re.search(r"\b(?:sum|total)\b", lowered):
        return sum(comparable), "sum"
    return None


def _numeric_values(text: str, *, evidence: bool = False) -> list[NumericValue]:
    values: list[NumericValue] = []
    previous = None
    matches = _evidence_numbers(text or "") if evidence else NUMBER_RE.finditer(text or "")
    for match in matches:
        unit = _normalize_unit(_measurement_unit(match))
        value = float("".join(numeric_literal(match.group(1)).split()))
        raw = match.group(0).strip() if unit else match.group(1)
        # In "7 ± 1 mV" the unit applies to 7 and 1 is not a second reading.
        if previous and text[previous.end():match.start()].strip() in {"±", "+/-", "+/"}:
            central = values.pop()
            if central.unit and unit and central.unit != unit:
                unit = f"{central.unit} ± {unit}"
            raw = text[previous.start():match.start() + len(raw)]
            values.append(NumericValue(central.value, unit or central.unit, raw, abs(value)))
        else:
            values.append(NumericValue(value, unit, raw))
        previous = match
        if len(values) > 32:
            break
    return values[:32]


def _normalize_unit(unit: str) -> str:
    raw = unit.strip().replace("μ", "µ").replace("⋅", "·").replace("−", "-")
    raw = re.sub(r"[ \t]*([/·])[ \t]*", r"\1", raw)
    raw = re.sub(_SUPERSCRIPT, lambda m: "^" + m.group().translate(_POWER_DIGITS), raw)
    # Spellings may be folded. SI symbols and prefixes must retain their
    # exact case, including mV vs MV, µA vs µa, and mHz vs MHz.
    lowered = raw.lower()
    if lowered in {"and", "or", "for", "of", "to", "in", "by", "was", "were", "is", "are", "from"}:
        return ""
    if lowered in {"joule", "joules"}:
        return "J"
    if lowered in {"watt", "watts"}:
        return "W"
    return UNIT_ALIASES.get(lowered, raw)


def _compatible_units(left: str, right: str) -> bool:
    return left == right and bool(left or right) or (not left and not right)


def _close(expected: float, actual: float) -> bool:
    if not math.isfinite(expected) or not math.isfinite(actual) or expected < 0 < actual or actual < 0 < expected:
        return False
    if expected.is_integer() and actual.is_integer():
        return expected == actual
    tolerance = max(NUMERIC_ABSOLUTE_TOLERANCE, abs(expected) * NUMERIC_RELATIVE_TOLERANCE)
    return abs(expected - actual) <= tolerance


def _unit_groups(values: list[NumericValue]) -> dict[str, list[NumericValue]]:
    groups: dict[str, list[NumericValue]] = {}
    for value in values:
        if value.unit:
            groups.setdefault(value.unit, []).append(value)
    return groups


_INCREASE = re.compile(r"\b(?:increas\w*|higher|grew|rose|rises?|rising|slower)\b", re.I)
_DECREASE = re.compile(r"\b(?:decreas\w*|reduc\w*|lower\w*|fell|drop(?:s|ped|ping)?|faster)\b", re.I)
_OPPOSITES = (
    (_INCREASE, _DECREASE),
    (re.compile(r"\b(?:improv\w*|better)\b", re.I), re.compile(r"\b(?:worsen\w*|worse)\b", re.I)),
    (re.compile(r"\bpositive(?:ly)?\b", re.I), re.compile(r"\bnegative(?:ly)?\b", re.I)),
)


def _polarities(text: str) -> tuple[int, ...]:
    # Mixed statements have no single direction. In particular a reduction
    # in error can be an improvement, so compare only within the same pair.
    return tuple(int(bool(up.search(text))) - int(bool(down.search(text))) for up, down in _OPPOSITES)


def _without_predicates(text: str, pair: tuple[re.Pattern, re.Pattern]) -> set[str]:
    for predicate in pair:
        text = predicate.sub("", text)
    return _subject_terms(text)[0]


def _polarity_conflict(claim: str, evidence_by_source: dict[str, str]) -> bool:
    """Compare the closest declarative sentences independently for every citation."""
    claim_terms, labels = _subject_terms(claim)
    claim_negated = bool(NEGATION_RE.search(claim))
    direction = _polarities(claim)
    for evidence in evidence_by_source.values():
        if not claim_negated and not any(direction) and not NEGATION_RE.search(evidence):
            continue
        closest = (0.0, False)
        for header, sentence in _subject_rows(evidence):
            if not header and sentence.rstrip(' \t"”’').endswith("?"):
                continue
            terms, _ = _subject_terms(f"{header} {sentence}")
            if not labels <= terms:
                continue
            negated = any(
                match.group().casefold() != "without" or claim_terms.intersection(_terms(sentence[match.end():]))
                for match in NEGATION_RE.finditer(sentence)
            )
            left, right = claim_terms, terms
            opposite = False
            for pair, a, b in zip(_OPPOSITES, direction, _polarities(sentence)):
                if a * b < 0:
                    opposite = True
                    # Compare the shared subject and outcome independently
                    # of the two deliberately different predicates.
                    left = _without_predicates(claim, pair)
                    right = _without_predicates(f"{header} {sentence}", pair)
                    break
            union = left | right
            similarity = len(left & right) / len(union) if union else 0.0
            closest = max(closest, (similarity, opposite or claim_negated != negated))
        if closest[0] >= CONTRADICTION_TERM_SIMILARITY and closest[1]:
            return True
    return False


def _claim_statements(answer_text: str) -> list[str]:
    answer_text = strip_hidden_reasoning(answer_text)
    tag = r"\[\[\s*src\s*:\s*[A-Za-z0-9_-]+\s*\]\]"
    # Resolve emphasis before sentence boundaries, without eating e.g. x**2.
    # Ordered list ordinals are not measurements. A bare "7. [[src:S1]]" is.
    answer_text = re.sub(r"(?<!\w)(?:\*\*|__)|(?:\*\*|__)(?!\w)", "", answer_text)
    answer_text = re.sub(r"(?m)^[ \t]*\d{1,3}[.)][ \t]+(?=[\w*])", "", answer_text)
    answer_text = re.sub(
        rf"({tag})[ \t]*(?:,|\band\b)[ \t]*(?={tag})", r"\1", answer_text, flags=re.I,
    )
    normalized = re.sub(
        rf"([.!?])[ \t]*(?:\n[ \t]*)?((?:{tag}[ \t]*)+)",
        lambda match: f"{match.group(1)} {match.group(2).strip()}\n",
        answer_text or "",
        flags=re.IGNORECASE,
    )
    # Split at a local citation before the next assertion. Splitting every
    # "and" would break names and detach numbers from their units.
    normalized = re.sub(
        rf"({tag})\s*[,;]?\s+(?:and|but|whereas|while|yet)\s+(?=\w)",
        r"\1\n",
        normalized,
        flags=re.IGNORECASE,
    )
    statements = []
    for statement in CLAIM_SPLIT_PATTERN.split(normalized):
        if not statement.strip():
            continue
        # Explicitly separated propositions can share a trailing reference.
        # Do not borrow one when another local tag already identifies a span.
        parts = re.split(r"\s*;\s+(?=\w)", statement)
        trailing = re.search(rf"((?:{tag}\s*)+)[.!?]?$", statement, flags=re.IGNORECASE)
        if trailing and len(parts) > 1 and not any(SOURCE_TAG_PATTERN.search(p) for p in parts[:-1]):
            statements.extend(f"{part} {trailing.group(1)}" for part in parts[:-1])
            statements.append(parts[-1])
        else:
            statements.extend(parts)
    return statements


def _cited_source_ids(text: str) -> list[str]:
    return list(dict.fromkeys(match.group(1).upper() for match in SOURCE_TAG_PATTERN.finditer(text or "")))


def _terms(text: str) -> set[str]:
    return {
        _term_root(term) for term in re.findall(r"[\w]+(?:[.-][\w]+)*", text.lower(), flags=re.UNICODE)
        if len(term) >= 3 and term not in CLAIM_STOPWORDS
    }


def _term_root(term: str) -> str:
    """Normalize ordinary inflection while retaining numbers and short terms."""

    return term[:6] if len(term) > 6 and term.replace(".", "", 1).isalpha() else term


def _term_coverage(claim_terms: set[str], evidence_terms: set[str]) -> float:
    return len(claim_terms & evidence_terms) / len(claim_terms) if claim_terms else 0.0


def claim_support_label(entailment: str) -> str:
    return {
        "entailed": "supported",
        "partially_entailed": "weak",
        "citation_missing": "uncited",
        "unsupported": "unsupported",
        "contradicted": "unsupported",
    }[entailment]
