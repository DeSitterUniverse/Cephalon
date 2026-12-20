"""Independent QASPER test sampling and diagnostics for scientific reports.

These metrics are deliberately separate from the application's v2 release gate.
A text overlap measures evidence location, never entailment or scientific validity.
"""

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import secrets
import statistics
import tarfile

from cephalon_core.services.claim_verification import strip_hidden_reasoning
from cephalon_core.services.evaluation import REFUSAL_MARKERS, REFUSAL_PREFIXES, SOURCE_TAG_PATTERN


ARCHIVE_SHA256 = "72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72"
SEED = "cephalon-science-1:"
RUBRIC = ("correct", "complete", "scope_preserved", "citations_support_claims", "units_correct")
_MISSING = re.compile(
    r"\b(?:not (?:explicitly )?(?:reported|provided|specified|stated|mentioned|given|available|described)"
    r"|(?:does not|do not|doesn't|don't) (?:explicitly )?(?:state|mention|specify|report|provide|contain)"
    r"|insufficient (?:information|evidence)|cannot (?:be )?determine[d]?)\b", re.I,
)
_TOKEN = re.compile(r"[+−-]?\d+(?:[.,]\d+)*|[^\W\d_]+|[%°]", re.UNICODE)


@dataclass(frozen=True)
class Question:
    paper: str
    id: str
    question: str
    alternatives: tuple[str, ...]
    evidence: tuple[str, ...]
    unanswerable: bool


def load_test(archive: Path) -> dict:
    """Read only the pinned test JSON. Never extract or execute archive contents."""
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Expected the official QASPER v0.3 test archive.")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:gz") as data:
            return json.load(data.extractfile("qasper-test-v0.3.json"))


def _order(identifier: str) -> bytes:
    return hashlib.sha256((SEED + identifier).encode()).digest()


def _answer(annotation: dict) -> str:
    if annotation["yes_no"] is not None:
        return "yes" if annotation["yes_no"] else "no"
    return (annotation["free_form_answer"] or " ".join(annotation["extractive_spans"])).strip()


def sample(papers: dict, count: int, per_paper: int) -> list[Question]:
    """Freeze the sample before accessing PDF extraction, the index or generated answers."""
    if not 0 < count <= len(papers) or per_paper < 1:
        raise ValueError("Require at least one paper and question, within the available split.")
    result = []
    for paper in sorted(papers, key=_order)[:count]:
        if not re.fullmatch(r"\d{4}\.\d{4,5}", paper):
            raise ValueError("Expected an arXiv identifier.")
        questions = []
        for q in papers[paper]["qas"]:
            answers = [item["answer"] for item in q["answers"]]
            if not answers or len({a["unanswerable"] for a in answers}) != 1:
                continue  # Conflicting absence annotations need adjudication.
            negative = answers[0]["unanswerable"]
            alternatives = tuple(dict.fromkeys(_answer(a) for a in answers if _answer(a)))
            evidence = tuple(dict.fromkeys(
                e.strip() for a in answers for e in a["evidence"]
                if e.strip() and not e.startswith("FLOAT SELECTED")
            ))
            if not negative and (not alternatives or not evidence):
                continue
            questions.append(Question(paper, q["question_id"], q["question"].strip(),
                                      alternatives, evidence, negative))
        questions.sort(key=lambda q: (not q.unanswerable, _order(q.id)))
        result.extend(questions[:per_paper])
    if not result or len({q.id for q in result}) != len(result):
        raise ValueError("Empty sample or duplicate question ID.")
    return result


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.replace("−", "-").lower())


def _f1(prediction: list[str], reference: str) -> float:
    target = _tokens(reference)
    common = sum((Counter(prediction) & Counter(target)).values())
    return 2 * common / (len(prediction) + len(target)) if common else 0.0


def shingles(text: str) -> set[tuple[str, ...]]:
    # A shared run of eight words is a locator. Retain signs, decimals and
    # unit case, and avoid scoring isolated numbers as supporting passages.
    words = _TOKEN.findall(text)
    return {tuple(words[i:i + 8]) for i in range(len(words) - 7)}


def score(question: Question, answer: str, sources: list[dict]) -> dict:
    visible = strip_hidden_reasoning(answer)
    text = SOURCE_TAG_PATTERN.sub("", visible).strip()
    ids = {match[1].upper() for match in SOURCE_TAG_PATTERN.finditer(visible)}
    counts = Counter(source["source_id"] for source in sources)
    refused = bool(_MISSING.search(text) or text.casefold().startswith(REFUSAL_PREFIXES)
                   or any(m in text.casefold() for m in REFUSAL_MARKERS))
    metrics = {"answered": int(bool(text))}
    if question.unanswerable:
        metrics["absence_language"] = int(refused)
        return metrics
    prediction = _tokens(text)
    metrics["best_token_f1"] = max(_f1(prediction, ref) for ref in question.alternatives)
    metrics["absence_language_on_positive"] = int(refused)
    metrics["valid_citation_ids"] = int(bool(ids) and all(counts[k] == 1 for k in ids))
    targets = [s for e in question.evidence if (s := shingles(e))]
    if not targets:
        return metrics
    hits = {}
    for source in sources:
        key = source["source_id"]
        if counts[key] != 1:
            continue
        passage = source.get("evidence_text")
        tokens = shingles(source.get("snippet", "") if passage is None else passage)
        hits[key] = {i for i, target in enumerate(targets) if tokens & target}
    supplied = set().union(*hits.values())
    cited = set().union(*(hits.get(k, set()) for k in ids))
    metrics.update(
        evidence_found=int(bool(supplied)), evidence_cited=int(bool(cited)),
        passage_precision=sum(bool(hits.get(k)) for k in ids) / max(1, len(ids)),
        passage_recall=len(cited) / len(targets),
    )
    return metrics


def summarize(records: list[dict]) -> dict:
    metrics = sorted({key for row in records for key in row["metrics"]})
    result = {"requests": len(records), "errors": sum(bool(r.get("error")) for r in records)}
    for key in metrics:
        values = [r["metrics"][key] for r in records if key in r["metrics"]]
        result[key] = {"mean": round(statistics.mean(values), 4), "n": len(values)}
    if records:
        result["median_seconds"] = round(statistics.median(r["seconds"] for r in records), 2)
    return result


def blind_review(left: list[dict], right: list[dict], directory: Path) -> None:
    """Produce paired anonymized records and a separate key kept by the coordinator."""
    def indexed(rows):
        index = {row["case"]["id"]: row for row in rows}
        if not rows or len(index) != len(rows):
            raise ValueError("Require unique, non-empty question sets.")
        return index

    a, b = indexed(left), indexed(right)
    if a.keys() != b.keys() or any(a[k]["case"] != b[k]["case"] or a[k]["pdf_sha256"] != b[k]["pdf_sha256"]
                                  for k in a):
        raise ValueError("Both runs must use identical questions, annotations and PDFs.")
    directory.mkdir(parents=True, exist_ok=False)
    pairs, key = [], {}
    for k in sorted(a):
        order = ["left", "right"]
        if secrets.randbits(1):
            order.reverse()
        key[k] = order
        views = []
        for side in order:
            row = (a if side == "left" else b)[k]
            views.append({"answer": row["answer"], "sources": row["sources"],
                          "ratings": dict.fromkeys(RUBRIC), "comment": ""})
        pairs.append({"case": a[k]["case"], "answers": views})
    (directory / "key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    (directory / "review.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8")


def review_summary(pairs: list[dict], key: dict) -> dict:
    """Report denominators per dimension. A skipped item is never a pass."""
    if not pairs or len(pairs) != len(key) or {p["case"]["id"] for p in pairs} != key.keys():
        raise ValueError("Missing or repeated review cases.")
    totals = {side: {dim: [] for dim in RUBRIC} for side in ("left", "right")}
    for pair in pairs:
        order = key[pair["case"]["id"]]
        if sorted(order) != ["left", "right"]:
            raise ValueError("Invalid review key.")
        for side, answer in zip(order, pair["answers"], strict=True):
            for dim in RUBRIC:
                value = answer["ratings"][dim]
                if value == "n/a":
                    continue
                if type(value) is not bool:
                    raise ValueError("Use true, false or the string n/a for each rating.")
                totals[side][dim].append(value)
    return {side: {dim: {"passed": sum(values), "rated": len(values)} for dim, values in ratings.items()}
            for side, ratings in totals.items()}
