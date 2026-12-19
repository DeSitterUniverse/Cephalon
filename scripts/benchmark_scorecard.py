"""Compare matched, per-case Cephalon measurements without publishing case IDs.

Usage: python scripts/benchmark_scorecard.py BASE.json HEAD.json --output report.json
See docs/rag/evaluation.md for the supported formats, controls and assumptions.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import statistics


RETRIEVAL = {
    "recall_at_k", "precision_at_k", "ndcg_at_k", "mrr", "expected_chunk_hit_rate", "expected_doc_hit_rate",
}
ANSWER = {
    "accepted_answer_match", "requirement_coverage", "numeric_accuracy", "citation_id_validity",
    "citation_source_recall", "citation_chunk_recall", "citation_evidence_precision", "citation_evidence_recall",
    "citation_literal_precision", "citation_literal_recall", "citation_layout_recovery",
    "invalid_citation_rate", "cell_citation_precision", "cell_citation_recall", "cell_citation_scorable",
    "claim_support_precision", "citation_support_precision", "claim_audit_complete", "citation_completeness",
    "scorable", "end_to_end_pass",
    "correct_refusal", "over_refusal",
}
V2_MARKERS = {"scorable", "end_to_end_pass", "over_refusal", "claim_support_precision", "citation_id_validity"}
LOWER_BETTER = {"elapsed", "over_refusal", "invalid_citation_rate", "rerank_error_rate"}
GROUP_FIELDS = ("group", "domain", "category", "mode", "workload")
ERROR_FIELDS = ("error", "rerank_error", "retrieval_error", "generation_error")


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if not isinstance(key, str):
            raise ValueError("Case IDs must be strings.")
        if key in result:
            raise ValueError("Duplicate JSON key or case ID.")
        result[key] = value
    return result


def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise ValueError("Unable to read a complete UTF-8 JSON input.") from None


def _keyed(rows):
    if isinstance(rows, dict):
        return rows
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("Expected a case map or list of per-case results.")
    return _unique((row.get("eval_id") or row.get("id"), row) for row in rows)


def _unwrap_report(data):
    """Select the graded rows once, leaving raw answers and timing repeats private."""
    if not isinstance(data, dict) or "run" not in data or "schema_version" not in data:
        return data
    run = data["run"]
    if data["schema_version"] != 1 or not isinstance(run, dict) or not isinstance(run.get("results"), list):
        raise ValueError("Invalid scientific benchmark report.")
    repetitions = data.get("retrieval_runs", [])
    if not isinstance(repetitions, list) or len(repetitions) > 1:
        raise ValueError("Select one retrieval repetition explicitly before comparing.")
    rows = _keyed(run["results"])
    failures = data.get("failures", [])
    metadata = data.get("answer_meta", {})
    if not isinstance(failures, list) or not isinstance(metadata, dict):
        raise ValueError("Invalid scientific run diagnostics.")
    failed = set()
    for item in failures:
        key = item.get("case_id") if isinstance(item, dict) else None
        if not isinstance(key, str) or key not in rows:
            raise ValueError("The report contains an unmatched failure.")
        failed.add(key)
    results = []
    for key, row in rows.items():
        record = dict(row)
        if key in failed:
            record["error"] = True
        details = metadata.get(key, {})
        if not isinstance(details, dict):
            raise ValueError("Invalid answer diagnostics.")
        degraded = details.get("reranker_degraded")
        if isinstance(degraded, bool):
            record["rerank_error"] = degraded
        results.append(record)
    return {**run, "results": results}


def _read_run(data, *, assume_v2: bool):
    if not isinstance(data, dict):
        raise ValueError("Expected a run object or per-case mapping.")
    envelope = "results" in data and (isinstance(data["results"], list) or "meta" in data or len(data) == 1)
    rows = _keyed(data["results"]) if envelope else data
    header = data.get("meta", {}) if envelope else {}
    if not isinstance(header, dict):
        raise ValueError("Invalid run metadata.")
    version = data.get("metrics_version", header.get("metrics_version")) if envelope else None
    top_k = data.get("top_k") if envelope else None
    result = {}
    observed = set()
    for key, raw in rows.items():
        if not isinstance(key, str) or not key or not isinstance(raw, dict):
            raise ValueError("Expected nonempty case identifiers and per-case objects.")
        scores = raw.get("metrics", raw)
        if not isinstance(scores, dict) or scores.get("case_count", 1) != 1:
            raise ValueError("Expected a single observation per case, not aggregate metrics.")
        if "metrics_version" in raw:
            if version is not None and version != raw["metrics_version"]:
                raise ValueError("Mixed metrics versions.")
            version = raw["metrics_version"]
        if "top_k" in raw:
            if top_k is not None and top_k != raw["top_k"]:
                raise ValueError("Mixed top_k settings.")
            top_k = raw["top_k"]
        values = {}
        for name in RETRIEVAL | ANSWER | {"elapsed"}:
            value = raw.get(name, scores.get(name)) if name == "elapsed" else scores.get(name)
            if value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid numeric measurement for {name}.")
            if name != "elapsed" and value > 1:
                raise ValueError(f"Expected {name} to be in [0,1].")
            values[name] = value
        if "over_refusal" in values and "correct_refusal" in values:
            raise ValueError("Refusal classes must be mutually exclusive for an individual case.")
        if values.get("scorable") == 0 and "end_to_end_pass" in values:
            raise ValueError("Unscorable cases cannot have a joint pass score.")
        if "rerank_error" in raw:
            values["rerank_error_rate"] = int(bool(raw["rerank_error"]))
        error = any(bool(raw.get(field)) for field in ERROR_FIELDS)
        if not values and not error:
            raise ValueError("Case has no recognized scores, duration or error.")
        case = raw.get("case") or {}
        if not isinstance(case, dict):
            raise ValueError("Invalid case metadata.")
        labels = {field: raw.get(field, case.get(field)) for field in GROUP_FIELDS}
        if labels["mode"] is None:
            labels["mode"] = raw.get("response_effort") or case.get("response_effort")
        observed.update(values)
        result[key] = (values, labels, error)
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        raise ValueError("Invalid top_k.")
    if version is not None and (type(version) is not int or version < 1):
        raise ValueError("Invalid metrics version.")
    stated_version = version is not None
    if observed & ANSWER:
        if version is None and (assume_v2 or observed & V2_MARKERS):
            version = 2
        if version != 2:
            raise ValueError("Answer metrics require version 2. Supply v2 records or explicitly confirm --assume-v2.")
    return result, top_k, version, stated_version, header


def _percentile(sorted_values, q):
    # Linear interpolation between observations at fractional rank (n-1)q.
    at = (len(sorted_values) - 1) * q
    low = math.floor(at)
    return sorted_values[low] + (at - low) * (sorted_values[math.ceil(at)] - sorted_values[low])


def _round(value):
    return round(value, 8)


def _interval(draws):
    if not draws:
        return None
    draws.sort()
    return [_round(_percentile(draws, q)) for q in (0.025, 0.975)]


def _metric(name, pairs, *, bootstrap, seed):
    a, b = zip(*pairs)
    differences = [right - left for left, right in pairs]
    direction = -1 if name in LOWER_BETTER else 1
    wins = sum(change * direction > 1e-12 for change in differences)
    losses = sum(change * direction < -1e-12 for change in differences)
    result = {
        "pairs": len(pairs), "baseline": _round(statistics.fmean(a)), "candidate": _round(statistics.fmean(b)),
        "delta": _round(statistics.fmean(differences)), "wins": wins, "losses": losses,
        "ties": len(pairs) - wins - losses, "lower_is_better": direction < 0,
    }
    draws = []
    quantiles = {"p50": 0.50, "p95": 0.95} if name == "elapsed" else {}
    tails = {key: [] for key in quantiles}
    if len(pairs) > 1:
        rng = random.Random(seed)
        # Always draw the same case indexes on both sides. Resampling two
        # independent means loses the correlation of easy and hard cases.
        for _ in range(bootstrap):
            selected = rng.choices(range(len(pairs)), k=len(pairs))
            draws.append(statistics.fmean(differences[i] for i in selected))
            if quantiles:
                left = sorted(a[i] for i in selected)
                right = sorted(b[i] for i in selected)
                for key, q in quantiles.items():
                    tails[key].append(_percentile(right, q) - _percentile(left, q))
    result["ci95"] = _interval(draws)
    for key, q in quantiles.items():
        left = _percentile(sorted(a), q)
        right = _percentile(sorted(b), q)
        result[key] = {
            "baseline": _round(left), "candidate": _round(right),
            "delta": _round(right - left), "ci95": _interval(tails[key]),
        }
    return result


def _summary(ids, before, after, *, bootstrap, seed):
    errors_a = {i for i in ids if before[i][2]}
    errors_b = {i for i in ids if after[i][2]}
    names = set().union(*(row[i][0] for i in ids for row in (before, after)))
    metrics = {}
    for name in sorted(names):
        a_ids = {i for i in ids if name in before[i][0]}
        b_ids = {i for i in ids if name in after[i][0]}
        pairs = [(before[i][0][name], after[i][0][name]) for i in ids if i in a_ids and i in b_ids]
        row = _metric(name, pairs, bootstrap=bootstrap, seed=seed) if pairs else {"pairs": 0}
        row.update(baseline_only=len(a_ids - b_ids), candidate_only=len(b_ids - a_ids))
        metrics[name] = row
    return {
        "cases": len(ids),
        "errors": {
            "baseline": len(errors_a), "candidate": len(errors_b), "both": len(errors_a & errors_b),
            "baseline_only": len(errors_a - errors_b), "candidate_only": len(errors_b - errors_a),
        },
        "metrics": metrics,
    }


def compare(
    baseline, candidate, *, labels=None, group_by=None, show_groups=False, allow_partial=False,
    assume_v2=False, bootstrap=2000, seed=73,
):
    """Return aggregate and within-group estimates over identically keyed cases."""
    if not 100 <= bootstrap <= 100_000:
        raise ValueError("Choose between 100 and 100000 bootstrap resamples.")
    before, k1, v1, stated1, meta1 = _read_run(_unwrap_report(baseline), assume_v2=assume_v2)
    after, k2, v2, stated2, meta2 = _read_run(_unwrap_report(candidate), assume_v2=assume_v2)
    for field, label in (("cases_sha256", "case definitions"), ("manifest_sha256", "corpus manifests")):
        if meta1.get(field) and meta2.get(field) and meta1[field] != meta2[field]:
            raise ValueError(f"The {label} differ.")
    if k1 is not None and k2 is not None and k1 != k2:
        raise ValueError("The top_k settings differ.")
    if v1 is not None and v2 is not None and v1 != v2:
        raise ValueError("The metrics versions differ.")
    ids = sorted(before.keys() & after.keys())
    if not ids:
        raise ValueError("No matched cases.")
    if not allow_partial and before.keys() != after.keys():
        raise ValueError("The case sets differ. Pass --allow-partial to compare only their intersection.")
    for key in ids:
        mode1, mode2 = before[key][1]["mode"], after[key][1]["mode"]
        if mode1 and mode2 and mode1 != mode2:
            raise ValueError("Response modes differ for a matched case.")
        refusal = {"correct_refusal", "over_refusal"}
        if refusal <= before[key][0].keys() | after[key][0].keys():
            raise ValueError("The expected refusal class differs for a matched case.")
    labels = _keyed(labels.get("cases", labels) if isinstance(labels, dict) else labels or {})
    groups = {}
    for field in group_by or GROUP_FIELDS:
        grouped = defaultdict(list)
        for key in ids:
            extra = labels.get(key, {})
            if isinstance(extra, str):
                extra = {"group": extra}
            if not isinstance(extra, dict):
                raise ValueError("Invalid grouping metadata.")
            if field == "id_prefix":
                label = key.partition("-")[0] if "-" in key else None
            else:
                if field not in GROUP_FIELDS:
                    raise ValueError("Unknown grouping dimension.")
                values = [v for v in (before[key][1][field], after[key][1][field], extra.get(field)) if v is not None]
                if any(not isinstance(value, str) or not value.strip() for value in values):
                    raise ValueError("Group values must be nonempty strings.")
                if len(set(values)) > 1:
                    raise ValueError("Group labels disagree for a matched case.")
                label = values[0] if values else None
            grouped[label].append(key)
        if len(grouped) == 1 and None in grouped:
            if group_by:
                raise ValueError("Missing labels for requested grouping.")
            continue
        output = {}
        for number, label in enumerate(sorted(grouped, key=lambda x: x or ""), start=1):
            public = label if show_groups and label is not None else f"group_{number:02d}"
            if public in output:
                raise ValueError("Two groups would have the same display label.")
            output[public] = _summary(grouped[label], before, after, bootstrap=bootstrap, seed=seed)
            if label is None:
                output[public]["unlabelled"] = True
        groups[field] = output
    return {
        "scorecard_version": 1, "paired_cases": len(ids),
        "baseline_only": len(before) - len(ids), "candidate_only": len(after) - len(ids),
        "all_errors": {"baseline": sum(v[2] for v in before.values()), "candidate": sum(v[2] for v in after.values())},
        "conditions": {
            "top_k": k1 if k1 is not None and k2 is not None else None,
            "metrics_version": v1 if v1 is not None and v2 is not None else None,
            "metric_versions_explicit": stated1 and stated2,
            "elapsed_unit": "seconds", "delta": "candidate minus baseline",
            "bootstrap": bootstrap, "seed": seed, "interval": "paired percentile 95%",
        },
        "aggregate": _summary(ids, before, after, bootstrap=bootstrap, seed=seed),
        "groups": groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--groups", type=Path, help="JSON case-to-label map or case metadata file")
    parser.add_argument("--group-by", action="append", choices=(*GROUP_FIELDS, "id_prefix"))
    parser.add_argument("--show-groups", action="store_true", help="Expose group names. Use only with public labels.")
    parser.add_argument("--allow-partial", action="store_true", help="Compare only matched cases")
    parser.add_argument("--assume-v2", action="store_true", help="Confirm unversioned answer rows use the v2 grader")
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--bootstrap", type=int, default=2000)
    options = parser.parse_args()
    try:
        result = compare(
            _load(options.baseline), _load(options.candidate), labels=_load(options.groups) if options.groups else None,
            group_by=options.group_by, show_groups=options.show_groups, allow_partial=options.allow_partial,
            assume_v2=options.assume_v2, bootstrap=options.bootstrap, seed=options.seed,
        )
        output = json.dumps(result, indent=2, allow_nan=False)
        if options.output:
            with options.output.open("x", encoding="utf-8") as destination:
                destination.write(output + "\n")
        else:
            print(output)
    except ValueError as exc:
        parser.error(str(exc))
    except OSError:
        parser.error("Output must be a new writable file.")


if __name__ == "__main__":
    main()
