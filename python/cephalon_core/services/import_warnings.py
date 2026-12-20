"""Bounded diagnostics for the published document and its import job."""

import json
import re


MAX_WARNINGS = 8192
MAX_WARNING_CHARS = 320
PREVIEW_LIMIT = 64


def _priority(text: str) -> int:
    if "OCR" not in text:
        return 1
    # A long run of successful OCR notices can precede a missed scan.
    return 2 if text.endswith("Used local OCR.") else 0


def clean(items) -> list[str]:
    if not isinstance(items, list):
        return []
    warnings = []
    for item in items:
        if not isinstance(item, str):
            continue
        text = " ".join(item[:MAX_WARNING_CHARS].split())
        # Parser exceptions can contain local paths and arbitrary input bytes.
        prefix, separator, _ = text.partition(" (")
        if separator and prefix.endswith(("failed", "unavailable", "could not be extracted")):
            text = prefix + "."
        text = "".join(char for char in text if char.isprintable())
        if text:
            warnings.append(text)
    return sorted(warnings, key=_priority)[:MAX_WARNINGS]


def from_record(raw: str | None) -> list[str]:
    if not isinstance(raw, str) or not raw or len(raw) > 8 * 1024 * 1024:
        return []
    try:
        return clean(json.loads(raw))
    except (ValueError, RecursionError):
        return []


def by_page(warnings: list[str]) -> dict[int, str]:
    """Keep page-local notes on chunks without multiplying the full file's warnings."""
    pages: dict[int, list[str]] = {}
    for warning in warnings:
        match = re.match(r"Page (\d+):", warning)
        if match:
            pages.setdefault(int(match.group(1)), []).append(warning)
    return {page: json.dumps(items[:PREVIEW_LIMIT], ensure_ascii=False) for page, items in pages.items()}


def failure(message: str, warnings: list[str]) -> str:
    """Failed attempts have no document generation of their own."""
    if not warnings:
        return message
    suffix = f" (+{len(warnings) - 4} more warnings)" if len(warnings) > 4 else ""
    return f"{message[:500]} {' '.join(warnings[:4])}{suffix}"
