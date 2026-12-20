"""Recognize section summaries without relaxing specific fact lookups."""

from functools import lru_cache
from itertools import islice
import re


MAX_SECTION_CHARS = 2048
_SECTION = re.compile(r"\b(?:executive\s+summary|abstract|introduction|conclusions?)\b", re.I)
_SPACED = {
    name: r"(?-i:" + r"[ \t]+".join(name.replace(" ", "").upper()) + ")"
    for name in ("abstract", "introduction", "conclusions", "executive summary")
}
_NEXT = re.compile(
    r"(?<!\S)(?:key\s*words?|index terms|(?:\d+|[IVX]+)\.\s+(?-i:[A-Z])\w+|"
    rf"{_SPACED['introduction']}|"
    r"introduction|references|bibliography|acknowledg[e]?ments)\b", re.I,
)
# An unknown word or a number keeps the ordinary fact/measurement path.
_OVERVIEW_WORDS = frozenset("""
    a about an and are as authors author briefly central core cover covers
    define defines describe describes discuss discusses do does document
    explain focus focuses for give how in is its key main me of on or overview
    paper please primary purpose report s say says scope section study subject
    summarise summarize summary tell that the their this topic what which work
""".split())
_STATEMENT = re.compile(
    r"\b(?:is|are|was|were|has|have|we|our|aims?|addresses|analy[sz]es|"
    r"describes|examines|explores|investigates|presents|proposes|reports|shows)\b", re.I,
)
# In flattened page text a capital letter alone cannot distinguish a
# heading from "see the Abstract". Allow a single wrap inside a reference.
_REFERENCE_BEFORE = re.compile(
    r"(?:\b(?:the|an|this|that|its|their|our|your|see|consult|under|in|from|word|term)\b|['’]s)"
    r"[ \t]*(?:\r?\n[ \t]*)?$", re.I,
)
_REFERENCE_AFTER = re.compile(
    r"(?:of\s+(?:a|an|another|the|this|that|our|their)\b|appears?\b|refers?\b|states?\b)", re.I,
)
_AFTER_INTRODUCTION = re.compile(
    r"(?:(?:materials\s+and\s+)?methods|methodology|results|discussion|conclusions?)[ \t]*[.:\n\r—–]", re.I,
)


@lru_cache(maxsize=8)
def _heading(section: str) -> re.Pattern:
    names = "conclusions?" if section == "conclusions" else r"\s+".join(map(re.escape, section.split()))
    # Some PDF fonts expose a separate word for each capital in a heading.
    # Match only a fully spaced title, leaving source characters and offsets intact.
    if section in _SPACED:
        names = rf"{names}|{_SPACED[section]}"
    return re.compile(rf"\b(?:{names})\b(?P<separator>[\s.:—–-]*)", re.I)


def _is_heading(text: str, match: re.Match) -> bool:
    before = text[max(0, match.start() - 64):match.start()]
    separator = match["separator"]
    if not separator or _REFERENCE_BEFORE.search(before):
        return False
    if not separator.isspace() or "\n" in separator:
        return True
    # A title and author block may run directly into a heading and prose.
    # Reject only specific signs of a running sentence in that layout.
    if _REFERENCE_AFTER.match(text, match.end()):
        return False
    return not before.strip() or before.rstrip(" \t").endswith("\n") or match[0][0].isupper()


def requested(question: str) -> str | None:
    """A heading and only generic overview language must account for the request."""
    matches = list(islice(_SECTION.finditer(question), 2))
    if len(matches) != 1:
        return None
    match = matches[0]
    other = question[:match.start()] + " " + question[match.end():]
    words = set(re.findall(r"\w+", other.casefold()))
    if not words <= _OVERVIEW_WORDS:
        return None
    name = " ".join(match.group().casefold().split())
    return "conclusions" if name.startswith("conclusion") else name


def excerpt(text: str, section: str) -> tuple[int, str] | None:
    """Require a heading followed by complete prose before the next section."""
    for heading in islice(_heading(section).finditer(text), 4):
        if not _is_heading(text, heading):
            continue
        cap = heading.start() + MAX_SECTION_CHARS
        # Keep lookahead outside the passage so a cutoff after "4." in
        # "4.8 m" cannot manufacture a sentence boundary.
        body = text[heading.end():cap + 64]
        # Do not borrow the next section's first paragraph for an empty
        # introduction. Structured abstracts may legitimately lead with Methods.
        if section == "introduction" and _AFTER_INTRODUCTION.match(body):
            continue
        if boundary := _NEXT.search(body):
            body = body[:boundary.start()]
        last = max((m.end() for m in re.finditer(r"[.!](?=\s|$)", body)
                    if heading.end() + m.end() <= cap), default=0)
        prose = body[:last]
        if len(prose.split()) >= 16 and _STATEMENT.search(prose):
            return heading.start(), text[heading.start():heading.end() + last]
    return None
