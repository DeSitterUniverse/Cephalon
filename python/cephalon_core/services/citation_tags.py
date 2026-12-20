"""Canonicalize the model's compact citation lists before display and scoring."""

import re


_GROUP = re.compile(
    r"\[\[\s*src\s*:\s*(S[0-9]{1,6}(?:\s*,\s*S[0-9]{1,6}){0,31})\s*\]\]",
    re.IGNORECASE | re.ASCII,
)


def expand_citations(text: str) -> str:
    """Preserve every ID, including unrecognized IDs for downstream validation."""
    return _GROUP.sub(
        lambda m: "".join(f"[[src:{item.strip().upper()}]]" for item in m.group(1).split(",")),
        text,
    )


class CitationStream:
    """Hold at most one unfinished source tag across arbitrary token boundaries."""

    def __init__(self):
        self.pending = ""

    def feed(self, text: str) -> str:
        text = self.pending + text
        self.pending = ""
        start = text.rfind("[[")
        if start >= 0 and len(text) - start <= 384 and "]]" not in text[start:]:
            prefix = text[start + 2:].lstrip().lower()
            if "src".startswith(prefix) or prefix.startswith("src"):
                self.pending = text[start:]
                text = text[:start]
        if not self.pending and text.endswith("["):
            text, self.pending = text[:-1], "["
        return expand_citations(text)

    def finish(self) -> str:
        remaining, self.pending = self.pending, ""
        return remaining
