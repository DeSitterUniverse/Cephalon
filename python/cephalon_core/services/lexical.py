"""Translate reader text into data-only FTS5 terms and exact identifier checks."""

from dataclasses import dataclass
import re


# unicode61 discards punctuation. Use its phrase matching to find possible
# rows, then check the original indexed text before counting exact matches.
_TOKEN = re.compile(
    r'"(?P<phrase>[^"\n]{1,256})"'
    r"|(?P<identifier>10\.\d{4,9}/[\w./;:()\-]*\w"
    r"|\w+(?:\+\+|#)"
    r"|\w+\s*(?:<=|>=|[<>≤≥=])\s*[+-]?\d+(?:\.\d+)?"
    r"|\w+(?:[-._:/]\w+)+)"
    r"|(?P<term>\w+)"
)


@dataclass(frozen=True)
class LexicalQuery:
    expression: str
    exact: tuple[re.Pattern, ...]

    def matches(self, text: str) -> bool:
        return all(pattern.search(text) for pattern in self.exact)


def compile_query(prompt: str, stopwords: set[str], *, keyword: bool) -> LexicalQuery:
    """Treat operators and punctuation as reader input, never as an FTS program."""
    clauses = {}
    exact = []
    for token in _TOKEN.finditer(prompt):
        if len(clauses) >= 24:
            break
        if token.lastgroup in {"phrase", "identifier"}:
            literal = token.group(token.lastgroup).strip()
            if not re.search(r"\w", literal):
                continue
            # A mixed natural-language search can mention several identifiers.
            # Apply strict matching for keyword mode and standalone literals.
            if keyword or token.group().strip() == prompt.strip():
                escaped = re.escape(literal)
                escaped = re.sub(r"(?:\\ )*([<>≤≥]=?|=)(?:\\ )*", r"\\s*\1\\s*", escaped)
                exact.append(re.compile(r"(?<!\w)" + escaped + r"(?!\w)", re.IGNORECASE))
            clauses[f'"{literal}"'] = None
            continue
        raw = token.group()
        term = raw.lower()
        short_identifier = any(c.isupper() or c.isdigit() or not c.isascii() for c in raw)
        if not keyword and (term in stopwords or (len(term) < 3 and not short_identifier)):
            continue
        if keyword or len(term) < 3 or term in {"and", "or", "not", "near"}:
            clauses[f'"{term}"'] = None
        else:
            clauses[f"{term}*"] = None
            if term.endswith("s") and len(term) > 4:
                clauses[f"{term[:-1]}*"] = None
    operator = " AND " if keyword else " OR "
    return LexicalQuery(operator.join(clauses) or '""', tuple(exact))
