"""Adapt the report writer's bracketed references to Cephalon's stable source IDs."""

import json
import re

from ..schemas import LlamaServerSettings
from .claim_verification import strip_hidden_reasoning


_HEADER = re.compile(r"^\[\[src:(S[1-9]\d*)\]\] (?=Source: )", re.MULTILINE)
_KEY = re.compile(r"(?<!\[)\[(?:src:)?(S[1-9]\d{0,5})\](?!\]|\()", re.ASCII)
_CITATION_SLOT = re.compile(
    r'<bound_slot fill_value="citation" slot_name="[\w-]{1,80}">\s*<(S[1-9]\d{0,5})>\s*</bound_slot>',
    re.ASCII,
)
_REPORT_MARKER = re.compile(
    r"^[ \t]*(?:</?(?:answer|report|missing|SentenceList|statement|inline_citation)>"
    r"|<end_(?:answer|report)>|\[end_(?:of_)?(?:answer|report)\])[ \t]*$", re.MULTILINE,
)
_TRAILER = re.compile(r"^\s*<(?:SysNote|chunk_index)>", re.MULTILINE)


def selected(server: LlamaServerSettings) -> bool:
    return server.managed and server.managed_model == "astabrief"


def report_request(question: str, context: str, repair: str) -> str:
    # Preserve coverage hints and source order. Never merge duplicate keys.
    parts = _HEADER.split(context)
    if len(parts) > 1 and len(set(parts[1::2])) == len(parts[1::2]):
        refs = {f"[{key}]": value.strip() for key, value in zip(parts[1::2], parts[2::2], strict=True)}
        data = json.dumps(refs, ensure_ascii=False)
        if parts[0].strip():
            data = json.dumps(parts[0].strip(), ensure_ascii=False) + "\n" + data
    else:
        data = json.dumps(context, ensure_ascii=False)
    data = data.replace("<", "\\u003c").replace(">", "\\u003e")
    return (
        f"Research question\n{question}\n\n<section_references>\n{data}\n</section_references>\n{repair}\n"
        "Write a concise answer using only these reference quotes. Cite the exact bracketed keys after "
        "each fact, e.g. [S1][S3]. Preserve the conditions of each study. If evidence is missing, "
        "say what is missing. Omit commentary, tags and reference lists. Finish with <end_report>."
    )


def normalize(text: str) -> str:
    # Occasionally the model continues into a training-format index or
    # internal checklist. Its references cannot support the preceding prose.
    visible = strip_hidden_reasoning(text)
    if trailer := _TRAILER.search(visible):
        visible = visible[:trailer.start()]
    visible = _REPORT_MARKER.sub("", visible).strip()
    if re.fullmatch(r"(\S+)(?:\s+\1){2,}", visible):
        return ""
    # Only a complete citation slot is a reference. A bare <S1> may be
    # scientific notation. Unknown keys stay visible to the verifier.
    visible = _CITATION_SLOT.sub(r"[[src:\1]]", visible)
    return _KEY.sub(r"[[src:\1]]", visible)
