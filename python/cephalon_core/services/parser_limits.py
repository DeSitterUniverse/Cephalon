"""Bound input size and Office archive expansion before loading a document."""

import os
from pathlib import PurePosixPath
from xml.parsers import expat
import zipfile

from openpyxl.utils.cell import range_boundaries

from .table_models import MAX_TABLE_CELLS


MAX_SOURCE_BYTES = 128 * 1024 * 1024
MAX_TEXT_BYTES = 32 * 1024 * 1024
MAX_ARCHIVE_FILES = 4096
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_COMPRESSION_RATIO = 300
OFFICE = {".docx", ".xlsx", ".pptx"}
ISOLATED_FORMATS = OFFICE | {".pdf"}


def check_source(path: str, *, force_text: bool = False) -> None:
    extension = os.path.splitext(path)[1].lower()
    limit = MAX_SOURCE_BYTES if not force_text and extension in ISOLATED_FORMATS else MAX_TEXT_BYTES
    if os.path.getsize(path) > limit:
        raise ValueError(f"Source exceeds the {limit // (1024 * 1024)} MiB import limit.")


def check_archive(path: str) -> None:
    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if len(members) > MAX_ARCHIVE_FILES:
                raise ValueError("Office archive has too many entries.")
            total = 0
            names = set()
            for member in members:
                name = member.filename.replace("\\", "/")
                if name in names or name.startswith("/") or ":" in name or ".." in PurePosixPath(name).parts:
                    raise ValueError("Office archive contains an unsafe or duplicate entry.")
                names.add(name)
                if member.flag_bits & 1:
                    raise ValueError("Encrypted Office documents cannot be imported.")
                total += member.file_size
                if total > MAX_ARCHIVE_BYTES or member.file_size > MAX_MEMBER_BYTES:
                    raise ValueError("Office archive exceeds the uncompressed size limit.")
                if member.file_size > 1024 * 1024 and member.file_size > MAX_COMPRESSION_RATIO * member.compress_size:
                    raise ValueError("Office archive exceeds the compression ratio limit.")
            # openpyxl materialises merged ranges while opening the workbook.
            # A very small XML entry can otherwise create billions of cells.
            cells = 0
            for member in members:
                if member.filename.startswith("xl/worksheets/") and member.filename.endswith(".xml"):
                    with archive.open(member) as sheet:
                        cells += _sheet_cells(sheet)
                        if cells > MAX_TABLE_CELLS:
                            raise ValueError("Workbook exceeds the cell limit.")
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid or damaged Office archive.") from exc


def _sheet_cells(sheet) -> int:
    width = height = merged_cells = 0

    def start(name, attrs):
        nonlocal width, height, merged_cells
        local = name.rsplit(":", 1)[-1]
        if local not in {"dimension", "mergeCell", "c"}:
            return
        ref = attrs.get("r" if local == "c" else "ref")
        if not ref:
            return
        left, top, right, bottom = range_boundaries(ref)
        if not all((left, top, right, bottom)) or left > right or top > bottom:
            raise ValueError("Invalid worksheet cell coordinates.")
        width, height = max(width, right), max(height, bottom)
        if local == "mergeCell":
            merged_cells += (right - left + 1) * (bottom - top + 1)
        if width * height > MAX_TABLE_CELLS or merged_cells > MAX_TABLE_CELLS:
            raise ValueError("Worksheet dimensions exceed the cell limit.")

    def deny_doctype(*_args):
        raise ValueError("Worksheet document type declarations are not supported.")

    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = deny_doctype
    parser.StartElementHandler = start
    parser.ParseFile(sheet)
    return width * height
