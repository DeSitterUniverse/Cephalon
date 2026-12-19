"""Bounded document extraction and OCR, without an OCR installation."""

import asyncio
import hashlib
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import zipfile

import pytest
from pypdf import PdfWriter

from cephalon_core.schemas import RagSettings
from cephalon_core.services import documents, ingestion, page_ocr, parser_limits, parser_worker, pdf_parser


FIXTURES = Path(__file__).resolve().parents[1] / "test-fixtures" / "pdfs"
SCAN = str(FIXTURES / "scan-only.pdf")
RICH = str(FIXTURES / "rich-layout.pdf")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("CEPHALON_OCR", raising=False)
    monkeypatch.delenv("CEPHALON_TESSERACT_BIN", raising=False)


def test_parser_process_preserves_binary_assets_and_typed_table_identity():
    native = pdf_parser.parse_pdf(RICH)
    extracted = documents.extract_document(RICH)
    assert native.text == extracted.text and native.page_count == extracted.page_count
    assert native.assets == extracted.assets
    assert extracted.tables == native.tables
    assert next(block.structured_table for block in extracted.blocks if block.structured_table) is extracted.tables[0]


def test_parser_deadline_and_cancellation_do_not_poison_the_next_request(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(parser_worker, "TIMEOUT_SECONDS", 0.001)
        with pytest.raises(ValueError, match="parsing exceeded"):
            documents.extract_document(RICH)
    with pytest.raises(ValueError, match="cancelled"):
        documents.extract_document(RICH, cancelled=lambda: True)
    assert documents.extract_document(RICH).page_count == 2


@pytest.mark.parametrize(("entry", "data", "error"), [
    ("../file.xml", b"<sheet/>", "unsafe"),
    ("xl/sharedStrings.xml", b"A" * (1024 * 1024 + 1), "compression ratio"),
    ("xl/worksheets/sheet1.xml", b'<sheet><dimension ref="A1:XFD1048576"/></sheet>', "cell limit"),
    ("xl/worksheets/sheet1.xml", b'<sheet><mergeCell ref="A1:XFD1048576"/></sheet>', "cell limit"),
    ("xl/worksheets/sheet1.xml", b'<!DOCTYPE sheet><sheet/>', "declarations"),
])
def test_office_archive_bounds_apply_before_workbook_expansion(tmp_path, entry, data, error):
    path = tmp_path / "fixture.xlsx"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(entry, data)
    with pytest.raises(ValueError, match=error):
        documents.extract_document(str(path))


def test_bounds_cover_input_archive_counts_uncompressed_size_and_pdf_geometry(tmp_path, monkeypatch):
    archive_path = tmp_path / "fixture.docx"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("file.xml", b"entry")
        archive.writestr("another.xml", b"entry")
    with monkeypatch.context() as patch:
        patch.setattr(parser_limits, "MAX_ARCHIVE_FILES", 1)
        with pytest.raises(ValueError, match="too many entries"):
            documents.extract_text(str(archive_path))
    with monkeypatch.context() as patch:
        patch.setattr(parser_limits, "MAX_ARCHIVE_BYTES", 8)
        with pytest.raises(ValueError, match="uncompressed"):
            documents.extract_text(str(archive_path))
    with monkeypatch.context() as patch:
        patch.setattr(parser_limits, "MAX_SOURCE_BYTES", 2)
        with pytest.raises(ValueError, match="Source exceeds"):
            documents.extract_document(SCAN)
    with monkeypatch.context() as patch:
        patch.setattr(pdf_parser, "MAX_PAGES", 1)
        with pytest.raises(ValueError, match="page limit"):
            pdf_parser.parse_pdf(RICH)
    path = tmp_path / "oversized.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=20_000, height=800)
    writer.write(path)
    with pytest.raises(ValueError, match="dimensions"):
        documents.extract_document(str(path))


def test_opt_in_local_ocr_only_for_missing_text_and_preserves_regions(monkeypatch):
    calls = []
    default_version = ingestion.parser_version_for_path(SCAN)
    monkeypatch.setenv("CEPHALON_OCR", "1")
    monkeypatch.setattr(page_ocr, "_executable", lambda: "stub-tesseract")

    def tesseract(command, *, input, timeout, **kwargs):
        assert command == ["stub-tesseract", "stdin", "stdout", "tsv"]
        assert not kwargs.get("shell") and 0 < timeout <= 30
        assert input.startswith(b"\x89PNG")
        calls.append(hashlib.sha256(input).hexdigest())
        return SimpleNamespace(stdout=(
            b"level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
            b"5\t1\t1\t1\t1\t1\t20\t20\t50\t40\t86.0\tNorthern\n"
            b"5\t1\t1\t1\t1\t2\t100\t20\t100\t40\t92.0\tlights\n"
            b"5\t1\t1\t1\t2\t1\t100\t100\t10\t10\t22.0\tfaint\n"
            b"5\t1\t1\t1\t3\t1\t-2\t-2\t10\t10\t90.0\tdiscard\n"
        ))

    monkeypatch.setattr(page_ocr, "subprocess", SimpleNamespace(**{**vars(subprocess), "run": tesseract}))
    native = pdf_parser.parse_pdf(RICH)
    assert native.text and not calls
    recognized = pdf_parser.parse_pdf(SCAN)
    assert len(calls) == 1, recognized.warnings
    assert recognized.text == "Northern lights\n\nfaint"
    assert any("low-confidence" in warning for warning in recognized.warnings)
    assert recognized.parser_version == ingestion.parser_version_for_path(SCAN) != default_version
    first = recognized.blocks[0]
    ocr = first.provenance["ocr"]
    assert ocr["page_sha256"] == calls[0] and ocr["confidence"] == 0.89
    assert ocr["parser_version"] == recognized.parser_version
    assert first.block_type == "ocr" and first.page_number == 1 and first.element_id
    assert first.bounding_box == pytest.approx((8.0, 8.0, 80.0, 24.0), abs=0.1)
    parents = ingestion.build_structured_parent_chunks(recognized.blocks, RagSettings())
    children = asyncio.run(ingestion.build_structured_child_chunks(None, parents[0].blocks, RagSettings()))
    region = children[0].provenance["ocr_regions"][0]
    assert region["element_id"] == first.element_id and region["bounding_box"] == first.bounding_box
    assert region["page_number"] == 1 and region["page_sha256"] == calls[0]


def test_ocr_unavailable_or_timeout_never_fabricates_text(tmp_path, monkeypatch):
    monkeypatch.setenv("CEPHALON_OCR", "1")
    monkeypatch.setenv("CEPHALON_TESSERACT_BIN", os.fspath(tmp_path / "missing-engine"))
    parsed = documents.extract_document(SCAN)
    assert parsed.text == "" and any("Tesseract unavailable" in warning for warning in parsed.warnings)
    monkeypatch.setattr(page_ocr, "_executable", lambda: "stub-tesseract")

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("stub-tesseract", 1)

    monkeypatch.setattr(page_ocr, "subprocess", SimpleNamespace(**{**vars(subprocess), "run": timeout}))
    timed_out = pdf_parser.parse_pdf(SCAN)
    assert timed_out.text == "" and any("timed out" in warning for warning in timed_out.warnings)
