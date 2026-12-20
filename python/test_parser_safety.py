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


def test_ocr_mixed_page_keeps_native_lines_and_only_accepts_uncovered_scan(tmp_path, monkeypatch):
    import io
    from PIL import Image
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    # Add running native text outside the existing scanned image. A whole-page
    # text/no-text decision loses all of the scanned body on this page.
    writer = PdfWriter(clone_from=SCAN)
    page = writer.pages[0]
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Courier"),
    })
    page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
    stream = DecodedStreamObject()
    stream.set_data(page.get_contents().get_data() + b"\nBT /F1 10 Tf 80 772 Td (Running header) Tj ET\n"
                    b"BT /F1 10 Tf 80 15 Td (Native footer) Tj ET")
    page.replace_contents(stream)
    path = tmp_path / "mixed.pdf"
    writer.write(path)
    assert pdf_parser.parse_pdf(str(path)).text == "Running header\n\nNative footer"
    calls = []

    def recognize(binary, png):
        calls.append(binary)
        with Image.open(io.BytesIO(png)) as image:
            # At 180 dpi the image starts 90 pixels below the top of the page.
            assert image.crop((0, 0, 1500, 80)).getextrema() == ((255, 255),) * 3
        return (
            "level\tblock_num\tpar_num\tline_num\tleft\ttop\twidth\theight\tconf\ttext\n"
            "5\t1\t1\t1\t210\t20\t120\t24\t100\tduplicate\n"
            "5\t1\t1\t2\t120\t200\t250\t25\t84\tRecovered\n"
        )

    monkeypatch.setenv("CEPHALON_OCR", "1")
    monkeypatch.setattr(page_ocr, "_executable", lambda: "local")
    monkeypatch.setattr(page_ocr, "_recognize_png", recognize)
    result = pdf_parser.parse_pdf(str(path))
    assert calls == ["local"]
    assert result.text == "Running header\n\nRecovered\n\nNative footer"
    assert "Recovered" not in result.page_texts[1]
    line = result.blocks[1]
    assert line.bounding_box == (48, 80, 148, 90)
    assert line.provenance["ocr"]["image_box"] == (36, 36, 576, 756)
    assert line.provenance["ocr"]["confidence"] == 0.84
    monkeypatch.setattr(page_ocr, "MAX_PAGES", 0)
    limited = pdf_parser.parse_pdf(str(path))
    assert len(calls) == 1 and "Recovered" not in limited.text
    assert any("OCR page limit" in warning for warning in limited.warnings)


def test_ocr_skips_native_overlays_small_images_and_ambiguous_geometry():
    layout = SimpleNamespace(width=600, height=800, bbox=(0, 0, 600, 800),
                             images=[dict(x0=50, top=120, x1=560, bottom=700)])
    block = pdf_parser.DocumentBlock("Heading", 1, bounding_box=(50, 10, 150, 24))
    assert page_ocr.uncovered_regions(layout, [block]) == [(50, 120, 560, 700)]
    layout.cropbox = (10, 10, 590, 790)
    assert not page_ocr.uncovered_regions(layout, [block])
    layout.cropbox = None
    layout.rotation = 90
    assert not page_ocr.uncovered_regions(layout, [block])
    layout.rotation = 0
    block.bounding_box = (50, 132, 380, 148)
    assert not page_ocr.uncovered_regions(layout, [block])
    layout.images[0]["top"] = 640
    assert not page_ocr.uncovered_regions(layout, [block])
