"""Exercise layout and independent page readings on small, generated PDFs."""

from types import SimpleNamespace

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from cephalon_core.services import pdf_parser


def parse(tmp_path, *pages):
    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Courier"),
    })
    for rows in pages:
        page = writer.add_blank_page(width=600, height=800)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        })
        stream = DecodedStreamObject()
        commands = [
            f"BT /F1 {size[0] if size else 10} Tf {x} {800 - top} Td <{text.encode().hex()}> Tj ET"
            for x, top, text, *size in rows
        ]
        stream.set_data("\n".join(commands).encode())
        page.replace_contents(stream)
    path = tmp_path / "sample.pdf"
    writer.write(path)
    return pdf_parser.parse_pdf(str(path))


def test_invalid_secondary_text_does_not_break_parser_transport(tmp_path, monkeypatch):
    from cephalon_core.services import documents, parser_worker

    pages = [
        SimpleNamespace(extract_text=lambda: "Measured \ud835\udc00 at 3 μm.", images=[]),
        SimpleNamespace(extract_text=lambda: "Malformed \ud835 variable.", images=[]),
        SimpleNamespace(extract_text=lambda: "Final observation.", images=[]),
    ]
    monkeypatch.setattr(pdf_parser, "PdfReader", lambda _: SimpleNamespace(pages=pages))
    parse(tmp_path, *[[(50, 170, f"Valid native text on page {i}.")] for i in (1, 2, 3)])
    document = documents._extract_document(str(tmp_path / "sample.pdf"))
    result = parser_worker.DOCUMENT.validate_json(parser_worker.DOCUMENT.dump_json(document))
    assert "Valid native text on page 2." in result.text
    assert result.page_texts == {1: "Measured 𝐀 at 3 μm.", 3: "Final observation."}
    assert any("Page 2" in warning and "Unicode" in warning for warning in result.warnings)


def test_off_center_narrow_gutter_and_spanning_heading(tmp_path):
    # 34 characters in Courier end at x=244, leaving a 12pt gutter.
    parsed = parse(tmp_path, [
        (256, 120, "Second column starts here."),
        (40, 120, "First column has a line of exactly"),
        (256, 134, "Its conclusion follows."),
        (40, 134, "thirty-four characters."),
        (100, 180, "A heading across the entire page", 16),
        (40, 220, "New left line"),
        (256, 220, "New right line"),
        (40, 234, "and left ending."),
        (256, 234, "and right ending."),
    ])
    assert [b.text for b in parsed.blocks] == [
        "First column has a line of exactly thirty-four characters.",
        "Second column starts here. Its conclusion follows.",
        "A heading across the entire page",
        "New left line and left ending.",
        "New right line and right ending.",
    ]
    assert not parsed.tables
    assert parsed.blocks[0].bounding_box[2] < parsed.blocks[1].bounding_box[0]
    assert parsed.blocks[0].provenance["column"] == 1
    assert parsed.blocks[1].provenance["column"] == 2


def test_hard_wraps_preserve_compounds_minus_and_separate_indented_paragraphs(tmp_path):
    parsed = parse(tmp_path, [
        (50, 100, "The experi-"),
        (50, 120, "ment evaluated well-"),
        (50, 140, "known methods in a model-"),
        (50, 160, "based experiment."),
        (68, 174, "Another result holds for x -"),
        (50, 188, "y = 3."),
    ])
    assert [b.text for b in parsed.blocks] == [
        "The experiment evaluated well-known methods in a model-based experiment.",
        "Another result holds for x - y = 3.",
    ]
    assert parsed.page_texts == {
        1: "The experi- ment evaluated well- known methods in a model- based experiment. Another result holds for x - y = 3."
    }


def test_sparse_pages_keep_repeated_body_and_remove_running_margins(tmp_path):
    pages = [[
        (40, 30, f"Journal of observations {number}", 8),
        (40, 240, f"The measured value was {number} units."),
        (40, 240, f"The measured value was {number} units."),
        (40, 300, "This notice belongs to the body."),
        (282, 775, f"Page {number} of 2", 8),
    ] for number in (1, 2)]
    parsed = parse(tmp_path, *pages)
    assert "Journal" not in parsed.text and "Page" not in parsed.text
    assert parsed.text.count("measured value") == parsed.text.count("notice") == 2
    assert [b.page_number for b in parsed.blocks] == [1, 1, 2, 2]
    assert len({block.element_id for block in parsed.blocks}) == 4
    assert set(parsed.page_texts) == {1, 2}
    for number, text in parsed.page_texts.items():
        assert f"value was {number} units" in text


def test_separate_tables_do_not_swallow_unrelated_intervening_text(tmp_path):
    parsed = parse(tmp_path, [
        (50, 150, "Product"), (190, 150, "Total"),
        (50, 164, "Oak"), (190, 164, "50"),
        (55, 178, "Read this intervening note."),
        (50, 192, "Product"), (190, 192, "Total"),
        (50, 206, "Pine"), (190, 206, "72"),
    ])
    assert len(parsed.tables) == 2
    assert [b.block_type for b in parsed.blocks] == ["table", "paragraph", "table"]
    assert parsed.text.count("intervening note") == 1
    assert parsed.text.count("Pine") == parsed.text.count("Oak") == 1
    assert [table.table_index for table in parsed.tables] == [0, 1]


def test_independent_reading_is_bounded_and_skips_blank_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(pdf_parser, "MAX_PAGE_TEXT_CHARS", 12)
    monkeypatch.setattr(pdf_parser, "MAX_DOCUMENT_PAGE_TEXT_CHARS", 17)
    parsed = parse(tmp_path, [(40, 200, "abcdefghijklmno")], [],
                   [(40, 200, "qrstuvwxyz")], [(40, 200, "More native layout text")])
    assert parsed.page_texts == {1: "abcdefghijkl", 3: "qrstu"}
    assert "More native layout text" in parsed.text
    assert parsed.blocks[-1].page_number == 4


def test_displaced_math_digits_stay_with_their_own_line(tmp_path):
    parsed = parse(tmp_path, [
        (40, 100, "Energy is x"), (106, 95, "2", 7), (112, 100, " + y"), (136, 95, "2", 7), (142, 100, "."),
        (40, 115, "Temperature and H"), (142, 118, "2", 7), (146.2, 115, "O behave differently."),
    ])
    assert parsed.text == "Energy is x² + y². Temperature and H₂O behave differently."


def test_separate_page_reader_preserves_scientific_text_and_skips_unusable_pages(tmp_path, monkeypatch):
    def broken():
        raise ValueError("damaged text stream")

    readers = [broken, lambda: "\ufffd" * 30, lambda: "A  ﬁlm\t10⁻³\ncm² thick."]
    reader = SimpleNamespace(pages=[SimpleNamespace(images=[], extract_text=read) for read in readers])
    monkeypatch.setattr(pdf_parser, "PdfReader", lambda _: reader)
    parsed = parse(tmp_path, *[[(40, 120, f"Native paragraph {i}.")] for i in range(1, 4)])
    assert parsed.page_texts == {3: "A film 10⁻³ cm² thick."}
    assert [block.page_number for block in parsed.blocks] == [1, 2, 3]
    assert "film" not in parsed.text


def test_native_fallback_does_not_guess_a_region(tmp_path, monkeypatch):
    monkeypatch.setattr(pdf_parser.pdfplumber.page.Page, "extract_words", lambda *args, **kwargs: [])
    parsed = parse(tmp_path, [(40, 250, "The independent reader rescues this text.")])
    assert len(parsed.blocks) == 1
    recovered = parsed.blocks[0]
    assert recovered.text == parsed.page_texts[1]
    assert recovered.bounding_box is None and recovered.page_number == 1
    assert recovered.provenance["fallback"] == "pypdf"
