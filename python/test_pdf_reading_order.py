"""Exercise layout and independent page readings on small, generated PDFs."""

import asyncio
import json
from types import SimpleNamespace

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from cephalon_core.services import ingestion, layout_expansion, pdf_parser, pdf_regions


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


def test_damaged_layout_uses_clean_secondary_text_and_never_swallows_a_zero_byte(tmp_path, monkeypatch):
    reader = SimpleNamespace(pages=[SimpleNamespace(images=[], extract_text=lambda: "The pressure was 1\x002 kPa under load.")])
    monkeypatch.setattr(pdf_parser, "PdfReader", lambda _: reader)
    monkeypatch.setattr(pdf_parser, "_parse_page", lambda *_: [pdf_parser.DocumentBlock("(cid:3)" * 3, 1)])
    parsed = parse(tmp_path, [(45, 140, "Example")])
    assert parsed.text == parsed.page_texts[1] == "The pressure was 1\ufffd2 kPa under load."
    assert parsed.blocks[0].bounding_box is None
    assert any("unknown glyphs" in warning for warning in parsed.warnings)


def test_unicode_minus_in_a_raised_exponent_is_not_a_subtraction():
    rows = pdf_parser._word_rows([
        dict(x0=40, top=100, x1=60, bottom=110, size=10, text="10"),
        dict(x0=61, top=96, x1=71, bottom=103, size=7, text="−3"),
        dict(x0=75, top=100, x1=95, bottom=110, size=10, text="μm"),
    ])
    line, = pdf_parser._words_to_lines(rows, set())
    assert line.text == "10⁻³ μm"


def test_wrapped_figure_caption_preserves_line_regions_and_separate_following_text(tmp_path):
    parsed = parse(tmp_path, [
        (50, 120, "Figure 2. The interference pattern at"),
        (50, 134, "low pressure is distinct from the reference."),
        (50, 148, "The article continues with ordinary prose."),
    ])
    caption, paragraph = parsed.blocks
    assert caption.text.endswith("at low pressure is distinct from the reference.")
    assert caption.block_type == "caption" and paragraph.block_type == "paragraph"
    first, second = caption.provenance["line_regions"]
    assert caption.text[slice(*first[:2])].endswith("at")
    assert caption.text[slice(*second[:2])].startswith("low pressure")
    assert first[5] < second[3]


def test_figure_links_use_the_matching_caption_and_unique_number():
    box = (50, 110, 260, 290)
    asset = pdf_parser.PdfAsset("plot", 1, box, b"")
    blocks = [
        pdf_parser.DocumentBlock("Table 2. Settings", 1, "caption", bounding_box=(50, 291, 215, 299)),
        pdf_parser.DocumentBlock("Figure 2. Other plot", 1, "caption", bounding_box=(310, 290, 559, 300)),
        pdf_parser.DocumentBlock("Figure 3. The plot", 1, "caption", bounding_box=(50, 304, 264, 315)),
        pdf_parser.DocumentBlock("The values in Fig. 3 confirm this.", 2),
        pdf_parser.DocumentBlock("See Figure 3.2 for the full survey.", 2),
        pdf_parser.DocumentBlock("See Figure 3 for a different plot.", 6),
    ]
    pdf_parser._associate_asset_captions(blocks, [asset])
    assert asset.caption == blocks[2].text
    assert [b.asset_ids for b in blocks] == [[], [], ["plot"], ["plot"], [], []]


def test_pdf_images_match_by_object_identity_and_ambiguous_placements_are_unmarked():
    first = pdf_parser.PdfAsset("one", 1, None, b"1", pdf_object_id=1)
    second = pdf_parser.PdfAsset("two", 1, None, b"2", pdf_object_id=2)
    repeated = pdf_parser.PdfAsset("three", 1, None, b"3", pdf_object_id=3)
    unknown = pdf_parser.PdfAsset("four", 1, None, b"4")
    images = [dict(x0=x, x1=x + 100, top=50, bottom=150, stream=SimpleNamespace(objid=obj))
              for x, obj in [(190, 2), (40, 1), (340, 3), (465, 3)]]
    page = SimpleNamespace(width=600, height=800, images=images)
    pdf_parser._position_page_assets([first, second, repeated, unknown], page)
    assert first.bounding_box == (40, 50, 140, 150)
    assert second.bounding_box == (190, 50, 290, 150)
    assert repeated.bounding_box is None and unknown.bounding_box is None


def test_cross_page_prose_keeps_independent_citation_targets(tmp_path):
    parsed = parse(tmp_path, [(50, 706, "The instrument loses calibration at")],
                   [(45, 108, "low pressure after ten cycles.")],
                   [(45, 108, "low pressure appears in a new paragraph.")])
    left, right, other = parsed.blocks
    assert left.provenance["continues_to"] == right.element_id
    assert right.provenance["continues_from"] == left.element_id
    assert "continues_to" not in right.provenance and "continues_from" not in other.provenance
    rows = _layout_rows(parsed.blocks)
    assert len(rows) == 3 and layout_expansion._should_expand(rows[0], False)
    assert layout_expansion._relationship(*rows[:2], False)[1] == "continues_on_next_page"
    assert layout_expansion._relationship(*rows[1:], False) is None


def _layout_rows(blocks):
    drafts = asyncio.run(ingestion.build_structured_child_chunks(None, blocks))
    return [
        dict(text=child.text, chunk_index=i, block_type=child.block_type, heading_path=None, parent_id=None,
             page_number=child.page_number, page_end=child.page_end, bounding_box=json.dumps(child.bounding_box),
             provenance_json=json.dumps(child.provenance))
        for i, child in enumerate(drafts)
    ]


def test_column_seam_is_a_link_not_a_page_wide_highlight(tmp_path):
    parsed = parse(tmp_path, [
        (40, 116, "Our experiment revealed"),
        (40, 130, "a contribution due to"),
        (326, 116, "residual thermal radiation."),
        (326, 130, "These errors were small."),
    ])
    rows = _layout_rows(parsed.blocks)
    assert len(rows) == 2
    assert layout_expansion._relationship(*rows, False)[1] == "continues_in_next_column"
    assert layout_expansion._relationship(*reversed(rows), False)[1] == "continues_in_next_column"
    assert pdf_regions.page_region(rows[0])[2] < pdf_regions.page_region(rows[1])[0]


def test_semantic_child_offsets_survive_hyphenation_and_repeated_chunks_do_not_guess(tmp_path):
    parsed = parse(tmp_path, [
        (55, 120, "An earlier result was ignored."),
        (55, 134, "The experi-"),
        (55, 148, "ment confirmed the prediction."),
        (55, 162, "An earlier result was ignored."),
    ])
    text = "The experiment confirmed the prediction."
    block, = parsed.blocks
    child = ingestion._child_from_blocks([block], text=text)
    a, b = child.provenance["line_regions"]
    assert text[slice(*a[:2])] == "The experi"
    assert text[slice(*b[:2])] == "ment confirmed the prediction."
    repeated = ingestion._child_from_blocks([block], text="An earlier result was ignored.")
    assert repeated.provenance["line_regions"] == []
