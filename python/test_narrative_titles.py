"""Protect attribution when a title has punctuation or a compact file name."""

import sqlite3
from types import SimpleNamespace

import pytest

from cephalon_core import storage
from cephalon_core.config import Settings
from cephalon_core.schemas import RagSettings, SourceChunk
from cephalon_core.services import document_scope, evidence_packing, generation


FINDING = (
    "We propose a new method for detecting helium transport in volcanic glass. "
    "Our results show that transport was slow under low pressure."
)


def pack(prompt, filename, *, text=FINDING, db=None, **options):
    source = SourceChunk(
        rank=1, source_id="S1", doc_id="a", doc_name=filename, chunk_id="x", page_number=1,
        document_version="v1", score=0.9, rerank_score=0.9, snippet=text, evidence_text=text,
        provenance={"index_generation": "current"},
    )
    meta = {}
    generation.prepare_answer_evidence(
        SimpleNamespace(sqlite=db), prompt, "", [source], [], RagSettings(**options), meta,
    )
    return meta


def test_punctuation_inside_a_quoted_title_does_not_turn_its_words_into_the_question():
    prompt = 'What specifically is reported by “Where did the helium go?”, instead of by “Gas transfer”?'
    meta = pack(prompt, "Where did the helium go.pdf")
    requirement, = meta["evidence_ledger"]["requirements"]
    assert requirement["evidence_need"] == ["result"]
    assert not meta["no_answer"]
    assert pack(prompt, "Gas transfer.pdf")["no_answer"]
    specific = 'What was the neon pressure in the paper “Where did the helium go?”'
    assert pack(specific, "Where did the helium go.pdf")["no_answer"]


@pytest.fixture
def catalog():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    storage.run_migrations(db, Settings())
    try:
        yield db
    finally:
        db.close()


def register(db, filename, doc="a"):
    db.execute(
        """INSERT INTO documents (id, path, display_name, content_hash, chunk_count, status, active_generation)
           VALUES (?, ?, ?, 'v1', 1, 'ready', 'current')""",
        (doc, f"{doc}/{filename}", filename),
    )


def test_compact_version_must_identify_one_file_in_the_full_selection(catalog):
    prompt = 'What did the paper "Helios 2: An Improved Chamber" introduce?'
    register(catalog, "Helios2.pdf")
    assert not pack(prompt, "Helios2.pdf", db=catalog)["no_answer"]
    assert pack(prompt.replace("2:", "3:"), "Helios2.pdf", db=catalog)["no_answer"]
    assert pack(prompt.replace("An Improved Chamber", "Revised Edition"), "Helios2.pdf", db=catalog)["no_answer"]
    register(catalog, "Helios 2.pdf", doc="b")
    assert pack(prompt, "Helios2.pdf", db=catalog)["no_answer"]
    with document_scope.selected_documents(["a"]):
        assert not pack(prompt, "Helios2.pdf", db=catalog)["no_answer"]
    with document_scope.selected_documents(["b"]):
        assert pack(prompt, "Helios2.pdf", db=catalog)["no_answer"]


def test_a_spaced_version_is_not_a_different_edition(catalog):
    register(catalog, "Helios 20.pdf")
    assert pack('What did the study "Helios 2" introduce?', "Helios 20.pdf", db=catalog)["no_answer"]
    assert not pack('What did the study "Helios20" introduce?', "Helios 20.pdf", db=catalog)["no_answer"]


def test_a_matching_filename_never_substitutes_for_a_missing_abstract(catalog):
    register(catalog, "archive-17-gas-transport-in-crystalline-rock.pdf")
    prompt = 'Summarize the abstract of the study "Gas Transport in Crystalline Rock near the Summit".'
    assert pack(prompt, "archive-17-gas-transport-in-crystalline-rock.pdf", db=catalog)["no_answer"]


TITLE = "Detecting Helium Transport in Volcanic Glass"
PROMPT = f'What finding does the study "{TITLE}" report?'


def register_pdf(db, filename="a.pdf", doc="a", title=TITLE):
    register(db, filename, doc)
    db.execute("INSERT INTO pdf_page_texts VALUES (?, 1, ?)", (doc, f"{title} Jane Smith Abstract {FINDING}"))
    wrapped = title.replace(" in ", " in\n\n")
    db.execute(
        """INSERT INTO parent_chunks (id, doc_id, parent_index, text, summary, created_at)
           VALUES (?, ?, 0, ?, '', 1)""",
        ("p" + doc, doc, f"Journal notice\n\n{wrapped}\n\nJane Smith\nAbstract {FINDING}"),
    )
    db.execute(
        "INSERT INTO chunks (id, doc_id, parent_id, page_number, chunk_index, text) VALUES (?, ?, ?, 1, 0, ?)",
        ("c" + doc, doc, "p" + doc, FINDING),
    )


def test_unique_title_agrees_across_both_readings_of_an_opaque_filename(catalog):
    register_pdf(catalog)
    meta = pack(PROMPT, "a.pdf", db=catalog)
    assert not meta["no_answer"]
    assert meta["evidence_ledger"]["requirements"][0]["resolved_doc_id"] == "a"
    assert not pack(f'Summarize the abstract of the paper "{TITLE}"', "a.pdf", db=catalog)["no_answer"]
    assert pack(PROMPT, "a.pdf", db=catalog, layout_evidence=False)["no_answer"]
    with document_scope.selected_documents([]):
        assert pack(PROMPT, "a.pdf", db=catalog)["no_answer"]
    register_pdf(catalog, filename="b.pdf", doc="b")
    assert pack(PROMPT, "a.pdf", db=catalog)["no_answer"]
    with document_scope.selected_documents(["a"]):
        assert not pack(PROMPT, "a.pdf", db=catalog)["no_answer"]


@pytest.mark.parametrize("change", [
    "UPDATE documents SET active_generation = 'new'",
    "UPDATE documents SET content_hash = 'v2'",
    "UPDATE documents SET status = 'pending'",
    "UPDATE documents SET display_name = 'A_revised.pdf'",
    "UPDATE pdf_page_texts SET text = 'References ' || text",
    "UPDATE pdf_page_texts SET text = replace(text, 'Glass', 'Glass Part II')",
    "UPDATE pdf_page_texts SET page_number = 2",
    "UPDATE parent_chunks SET text = replace(text, 'Detecting', 'We cite Detecting')",
    "UPDATE parent_chunks SET text = replace(text, 'Glass', 'Glass Revised')",
    "UPDATE parent_chunks SET parent_index = 1",
])
def test_first_page_alias_requires_the_exact_heading_in_both_current_readings(catalog, change):
    register_pdf(catalog)
    catalog.execute(change)
    assert pack(PROMPT, "a.pdf", db=catalog)["no_answer"]


def test_first_page_alias_cannot_select_measurements_or_overrule_an_identified_file(catalog):
    register_pdf(catalog)
    scoped = f'What pressure is expressed in kPa in the paper "{TITLE}"?'
    assert pack(scoped, "a.pdf", text="Pressure was 2 kPa.", db=catalog)["no_answer"]
    register(catalog, TITLE + ".pdf", doc="b")
    assert pack(PROMPT, "a.pdf", db=catalog)["no_answer"]


def test_page_identity_does_not_establish_evidence_or_uniqueness(catalog, monkeypatch):
    register_pdf(catalog)
    catalog.execute("UPDATE pdf_page_texts SET text = ?", (f"{TITLE} Jane Smith",))
    assert pack(PROMPT, "a.pdf", text="A study of helium.", db=catalog)["no_answer"]
    register(catalog, "b.pdf", doc="b")
    monkeypatch.setattr(evidence_packing, "MAX_TITLE_CATALOG", 1)
    assert pack(PROMPT, "a.pdf", db=catalog)["no_answer"]
