# Scientific PDF evidence and region reading

Choose **Reindex stale** to rebuild existing PDFs with the updated parser.
The new line locations, image associations and interrupted paragraph links
are created during import. A saved citation still refers to the generation
that produced it.

## From a claim to the original page

Cephalon keeps two independent readings of a PDF. The layout reader records
paragraphs, columns, captions, tables and their coordinates. The second reader
provides a continuous page transcript for additional passages and measurements.
The layout reader checks raised and lowered digits against the position of
the preceding character. A missing glyph can appear as `�`. Check signs,
units, superscripts and subscripts against the original before using a value.

The layout reader keeps each column and page independently citable. It records
links when prose appears to continue across a column or page break. Nearby
retrieval can follow a link within the existing layout budget. A multiline
caption can remain attached to one figure. When possible, the PDF readers
match an embedded image by its PDF object number. A repeated placement or an
out-of-page image has no region. For an independent page reading, a related
figure must have a single location on that page and an exact caption in the
selected passage. The image box stays separate from the passage highlight.

The passage search checks the retrieved pages of a long document before
filling its 64-page budget in page order. A question about a single numbered
figure or table looks for that label and stops before the next one. The
authors' opening summary can help answer broad overview questions. A request
for a specific section still needs a recognizable heading and substantive
prose. Text such as `A B S T R A C T` retains its printed spacing.

For each exact text span the reader can highlight the lines containing that
passage. A line may include words outside the quote. An independent page
reading receives a highlight only if the indexed lines match uniquely and
cover every non-space character in the passage. An ambiguous mapping leaves
the page readable without a highlight. Matching never joins digits across a
gap. A highlight locates a passage and does not establish that a claim is true.

## Scans and figures

Enable [local OCR](operations.md#document-parsing-and-ocr) for scanned pages.
When a page has some native text, such as a running header above a scan,
Cephalon checks for up to four large image regions without overlapping native
blocks. Each region must cover at least 15% of the page. One masked image goes
to local Tesseract. Lines outside the selected panels are rejected. OCR lines
retain confidence and location separately from the native transcript. Check
the import warnings, particularly for scientific symbols and units.

To inspect a plot or equation, use **Read region…** on a highlighted PDF
preview. [The research workspace](research-workspace.md#read-a-pdf-region)
explains how to enable managed Qwen vision. To use an existing local
OpenAI-compatible vision server instead, set its model ID and port in the
environment of the Cephalon backend before launch. For example, with a local
model registered as `my-vision-model` on port 8084, use

```powershell
$env:CEPHALON_VISION_MODEL = "my-vision-model"
$env:CEPHALON_VISION_PORT = "8084"
```

Use only a local server you trust. It can log or forward images independently
of Cephalon. This connection uses IPv4 loopback at `127.0.0.1`, bypasses
system proxies and follows no redirects. The external server must accept a
PNG data URI at `/v1/chat/completions` without an API key. The configuration
indicator checks the settings. It makes no model request.

After confirmation, the authenticated `POST /documents/{doc_id}/read-region`
route checks the document revision, index generation, selected page, box,
model and port. It sends the cropped pixels, a short instruction and the
optional question. It excludes the file path, surrounding page, chat history
and cloud credentials. A rotated page, an ambiguous frame or an invalid crop
cannot trigger a full-page upload. The reader rechecks the document after
inference and discards a stale result.

One reading can run at a time. The interpretation is transient and marked
`verified=false`. The response carries a digest of the crop and the selected
page coordinates. Generated interpretations never enter the search index,
source ledger, citation checks or saved messages.

## Coverage checks

The private [scientific benchmark](scientific-benchmark.md) contains 154
labelled phrases on 76 distinct pages. A CPU-only diagnostic parsed the
layout of those pages and built child chunks using the default settings.
It found 20 phrases verbatim in a child, unchanged from the previous index.
Of the 72 exact matches in the saved independent page transcripts, 27
gained an unambiguous page-reading highlight. The remaining readings retain
their text offsets.

To measure highlight size, the diagnostic selected punctuation-terminated
spans of at least 25 characters within the new children with line geometry.
Of 1,332 such spans, 1,288 had an unambiguous rectangle and 1,153 received
a smaller rectangle than the enclosing chunk. The reader withheld 44
highlights where a single rectangle would span disjoint lines. Among the
mapped spans, the median rectangle area was 16.2% of the original. This
measures geometry only. It does not evaluate whether a passage answers a
question.

Across the same pages, 54 of 58 decoded embedded images had a unique
in-bounds placement. Two icons appeared repeatedly. Two more images extended
past the page edge and lost their former out-of-bounds regions. One additional
image exceeded the PDF reader's decompression limit.

A second check replayed the 118 nonnumeric requests from the
[saved evidence comparison](terra-comparison.md) with the same anchors,
read-only index and 32,768-token window. Among 109 answerable requests,
the count of exact reference hits increased from 58 to 61 out of 158.
The number of requests with all references supplied stayed at 36.
Seven requests still lacked a verified section. All nine negative cases
remained blocked. This replay measured passage selection with no new
model calls. See [scientific validation](scientific-validation.md) for the
independent evaluation.

For a local regression check using generated and bundled PDFs, run

```powershell
.\.venv\Scripts\python.exe -m pytest -q python/test_pdf_reading_order.py python/test_pdf_evidence.py python/test_section_boundaries.py python/test_pdf_integration.py python/test_pdf_preview.py python/test_parser_safety.py
```

These tests use a Tesseract stand-in, a real PDFium worker and a local HTTP
fixture. They require neither a GPU nor a cloud API key.

## Live OCR check

To check a local engine with a generated image-only PDF, run
`scripts/smoke_ocr.py` in the project environment. For a portable setup,
pass `--tesseract` with the executable path and `--tessdata` with the directory
containing `eng.traineddata` and `configs/tsv`. The script uses constant
embeddings and checks keyword retrieval after reopening the temporary catalog.

On Windows, [Tesseract 5.5.3](https://github.com/microsoft/winget-pkgs/blob/master/manifests/t/tesseract-ocr/tesseract/5.5.3/tesseract-ocr.tesseract.installer.yaml)
with [English fast data](https://github.com/tesseract-ocr/tessdata_fast/tree/87416418657359cb625c412a48b6e1d6d41c29bd)
recovered “Quartz calibration measured 42 grams.” exactly. A second generated
PDF placed the same scan between a native header and footer. The parser kept
both native lines once, inserted the OCR text between them and preserved the
independent native transcript. At 180 dpi both readings had mean word
confidence 0.9638 and a maximum box edge error of 1.2 PDF points.

**Verify scientific measurements against the scan even at high confidence.**
On a separate six-line scan rendered in Arial at 180 dpi, the same engine
preserved `0.0025 g at 27 °C` but read `13 ± 2 μm` as `13 + 2 um` (line
confidence 0.9542) and `31 mm²` as `31 mm?` (0.9315). It split
`2.5 × 10⁻³ mol/L` across lines and dropped the exponent sign. These
generated fixtures illustrate failure modes and give no estimate of the
error rate on real papers.
