# Native frontend

Cephalon uses Rust 2021, GPUI Kit 1.0.0 and GPUI 0.3.0. The workspace and CI
pin Rust 1.100.1. Run `cargo run --locked` from the repository root with
the rustup toolchain. On Windows with another installation of Cargo first on
PATH, use `rustup run 1.100.1 cargo run --locked`.

## Workspace and chat

The desktop opens after checking the local backend identity and database.
The library, saved conversations and keyword search remain available without
an inference server. Embedding, reranking, chat and index freshness have
separate readiness states. **Start Qwen** explicitly launches the default
local chat model. **Stop Qwen** releases it after generation ends. Connecting
an external server is a separate choice in Settings.

GPUI Kit supplies the application runtime, native controls, dialogs and
notifications. Cephalon owns the research workspace, Graphite theme, Markdown
and citation rendering. Kit's input entities hold editable text. Tab and
Shift+Tab move through fields inside the active focus scope. Ctrl+Enter
submits from the message editor. Stream events use a bounded channel, and
nearby token events are combined before redrawing. Cancelling an answer
also interrupts the backend request.

| Keys | Action |
| --- | --- |
| Ctrl+P | Search all panels by name or keyword. Use arrows and Enter to open a result. Escape clears a search, then closes the menu. |
| Ctrl+1 through Ctrl+5 | Open Chats, Sources, Support, Reviews or Report |
| Ctrl+, | Open Settings |
| Ctrl+K / Ctrl+L | Focus library search or the message editor |
| Ctrl+N / Ctrl+. | Open a new chat or stop generation |
| Ctrl+S | Save a copy while Report is open |
| Ctrl+Plus / Ctrl+Minus / Ctrl+0 | Increase, decrease or reset reading size outside the PDF reader |
| Alt+Left / Alt+Right | Page through a comparison while Reviews is open |
| Escape | Close the active reader, drawer or inspector |

**Tools** also opens the searchable panel menu. Under **Settings**, use
**Model** for providers, **Index** for retrieval models and reindexing,
**Workspace** for colors, reading size and local storage, and **Advanced**
for retrieval switches, thresholds and chunk sizes.

Library rows, chat titles and message history are virtualized. Recent and
archived chats load 50 titles at a time. **Load older chats** extends the
current list and applies the same filter to the next page. **Load older
messages** reaches earlier turns within an open chat. Failed requests
show a retry control. If a chat could not load at all, retry before adding
a turn. Switching chats keeps ordinary message drafts and interrupted
questions in memory for this session. Leaving a private chat discards its prompt. [Report recovery](rag/research-workspace.md#prepare-a-report)
uses separate storage.

Tab to a wide table, code block or equation. Use Left and Right to pan
or Home and End to jump to the first or last column.
Common dollar-delimited scientific notation uses readable symbols, including
Greek letters, numeric powers and simple fractions. Unsupported TeX stays
literal. Copy and export retain the original formula.

## Reading a citation

The source panel resolves a citation against the selected answer. A saved
excerpt stays readable when a document is superseded. For a current PDF,
request the page from Sources and choose **Expand page** to zoom. Use
**Back to excerpt** to continue reading the answer.

Some answers cite a group of passages. Select a passage to see its own
page and copy its exact text. The viewer does not guess a highlight when
the same words appear twice or when only page text could be verified.
These shortcuts are available while **Sources** is open.

| Keys | Action |
| --- | --- |
| Alt+Left / Alt+Right | Select the previous or next source |
| Alt+Up / Alt+Down | Select the previous or next passage in that source |
| Alt+C | Copy the current passage |
| Alt+P | Open the PDF preview or toggle its size |
| Alt+J | Return from a context page or figure to the selected passage and locate its highlight |
| Page Up / Page Down | Previous or next page in the expanded reader |
| Home / End | First or last page |
| Arrow keys | Pan the page |
| Ctrl+Plus / Ctrl+Minus | Zoom the existing page image from 25% to 300% of available width |
| Ctrl+0 / Ctrl+9 | Fit width or the whole page |
| Escape | Return to the source panel |

Zoom reuses the bounded image. It cannot reveal details beyond the original
raster. Context pages are for reading and never inherit a cited region or
authorize a vision crop. The excerpt stays tied to its original source.

A page request includes the content hash, index generation, one-based page
number and available region in top-left page coordinates. The backend opens
the registered PDF, checks the indexed generation and renders a verified
snapshot in a short-lived process. It checks the current file and database
again before returning a PNG. The page count comes from the same verified
snapshot as the image. Without a valid count, navigation stays on the cited page. Images stay in memory and are served with
`Cache-Control: no-store`. A rotated or cropped page, or one without reliable
coordinates, is labeled **Page only**. The viewer keeps the excerpt available
if the PDF moved, changed or cannot be rendered.

## Runtime and packaging

The native client uses authenticated loopback HTTP and server-sent events.
`BackendService` starts the development or packaged Python service, or
connects to an explicitly configured external backend. The API credential is
unique to the application launch. The Python backend owns inference workers,
document parsing, indexing, retrieval and chat generation.

`reqwest` and Serde handle API requests, `async-channel` and `smol` carry
events, and `pulldown-cmark` parses Markdown. The `image` crate handles PNGs.
Linux builds use Kit's X11 and Wayland support. The Unix backend runs in its
own process group. The Windows executable embeds `assets/cephalon.ico`.
The native window uses `assets/cephalon.png`, and the portable Linux folder
contains the SVG beside its relocatable `.desktop` entry.

## Local UI checks

The [desktop audit](ui-ux-audit.md) summarizes the issues found during the
redesign and the workflows covered by the tests.

Run the following in a development checkout with the project Python environment
and Rust toolchain. The last two commands require a Windows desktop with Direct3D.
Use new, empty output directories for each run.

```powershell
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked -- --test-threads=1
.\.venv\Scripts\python.exe scripts/check_native_ui.py target/ui-baseline
.\.venv\Scripts\python.exe scripts/check_native_ui.py target/ui-candidate --compare target/ui-baseline
```

The ignored capture test uses the production GPUI root, theme, icons and renderer.
Hidden windows use synthetic documents, a generated PDF rendered through PDFium,
and a temporary recovery directory. They never launch a model or access a user's
library. Compare only runs made on the same display scale, fonts and graphics
setup. The comparison checks the scene set, pixel dimensions and exact pixel data.
Review changed scenes before accepting a new baseline. The default native suite
also exercises input, focus, resize boundaries and display scaling without a GPU.
