# Cephalon desktop UI and UX audit

The audit followed a research question from import and chat through verification, comparison and report writing. It also covered a fresh profile, unavailable services, interrupted queries, long document and conversation lists, and large text on small windows.

## What changed

| Observed friction | Change | How to check it |
| --- | --- | --- |
| The original Windows capture had blank icons. Thirteen destinations competed for space, with most tools difficult to identify on a small display. | Bundle the missing icons. Keep Chats, Sources, Support, Reviews and Report labeled. Make all 13 destinations searchable and group settings by task. | Press Ctrl+P, type “benchmark” and open the result. Open Settings with Ctrl+Comma and check all four sections. |
| A question, its answer and secondary actions were hard to distinguish. Formula markup and dense tables interrupted reading. | Differentiate the question and answer, group actions, give citations a page or location label and use a shared type scale. Show simple scientific notation and preserve the original Markdown for export. | [Inspect the workspace](screenshots/workspace.png). Tab to a wide block and use the arrows or Home and End. |
| A support count could obscure gaps in the saved evidence. | Show claim verdicts in text, report the strength of each checked citation, and avoid linking to an unrelated answer when a saved source is absent. | Open Support, select a source and return to the claim. |
| Comparing studies required scrolling between papers and remembering earlier findings. | [Align topics across studies](screenshots/comparison.png), show evidence gaps and both sides of a potential within-paper conflict, and let a reader keep one study visible when paging. | Use Alt+Left and Alt+Right. Resize or enlarge the text and check the last paper remains reachable. |
| The inline PDF preview left little room to read around a citation. | [Expand the reader](screenshots/reader.png), pan, zoom, fit width or page, navigate by page and return to the highlighted passage. The selected excerpt stays available. | Page Down to an uncited page. Confirm the cited region and crop action disappear. Alt+J restores the cited passage. |
| Interrupted work and simultaneous errors could hide a draft or make a fetch failure look like a fresh profile. | Keep interrupted questions with their chat, retry failed lists independently, and recover unsaved Markdown after a restart. | Switch chats during generation, check private chat isolation, then [exercise report recovery](rag/research-workspace.md#prepare-a-report). |

## Verification

- The Windows renderer captured the original welcome, answer and compact views from `7d07861`. Subsequent rounds used the same native window, production GPUI workspace, theme and icons. [Reproduce the visual comparison](native-frontend.md#local-ui-checks) in two empty directories.
- Two final runs produced identical pixels for all 23 scenes, covering all 13 panels, two themes, a 24 px reading size, compact and expanded readers, advanced search, and concurrent errors. Hidden Direct3D windows ranged from 760 × 540 to 1440 × 900 logical pixels at the machine's 125% scale. The renderer uses a fixed scrollbar visibility setting during capture so an opacity transition cannot obscure a layout change.
- GPUI input tests exercised resizing and focus at simulated scales of 100%, 125%, 150% and 200%. A separate check of nine opaque foreground colors against four backgrounds found minimum contrast ratios of 5.44 to 1 in Graphite and 8.56 to 1 in Black. This calculation excludes blends, disabled controls and text drawn over images.
- The virtual list tests cover 2,000 documents, 5,000 chat titles and 1,000 messages. A SQLite check traversed 5,000 active and 5,000 archived titles in 100 pages per list, including tied timestamps, without omissions or duplicates. Title filtering applies to the loaded pages.
- The captures use synthetic data, a PDF rendered through the production PDFium worker and temporary report storage. The packaged backend passed its smoke test and an authenticated desktop client check. All 832 Python and 127 native tests passed. The two opt-in checks for the Windows renderer and authenticated workspace ran separately. The screenshots illustrate controls and layout. They provide no evidence of model accuracy.
- Actual Linux rendering, a screen reader session and multiple physical DPI settings remain untested. Formula display covers common symbols, atomic fractions and selected scripts. More complex TeX stays literal. Report recovery writes local plaintext after 400 ms of inactivity. An abrupt exit can lose recent keystrokes.

The independent reviews below cover the first implementation in `cdca255` and `bf18c61` against `7d07861`. File references describe that review point. The last column records the follow-up work.

## Standards

No hard violations of documented conventions were found. The three observations were judgment calls.

| Observation | Evidence | Resolution |
| --- | --- | --- |
| Possible Data Clumps | In `native/src/ui/history.rs`, `.or_else(|| self.recover_draft.take())` and assignment to `self.recover_draft` could discard a prior interrupted question during another switch. | Keep a queue of interrupted questions alongside the editor text in the chat draft. Test switching while another answer streams. |
| Possible Duplicated Code | In `native/src/ui.rs`, refresh used `history.list_failed = result.is_err()` while startup used `unwrap_or_default()`. The same error could appear as an empty history. | Share title result handling across startup and refresh. Keep errors distinct from empty lists for documents too. |
| Possible Repeated Switches | The Open and Close paths in `native/src/ui/report/files.rs` and `report.rs` considered pending writes but could overlook a failed removal after Save As. | Track cleanup failure separately, retain its warning and retry before opening another file or closing. Test a failed deletion followed by recovery. |

## Spec

| Priority and requirement | Finding | Resolution |
| --- | --- | --- |
| High · “simultaneous-failure resilience” | Startup masked failed library and chat list requests. | Show separate retry actions and test both failures together at narrow and wide sizes. |
| High · “unambiguous supported/unverified/missing claims” | The claim view omitted `source_support`. A supported first source and unsupported second source looked equally reliable. | Show per-source labels when available and test mixed verdicts. |
| High · “report autosave and recovery” | An oversized paste exceeded the 1 MiB save and recovery limits. Close guidance still suggested saving. | Provide a full clipboard copy, explain the limit and resume recovery once the text fits again. |
| Medium · “large library resilience” | The title filter operated on only the latest 50 chats. A synthetic long-list test missed this backend limit. | Add indexed, cursor-based paging to both chat lists, show the loaded count and retain the filter through retries. |
| Medium · “keyboard accessibility” | Wide tables and equations required pointer scrolling. | Add focus indicators and keyboard panning. Exercise the last cited column, a long code line and an equation. |

**Review totals** — Standards had three judgment calls, with loss of a previously interrupted question the most serious. Spec had five findings, with loss of oversized report edits the most serious.
