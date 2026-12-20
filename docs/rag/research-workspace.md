# Scientific research in the desktop app

## Compare papers

1. Select indexed documents in **Library** or choose a collection. Select **Reviews** to collect excerpts about methods, findings and limitations. A review saves its document selection locally. Private chat disables creation of new reviews.
2. Open a review and select **Findings**, **Methods** or **Limitations** to read the same topic across papers. **Gaps** and **Conflicts** count papers within the chosen topic. A conflict here is a pair of potentially inconsistent excerpts in the same paper. The CSV and Markdown exports include the full review.
3. Once the review is complete, filter to 2–10 current papers and choose **Draft comparison**. This prepares a new chat with only those documents selected. A changed file or index generation blocks the handoff. The draft stays pinned to the reviewed files through edits, retries and follow-up questions in that chat. Changing the selection, scope or chat releases the pins. If a paper changes, run the review again. A pending message draft is preserved.
4. Inspect the prompt, selected count and model, then choose **Send**. The handoff makes no model request by itself. You can also choose **Research** directly under the composer for any document question.

The app starts in **Balanced**. The chosen effort applies until you change it or restart the app. **Research** needs document evidence. It uses high search depth unless you set a depth through **Advanced**. The backend excludes conversation memory from document retrieval in this mode. Additional calls may increase cloud charges. The provider shown in the chat can receive the question, relevant history, filenames, selected excerpts and draft text. **Private chat** disables local history and tracing but does not change the selected provider.

## Check a result

The chat shows the current stage and, during a follow-up search, the round and target. A completed answer can show the model, separate search and generation times, model call count and estimated prompt tokens. Output token reservations are excluded. Prompt counts are not a bill and the timings omit some client and transport overhead.

Choose **Research evidence** to inspect study coverage, missing material and differences worth checking. A located passage is a candidate. Its presence does not prove the claim. **Answer support** shows the automated checks. Read the quoted evidence to check that the claim preserves qualifications, units and experimental conditions.

Select a source in the coverage or claim list to inspect the original text alongside the claim. A current PDF with a verified page opens an inline preview. Use **Expand page** and **Jump to highlight** for a closer look. Some passages have a page number without a precise region. Check each passage of a multi-page source. **Back to answer support** restores the previous position. Saved chats retain cited passages only, so a coverage entry may remain visible without a saved excerpt. Reindexed or replaced files cannot provide a preview of the prior citation.

## Choose a local model

**Settings → Chat model** keeps Qwen as the default. Local models start on demand. Selecting an option in the editor does not install, save or start it.

- **Local Qwen** supports text-only operation. Turn on **Use vision projector** and choose **Apply Qwen + Vision** for optional image reading. This requires additional disk space and memory.
- **Local AstaBrief** is experimental for cited literature synthesis. Choose **Use AstaBrief** and check its answers against the source passages.

Use **Copy setup** if files are missing, then **Check installation** and start the selected model. The model-specific setup targets are `qwen`, `qwen-vision` and `astabrief` in `scripts/setup_retrieval_models.py`. Changing the chat model leaves the retrieval index intact.

### Read a PDF region

Choose **View figure** for a linked, captioned image to open its own page and region. **View cited passage** restores the text highlight. Confirm a figure crop separately. A highlighted PDF preview can show **Read region…** when the managed Qwen vision model is running or a separate local vision server is configured. The confirmation names the model and loopback port. **Send crop once** authorizes a single image request. Cephalon checks the selected revision, generation, page, crop and model target. A separately operated server can log or relay an image.

The reading appears as unverified plain text. It has no automatic effect on the answer, citations, feedback, history or export. Discard it or close the preview to remove it. No full-page fallback is sent for an ambiguous crop.

## Prepare a report

Choose **Add to report** under a completed answer or **Add quote to report** on a passage. The **Research report** panel holds one editable Markdown draft across regular chats. Each inserted answer uses separate footnotes for its saved citations, including the excerpt, document label, revision and location when available. Check unsupported claims before sharing. Edits do not change the original answers or rerun verification.

Use **Save as…** before closing Cephalon. The draft is in memory only and is separate from chat deletion. Existing files are protected from overwrites. To resume, clear the draft after saving and use **Open…** for a UTF-8 `.md`, `.markdown` or `.txt` file up to 1 MiB. Private chats cannot access the shared report draft. Explicit exports from a private chat still leave copies on disk or the clipboard.

For reference managers, select **Feedback and export → BibTeX** on an answer. Import the resulting `.bib` file into Zotero. Each cited document revision has one entry with its library title and cited locations. Keys are local to this export. Verify the publication metadata before citing. Cephalon does not infer missing authors, publication years, journals or DOIs.
