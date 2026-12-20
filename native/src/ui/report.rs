//! A report is a local, user-edited document. The model never sees this text,
//! and no file is created until the user explicitly chooses Save as.
use super::*;
use gpui_kit::component::input::Textarea;
use std::io::Read;
use std::path::Path;

const MAX_REPORT_BYTES: usize = 1_048_576;

fn open_markdown(path: &Path) -> Result<String, &'static str> {
    if !path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "md" | "markdown" | "txt"))
        || !path.is_file()
    {
        return Err("Choose a Markdown or text file.");
    }
    let file = std::fs::File::open(path).map_err(|_| "Could not open the selected report.")?;
    let mut bytes = Vec::new();
    file.take(MAX_REPORT_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "Could not read the selected report.")?;
    if bytes.len() > MAX_REPORT_BYTES {
        return Err("Choose a report of up to 1 MiB.");
    }
    let text = String::from_utf8(bytes).map_err(|_| "Open a UTF-8 Markdown or text file.")?;
    if text.contains('\0') {
        return Err("This file contains binary data.");
    }
    Ok(text.trim_start_matches('\u{feff}').to_owned())
}

fn source_note(source: &SourceChunk, location: &str, ocr: Option<&str>) -> String {
    let mut parts = vec![source.doc_name.clone()];
    if !location.is_empty() {
        parts.push(location.to_owned());
    }
    if let Some(version) = &source.document_version {
        parts.push(format!("Revision {}", clamp_text(version, 12)));
    }
    if matches!(
        source.version_status.as_deref(),
        Some("changed" | "unavailable")
    ) {
        parts.push("Archived evidence".into());
    }
    if let Some(notice) = ocr {
        parts.push(notice.into());
    }
    parts.join(" · ").replace(['\r', '\n'], " ")
}

pub(super) fn quote(
    source: &SourceChunk,
    location: &str,
    passage: &str,
    ocr: Option<&str>,
) -> String {
    let quoted = passage
        .lines()
        .map(|line| format!("> {line}"))
        .collect::<Vec<_>>()
        .join("\n");
    format!("{quoted}\n\n— {}", source_note(source, location, ocr))
}

fn answer_section(answer: &ChatMessage, draft: &str) -> String {
    let sources = answer.cited_sources();
    // Allocate a namespace per insertion. Every chat turn starts at S1, and
    // users can reopen a report and append another answer from a different chat.
    let in_use: std::collections::HashSet<_> = draft
        .to_ascii_lowercase()
        .split("[^cephalon")
        .skip(1)
        .filter_map(|part| part.split_once('-')?.0.parse::<usize>().ok())
        .collect();
    let next = (1..)
        .find(|n| !in_use.contains(n))
        .expect("a bounded report has a free footnote number");
    let prefix = format!("cephalon{next}-");
    let mut text = String::new();
    for fragment in markdown::split_citations(&visible_answer(&answer.content)) {
        match fragment {
            markdown::InlineFragment::Text(part) => text.push_str(&part),
            markdown::InlineFragment::Citation(tag) => {
                if let Some(i) = sources.iter().position(|source| source.label() == tag) {
                    text.push_str(&format!("[^{prefix}{}]", i + 1));
                } else {
                    text.push_str(&format!("[Unresolved citation {tag}]"));
                }
            }
        }
    }
    for (index, source) in sources.into_iter().enumerate() {
        let note = source_note(
            source,
            &source.location(),
            source.quote_ocr_notice().as_deref(),
        );
        text.push_str(&format!("\n\n[^{prefix}{}]: {note}", index + 1));
        for line in source.quote().lines() {
            text.push_str(&format!("\n    > {line}"));
        }
    }
    text
}

impl NativeApp {
    pub(super) fn append_answer(
        &mut self,
        id: Option<&str>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(answer) = find_selected_answer(&self.messages, id).filter(|m| {
            m.role == "assistant" && !m.streaming && !m.error && !self.research.private
        }) else {
            return;
        };
        let section = answer_section(answer, &self.inputs.report.read(cx).value());
        self.append_report(&section, window, cx);
    }

    pub(super) fn append_report(
        &mut self,
        addition: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.research.private || addition.is_empty() {
            return;
        }
        let mut draft = self.inputs.report.read(cx).value().to_string();
        if !draft.is_empty() {
            draft.push_str("\n\n---\n\n");
        }
        if draft.len().saturating_add(addition.len()) > MAX_REPORT_BYTES {
            self.notify(
                "Save a copy and start another report. This addition would exceed 1 MiB.",
                yellow(),
                cx,
            );
            return;
        }
        draft.push_str(addition);
        self.inputs
            .report
            .update(cx, |editor, cx| editor.replace_all(draft, window, cx));
        self.choose_panel(Panel::Report, cx);
    }

    fn open_report(&mut self, cx: &mut Context<Self>) {
        if self.research.private || !self.inputs.report.read(cx).value().is_empty() {
            self.notify(
                "Save and clear your draft before opening another report.",
                yellow(),
                cx,
            );
            return;
        }
        let prompt = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Open report".into()),
        });
        let handle = self.window_handle;
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let Some(path) = prompt
                    .await
                    .ok()
                    .and_then(Result::ok)
                    .flatten()
                    .and_then(|paths| paths.into_iter().next())
                else {
                    return;
                };
                let result = smol::unblock(move || open_markdown(&path)).await;
                let _ = cx.update_window(handle, |_, window, cx| {
                    let _ = this.update(cx, |app, cx| {
                        if app.research.private || !app.right_open || app.panel != Panel::Report {
                            return;
                        }
                        if !app.inputs.report.read(cx).value().is_empty() {
                            app.notify("The draft changed. Your edits are safe.", yellow(), cx);
                            return;
                        }
                        match result {
                            Ok(text) => app
                                .inputs
                                .report
                                .update(cx, |editor, cx| editor.set_value(text, window, cx)),
                            Err(reason) => app.notify(reason, red(), cx),
                        }
                    });
                });
            },
        )
        .detach();
    }

    fn clear_report(&self, window: &mut Window, cx: &mut Context<Self>) {
        let editor = self.inputs.report.clone();
        window.open_alert_dialog(cx, move |dialog, _, _| {
            let editor = editor.clone();
            dialog
                .title("Clear the report draft?")
                .description(
                    "Unsaved edits will be lost. Saved copies and original chats stay unchanged.",
                )
                .confirm()
                .ok_text("Clear draft")
                .cancel_text("Cancel")
                .on_ok(move |_, window, cx| {
                    editor.update(cx, |editor, cx| editor.set_value("", window, cx));
                    true
                })
        });
    }

    pub(super) fn render_report(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        if self.research.private {
            return div()
                .text_color(muted())
                .child("Leave private chat to access the shared report draft.");
        }
        div().flex().flex_col().gap_3()
            .child(div().text_size(px(16.)).child("Markdown draft"))
            .child(div().text_size(px(12.)).text_color(muted()).child(
                "Add answers and cited quotes across chats. The draft stays in memory until you save a copy. Closing Cephalon discards it."))
            .child(div().flex().flex_wrap().gap_1()
                .child(Button::new("report-save").primary().compact().label("Save as…")
                    .on_click(cx.listener(|app, _, _, cx| {
                        let text = app.inputs.report.read(cx).value();
                        if text.trim().is_empty() {
                            app.notify("Add text to the report first.", yellow(), cx);
                        } else {
                            app.save_export(text.to_string(), "Research report.md", cx);
                        }
                    })))
                .child(Button::new("report-open").secondary().compact().label("Open…")
                    .tooltip("Open a UTF-8 Markdown or text file up to 1 MiB in an empty draft")
                    .on_click(cx.listener(|app, _, _, cx| app.open_report(cx))))
                .child(Button::new("report-clear").compact().ghost().label("Clear draft")
                    .on_click(cx.listener(|app, _, window, cx| app.clear_report(window, cx)))))
            .child(div().id("report-editor").child(Textarea::new(&self.inputs.report)
                .aria_label("Editable Markdown report")
                .h(px(if self.layout == LayoutMode::Narrow { 270. } else { 440. }))))
            .child(div().text_size(px(12.)).text_color(muted()).child(
                "Review the citations after editing. Save under a new name to keep previous versions."))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_warning_stays_in_its_own_ocr_footnote_and_out_of_native_quotes() {
        let source = |id: &str, kind: &str| SourceChunk {
            source_id: Some(id.into()),
            doc_name: id.into(),
            page_number: Some(2),
            block_type: Some(kind.into()),
            evidence_text: Some("5 ± 2 × 10⁻³".into()),
            provenance: json!({"ocr_regions":[{"page_number":2, "confidence":0.23}]}),
            ..Default::default()
        };
        let answer = ChatMessage::from(&crate::api::StoredMessage {
            role: "assistant".into(),
            content: "Results [[src:S1]] [[src:S2]]".into(),
            sources: vec![
                source("S1", "paragraph"),
                source("S2", "ocr"),
                source("S3", "ocr"),
            ],
            ..Default::default()
        });
        let report = answer_section(&answer, "");
        assert_eq!(
            report
                .matches("Check numbers, signs, exponents and units")
                .count(),
            1
        );
        assert!(report.contains("[^cephalon1-1]: S1 · p. 2\n    > 5 ± 2 × 10⁻³"));
        assert!(report.contains("[^cephalon1-2]: S2 · p. 2 · Some lines have low OCR confidence."));
        assert!(!report.contains("S3"));
        assert!(answer.cited_ocr_notice().unwrap().starts_with("OCR in S2."));
    }

    #[test]
    fn answers_keep_independent_footnotes_and_flag_missing_citations() {
        let answer = ChatMessage::from(&crate::api::StoredMessage {
            content: "<think>hidden</think>Estimate [[src:S1]] [[src:S99]]".into(),
            sources: vec![SourceChunk {
                source_id: Some("S1".into()),
                doc_name: "Experiment".into(),
                page_number: Some(8),
                evidence_text: Some("Measured 9.2 μm.\nAt 20 °C.".into()),
                ..Default::default()
            }],
            ..Default::default()
        });
        let a = answer_section(&answer, "");
        let b = answer_section(&answer, &a);
        assert!(a.starts_with("Estimate [^cephalon1-1] [Unresolved citation S99]"));
        assert!(a.contains(
            "[^cephalon1-1]: Experiment · p. 8\n    > Measured 9.2 μm.\n    > At 20 °C."
        ));
        assert!(!b.contains("[^cephalon1-1]"));
        assert!(!b.contains("hidden"));
        assert!(!answer_section(&answer, "[^Cephalon2-1]").contains("[^cephalon2-1]"));
    }
}
