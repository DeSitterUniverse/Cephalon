//! The editor holds one shared Markdown document, separate from chat state.
//! Only unsaved edits go to recovery. Save as always creates a new file.
use super::*;
use gpui_kit::component::input::{Rope, Textarea};
use std::path::Path;

mod files;
mod recovery;
#[cfg(test)]
mod recovery_tests;

use recovery::Store;

const MAX_REPORT_BYTES: usize = 1_048_576;

enum Autosave {
    Ready,
    Recovered,
    Pending,
    Failed(&'static str),
}

pub(super) struct ReportState {
    _edits: Subscription,
    quit_flush: Option<Subscription>,
    store: Result<Arc<Store>, &'static str>,
    task: Option<gpui_kit::Task<()>>,
    revision: u64,
    // Rope snapshots share storage. Typing never serializes the whole report.
    saved: Rope,
    draft: Option<Rope>,
    autosave: Autosave,
}

impl ReportState {
    pub(super) fn new(
        editor: &Entity<TextareaState>,
        window: &Window,
        cx: &mut Context<NativeApp>,
    ) -> Self {
        let edits = cx.subscribe_in(editor, window, |app, editor, event: &InputEvent, _, cx| {
            if matches!(event, InputEvent::Change) && !app.research.private {
                let text = editor.read(cx).text();
                let draft =
                    (text.len() > 0 && text != &app.report_state.saved).then(|| text.clone());
                app.report_state.schedule(draft, cx);
            }
        });
        Self {
            _edits: edits,
            quit_flush: None,
            store: Err("Local recovery is off. Save a copy before closing."),
            task: None,
            revision: 0,
            saved: Rope::new(),
            draft: None,
            autosave: Autosave::Ready,
        }
    }

    fn advance(&mut self) {
        self.task = None;
        self.revision += 1;
    }

    fn schedule(&mut self, draft: Option<Rope>, cx: &mut Context<NativeApp>) {
        self.advance();
        self.draft = draft;
        cx.notify();
        if self
            .draft
            .as_ref()
            .is_some_and(|text| text.len() > MAX_REPORT_BYTES)
        {
            self.autosave = Autosave::Failed("Over 1 MiB. Shorten the report to resume saving.");
            return;
        }
        let Ok(store) = self.store.clone() else {
            self.autosave = Autosave::Ready;
            return;
        };
        self.autosave = Autosave::Pending;
        let revision = self.revision;
        let draft = self.draft.clone();
        let delay = cx.background_executor().timer(Duration::from_millis(400));
        self.task = Some(cx.spawn(async move |this, cx| {
            if draft.is_some() {
                delay.await;
            }
            let result =
                smol::unblock(move || store.update(revision, draft.map(|text| text.to_string())))
                    .await;
            let _ = this.update(cx, |app, cx| {
                if app.report_state.revision == revision {
                    app.report_state.autosave = match result {
                        Ok(()) => Autosave::Ready,
                        Err(reason) => Autosave::Failed(reason),
                    };
                    cx.notify();
                }
            });
        }));
    }

    // Close and explicit clear are barriers. A delayed write must not resurrect
    // a deleted draft or outrun the final edit when the window disappears.
    fn flush(&mut self, discard: bool) -> Result<(), &'static str> {
        self.advance();
        let draft = if discard { None } else { self.draft.as_ref() };
        if draft.is_some_and(|text| text.len() > MAX_REPORT_BYTES) {
            return Err("The report exceeds 1 MiB.");
        }
        match &self.store {
            Ok(store) => store.update(self.revision, draft.map(ToString::to_string)),
            Err(reason) if draft.is_some() => Err(reason),
            Err(_) => Ok(()),
        }
    }

    fn status(&self) -> (&'static str, gpui_kit::Rgba) {
        match self.autosave {
            Autosave::Failed(reason) => (reason, red()),
            _ if let Err(reason) = self.store => (reason, yellow()),
            Autosave::Recovered => ("Unsaved · Recovered from this device", yellow()),
            Autosave::Pending if self.draft.is_some() => ("Unsaved · Saving locally…", muted()),
            _ if self.draft.is_some() => ("Unsaved · Restores on restart", muted()),
            _ if self.saved.len() > 0 => ("No unsaved changes", green()),
            _ => ("Drafts autosave on this device.", muted()),
        }
    }
}

impl NativeApp {
    pub(super) fn report_unsaved(&self) -> bool {
        !self.research.private && self.report_state.draft.is_some()
    }

    pub(super) fn enable_report_recovery(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        // Test workspaces never implicitly open the user's data directory.
        if !cfg!(test) {
            self.restore_report(&crate::backend::default_data_dir(), window, cx);
        }

        let app = cx.weak_entity();
        window.on_window_should_close(cx, move |window, cx| {
            app.update(cx, |app, cx| app.can_close_report(window, cx))
                .unwrap_or(true)
        });
        self.report_state.quit_flush = Some(cx.on_app_quit(|app, _| {
            let _ = app.report_state.flush(false);
            async {}
        }));
    }

    pub(super) fn restore_report(
        &mut self,
        root: &Path,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match Store::open(root) {
            Ok((store, text)) => {
                self.report_state.store = Ok(Arc::new(store));
                if let Some(text) = text {
                    self.load_report(text, true, window, cx);
                }
            }
            Err(reason) => self.report_state.store = Err(reason),
        }
    }

    fn load_report(
        &mut self,
        text: String,
        recovered: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let text = self.inputs.report.update(cx, |editor, cx| {
            editor.set_value(text, window, cx);
            editor.text().clone()
        });
        let state = &mut self.report_state;
        state.advance();
        if recovered && text.len() > 0 {
            state.saved = Rope::new();
            state.draft = Some(text);
            state.autosave = Autosave::Recovered;
        } else {
            state.saved = text;
            state.draft = None;
            state.autosave = Autosave::Ready;
        }
        cx.notify();
    }

    fn can_close_report(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let Err(reason) = self.report_state.flush(false) else {
            return true;
        };
        self.report_state.autosave = Autosave::Failed(reason);
        cx.notify();
        if self.report_state.draft.is_none() {
            // A cleanup failure cannot endanger an already saved file.
            return true;
        }
        if window.has_active_dialog(cx) {
            return false;
        }
        let app = cx.weak_entity();
        window.open_alert_dialog(cx, move |dialog, _, _| {
            let app = app.clone();
            dialog
                .title("Close without saving report edits?")
                .description("Local recovery failed. Save a copy to keep your latest edits.")
                .confirm()
                .ok_text("Close anyway")
                .ok_variant(ButtonVariant::Danger)
                .cancel_text("Keep editing")
                .on_ok(move |_, window, cx| {
                    // The user declined recovery. An app-quit callback must not
                    // retry the rejected write after the close was confirmed.
                    let _ = app.update(cx, |app, _| app.report_state.quit_flush = None);
                    window.remove_window();
                    true
                })
        });
        false
    }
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

    fn clear_report(&self, window: &mut Window, cx: &mut Context<Self>) {
        let app = cx.weak_entity();
        window.open_alert_dialog(cx, move |dialog, _, _| {
            let app = app.clone();
            dialog
                .title("Clear the report draft?")
                .description("This removes the draft and its recovery copy. Saved files and chats stay unchanged.")
                .confirm()
                .ok_text("Clear draft")
                .ok_variant(ButtonVariant::Danger)
                .cancel_text("Keep draft")
                .on_ok(move |_, window, cx| {
                    let _ = app.update(cx, |app, cx| {
                        if app.research.private {
                            return;
                        }
                        match app.report_state.flush(true) {
                            Ok(()) => app.load_report(String::new(), false, window, cx),
                            Err(reason) => {
                                app.report_state.autosave = Autosave::Failed(reason);
                                app.notify("Could not remove the recovery file. Draft kept.", red(), cx);
                            }
                        }
                    });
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
        let (status, color) = self.report_state.status();
        let empty = self.inputs.report.read(cx).text().len() == 0;
        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(div().text_size(px(16.)).child("Markdown draft"))
            .child(
                div()
                    .id("report-status")
                    .text_size(px(12.))
                    .text_color(color)
                    .child(status),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_1()
                    .child(
                        Button::new("report-save")
                            .primary()
                            .compact()
                            .label("Save as…")
                            .disabled(empty)
                            .tooltip("Save a new Markdown file (Ctrl+S)")
                            .on_click(cx.listener(|app, _, _, cx| app.save_report(cx))),
                    )
                    .child(
                        Button::new("report-open")
                            .secondary()
                            .compact()
                            .label("Open…")
                            .tooltip("Open a UTF-8 Markdown or text file up to 1 MiB")
                            .on_click(cx.listener(|app, _, _, cx| app.open_report(cx))),
                    )
                    .child(
                        Button::new("report-clear")
                            .compact()
                            .ghost()
                            .label("Clear draft")
                            .disabled(empty)
                            .on_click(
                                cx.listener(|app, _, window, cx| app.clear_report(window, cx)),
                            ),
                    ),
            )
            .child(
                div().id("report-editor").child(
                    Textarea::new(&self.inputs.report)
                        .aria_label("Editable Markdown report")
                        .h(px(if self.layout == LayoutMode::Narrow {
                            270.
                        } else {
                            440.
                        })),
                ),
            )
            .child(
                div()
                    .text_size(px(12.))
                    .text_color(muted())
                    .child("Check citations before sharing. Saving creates a new file."),
            )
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
