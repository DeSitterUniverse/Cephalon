//! Exports are prepared locally, previewed and then explicitly copied or saved.
//! Creating a file is exclusive so choosing an existing note cannot overwrite it.
use super::*;
use std::io::Write;
use std::path::Path;
mod bibliography;

#[derive(Copy, Clone, Default, Eq, PartialEq)]
enum Format {
    #[default]
    Markdown,
    Bibliography,
    BibTeX,
    Csv,
}

#[derive(Default)]
pub(super) struct Outputs {
    format: Format,
    preview: String,
    rating: Option<&'static str>,
    expected: Option<String>,
    submitting: bool,
    saved: bool,
    pub(super) storage: Option<Value>,
}

impl ChatMessage {
    // The live stream can include uncited candidates. Saved history normally
    // only contains cited passages. Apply the same rule to both exports.
    pub(super) fn cited_sources(&self) -> Vec<&SourceChunk> {
        let citations = self
            .support
            .as_ref()
            .and_then(|support| support["accounting"]["valid_source_ids"].as_array())
            .map(|ids| {
                ids.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect::<std::collections::HashSet<_>>()
            })
            .unwrap_or_else(|| {
                markdown::split_citations(&self.content)
                    .into_iter()
                    .filter_map(|fragment| {
                        if let markdown::InlineFragment::Citation(id) = fragment {
                            Some(id)
                        } else {
                            None
                        }
                    })
                    .collect()
            });
        self.sources
            .iter()
            .filter(|source| citations.contains(&source.label()))
            .collect()
    }
}

fn csv_field(text: &str) -> String {
    let escape = if text.trim_start().starts_with(['=', '+', '-', '@']) {
        "'"
    } else {
        ""
    };
    format!("\"{escape}{}\"", text.replace('"', "\"\""))
}

fn render_export(answer: &ChatMessage, format: Format) -> String {
    if format == Format::BibTeX {
        return bibliography::bibtex(answer);
    }
    if format == Format::Csv {
        let mut csv = String::from("Citation,Document,Location,Version,Quote\r\n");
        for source in &answer.sources {
            let fields = [
                source.label(),
                source.doc_name.clone(),
                source.location(),
                source.document_version.clone().unwrap_or_default(),
                source.quote().to_owned(),
            ];
            csv.push_str(&fields.map(|s| csv_field(&s)).join(","));
            csv.push_str("\r\n");
        }
        return csv;
    }
    let mut out = String::new();
    if format == Format::Markdown {
        if let Some(notice) = answer.cited_ocr_notice() {
            out.push_str(&format!("{notice}\n\n"));
        }
        out.push_str(&format!("{}\n\n", visible_answer(&answer.content)));
    }
    if !answer.sources.is_empty() {
        out.push_str("## Sources\n\n");
        for source in &answer.sources {
            let location = source.location();
            out.push_str(&format!("- [{}] {}", source.label(), source.doc_name));
            if !location.is_empty() {
                out.push_str(&format!(" · {location}"));
            }
            if let Some(version) = &source.document_version {
                out.push_str(&format!(" · Revision {}", clamp_text(version, 12)));
            }
            if matches!(
                source.version_status.as_deref(),
                Some("changed" | "unavailable")
            ) {
                out.push_str(" · Archived evidence");
            }
            out.push('\n');
        }
    }
    out
}

pub(super) fn save_new(path: &Path, content: &str) -> std::io::Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(content.as_bytes())?;
    file.flush()?;
    file.sync_all()
}

impl NativeApp {
    pub(super) fn preview_answer(&mut self, id: Option<String>, cx: &mut Context<Self>) {
        self.selected_answer_id = id;
        self.outputs = Outputs {
            storage: self.outputs.storage.take(),
            ..Default::default()
        };
        self.set_input_text(InputTarget::Correction, "", cx);
        self.prepare_export(Format::Markdown, cx);
        self.choose_panel(Panel::Export, cx);
    }

    fn prepare_export(&mut self, format: Format, cx: &mut Context<Self>) {
        self.outputs.format = format;
        self.outputs.preview = self
            .selected_answer()
            .map(|a| render_export(a, format))
            .unwrap_or_default();
        cx.notify();
    }

    pub(super) fn save_export(
        &self,
        content: String,
        filename: &'static str,
        cx: &mut Context<Self>,
    ) {
        let receiver = cx.prompt_for_new_path(Path::new("."), Some(filename));
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let Some(path) = receiver.await.ok().and_then(Result::ok).flatten() else {
                    return;
                };
                let result = smol::unblock(move || save_new(&path, &content)).await;
                let _ = this.update(cx, |app, cx| match result {
                    Ok(()) => app.notify("Export saved.", green(), cx),
                    Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => app.notify(
                        "That file exists. Choose a new name to keep both copies.",
                        yellow(),
                        cx,
                    ),
                    Err(err) => app.notify(err.to_string(), red(), cx),
                });
            },
        )
        .detach();
    }

    fn submit_feedback(&mut self, cx: &mut Context<Self>) {
        if self.research.private || self.outputs.submitting || self.outputs.saved {
            return;
        }
        let Some(id) = self.selected_answer_id.clone() else {
            return;
        };
        let Some(rating) = self.outputs.rating else {
            return;
        };
        let Some(index) = self
            .messages
            .iter()
            .position(|m| m.id.as_ref() == Some(&id) && !m.streaming)
        else {
            return;
        };
        let question = self
            .outputs
            .expected
            .as_ref()
            .and_then(|_| {
                self.messages[..index]
                    .iter()
                    .rev()
                    .find(|m| m.role == "user")
            })
            .map(|m| m.content.clone());
        let correction = self.input_text(InputTarget::Correction, cx);
        let body = json!({
            "message_id":id,"feedback_value":rating,"failure_reason":(rating!="helpful").then_some(rating),
            "correction_text":(!correction.trim().is_empty()).then_some(correction.trim()),
            "expected_doc_id":self.outputs.expected,"question":question,
        });
        self.outputs.submitting = true;
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.feedback(body)).await;
                let _ = this.update(cx, |app, cx| {
                    if app.selected_answer_id.as_ref() != Some(&id) {
                        return;
                    }
                    app.outputs.submitting = false;
                    match result {
                        Ok(_) => {
                            app.outputs.saved = true;
                            app.notify("Feedback saved locally.", green(), cx);
                        }
                        Err(err) => app.notify(err.to_string(), red(), cx),
                    }
                });
            },
        )
        .detach();
        cx.notify();
    }

    pub(super) fn render_export_panel(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let mut panel = div().flex().flex_col().gap_3();
        let Some(answer) = self
            .selected_answer()
            .filter(|m| m.id == self.selected_answer_id && !m.streaming)
        else {
            return panel.child("Select a completed answer.");
        };
        let outputs = &self.outputs;
        if self.research.private {
            panel = panel.child(div().text_color(yellow()).child(
                "Private chat. Exported copies remain on disk or the clipboard. Feedback is off.",
            ));
        } else if outputs.saved {
            panel = panel.child(div().text_color(green()).child("Feedback saved locally."));
        } else {
            let mut options = div().flex().flex_wrap().gap_1();
            for (value, label) in [
                ("helpful", "Helpful"),
                ("wrong_source", "Wrong source"),
                ("incorrect", "Incorrect"),
                ("incomplete", "Incomplete"),
            ] {
                let active = outputs.rating == Some(value);
                options = options.child(
                    Button::new(format!("rate-{value}"))
                        .label(label)
                        .compact()
                        .aria_selected(active)
                        .with_variant(if active {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Secondary
                        })
                        .on_click(cx.listener(move |app, _, _, cx| {
                            app.outputs.rating = Some(value);
                            cx.notify();
                        })),
                );
            }
            panel = panel
                .child(div().text_size(px(15.)).child("How useful was the answer?"))
                .child(options);
            if outputs.rating.is_some() {
                panel=panel.child(Input::new(&self.inputs.get(InputTarget::Correction)).id("feedback-correction"))
                    .child(div().text_size(px(12.)).text_color(muted()).child("Save this rating and optional correction with the message ID on this device."));
                if let Some(doc) = self
                    .data
                    .documents
                    .iter()
                    .find(|d| self.selected_document.as_ref() == Some(&d.id))
                {
                    let id = doc.id.clone();
                    let checked = outputs.expected.as_ref() == Some(&id);
                    panel = panel
                        .child(
                            Button::new("feedback-case")
                                .compact()
                                .secondary()
                                .aria_selected(checked)
                                .icon(if checked {
                                    gpui_kit::assets::IconName::SquareCheck
                                } else {
                                    gpui_kit::assets::IconName::Square
                                })
                                .label("Also save a test case")
                                .on_click(cx.listener(move |app, _, _, cx| {
                                    app.outputs.expected = (!checked).then(|| id.clone());
                                    cx.notify();
                                })),
                        )
                        .child(div().text_size(px(12.)).text_color(muted()).child(format!(
                            "Includes this question and expected document {}",
                            doc.name
                        )));
                }
                panel = panel.child(
                    Button::new("submit-feedback")
                        .primary()
                        .label("Save feedback locally")
                        .disabled(outputs.submitting)
                        .on_click(cx.listener(|app, _, _, cx| app.submit_feedback(cx))),
                );
            }
        }
        let mut formats = div().flex().flex_wrap().gap_1();
        for (format, label) in [
            (Format::Markdown, "Markdown"),
            (Format::Bibliography, "Sources"),
            (Format::BibTeX, "BibTeX"),
            (Format::Csv, "CSV"),
        ] {
            formats = formats.child(
                Button::new(format!("export-{label}"))
                    .label(label)
                    .compact()
                    .aria_selected(outputs.format == format)
                    .disabled(answer.sources.is_empty() && format != Format::Markdown)
                    .with_variant(if outputs.format == format {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .on_click(cx.listener(move |app, _, _, cx| app.prepare_export(format, cx))),
            );
        }
        panel
            .child(
                div()
                    .pt_2()
                    .border_t_1()
                    .border_color(line())
                    .child("Export preview"),
            )
            .child(formats)
            .when(outputs.format == Format::BibTeX, |panel| panel.child(div().text_size(px(12.)).text_color(muted()).child(
                if outputs.preview.is_empty() {
                    "No cited documents available to export."
                } else {
                    "Import this .bib file into Zotero. Entries use library titles and cited locations. Check publication details before citing."
                }
            )))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_1()
                    .when(!self.research.private && outputs.format == Format::Markdown, |row| {
                        let answer_id = answer.id.clone();
                        row.child(Button::new("edit-report")
                            .label("Add to report")
                            .primary()
                            .on_click(cx.listener(move |app, _, window, cx| {
                                app.append_answer(answer_id.as_deref(), window, cx);
                            })))
                    })
                    .child(
                        Button::new("copy-export")
                            .label("Copy")
                            .secondary()
                            .disabled(outputs.preview.is_empty())
                            .on_click(cx.listener(|app, _, _, cx| {
                                cx.write_to_clipboard(gpui_kit::ClipboardItem::new_string(
                                    app.outputs.preview.clone(),
                                ));
                                app.notify("Copied preview.", green(), cx);
                            })),
                    )
                    .child(
                        Button::new("save-export")
                            .label("Save as…")
                            .secondary()
                            .disabled(outputs.preview.is_empty())
                            .on_click(cx.listener(|app, _, _, cx| {
                                let filename = match app.outputs.format {
                                    Format::Markdown => "Cephalon answer.md",
                                    Format::Bibliography => "Sources.md",
                                    Format::BibTeX => "Sources.bib",
                                    Format::Csv => "Evidence.csv",
                                };
                                app.save_export(app.outputs.preview.clone(), filename, cx);
                            })),
                    ),
            )
            .when(outputs.format == Format::Markdown, |panel| panel.child(div().text_color(muted()).text_size(px(12.)).child(
                "Review before saving. For Obsidian, choose a new Markdown file inside your vault.",
            )))
            .child(
                div()
                    .p_3()
                    .bg(panel_2())
                    .rounded_lg()
                    .text_color(text())
                    .text_size(px(13.))
                    .child(outputs.preview.clone()),
            )
    }

    pub(super) fn inspect_storage(&self, cx: &mut Context<Self>) {
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.storage_counts()).await;
                let _ = this.update(cx, |app, cx| match result {
                    Ok(counts) => {
                        app.outputs.storage = Some(counts);
                        cx.notify();
                    }
                    Err(err) => app.notify(err.to_string(), red(), cx),
                });
            },
        )
        .detach();
    }

    pub(super) fn storage_summary(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let mut panel=div().flex().flex_col().gap_1().rounded_lg().p_3().bg(panel_2())
            .child("Local storage")
            .child(div().text_size(px(12.)).text_color(muted()).child("Archiving hides a chat. Permanently deleting removes saved messages. Private chats skip history, conversation memory and traces."))
            .child(Button::new("storage-counts").secondary().label("Inspect saved records").on_click(cx.listener(|app,_,_,cx|app.inspect_storage(cx))));
        if let Some(map) = self.outputs.storage.as_ref().and_then(Value::as_object) {
            for (table, count) in map {
                panel = panel.child(detail_line(
                    &humanize_key(table),
                    &count.to_string(),
                    text(),
                ));
            }
        }
        panel
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn csv_cannot_execute_a_cell_formula_and_keeps_quotes() {
        assert_eq!(csv_field("  =FORMULA"), "\"'  =FORMULA\"");
        assert_eq!(csv_field("A\"B"), "\"A\"\"B\"");
    }
    #[test]
    fn markdown_export_excludes_hidden_thinking_and_preserves_citations() {
        let answer = ChatMessage::from(&crate::api::StoredMessage {
            content: "<think>hidden</think>Visible [S2]".into(),
            sources: vec![SourceChunk {
                source_id: Some("S2".into()),
                doc_name: "Study".into(),
                page_number: Some(4),
                ..Default::default()
            }],
            ..Default::default()
        });
        let markdown = render_export(&answer, Format::Markdown);
        assert!(!markdown.contains("hidden"));
        assert!(markdown.contains("[S2] Study · p. 4"));
    }
}
