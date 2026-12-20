//! Native GPUI view rendering for this part of the workbench.

use super::*;

impl NativeApp {
    pub(super) fn reindex_button(&self, id: &str, cx: &mut Context<Self>) -> Button {
        let id = id.to_owned();
        Button::new("reindex-document")
            .label("Reindex")
            .secondary()
            .compact()
            .on_click(cx.listener(move |app, _, _, cx| app.reindex_document(id.clone(), cx)))
    }

    pub(super) fn render_document(&mut self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let document = self
            .selected_document
            .as_ref()
            .and_then(|id| self.data.document(id));
        let Some(document) = document else {
            return div()
                .p_3()
                .text_color(muted())
                .child("Select a document from the library to inspect it.");
        };
        let mut tags = div().flex().flex_wrap().gap_1();
        for tag in &document.tags {
            let target = tag.clone();
            let tag_value = tag.clone();
            tags = tags.child(
                div()
                    .flex()
                    .items_center()
                    .child(
                        Button::new(format!("tag-{tag}"))
                            .label(format!("#{tag}"))
                            .compact()
                            .secondary()
                            .tooltip("Search this collection")
                            .on_click(cx.listener(move |app, _, _, cx| {
                                app.set_scope(Scope::Collection(target.clone()), cx)
                            })),
                    )
                    .child(
                        Button::new(format!("remove-tag-{tag}"))
                            .icon(gpui_kit::assets::IconName::X)
                            .ghost()
                            .compact()
                            .tooltip(format!("Remove #{tag}"))
                            .accessibility_label(format!("Remove #{tag}"))
                            .on_click(cx.listener(move |app, _, _, cx| {
                                app.remove_tag(tag_value.clone(), cx)
                            })),
                    ),
            );
        }
        let mut chunk_preview = div().flex().flex_col().gap_1();
        for (index, chunk) in document.chunk_preview.iter().enumerate() {
            chunk_preview = chunk_preview.child(render_chunk_preview(index, chunk));
        }
        let document_id = document.id.clone();
        let document_path = document.path.clone();
        let scope_id = document.id.clone();
        let selected = self.research.selected.contains(&scope_id);
        let compare_id = scope_id.clone();
        let compare = self.research.selected.len() == 1 && !selected;
        let duplicates = self
            .data
            .documents
            .iter()
            .filter(|d| {
                d.id != document.id
                    && d.content_hash.is_some()
                    && d.content_hash == document.content_hash
            })
            .map(|d| d.name.as_str())
            .collect::<Vec<_>>();
        div()
            .flex()
            .flex_col()
            .gap_2()
            .flex_1()
            .child(
                div()
                    .text_size(px(18.))
                    .text_color(text())
                    .child(document.name.clone()),
            )
            .child(div().flex().flex_wrap().gap_1()
                .child(Button::new("scope-document").primary().label(if selected {"Remove from selection"} else {"Select for questions"})
                    .disabled(!selected && !document.current())
                    .on_click(cx.listener(move|app,_,_,cx|{app.research.toggle(scope_id.clone());cx.notify();})))
                .when(compare && document.current(),|row|row.child(Button::new("compare-document").secondary().label("Compare with selection")
                    .on_click(cx.listener(move|app,_,window,cx|{
                        app.research.toggle(compare_id.clone());
                        if app.input_text(InputTarget::Composer,cx).trim().is_empty() {
                            app.set_input_text(InputTarget::Composer,"Compare the two selected documents. Cite both sources and identify any gaps or disagreements.",cx);
                        }
                        app.inputs.composer.read(cx).focus_handle(cx).focus(window,cx);
                        cx.notify();
                    })))))
            .when(!duplicates.is_empty(),|panel|panel.child(div().text_color(yellow()).child(format!("Identical contents · {}",duplicates.join(", ")))))
            .when(document.note_count() > 0, |panel| panel.child(self.extraction_notes(document, cx)))
            .when_some(document.content_hash.clone(),|panel,hash|panel.child(detail_line("Revision",&clamp_text(&hash,14),muted())))
            .child(detail_line(
                "Status",
                &document.status,
                if document.current() && document.note_count() > 0 { yellow() } else { status_color(&document.status) },
            ))
            .child(detail_line("Path", &document.path, muted()))
            .child(detail_line(
                "Type",
                document.kind.as_deref().unwrap_or("file"),
                muted(),
            ))
            .child(detail_line("Chunks", &document.chunks.to_string(), text()))
            .child(detail_line(
                "Size",
                &document
                    .size_bytes
                    .map(format_bytes)
                    .unwrap_or_else(|| "Unknown".into()),
                muted(),
            ))
            .child(detail_line(
                "Modified",
                &document
                    .modified_at
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "Unknown".into()),
                muted(),
            ))
            .child(detail_line(
                "Last indexed",
                &document
                    .last_indexed_at
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "Unknown".into()),
                muted(),
            ))
            .child(detail_line(
                "Extraction",
                &document.extraction_mode.as_deref().map(humanize_key).unwrap_or_else(|| "Unknown".into()),
                muted(),
            ))
            .child(detail_line(
                "Embedding",
                &document
                    .embedding_model_id
                    .clone()
                    .unwrap_or_else(|| "Unknown".into()),
                muted(),
            ))
            .child(if document.stale_embedding {
                div()
                    .text_color(yellow())
                    .child("The index is outdated. Reindex to include this document.")
            } else if document.current() && document.note_count() > 0 {
                div().text_color(yellow()).child("Only extracted text is searchable. Review the notes above.")
            } else if document.current() {
                div().text_color(green()).child("Index is current.")
            } else {div().text_color(yellow()).child("Not available for retrieval yet.")
            })
            .child(if let Some(error) = document.last_error.clone() {
                div().p_2().bg(panel_3()).text_color(red()).child(error)
            } else {
                div()
            })
            .child(if !document.stale_reasons.is_empty() {
                disclosure_value(
                    "Stale / reindex reasons",
                    &Value::Array(document.stale_reasons.clone()),
                )
            } else {
                div()
            })
            .child(if !document.chunk_preview.is_empty() {
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .text_size(px(12.))
                            .text_color(muted())
                            .child("Chunk preview"),
                    )
                    .child(chunk_preview)
            } else {
                div()
            })
            .child(div().text_size(px(12.)).text_color(muted()).child("Tags"))
            .child(tags)
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_1()
                    .child(Input::new(&self.inputs.get(InputTarget::Tag)).id("new-tag"))
                    .child(
                        Button::new("add-tag")
                            .label("Add")
                            .secondary()
                            .on_click(cx.listener(|this, _, _, cx| this.add_tag(cx))),
                    ),
            )
            .child(Input::new(&self.inputs.get(InputTarget::RenameDocument)).id("rename-document"))
            .child(
                div()
                    .flex()
                    .gap_1().flex_wrap()
                    .child(
                        Button::new("open-document")
                            .label("Open")
                            .secondary()
                            .on_click(cx.listener({
                                let path = document_path.clone();
                                move |this, _, _, cx| {
                                    this.open_document_path(path.clone(), false, cx)
                                }
                            })),
                    )
                    .child(
                        Button::new("reveal-document")
                            .label("Reveal")
                            .secondary()
                            .on_click(cx.listener({
                                let path = document_path.clone();
                                move |this, _, _, cx| {
                                    this.open_document_path(path.clone(), true, cx)
                                }
                            })),
                    )
                    .child(
                        Button::new("save-document-name")
                            .label("Save name")
                            .secondary()
                            .on_click(cx.listener(|this, _, _, cx| this.rename_document(cx))),
                    )
                    .when(document.parse_warnings.is_empty(), |row| row.child(self.reindex_button(&document_id, cx)))
                    .child(
                        Button::new("delete-document")
                            .label("Delete")
                            .secondary()
                            .on_click({
                                let id = document_id.clone();
                                let name = document.name.clone();
                                cx.listener(move |this, _, window, cx| {
                                    this.ask_delete_document(id.clone(), name.clone(), window, cx)
                                })
                            }),
                    ),
            )
    }
}
