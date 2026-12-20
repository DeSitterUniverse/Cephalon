//! The library indexes a compact set of visible rows on a filter or document
//! change. Only rows in the viewport construct GPUI controls.
use super::*;
use gpui_kit::assets::IconName;
use gpui_kit::uniform_list;

#[derive(Default)]
pub(super) struct LibraryRows {
    indices: Vec<usize>,
    dirty: bool,
    filter: String,
    search: String,
}

impl LibraryRows {
    pub(super) fn invalidate(&mut self) {
        self.dirty = true;
    }

    fn filter(&mut self, docs: &[Document], filter: &str, search: String) {
        if !self.dirty && self.filter == filter && self.search == search {
            return;
        }
        self.filter = filter.into();
        self.search = search;
        self.dirty = false;
        let query = self.search.trim().to_lowercase();
        self.indices.clear();
        self.indices
            .extend(docs.iter().enumerate().filter_map(|(i, doc)| {
                let status = match filter {
                    "all" => true,
                    "ready" => doc.current(),
                    "notes" => doc.note_count() > 0,
                    "stale" => doc.stale_embedding,
                    "error" => matches!(doc.status.as_str(), "failed" | "error"),
                    _ => false,
                };
                let matched = query.is_empty()
                    || doc.name.to_lowercase().contains(&query)
                    || doc.path.to_lowercase().contains(&query)
                    || doc
                        .tags
                        .iter()
                        .any(|tag| tag.to_lowercase().contains(query.trim_start_matches('#')));
                (status && matched).then_some(i)
            }));
    }
}

impl NativeApp {
    pub(super) fn invalidate_document_views(&mut self) {
        self.rows.invalidate();
        self.data.document_index.take();
    }

    fn document_row(&self, row: usize, cx: &mut Context<Self>) -> gpui_kit::Div {
        let Some(doc) = self
            .rows
            .indices
            .get(row)
            .and_then(|&index| self.data.documents.get(index))
        else {
            return div();
        };
        let id = doc.id.clone();
        let scope_id = id.clone();
        let selected = self.research.selected.contains(&id);
        let focused = self.selected_document.as_deref() == Some(&id)
            && self.right_open
            && self.panel == Panel::Document;
        let status = if doc.stale_embedding {
            "Outdated"
        } else if doc.current() {
            "Ready"
        } else {
            &doc.status
        };
        let status = if doc.note_count() > 0 {
            format!("{status} · {}", doc.note_summary())
        } else {
            status.to_owned()
        };
        let mut subtitle = format!("{status} · {} chunks", doc.chunks);
        if let Some(tag) = doc.tags.first() {
            subtitle.push_str(&format!(" · #{tag}"));
        }
        let pick = if selected {
            "Remove from selection"
        } else {
            "Select for a question"
        };
        div().h(px(68.)).w_full().pb_1().child(
            div()
                .h_full()
                .w_full()
                .flex()
                .gap_1()
                .px_1()
                .items_center()
                .rounded_lg()
                .bg(if focused || selected {
                    panel_3()
                } else {
                    panel_2()
                })
                .border_1()
                .border_color(if focused { orange() } else { line() })
                .child(
                    Button::new(format!("select-{scope_id}"))
                        .icon(if selected {
                            IconName::SquareCheck
                        } else {
                            IconName::Square
                        })
                        .ghost()
                        .compact()
                        .aria_selected(selected)
                        .disabled(!selected && !doc.current())
                        .accessibility_label(format!("{pick} · {}", doc.name))
                        .tooltip(if selected || doc.current() {
                            pick
                        } else {
                            "Index this document before selecting it"
                        })
                        .on_click(cx.listener(move |app, _, _, cx| {
                            app.research.toggle(scope_id.clone());
                            cx.notify();
                        })),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .items_start()
                        .overflow_hidden()
                        .child(
                            Button::new(format!("library-{id}"))
                                .compact()
                                .ghost()
                                .accessibility_label(format!("Inspect {} · {status}", doc.name))
                                .label(clamp_text(&doc.name, 24))
                                .tooltip(format!("{}\n{}\n{status}", doc.name, doc.path))
                                .on_click(cx.listener(move |app, _, _, cx| {
                                    app.select_document(id.clone(), cx)
                                })),
                        )
                        .child(
                            div()
                                .pl_2()
                                .w_full()
                                .truncate()
                                .text_size(px(12.))
                                .text_color(
                                    if doc.stale_embedding
                                        || (doc.current() && doc.note_count() > 0)
                                    {
                                        yellow()
                                    } else if doc.current() {
                                        muted()
                                    } else {
                                        status_color(&doc.status)
                                    },
                                )
                                .child(subtitle),
                        ),
                ),
        )
    }

    pub(super) fn render_library(&mut self, width: f32, cx: &mut Context<Self>) -> gpui_kit::Div {
        let search = self.input_text(InputTarget::Search, cx);
        let has_query = !search.trim().is_empty();
        self.rows
            .filter(&self.data.documents, &self.status_filter, search);
        let count = self.rows.indices.len();
        let view = cx.entity();
        let selected = self.research.selected.len();
        let active = self.imports.active_count();
        let mut collections = div().flex().flex_wrap().gap_1();
        for (i, (tag, summary)) in self
            .data
            .index()
            .collections
            .iter()
            .filter(|(tag, _)| {
                !has_query
                    || tag.to_lowercase().contains(
                        self.rows
                            .search
                            .trim()
                            .trim_start_matches('#')
                            .to_lowercase()
                            .as_str(),
                    )
            })
            .take(3)
            .enumerate()
        {
            let scope = Scope::Collection(tag.clone());
            let active = self.research.scope == scope;
            collections = collections.child(
                Button::new(format!("collection-{i}"))
                    .label(format!("#{} · {}", clamp_text(tag, 12), summary.current))
                    .tooltip(format!("Search the {tag} collection"))
                    .compact()
                    .aria_selected(active)
                    .with_variant(if active {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .on_click(cx.listener(move |app, _, _, cx| app.set_scope(scope.clone(), cx))),
            );
        }
        let list = if count == 0 {
            let message = if self.data.documents.is_empty() {
                "Drop files here, or import a document or folder."
            } else if self.status_filter == "notes" && !has_query {
                "No files have extraction notes. Select All to see the library."
            } else {
                "No matching titles or tags."
            };
            div()
                .flex_1()
                .p_2()
                .text_color(muted())
                .child(message)
                .into_any_element()
        } else {
            uniform_list("library-scroll", count, move |range, _, cx| {
                view.update(cx, |app, cx| {
                    range
                        .map(|index| app.document_row(index, cx))
                        .collect::<Vec<_>>()
                })
            })
            .flex_1()
            .min_h_0()
            .w_full()
            .into_any_element()
        };
        div()
            .w(px(width))
            .flex_none()
            .h_full()
            .p_3()
            .flex()
            .flex_col()
            .gap_2()
            .bg(panel())
            .border_r_1()
            .border_color(line())
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(div().text_size(px(16.)).child(format!("Library · {count}")))
                    .child(
                        Button::new("close-library")
                            .icon(IconName::X)
                            .ghost()
                            .compact()
                            .accessibility_label("Close library")
                            .tooltip("Close library")
                            .on_click(cx.listener(|app, _, _, cx| {
                                app.left_open = false;
                                cx.notify();
                            })),
                    ),
            )
            .child(Input::new(&self.inputs.get(InputTarget::Search)).id("library-search"))
            .when(!self.data.index().collections.is_empty(), |library| {
                library.child(collections)
            })
            .when(has_query, |panel| {
                panel.child(
                    Button::new("search-contents")
                        .label("Search document text")
                        .icon(IconName::TextSearch)
                        .secondary()
                        .on_click(cx.listener(|app, _, _, cx| app.search_text(cx))),
                )
            })
            .child(
                div().flex().flex_wrap().gap_1().children(
                    ["all", "ready", "stale", "error", "notes"]
                        .into_iter()
                        .filter(|&filter| {
                            filter != "notes"
                                || self.data.index().with_notes > 0
                                || self.status_filter == "notes"
                        })
                        .map(|filter| status_filter_button(filter, &self.status_filter, cx)),
                ),
            )
            .when(selected > 0, |panel| {
                panel.child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(format!("{selected} selected"))
                        .child(
                            Button::new("review-selection")
                                .compact()
                                .secondary()
                                .label("Review")
                                .on_click(cx.listener(|app, _, _, cx| {
                                    app.set_scope(Scope::Selected, cx);
                                    app.choose_panel(Panel::Reviews, cx);
                                })),
                        )
                        .child(
                            Button::new("clear-selection")
                                .compact()
                                .ghost()
                                .label("Clear")
                                .on_click(cx.listener(|app, _, _, cx| {
                                    app.research.clear_selection();
                                    cx.notify();
                                })),
                        ),
                )
            })
            .child(list)
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_1()
                    .child(
                        Button::new("import-file")
                            .label("Add files")
                            .icon(IconName::Plus)
                            .primary()
                            .on_click(
                                cx.listener(|app, _, _, cx| {
                                    app.select_and_ingest(false, false, cx)
                                }),
                            ),
                    )
                    .child(
                        Button::new("import-folder")
                            .label("Folder")
                            .icon(IconName::FolderOpen)
                            .secondary()
                            .on_click(
                                cx.listener(|app, _, _, cx| app.select_and_ingest(true, false, cx)),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_1()
                    .child(
                        Button::new("import-queue")
                            .compact()
                            .ghost()
                            .label(if active == 0 {
                                "Imports".to_owned()
                            } else {
                                format!("{active} active")
                            })
                            .on_click(
                                cx.listener(|app, _, _, cx| app.choose_panel(Panel::Imports, cx)),
                            ),
                    )
                    .child(
                        Button::new("import-text")
                            .compact()
                            .ghost()
                            .label("Force text")
                            .tooltip("Read a file with an unrecognized extension as plain text")
                            .on_click(
                                cx.listener(|app, _, _, cx| app.select_and_ingest(false, true, cx)),
                            ),
                    ),
            )
    }

    pub(super) fn render_nav(&self, compact: bool, cx: &mut Context<Self>) -> gpui_kit::Div {
        let mut nav = div()
            .w(px(if compact { 54. } else { 68. }))
            .h_full()
            .flex_none()
            .py_2()
            .flex()
            .flex_col()
            .items_center()
            .gap_1()
            .bg(panel_2())
            .border_r_1()
            .border_color(line());
        for (panel, icon, label) in [
            (Panel::History, IconName::MessagesSquare, "Chats"),
            (Panel::Document, IconName::FileText, "Document"),
            (Panel::Imports, IconName::Import, "Imports"),
            (Panel::Reviews, IconName::BookMarked, "Reviews"),
            (Panel::Report, IconName::NotebookPen, "Report"),
            (Panel::Sources, IconName::BookOpen, "Sources"),
            (Panel::Support, IconName::ShieldCheck, "Support"),
            (Panel::Trace, IconName::Layers, "Trace"),
            (Panel::Health, IconName::Activity, "Health"),
            (Panel::Evaluation, IconName::ChartColumn, "Eval"),
            (Panel::Settings, IconName::Settings, "Settings"),
        ] {
            if panel == Panel::Trace {
                nav = nav.child(div().my_1().h(px(1.)).w(px(30.)).bg(line()));
            }
            if panel == Panel::Settings {
                nav = nav.child(div().flex_1());
            }
            let active = self.right_open && self.panel == panel;
            nav = nav.child(
                Button::new(format!("nav-{}", label.to_ascii_lowercase()))
                    .icon(icon)
                    .tooltip(panel.title())
                    .accessibility_label(panel.title())
                    .aria_selected(active)
                    .with_variant(if active {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .on_click(cx.listener(move |app, _, _, cx| app.choose_panel(panel, cx))),
            );
        }
        nav
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn filters_include_unicode_tags_and_exclude_stale_ready_rows() {
        let mut rows = LibraryRows::default();
        let docs = [
            Document {
                name: "Article".into(),
                tags: vec!["Méthodes".into()],
                status: "ready".into(),
                chunks: 2,
                ..Default::default()
            },
            Document {
                name: "Outdated".into(),
                stale_embedding: true,
                status: "ready".into(),
                chunks: 2,
                ..Default::default()
            },
        ];
        rows.filter(&docs, "all", "#MÉTH".into());
        assert_eq!(rows.indices, [0]);
        rows.filter(&docs, "ready", String::new());
        assert_eq!(rows.indices, [0]);
        rows.filter(&docs, "stale", String::new());
        assert_eq!(rows.indices, [1]);
    }
}
