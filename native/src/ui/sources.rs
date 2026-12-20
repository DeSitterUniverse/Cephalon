//! Citations resolve inside a single answer, including after history pagination.
//! A source excerpt is the saved evidence, never a replacement from today's index.
use super::*;
use gpui_kit::TestSupportExt;
mod preview;
mod spans;
use spans::{Origin, Passages};

pub(super) fn ocr_warning(id: impl Into<SharedString>, notice: String) -> impl IntoElement {
    div()
        .id(id.into())
        .test_support()
        .role(gpui_kit::Role::Status)
        .aria_label(notice.clone())
        .text_color(yellow())
        .text_size(px(13.))
        .whitespace_normal()
        .p_2()
        .child(notice)
}

#[derive(Default)]
pub(super) struct Evidence {
    answer_id: Option<String>,
    marker: Option<String>,
    passage: Option<usize>,
    diagnostics: bool,
    origin: Option<gpui_kit::ListOffset>,
    inspection: Option<Inspection>,
    preview: Option<preview::PagePreview>,
}

struct Inspection {
    context: String,
    marker: String,
    support_offset: gpui_kit::Point<gpui_kit::Pixels>,
}

impl Evidence {
    pub(super) fn persisted(&mut self, previous: &Option<String>, id: &str) {
        if self.answer_id.is_some() && self.answer_id == *previous {
            self.answer_id = Some(id.to_owned());
        }
    }

    fn current_index(&self, answer: &ChatMessage) -> Option<usize> {
        // The live stream includes candidates that are omitted on reload.
        // Never reuse the same array position to identify a compacted source.
        if self.answer_id == answer.id {
            if let Some(marker) = &self.marker {
                return answer
                    .sources
                    .iter()
                    .position(|source| source.label() == *marker);
            }
        }
        (!answer.sources.is_empty()).then_some(0)
    }
}

impl SourceChunk {
    pub(super) fn label(&self) -> String {
        self.source_id
            .clone()
            .unwrap_or_else(|| format!("S{}", self.rank))
    }

    pub(super) fn quote(&self) -> &str {
        self.evidence_text
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.snippet)
    }

    pub(super) fn location(&self) -> String {
        self.passage_location(&self.passages(None), false)
    }

    fn passage_location(&self, passages: &Passages<'_>, selected: bool) -> String {
        let mut parts = Vec::new();
        let item = passages.selected();
        if item.origin == Origin::Legacy {
            if let Some(page) = item.page {
                parts.push(match self.page_end.filter(|&end| end > page) {
                    Some(end) => format!("pp. {page}–{end}"),
                    None => format!("p. {page}"),
                });
            }
        } else if selected {
            if let Some(page) = item.page {
                parts.push(format!("p. {page}"));
            }
        } else {
            let pages = passages.pages();
            match pages.as_slice() {
                [] => {}
                [(page, _)] => parts.push(format!("p. {page}")),
                _ => parts.push(format!(
                    "pp. {}",
                    pages
                        .iter()
                        .map(|(p, _)| p.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                )),
            }
            if passages.items.iter().any(|item| item.warning().is_some()) {
                parts.push("Uncertain location".to_owned());
            }
        }
        // Section and table labels describe the retrieved chunk. Sibling
        // text, including text on a different page, may have a different heading.
        if !item.anchor || (!selected && passages.items.iter().any(|item| !item.anchor)) {
            return parts.join(" · ");
        }
        if !self.heading_path.is_empty() {
            parts.push(self.heading_path.join(" › "));
        } else if let Some(heading) = &self.section_heading {
            parts.push(heading.clone());
        }
        if let Some(sheet) = &self.sheet_name {
            parts.push(sheet.clone());
        }
        if let Some(title) = &self.table_title {
            parts.push(title.clone());
        }
        if !self.cell_refs.is_empty() {
            parts.push(self.cell_refs.join(", "));
        }
        parts.join(" · ")
    }

    fn version_state(&self, current: Option<&Document>) -> &'static str {
        if current.is_none() || self.version_status.as_deref() == Some("unavailable") {
            return "unavailable";
        }
        if self.version_status.as_deref() == Some("changed")
            || current.is_some_and(|doc| doc.stale_embedding)
            || self
                .document_version
                .as_ref()
                .zip(current.and_then(|doc| doc.content_hash.as_ref()))
                .is_some_and(|(saved, current)| saved != current)
        {
            return "changed";
        }
        if self
            .document_version
            .as_deref()
            .is_none_or(|version| version.trim().is_empty())
        {
            return "unknown";
        }
        // A parser change can move evidence without changing the file hash.
        // Indexes without a generation explicitly record null. An absent field
        // on a legacy citation provides no such guarantee.
        let saved_generation = match self.provenance.get("index_generation") {
            Some(Value::String(id)) if !id.trim().is_empty() => Some(id.as_str()),
            Some(Value::Null) => None,
            _ => return "unverified_index",
        };
        if saved_generation != current.and_then(|doc| doc.active_generation.as_deref()) {
            return "reindexed";
        }
        if self.version_status.as_deref() == Some("current")
            || current.is_some_and(|doc| doc.content_hash.is_some())
        {
            return "current";
        }
        "unknown"
    }
}

pub(super) fn citation_index(sources: &[SourceChunk], marker: &str) -> Option<usize> {
    let marker = marker.strip_prefix("src:").unwrap_or(marker);
    sources
        .iter()
        .position(|s| s.source_id.as_deref() == Some(marker))
        .or_else(|| sources.iter().position(|s| s.chunk_id == marker))
        .or_else(|| {
            sources
                .iter()
                .position(|s| s.source_id.is_none() && format!("S{}", s.rank) == marker)
        })
}

fn cell_description(cell: &Value) -> String {
    let reference = value_string(cell, &["cell_ref"]).unwrap_or_else(|| "Cell".into());
    let mut parts = vec![reference];
    if let Some(header) = value_string(cell, &["header", "header_ref"]) {
        parts.push(header);
    }
    let raw = value_string(cell, &["raw_value", "value"]).unwrap_or_else(|| "Empty".into());
    parts.push(raw.clone());
    if let Some(normalized) = value_string(cell, &["normalized_value"]).filter(|s| *s != raw) {
        parts.push(format!("Normalized {normalized}"));
    }
    if let Some(unit) = value_string(cell, &["unit"]) {
        parts.push(format!("Unit {unit}"));
    }
    if let Some(kind) = value_string(cell, &["value_type"]) {
        parts.push(humanize_key(&kind));
    }
    parts.join(" · ")
}

impl NativeApp {
    pub(super) fn open_source_citation(
        &mut self,
        citation: String,
        answer_id: Option<String>,
        cx: &mut Context<Self>,
    ) {
        self.follow_citation(citation, answer_id, None, cx);
    }

    pub(super) fn inspect_evidence(
        &mut self,
        citation: String,
        answer_id: Option<String>,
        context: String,
        cx: &mut Context<Self>,
    ) {
        self.follow_citation(citation, answer_id, Some(context), cx);
    }

    fn follow_citation(
        &mut self,
        citation: String,
        answer_id: Option<String>,
        context: Option<String>,
        cx: &mut Context<Self>,
    ) {
        let answer = find_selected_answer(&self.messages, answer_id.as_deref());
        let Some(index) = answer.and_then(|answer| citation_index(&answer.sources, &citation))
        else {
            self.notify(
                format!("Citation {citation} is missing from this answer."),
                yellow(),
                cx,
            );
            return;
        };
        let support_offset = self.details_scroll.offset();
        self.show_evidence(answer_id, index, cx);
        if let (Some(context), Some(marker)) = (context, self.evidence.marker.clone()) {
            self.evidence.inspection = Some(Inspection {
                context,
                marker,
                support_offset,
            });
            self.request_page_preview(cx);
        }
    }

    pub(super) fn show_evidence(
        &mut self,
        answer_id: Option<String>,
        index: usize,
        cx: &mut Context<Self>,
    ) {
        self.clear_page_preview(cx);
        self.evidence = Evidence {
            origin: Some(self.chat_scroll.logical_scroll_top()),
            answer_id: answer_id.clone(),
            marker: find_selected_answer(&self.messages, answer_id.as_deref())
                .and_then(|answer| answer.sources.get(index))
                .map(SourceChunk::label),
            passage: None,
            inspection: None,
            diagnostics: false,
            preview: None,
        };
        self.selected_answer_id = answer_id;
        self.choose_panel(Panel::Sources, cx);
    }

    pub(super) fn cycle_evidence(&mut self, delta: isize, cx: &mut Context<Self>) {
        if let Some(answer) = self.selected_answer().filter(|a| !a.sources.is_empty()) {
            let count = answer.sources.len();
            let index = self.evidence.current_index(answer).unwrap_or_default();
            let next = (index as isize + delta).rem_euclid(count as isize) as usize;
            if next == index && self.evidence.current_index(answer).is_some() {
                return;
            }
            let marker = answer.sources[next].label();
            self.evidence.answer_id = answer.id.clone();
            self.evidence.marker = Some(marker);
            self.evidence.passage = None;
            self.evidence.diagnostics = false;
            if self.page_reader_open() {
                self.refresh_passage_preview(cx);
            } else {
                self.clear_page_preview(cx);
            }
            self.details_scroll
                .set_offset(gpui_kit::point(px(0.), px(0.)));
            cx.notify();
        }
    }

    pub(super) fn return_to_answer(&mut self, cx: &mut Context<Self>) {
        self.clear_page_preview(cx);
        self.right_open = false;
        if let Some(offset) = self.evidence.origin.take() {
            self.chat_scroll.pause_following_tail();
            self.chat_scroll.scroll_to(offset);
        }
        cx.notify();
    }

    fn source_navigation(
        &self,
        current: usize,
        count: usize,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        div()
            .flex()
            .items_center()
            .justify_between()
            .child(
                Button::new("previous-source")
                    .icon(gpui_kit::assets::IconName::ChevronLeft)
                    .accessibility_label("Previous source")
                    .tooltip("Previous source · Alt + Left")
                    .secondary()
                    .compact()
                    .disabled(count == 1)
                    .on_click(cx.listener(|app, _, _, cx| app.cycle_evidence(-1, cx))),
            )
            .child(
                div()
                    .text_size(px(13.))
                    .child(format!("Source {} of {count}", current + 1)),
            )
            .child(
                Button::new("next-source")
                    .icon(gpui_kit::assets::IconName::ChevronRight)
                    .accessibility_label("Next source")
                    .tooltip("Next source · Alt + Right")
                    .secondary()
                    .compact()
                    .disabled(count == 1)
                    .on_click(cx.listener(|app, _, _, cx| app.cycle_evidence(1, cx))),
            )
    }

    pub(super) fn render_sources(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let Some(answer) = self.selected_answer().filter(|a| !a.sources.is_empty()) else {
            return div()
                .p_3()
                .text_color(muted())
                .child("Select a citation in an answer to inspect its evidence.");
        };
        let count = answer.sources.len();
        let Some(current) = self.evidence.current_index(answer) else {
            let id = answer.id.clone();
            return div().flex().flex_col().gap_2()
                .child("The selected excerpt is unavailable in saved history. Only cited passages were retained.")
                .child(Button::new("show-saved-sources").secondary().label("View saved sources")
                    .on_click(cx.listener(move |app, _, _, cx| app.show_evidence(id.clone(), 0, cx))));
        };
        let source = &answer.sources[current];
        let passages = source.passages(self.evidence.passage);
        let inspection = self
            .evidence
            .inspection
            .as_ref()
            .filter(|_| self.evidence.answer_id == answer.id);
        let mut list = div()
            .flex()
            .flex_col()
            .gap_3()
            .when_some(inspection, |list, inspection| {
                let offset = inspection.support_offset;
                list.child(
                    Button::new("back-to-support")
                        .label("Back to answer support")
                        .compact()
                        .ghost()
                        .on_click(cx.listener(move |app, _, _, cx| {
                            app.clear_page_preview(cx);
                            app.choose_panel(Panel::Support, cx);
                            app.details_scroll.set_offset(offset);
                        })),
                )
                .when(source.label() == inspection.marker, |list| {
                    list.child(
                        div()
                            .rounded_lg()
                            .p_3()
                            .bg(panel_3())
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .text_color(orange_light())
                                    .child("Review against the source"),
                            )
                            .child(inspection.context.clone()),
                    )
                })
            })
            .child(self.source_navigation(current, count, cx))
            .when(passages.items.len() > 1, |list| {
                list.child(self.passage_navigation(&passages, cx))
            })
            .when_some(passages.ocr_notice(source, true), |list, notice| {
                list.child(ocr_warning("citation-ocr", notice))
            })
            .when_some(
                self.render_page_preview(source, passages.selected(), cx),
                |list, preview| list.child(preview),
            )
            .child(self.source_card(source, "citation", &passages, true, cx))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_1()
                    .child(
                        Button::new("back-to-answer")
                            .label("Back to answer")
                            .secondary()
                            .compact()
                            .on_click(cx.listener(|app, _, _, cx| app.return_to_answer(cx))),
                    )
                    .child(
                        Button::new("source-diagnostics")
                            .label("Retrieval details")
                            .ghost()
                            .compact()
                            .aria_expanded(self.evidence.diagnostics)
                            .on_click(cx.listener(|app, _, _, cx| {
                                app.evidence.diagnostics = !app.evidence.diagnostics;
                                cx.notify();
                            })),
                    ),
            );
        if self.evidence.diagnostics {
            list = list
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap_1()
                        .child(score_badge("Dense", source.vector_score))
                        .child(score_badge("BM25", source.lexical_score))
                        .child(score_badge("Fusion", source.fusion_score))
                        .child(score_badge("Rerank", source.rerank_score))
                        .child(score_badge("Final", source.final_score)),
                )
                .child(disclosure_value("Retrieval record", &json!(source)));
        }
        for (index, other) in answer
            .sources
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != current)
        {
            let step = index as isize - current as isize;
            list = list.child(
                Button::new(format!("source-{index}"))
                    .secondary()
                    .label(format!(
                        "{} · {}",
                        other.label(),
                        clamp_text(&other.doc_name, 25)
                    ))
                    .tooltip(other.location())
                    .on_click(cx.listener(move |app, _, _, cx| app.cycle_evidence(step, cx))),
            );
        }
        list
    }

    pub(super) fn evidence_card(
        &self,
        source: &SourceChunk,
        key: &str,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        self.source_card(source, key, &source.passages(None), false, cx)
    }

    fn saved_excerpt(&self, id: impl Into<SharedString>, quote: String) -> impl IntoElement {
        div()
            .id(id.into())
            .bg(panel_3())
            .border_l_2()
            .border_color(orange())
            .p_3()
            .text_size(px(self.reading_size))
            .line_height(px(self.reading_size * 1.5))
            .text_color(text())
            .whitespace_normal()
            .child(quote)
    }

    fn source_card(
        &self,
        source: &SourceChunk,
        key: &str,
        passages: &Passages<'_>,
        selected: bool,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let document = self.data.document(&source.doc_id);
        let version = source.version_state(document);
        let item = passages.selected();
        let location = source.passage_location(passages, selected);
        let text_to_copy = if selected { item.text } else { source.quote() }.to_owned();
        let full_quote = (selected && passages.items.len() > 1).then(|| source.quote().to_owned());
        let show_location = selected || passages.items.len() == 1;
        let ocr = passages.ocr_notice(source, selected);
        let report_quote = (!self.research.private && !text_to_copy.trim().is_empty())
            .then(|| super::report::quote(source, &location, &text_to_copy, ocr.as_deref()));
        let notes =
            document.filter(|doc| version == "current" && doc.current() && doc.note_count() > 0);
        let id = source.doc_id.clone();
        let mut card = div()
            .flex()
            .flex_col()
            .gap_2()
            .rounded_lg()
            .bg(panel_2())
            .p_3()
            .child(
                div()
                    .text_color(orange_light())
                    .text_size(px(15.))
                    .child(format!("{} · {}", source.label(), source.doc_name)),
            )
            .when(!location.is_empty(), |card| {
                card.child(div().text_color(muted()).text_size(px(12.)).child(location))
            })
            .when_some(source.document_version.clone(), |card, revision| {
                card.child(
                    div()
                        .text_color(muted())
                        .text_size(px(12.))
                        .child(format!("Revision {}", clamp_text(&revision, 12))),
                )
            })
            .when(version != "current", |card| {
                let notice = match version {
                    "unavailable" => "Original unavailable. Showing the saved excerpt.",
                    "changed" => {
                        "The document has changed. This excerpt belongs to an earlier version."
                    }
                    "reindexed" => "The document was reindexed. Showing the saved excerpt.",
                    "unverified_index" => {
                        "The index version is unknown. Showing the saved excerpt."
                    }
                    _ => "Version not verified.",
                };
                card.child(div().text_color(yellow()).text_size(px(12.)).child(notice))
            })
            .when_some(item.warning().filter(|_| show_location), |card, warning| {
                card.child(div().text_color(yellow()).text_size(px(12.)).child(warning))
            })
            .when_some(ocr.as_ref().filter(|_| !selected), |card, notice| {
                card.child(ocr_warning(format!("{key}-ocr"), notice.clone()))
            })
            .child(self.saved_excerpt(format!("{key}-excerpt"), text_to_copy.clone()));
        if let Some(bounds) = item.region.filter(|_| show_location) {
            card = card.child(div().text_size(px(12.)).text_color(muted()).child(format!(
                "Page region · ({:.1}, {:.1}) to ({:.1}, {:.1})",
                bounds[0], bounds[1], bounds[2], bounds[3]
            )));
        }
        for cell in &source.cells {
            let referenced = cell["cell_ref"]
                .as_str()
                .is_some_and(|id| source.verification_cell_refs.iter().any(|r| r == id));
            card = card.child(
                div()
                    .p_2()
                    .bg(panel_3())
                    .border_l_2()
                    .border_color(if referenced { orange() } else { line() })
                    .text_size(px(13.))
                    .child(cell_description(cell)),
            );
        }
        if let Some(operation) = &source.table_operation {
            card = card.child(detail_line("Calculation", &humanize_key(operation), text()));
        }
        for result in &source.table_result {
            let fields = result
                .as_object()
                .into_iter()
                .flatten()
                .filter_map(|(name, value)| {
                    if value.is_null() || value.is_object() || value.is_array() {
                        return None;
                    }
                    Some(format!(
                        "{} {}",
                        humanize_key(name),
                        value
                            .as_str()
                            .map(str::to_owned)
                            .unwrap_or_else(|| value.to_string())
                    ))
                })
                .collect::<Vec<_>>();
            if !fields.is_empty() {
                card = card.child(div().text_color(text()).child(fields.join(" · ")));
            }
        }
        if let Some(warnings) = source.provenance["parse_warnings"].as_array() {
            for warning in warnings.iter().filter_map(Value::as_str) {
                card = card.child(div().text_color(yellow()).child(warning.to_owned()));
            }
        }
        card.child(
            div()
                .flex()
                .flex_wrap()
                .gap_1()
                .when_some(report_quote, |row, quote| {
                    row.child(
                        Button::new(format!("{key}-report"))
                            .compact()
                            .secondary()
                            .label("Add quote to report")
                            .tooltip("Include this passage, document, revision and location")
                            .on_click(cx.listener(move |app, _, window, cx| {
                                app.append_report(&quote, window, cx);
                            })),
                    )
                })
                .child(
                    Button::new(format!("{key}-copy"))
                        .label("Copy quote")
                        .when_some(ocr, |button, notice| {
                            button.accessibility_label(format!("Copy quote · {notice}"))
                        })
                        .tooltip(if selected {
                            "Copy this excerpt · Alt + C"
                        } else {
                            "Copy the saved quote"
                        })
                        .compact()
                        .secondary()
                        .disabled(text_to_copy.is_empty())
                        .on_click(cx.listener(move |app, _, _, cx| {
                            cx.write_to_clipboard(gpui_kit::ClipboardItem::new_string(
                                text_to_copy.clone(),
                            ));
                            app.notify("Quote copied.", green(), cx);
                        })),
                )
                .when_some(full_quote, |actions, quote| {
                    actions.child(
                        Button::new("copy-all-passages")
                            .label("Copy all")
                            .tooltip(
                                "Copy every excerpt from this source, with original line breaks",
                            )
                            .compact()
                            .secondary()
                            .on_click(cx.listener(move |app, _, _, cx| {
                                cx.write_to_clipboard(gpui_kit::ClipboardItem::new_string(
                                    quote.clone(),
                                ));
                                app.notify("All excerpts copied.", green(), cx);
                            })),
                    )
                })
                .when_some(notes, |row, doc| {
                    let target = doc.id.clone();
                    row.child(
                        Button::new(format!("{key}-extraction-notes"))
                            .label(doc.note_summary())
                            .accessibility_label(format!(
                                "Review extraction notes for {}",
                                doc.name
                            ))
                            .compact()
                            .secondary()
                            .on_click(cx.listener(move |app, _, _, cx| {
                                app.select_document(target.clone(), cx)
                            })),
                    )
                })
                .child(
                    Button::new(format!("{key}-open"))
                        .label(if version == "changed" {
                            "Open current file"
                        } else {
                            "Open original"
                        })
                        .compact()
                        .ghost()
                        .disabled(version == "unavailable")
                        .on_click(cx.listener(move |app, _, _, cx| {
                            app.open_document_by_id(id.clone(), cx)
                        })),
                ),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_follows_citation_identity_when_history_retains_only_cited_passages() {
        let mut answer = ChatMessage::from(&crate::api::StoredMessage {
            id: "saved".into(),
            sources: ["S2", "S4", "S1"]
                .map(|id| SourceChunk {
                    source_id: Some(id.into()),
                    ..Default::default()
                })
                .to_vec(),
            ..Default::default()
        });
        let mut selection = Evidence {
            answer_id: Some("draft".into()),
            marker: Some("S4".into()),
            ..Default::default()
        };
        selection.persisted(&Some("draft".into()), "saved");
        assert_eq!(selection.current_index(&answer), Some(1));
        answer.sources.remove(0);
        assert_eq!(selection.current_index(&answer), Some(0));
        answer.sources.remove(0);
        assert_eq!(selection.current_index(&answer), None);
    }

    #[test]
    fn explicit_source_id_has_priority_over_rank_and_other_answers() {
        let first = SourceChunk {
            source_id: Some("S3".into()),
            rank: 1,
            ..Default::default()
        };
        let second = SourceChunk {
            source_id: Some("S1".into()),
            rank: 2,
            ..Default::default()
        };
        assert_eq!(citation_index(&[first.clone(), second], "src:S1"), Some(1));
        assert_eq!(citation_index(&[first], "S1"), None);
    }

    #[test]
    fn evidence_uses_the_saved_quote_and_flags_changed_or_missing_documents() {
        let source = SourceChunk {
            snippet: "short".into(),
            evidence_text: Some("full text".into()),
            document_version: Some("old".into()),
            version_status: Some("current".into()),
            ..Default::default()
        };
        let current = Document {
            content_hash: Some("now".into()),
            ..Default::default()
        };
        assert_eq!(source.quote(), "full text");
        assert_eq!(source.version_state(Some(&current)), "changed");
        assert_eq!(source.version_state(None), "unavailable");
        let description = cell_description(
            &json!({"cell_ref":"B6","raw_value":"24.00","normalized_value":"24","unit":"kg","header":"Mass"}),
        );
        for part in ["B6", "24.00", "24", "kg", "Mass"] {
            assert!(description.contains(part));
        }
    }
}
