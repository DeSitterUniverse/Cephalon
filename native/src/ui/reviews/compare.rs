//! Rebuild the projection on a data or filter change. Rendering the inspector
//! stays bounded to one page even for a two-thousand-document collection.
use super::*;
use crate::api::ExpectedDocumentVersion;
use crate::ui::research::COMPARISON_SIZE;

#[derive(Default, Copy, Clone, PartialEq, Eq)]
enum Filter {
    #[default]
    All,
    Gaps,
    Conflicts,
}

#[derive(Default)]
pub(super) struct Comparison {
    filter: Filter,
    pub(super) topic: Option<&'static str>,
    pub(super) first: usize,
    pub(super) expanded: Option<(usize, &'static str)>,
    pub(super) visible: Vec<usize>,
    gaps: usize,
    conflicts: usize,
}

impl Comparison {
    pub(super) fn refresh(&mut self, review: &Review) {
        self.visible.clear();
        self.gaps = 0;
        self.conflicts = 0;
        for (index, row) in review.rows.iter().enumerate() {
            let mut gap = false;
            let mut conflict = false;
            for (column, _) in COLUMNS {
                if self.topic.is_some_and(|topic| topic != column) {
                    continue;
                }
                match row.cells.get(column).map(|cell| cell.status.as_str()) {
                    Some("sufficient") => {}
                    Some("conflicting") => conflict = true,
                    _ => gap = true,
                }
            }
            self.gaps += usize::from(gap);
            self.conflicts += usize::from(conflict);
            if match self.filter {
                Filter::All => true,
                Filter::Gaps => gap,
                Filter::Conflicts => conflict,
            } {
                self.visible.push(index);
            }
        }
        if self.first >= self.visible.len() {
            self.first = 0;
        }
    }

    fn scope(&self, review: &Review, data: &WorkspaceData) -> Option<Vec<ExpectedDocumentVersion>> {
        if review.status != "completed" || !COMPARISON_SIZE.contains(&self.visible.len()) {
            return None;
        }
        let mut versions = Vec::with_capacity(self.visible.len());
        for &index in &self.visible {
            let row = review.rows.get(index)?;
            let version = ExpectedDocumentVersion {
                document_id: row.doc_id.clone(),
                content_hash: row.document_version.clone()?,
                active_generation: row.index_generation.clone()?,
            };
            if !version.matches(data) {
                return None;
            }
            versions.push(version);
        }
        // Align with the sorted document_ids sent on the wire.
        versions.sort_unstable_by(|a, b| a.document_id.cmp(&b.document_id));
        if versions
            .windows(2)
            .any(|pair| pair[0].document_id == pair[1].document_id)
        {
            return None;
        }
        Some(versions)
    }

    fn question(&self, review: &Review) -> String {
        let topic = COLUMNS
            .iter()
            .find(|(key, _)| self.topic == Some(*key))
            .map(|(_, title)| title.to_lowercase())
            .unwrap_or_else(|| "methods, findings and limitations".into());
        let mut prompt = format!(
            "Compare the {topic} of these studies. Cite each study, distinguish experimental conditions and explain any missing evidence or potential disagreements."
        );
        // The paper selection already comes from the filtered rows. Quoted
        // keywords would otherwise become named paper requirements.
        let focus = review
            .question
            .replace(['"', '“', '”', '‘'], " ")
            .replace('\'', "’");
        let words = focus
            .split_whitespace()
            .map(|word| word.trim_matches('’'))
            .filter(|word| !word.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        if !words.is_empty() {
            prompt.push_str("\n\nFocus on ");
            prompt.push_str(&words);
        }
        prompt
    }
}

impl NativeApp {
    fn draft_comparison(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.is_typing || self.research.private {
            return;
        }
        if !self.input_text(InputTarget::Composer, cx).is_empty() || self.recover_draft.is_some() {
            self.notify(
                "Finish your current draft before preparing a comparison.",
                yellow(),
                cx,
            );
            return;
        }
        let Some(review) = &self.reviews.current else {
            return;
        };
        let Some(versions) = self.reviews.view.scope(review, &self.data) else {
            self.notify(
                "Check the review and current document versions before comparing.",
                yellow(),
                cx,
            );
            return;
        };
        let prompt = self.reviews.view.question(review);
        // Isolate the comparison from previous chat turns and memory. The user
        // still sees the selected documents and must explicitly send the draft.
        self.new_conversation(cx);
        self.research.selected = versions.iter().map(|row| row.document_id.clone()).collect();
        self.research.review_versions = Some(versions);
        self.research.scope = Scope::Selected;
        self.response_effort = Effort::Research;
        if !self.research.advanced {
            self.retrieval_scope = "high".into();
        }
        self.set_input_text(InputTarget::Composer, prompt, cx);
        self.right_open = false;
        self.inputs
            .composer
            .read(cx)
            .focus_handle(cx)
            .focus(window, cx);
        cx.notify();
    }

    pub(super) fn comparison_controls(
        &self,
        review: &Review,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let view = &self.reviews.view;
        let mut filters = div().flex().flex_wrap().gap_1();
        for (filter, label, count) in [
            (Filter::All, "All", review.rows.len()),
            (Filter::Gaps, "Gaps", view.gaps),
            (Filter::Conflicts, "Conflicts", view.conflicts),
        ] {
            let active = filter == view.filter;
            filters = filters.child(
                Button::new(format!("review-filter-{label}"))
                    .compact()
                    .label(format!("{label} · {count}"))
                    .aria_selected(active)
                    .with_variant(if active {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Secondary
                    })
                    .on_click(cx.listener(move |app, _, _, cx| {
                        let state = &mut app.reviews;
                        if let Some(review) = &state.current {
                            state.view.filter = filter;
                            state.view.first = 0;
                            state.view.expanded = None;
                            state.view.refresh(review);
                            cx.notify();
                        }
                    })),
            );
        }
        let mut topics = div().flex().flex_wrap().gap_1();
        for (key, label) in std::iter::once(("", "Overview")).chain(COLUMNS) {
            let topic = (!key.is_empty()).then_some(key);
            let active = view.topic == topic;
            topics = topics.child(
                Button::new(format!("review-topic-{label}"))
                    .compact()
                    .label(label)
                    .aria_selected(active)
                    .with_variant(if active {
                        ButtonVariant::Secondary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .on_click(cx.listener(move |app, _, _, cx| {
                        let state = &mut app.reviews;
                        if let Some(review) = &state.current {
                            state.view.topic = topic;
                            state.view.first = 0;
                            state.view.expanded = None;
                            state.view.refresh(review);
                            cx.notify();
                        }
                    })),
            );
        }
        let count = view.visible.len();
        let mut controls = div().flex().flex_col().gap_2()
            .child(topics)
            .child(filters)
            .child(div().text_size(px(12.)).text_color(muted()).child(
                "Gaps and conflicts refer to excerpts within each paper. Markdown and CSV export the full review."));
        if !self.research.private && review.status == "completed" {
            if COMPARISON_SIZE.contains(&count) {
                let current = view.scope(review, &self.data).is_some();
                controls = controls.child(
                    Button::new("draft-comparison").secondary()
                        .label(format!("Draft comparison · {count} papers"))
                        .tooltip("Prepare a new Research chat with the filtered papers. Review the draft before sending.")
                        .disabled(!current || self.is_typing || self.reviews.loading)
                        .on_click(cx.listener(|app,_,window,cx|app.draft_comparison(window,cx)))
                ).when(!current, |row|row.child(div().text_size(px(12.)).text_color(yellow()).child(
                    "A reviewed file is missing or changed. Refresh this review to compare current papers.")));
            } else if count > *COMPARISON_SIZE.end() {
                controls = controls.child(
                    div()
                        .text_size(px(12.))
                        .text_color(muted())
                        .child("Filter to 2–10 papers to prepare a Research chat."),
                );
            }
        }
        controls
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topic_filters_cover_the_whole_review_and_reject_changed_files() {
        let mut data = WorkspaceData::default();
        let mut review: Review = serde_json::from_value(json!({
            "id":"review","status":"completed","total":12,"completed":12,"question":"latency"
        }))
        .unwrap();
        for i in 0..12 {
            let id = format!("trial-{i}");
            data.documents.push(Document {
                id: id.clone(),
                status: "ready".into(),
                chunks: 1,
                active_generation: Some("g".into()),
                content_hash: Some("v".into()),
                ..Default::default()
            });
            review.rows.push(serde_json::from_value(json!({
                "doc_id":id,"doc_name":"Study", "index_generation":"g", "document_version":"v",
                "cells":{
                    "method":{"status":"sufficient"},
                    "result":{"status":if i == 0 || i == 11 { "missing" } else { "sufficient" }},
                    "limitation":{"status":if i == 5 { "conflicting" } else { "sufficient" }}
                }
            })).unwrap());
        }
        let mut view = Comparison::default();
        view.refresh(&review);
        assert_eq!((view.gaps, view.conflicts), (2, 1));
        assert!(view.scope(&review, &data).is_none());
        view.filter = Filter::Gaps;
        view.topic = Some("result");
        view.first = PAGE;
        view.refresh(&review);
        assert_eq!(view.first, 0);
        assert_eq!(view.visible, [0, 11]);
        assert_eq!(view.conflicts, 0);
        assert!(view.question(&review).contains("findings"));
        review.question = "“error rate” and 'latency'".into();
        assert!(view
            .question(&review)
            .ends_with("Focus on error rate and latency"));
        let versions = view.scope(&review, &data).unwrap();
        assert_eq!(versions[0].document_id, "trial-0");
        assert_eq!(versions[1].document_id, "trial-11");
        data.documents[11].active_generation = Some("reindexed".into());
        assert!(view.scope(&review, &data).is_none());
        data.documents[11].active_generation = None;
        review.rows[11].index_generation = None;
        assert!(view.scope(&review, &data).is_none());
        review.rows[11].index_generation = Some("g".into());
        review.rows[11].doc_id = "trial-0".into();
        assert!(view.scope(&review, &data).is_none());
    }
}
