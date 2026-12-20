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

impl ReviewRow {
    pub(super) fn version(&self) -> Option<ExpectedDocumentVersion> {
        Some(ExpectedDocumentVersion {
            document_id: self.doc_id.clone(),
            content_hash: self.document_version.clone()?,
            active_generation: self.index_generation.clone()?,
        })
    }
}

#[derive(Default)]
pub(super) struct Comparison {
    list: bool,
    columns: usize,
    filter: Filter,
    pub(super) topic: Option<&'static str>,
    pub(super) first: usize,
    pub(super) reference: Option<usize>,
    pub(super) expanded: Option<(usize, &'static str)>,
    pub(super) visible: Vec<usize>,
    gaps: usize,
    conflicts: usize,
}

impl Comparison {
    pub(super) fn side_by_side(&self) -> bool {
        !self.list
    }

    pub(super) fn resize(&mut self, width: f32, font_size: f32) {
        // Each column needs room for a readable sentence and the source button.
        // Use the user's reading size when the enlarged text needs more space.
        let column_width = (font_size * 20.).max(290.);
        self.columns = (((width - 36.) / column_width) as usize).clamp(1, 3);
        self.reconcile_page();
    }

    pub(super) fn stacked(&self) -> bool {
        self.list || self.columns < 2
    }

    fn page_size(&self) -> usize {
        if self.list {
            PAGE
        } else {
            self.columns.max(2)
        }
    }

    /// A reference occupies slot zero on every page. Map the remaining
    /// slots into the original, sorted projection, skipping that paper.
    /// Draft scope and export order stay independent of the display order.
    pub(super) fn page(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        let reference = self
            .reference
            .and_then(|index| self.visible.binary_search(&index).ok());
        let end = (self.first + self.page_size()).min(self.visible.len());
        (self.first..end).map(move |position| {
            let offset = match reference {
                Some(fixed) if position == self.first => fixed,
                Some(fixed) if position <= fixed => position - 1,
                _ => position,
            };
            self.visible[offset]
        })
    }

    pub(super) fn toggle_reference(&mut self, index: usize) {
        self.reference = (self.reference != Some(index)).then_some(index);
        self.expanded = None;
        self.reconcile_page();
    }

    pub(super) fn can_keep_paper(&self) -> bool {
        self.side_by_side() && self.visible.len() > self.page_size()
    }

    pub(super) fn has_next(&self) -> bool {
        self.first + self.page_size() < self.visible.len()
    }

    fn reconcile_page(&mut self) {
        if !self.can_keep_paper()
            || self
                .reference
                .is_some_and(|index| self.visible.binary_search(&index).is_err())
        {
            self.reference = None;
        }
        if self.first >= self.visible.len() {
            self.first = 0;
        } else if self.list {
            self.first = self.first / PAGE * PAGE;
        } else {
            // Never strand a single paper on the final comparison page.
            self.first = self
                .first
                .min(self.visible.len().saturating_sub(self.page_size()));
        }
        if self
            .expanded
            .is_some_and(|(index, _)| !self.page().any(|paper| paper == index))
        {
            self.expanded = None;
        }
    }

    pub(super) fn move_page(&mut self, forward: bool) {
        let step = self.page_size() - usize::from(self.reference.is_some());
        if forward && self.has_next() {
            self.first += step;
        } else if !forward && self.first > 0 {
            // Return to the preceding full page even when the last pair overlaps.
            self.first = self.first.saturating_sub(1) / step * step;
        } else {
            return;
        }
        self.expanded = None;
        self.reconcile_page();
    }

    fn reset(&mut self, review: &Review) {
        self.reference = None;
        self.first = 0;
        self.expanded = None;
        self.refresh(review);
    }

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
        self.reconcile_page();
    }

    fn scope(&self, review: &Review, data: &WorkspaceData) -> Option<Vec<ExpectedDocumentVersion>> {
        if review.status != "completed" || !COMPARISON_SIZE.contains(&self.visible.len()) {
            return None;
        }
        let mut versions = Vec::with_capacity(self.visible.len());
        for &index in &self.visible {
            let row = review.rows.get(index)?;
            let version = row.version()?;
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
        if self.history.has_unsent_chat() {
            self.notify(
                "Open New chat to finish your unsent draft before preparing a comparison.",
                yellow(),
                cx,
            );
            return;
        }
        if !self.input_text(InputTarget::Composer, cx).is_empty()
            || !self.interrupted_drafts.is_empty()
        {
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
                            state.view.reset(review);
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
                            state.view.reset(review);
                            cx.notify();
                        }
                    })),
            );
        }
        let count = view.visible.len();
        let mut selector = div().flex().items_center().flex_wrap().gap_1();
        if review.total > 1 {
            for (list, key, label) in [
                (false, "review-layout-compare", "Compare"),
                (true, "review-layout-list", "List"),
            ] {
                let active = list == view.list;
                selector = selector.child(
                    Button::new(key)
                        .label(label)
                        .compact()
                        .aria_selected(active)
                        .accessibility_label(if list {
                            "Show compact paper list"
                        } else {
                            "Compare papers side by side"
                        })
                        .with_variant(if active {
                            ButtonVariant::Secondary
                        } else {
                            ButtonVariant::Ghost
                        })
                        .on_click(cx.listener(move |app, _, window, cx| {
                            let view = &mut app.reviews.view;
                            if view.list && !list {
                                app.focus.focus(window, cx);
                            }
                            view.list = list;
                            view.expanded = None;
                            view.reconcile_page();
                            cx.notify();
                        })),
                );
            }
        }
        let mut controls = div().flex().flex_col().gap_2().child(
            div()
                .flex()
                .justify_between()
                .items_center()
                .flex_wrap()
                .gap_1()
                .child(topics)
                .child(selector),
        );
        let mut action_row = div()
            .flex()
            .justify_between()
            .items_center()
            .flex_wrap()
            .gap_1()
            .child(filters);
        let mut hint = None;
        if !self.research.private && review.status == "completed" {
            if COMPARISON_SIZE.contains(&count) {
                let current = view.scope(review, &self.data).is_some();
                action_row = action_row.child(
                    Button::new("draft-comparison")
                        .secondary()
                        .compact()
                        .label(format!("Draft comparison · {count} papers"))
                        .tooltip("Prepare an editable Research chat with all filtered papers, including other pages.")
                        .disabled(!current || self.is_typing || self.reviews.loading)
                        .on_click(cx.listener(|app, _, window, cx| app.draft_comparison(window, cx))),
                );
                if !current {
                    hint = Some("A file changed or is unavailable. Refresh the review, then resume it to include current versions.");
                }
            } else if count > *COMPARISON_SIZE.end() {
                hint = Some("Filter to 2–10 papers to prepare a Research chat.");
            }
        }
        controls = controls.child(action_row);
        controls
            .child(div().text_size(px(12.)).text_color(muted()).child(
                "Gaps mean the search found too little evidence. Conflicts flag differing passages within one paper. Exports include all papers.",
            ))
            .when_some(hint, |p, hint| p.child(div().text_size(px(12.)).text_color(yellow()).child(hint)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn responsive_pages_keep_the_last_paper_comparable_and_never_skip_papers() {
        for count in 0..=21 {
            let mut view = Comparison {
                visible: (0..count).collect(),
                ..Default::default()
            };
            for (width, stacked, page_size) in
                [(420., true, 2), (800., false, 2), (1030., false, 3)]
            {
                view.resize(width, 15.);
                assert_eq!(view.stacked(), stacked);
                assert_eq!(view.page_size(), page_size);
                let mut covered = Vec::new();
                loop {
                    assert_eq!(view.page().len(), count.min(page_size));
                    covered.extend(view.page());
                    if !view.has_next() {
                        break;
                    }
                    let first = view.first;
                    view.move_page(true);
                    assert!(view.first > first);
                }
                covered.sort_unstable();
                covered.dedup();
                assert_eq!(covered, view.visible);
                while view.first > 0 {
                    let first = view.first;
                    view.move_page(false);
                    assert!(view.first < first);
                }
            }
        }
    }

    #[test]
    fn a_reference_stays_first_without_hiding_other_papers_or_reordering_the_scope() {
        for width in [800., 1070.] {
            for reference in 0..11 {
                let mut view = Comparison {
                    visible: (0..11).map(|index| index * 2).collect(),
                    ..Default::default()
                };
                view.resize(width, 15.);
                let before = view.visible.clone();
                view.toggle_reference(reference * 2);
                let mut covered = Vec::new();
                loop {
                    let mut page = view.page();
                    assert_eq!(page.next(), Some(reference * 2));
                    for index in page {
                        assert_ne!(index, reference * 2);
                        covered.push(index);
                    }
                    if !view.has_next() {
                        break;
                    }
                    view.move_page(true);
                }
                covered.sort_unstable();
                covered.dedup();
                assert!(covered
                    .into_iter()
                    .eq(before.iter().copied().filter(|&n| n != reference * 2)));
                assert_eq!(view.visible, before);
                view.toggle_reference(reference * 2);
                assert!(view.reference.is_none());
            }
        }
    }

    #[test]
    fn changing_layout_keeps_the_current_paper_in_view() {
        let mut view = Comparison {
            visible: (0..25).collect(),
            first: 12,
            ..Default::default()
        };
        view.resize(800., 15.);
        assert!(view.page().eq([12, 13]));
        view.resize(800., 22.);
        assert!(view.stacked());
        view.list = true;
        view.reconcile_page();
        assert_eq!(view.first, PAGE);
        assert!(view.page().any(|paper| paper == 12));
        assert_eq!(view.page().len(), PAGE);
    }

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
