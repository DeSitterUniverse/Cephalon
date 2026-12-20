use super::*;
use crate::api::reviews::ReviewCell;
use gpui_kit::test::TestWindowExt;
use gpui_kit::TestAppContext;

impl NativeApp {
    /// Synthetic studies for renderer captures and headless interaction checks.
    pub(in crate::ui) fn seed_review_preview(&mut self) {
        let studies: [(&str, [&[&str]; 3]); 3] = [
            (
                "Thermal transport in thin films",
                [
                    &["We measured silicon films between 50 and 200 nm at 300 K."],
                    &["Conductivity rose from 8.2 to 15.6 W/mK as film thickness increased."],
                    &["The sample set was limited to polished films."],
                ],
            ),
            (
                "Interface scattering measurements",
                [
                    &["We used pulsed laser heating on 12 coated samples."],
                    &[
                        "We measured a conductivity of 12.4 W/mK at 300 K.",
                        "We measured a conductivity of 14.2 W/mK at 300 K.",
                    ],
                    &[],
                ],
            ),
            (
                "Low-temperature conductivity",
                [
                    &["We cooled films to 80 K and varied the interface roughness."],
                    &["Rough interfaces reduced conductivity by 18% at 80 K."],
                    &["We could not isolate the effect of grain size."],
                ],
            ),
        ];
        let mut review = Review {
            id: "comparison".into(),
            status: "completed".into(),
            completed: studies.len(),
            total: studies.len(),
            question: "Thermal conductivity of thin films".into(),
            error: None,
            rows: Vec::new(),
        };
        self.data.documents.clear();
        let mut rank = 0;
        for (i, (title, excerpts)) in studies.into_iter().enumerate() {
            let doc = Document {
                id: format!("study-{i}"),
                name: title.into(),
                path: format!("{title}.pdf"),
                status: "ready".into(),
                chunks: 38,
                content_hash: Some(format!("version-{i}")),
                active_generation: Some("indexed".into()),
                ..Default::default()
            };
            let mut row = ReviewRow {
                doc_id: doc.id.clone(),
                doc_name: doc.name.clone(),
                document_version: doc.content_hash.clone(),
                index_generation: doc.active_generation.clone(),
                cells: Default::default(),
            };
            for (j, (column, _)) in COLUMNS.iter().enumerate() {
                let status = match excerpts[j].len() {
                    0 => "missing",
                    1 => "sufficient",
                    _ => "conflicting",
                };
                let evidence = excerpts[j]
                    .iter()
                    .enumerate()
                    .map(|(k, quote)| {
                        rank += 1;
                        SourceChunk {
                            rank,
                            source_id: Some(format!("S{rank}")),
                            doc_id: doc.id.clone(),
                            doc_name: doc.name.clone(),
                            document_version: doc.content_hash.clone(),
                            provenance: json!({"index_generation": "indexed"}),
                            chunk_id: format!("excerpt-{rank}"),
                            page_number: Some((2 + j * 2 + i + k) as i64),
                            evidence_text: Some((*quote).into()),
                            ..Default::default()
                        }
                    })
                    .collect();
                row.cells.insert(
                    (*column).into(),
                    ReviewCell {
                        status: status.into(),
                        evidence,
                    },
                );
            }
            self.data.documents.push(doc);
            review.rows.push(row);
        }
        self.invalidate_document_views();
        self.reviews = Reviews::default();
        self.reviews.show(review);
        self.right_open = true;
        self.panel = Panel::Reviews;
    }
}

#[gpui_kit::test]
fn comparison_aligns_papers_and_reveals_both_sides_of_a_conflict(cx: &mut TestAppContext) {
    let (window, app) = crate::ui::kit_input_tests::workspace(cx, 1550., 1000.);
    app.update(cx, |app, cx| {
        app.seed_review_preview();
        cx.notify();
    });
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        let first = window.find("review-paper-0").bounds();
        let second = window.find("review-paper-1").bounds();
        let third = window.find("review-paper-2").bounds();
        assert!(first.right() <= second.left() && second.right() <= third.left());
        assert_eq!(first.top(), third.top());
        assert_eq!(
            window.find("review-cell-0-result").bounds().top(),
            window.find("review-cell-1-result").bounds().top()
        );
        let gap = window.find("review-status-1-limitation");
        assert!(gap
            .label()
            .unwrap()
            .contains("Limitations · No matching excerpt"));
        window.click("review-topic-Findings", cx);
        window.click("review-filter-Conflicts", cx);
        assert!(window.try_find("review-paper-0").is_none());
        window.click("review-cell-1-result", cx);
        assert!(window.try_find("review-1-result-0-copy").is_some());
        assert!(window.try_find("review-1-result-1-copy").is_some());
        window.click("review-cell-1-result", cx);
        assert!(window.try_find("review-1-result-0-copy").is_none());
        window.click("review-layout-list", cx);
        assert!(!app.read(cx).review_expanded());
        window.click("review-filter-All", cx);
        assert!(window.try_find("review-paper-0").is_some());
        window.click("review-layout-compare", cx);
        assert!(app.read(cx).review_expanded());
    })
    .unwrap();
}

#[gpui_kit::test]
fn compact_review_pages_are_keyboard_accessible_and_stack_at_large_text_sizes(
    cx: &mut TestAppContext,
) {
    let (window, app) = crate::ui::kit_input_tests::workspace(cx, 760., 1000.);
    app.update(cx, |app, cx| {
        app.seed_review_preview();
        cx.notify();
    });
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        app.read(cx).focus_handle(cx).focus(window, cx);
        assert!(window.try_find("review-paper-2").is_none());
        window.press("alt-right", cx);
        assert!(window.try_find("review-paper-0").is_none());
        assert!(window.try_find("review-paper-2").is_some());
        window.press("alt-left", cx);
        assert!(window.try_find("review-paper-0").is_some());
        window.click("review-keep-0", cx);
        window.click("review-next", cx);
        assert!(window.try_find("review-paper-0").is_some());
        assert!(window.try_find("review-paper-1").is_none());
        assert!(window.try_find("review-paper-2").is_some());
        assert_eq!(
            window.find("draft-comparison").label(),
            Some("Draft comparison · 3 papers")
        );
        window.click("review-topic-Methods", cx);
        assert!(app.read(cx).reviews.view.reference.is_none());
        app.update(cx, |app, cx| {
            app.update_text_size(8., cx);
        });
        window.render_frame(cx);
        let first = window.find("review-paper-0").bounds();
        let second = window.find("review-paper-1").bounds();
        assert!(first.bottom() < second.top());
        assert_eq!(first.left(), second.left());
        window.click("review-next", cx);
        assert!(window.try_find("review-paper-2").is_some());
    })
    .unwrap();
}

#[test]
fn superseded_review_requests_cannot_clear_progress_or_replace_errors() {
    let mut state = Reviews::default();
    let old = state.begin();
    let new = state.begin();
    let error = |message: &str| ApiError {
        status: None,
        message: message.into(),
    };
    assert!(state.finish::<()>(old, Err(error("obsolete"))).is_none());
    assert!(state.loading && state.error.is_none());
    assert!(state.finish::<()>(new, Err(error("offline"))).is_none());
    assert!(!state.loading);
    assert!(state.finish(old, Ok(())).is_none());
    assert_eq!(state.error.as_deref(), Some("offline"));
}

#[test]
fn kept_papers_and_excerpts_follow_the_saved_version_when_a_review_changes() {
    let snapshot = |ids: &[&str], version: &str| {
        let rows = ids.iter().map(|id| json!({
            "doc_id": id, "doc_name": id, "document_version": version, "index_generation":"index", "cells":{}
        })).collect::<Vec<_>>();
        serde_json::from_value::<Review>(json!({
            "id":"science", "status":"running", "completed":rows.len(), "total":5, "rows":rows
        }))
        .unwrap()
    };
    let mut state = Reviews::default();
    state.show(snapshot(&["A", "B", "C", "D"], "original"));
    state.view.toggle_reference(1);
    state.view.expanded = Some((1, "method"));
    state.show(snapshot(&["B", "C", "D"], "original"));
    assert_eq!(state.view.reference, Some(0));
    assert_eq!(state.view.expanded, Some((0, "method")));
    state.show(snapshot(&["B", "C", "D"], "updated"));
    assert!(state.view.reference.is_none());
    assert!(state.view.expanded.is_none());
}
