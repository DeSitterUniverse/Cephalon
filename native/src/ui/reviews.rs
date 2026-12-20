//! Saved reviews use immutable excerpts. Display, filtering and paging never
//! change which document versions are eligible for a Research draft.
use super::*;
use crate::api::reviews::{Review, ReviewAction, ReviewRow};

mod compare;
mod matrix;
#[cfg(test)]
mod tests;

const COLUMNS: [(&str, &str); 3] = [
    ("method", "Methods"),
    ("result", "Findings"),
    ("limitation", "Limitations"),
];
const PAGE: usize = 10;

#[derive(Default)]
pub(super) struct Reviews {
    generation: u64,
    loading: bool,
    recent: Vec<Review>,
    current: Option<Review>,
    view: compare::Comparison,
    error: Option<String>,
}

impl Reviews {
    fn begin(&mut self) -> u64 {
        self.generation = self.generation.wrapping_add(1);
        self.loading = true;
        self.error = None;
        self.generation
    }

    fn finish<T>(&mut self, generation: u64, result: Result<T, ApiError>) -> Option<T> {
        if self.generation != generation {
            return None;
        }
        self.loading = false;
        match result {
            Ok(value) => Some(value),
            Err(error) => {
                self.error = Some(error.to_string());
                None
            }
        }
    }

    fn show(&mut self, review: Review) {
        if let Some(old) = self.current.as_ref().filter(|old| old.id == review.id) {
            // A refresh can drop superseded rows or insert rows after Resume.
            // Never transfer a kept paper or expanded excerpt to a new version.
            let rebind = |index: usize| {
                let prior = old.rows.get(index)?;
                review.rows.iter().position(|row| {
                    !prior.doc_id.is_empty()
                        && prior.doc_id == row.doc_id
                        && prior.document_version == row.document_version
                        && prior.index_generation == row.index_generation
                })
            };
            self.view.reference = self.view.reference.and_then(rebind);
            self.view.expanded = self
                .view
                .expanded
                .and_then(|(row, key)| Some((rebind(row)?, key)));
        } else {
            self.view = compare::Comparison::default();
        }
        self.view.refresh(&review);
        self.current = Some(review);
    }
}

impl Review {
    fn title(&self) -> &str {
        match self.question.trim() {
            "" => "All topics",
            title => title,
        }
    }
}

impl NativeApp {
    pub(super) fn review_expanded(&self) -> bool {
        self.right_open
            && self.panel == Panel::Reviews
            && self.reviews.current.as_ref().is_some_and(|r| r.total > 1)
            && self.reviews.view.side_by_side()
    }

    pub(super) fn open_review_selection(&mut self, cx: &mut Context<Self>) {
        self.reviews.current = None;
        self.choose_panel(Panel::Reviews, cx);
    }

    pub(super) fn refresh_reviews(&mut self, cx: &mut Context<Self>) {
        if let Some(review) = &self.reviews.current {
            self.run_review(ReviewAction::Inspect(review.id.clone()), cx);
            return;
        }
        let generation = self.reviews.begin();
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.reviews()).await;
                let _ = this.update(cx, |app, cx| {
                    if let Some(history) = app.reviews.finish(generation, result) {
                        app.reviews.recent = history;
                    }
                    cx.notify();
                });
            },
        )
        .detach();
        cx.notify();
    }

    fn run_review(&mut self, action: ReviewAction, cx: &mut Context<Self>) {
        let api = self.api.clone();
        let generation = self.reviews.begin();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.review(action)).await;
                let _ = this.update(cx, |app, cx| {
                    if let Some(review) = app.reviews.finish(generation, result) {
                        if app.reviews.current.is_none() && app.panel == Panel::Reviews {
                            app.details_scroll
                                .set_offset(gpui_kit::point(px(0.), px(0.)));
                        }
                        if review.active() {
                            app.poll_review(review.id.clone(), generation, cx);
                        }
                        app.reviews.show(review);
                    }
                    cx.notify();
                });
            },
        )
        .detach();
        cx.notify();
    }

    fn poll_review(&self, id: String, generation: u64, cx: &mut Context<Self>) {
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                smol::Timer::after(Duration::from_millis(1200)).await;
                let _ = this.update(cx, |app, cx| {
                    if app.right_open
                        && app.panel == Panel::Reviews
                        && app.reviews.generation == generation
                    {
                        app.run_review(ReviewAction::Inspect(id), cx);
                    }
                });
            },
        )
        .detach();
    }

    fn export_review(&self, id: String, csv: bool, cx: &mut Context<Self>) {
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.export_review(&id, csv)).await;
                let _ = this.update(cx, |app, cx| match result {
                    Ok(content) => {
                        app.save_export(content, if csv { "Review.csv" } else { "Review.md" }, cx)
                    }
                    Err(err) => app.notify(err.to_string(), red(), cx),
                });
            },
        )
        .detach();
    }

    pub(super) fn delete_review(&mut self, id: String, cx: &mut Context<Self>) {
        let generation = self.reviews.begin();
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.delete_review(&id)).await;
                let _ = this.update(cx, |app, cx| {
                    if app.reviews.finish(generation, result).is_some() {
                        app.reviews.current = None;
                        app.refresh_reviews(cx);
                    }
                    cx.notify();
                });
            },
        )
        .detach();
        cx.notify();
    }

    pub(super) fn render_reviews(&mut self, width: f32, cx: &mut Context<Self>) -> gpui_kit::Div {
        self.reviews.view.resize(width, self.reading_size);
        let state = &self.reviews;
        let panel = div()
            .flex()
            .flex_col()
            .gap_3()
            .when_some(state.error.clone(), |p, error| {
                p.child(div().text_color(red()).child(error)).child(
                    Button::new("retry-reviews")
                        .compact()
                        .secondary()
                        .label("Reload reviews")
                        .on_click(cx.listener(|app, _, _, cx| app.refresh_reviews(cx))),
                )
            });
        let Some(review) = &state.current else {
            return panel.child(self.review_library(cx));
        };
        let panel = panel.child(self.review_header(review, cx));
        if review.rows.is_empty() {
            return panel.child(div().text_color(muted()).child(if review.active() {
                "The first paper will appear here when its review finishes."
            } else {
                "This review has no saved excerpts."
            }));
        }
        panel
            .child(self.comparison_controls(review, cx))
            .child(self.review_matrix(review, cx))
    }

    fn review_library(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let state = &self.reviews;
        let scope = self.research.scope_count(&self.data);
        let count = scope.ok().flatten().unwrap_or_default();
        let scope_label = match &self.research.scope {
            Scope::Collection(tag) => format!("Collection · {tag}"),
            Scope::Selected if count > 0 => "Selected documents".to_string(),
            _ => "Choose indexed documents in the library or select a collection.".to_string(),
        };
        let mut panel = div()
            .flex()
            .flex_col()
            .gap_2()
            .child(div().text_size(px(17.)).font_weight(gpui_kit::FontWeight::SEMIBOLD)
                .child("Compare documents"))
            .child(div().text_color(muted()).child(
                "Save a local review of methods, findings and limitations with the original excerpts.",
            ))
            .child(div().text_color(text()).child(scope_label))
            .when_some(scope.err(), |panel, error| panel.child(div().text_color(yellow()).child(error)))
            .child(Input::new(&self.inputs.get(InputTarget::ReviewQuestion)).id("review-focus"))
            .child(Button::new("start-review")
                .primary()
                .label(match count {
                    0 => "Select documents first".into(),
                    1 => "Review 1 document".into(),
                    _ => format!("Review {count} documents"),
                })
                .disabled(count == 0 || state.loading || self.research.private)
                .on_click(cx.listener(|app, _, window, cx| {
                    if let Ok(Some(ids)) = app.research.document_ids(&app.data) {
                        let question = app.input_text(InputTarget::ReviewQuestion, cx);
                        app.focus.focus(window, cx);
                        app.run_review(ReviewAction::Start(ids, question), cx);
                    }
                })))
            .when(self.research.private, |p| p.child(div().text_color(yellow())
                .child("Leave private chat to save a new review.")))
            .child(div().mt_2().text_size(px(14.)).font_weight(gpui_kit::FontWeight::SEMIBOLD)
                .child("Recent reviews"));
        if state.recent.is_empty() && state.error.is_none() {
            panel = panel.child(div().text_color(muted()).child(if state.loading {
                "Loading reviews…"
            } else {
                "Your saved reviews will appear here."
            }));
        }
        for recent in &state.recent {
            let id = recent.id.clone();
            let status = format!("{}/{} · {}", recent.completed, recent.total, recent.status);
            let label = format!("{} · {status}", recent.title());
            panel = panel.child(
                Button::new(format!("review-{id}"))
                    .secondary()
                    .label(format!("{} · {status}", clamp_text(recent.title(), 20)))
                    .accessibility_label(label.clone())
                    .tooltip(label)
                    .disabled(state.loading)
                    .on_click(cx.listener(move |app, _, window, cx| {
                        app.focus.focus(window, cx);
                        app.run_review(ReviewAction::Inspect(id.clone()), cx)
                    })),
            );
        }
        panel
    }

    fn review_header(&self, review: &Review, cx: &mut Context<Self>) -> gpui_kit::Div {
        let id = review.id.clone();
        let cancel = id.clone();
        let resume = id.clone();
        let active = review.active();
        let mut actions = div()
            .flex()
            .items_center()
            .flex_wrap()
            .gap_1()
            .when(!active && self.reviews.error.is_none(), |row| {
                row.child(
                    Button::new("refresh-review")
                        .label("Refresh")
                        .tooltip("Reload review progress and check for changed papers")
                        .ghost()
                        .compact()
                        .disabled(self.reviews.loading)
                        .on_click(cx.listener(|app, _, _, cx| app.refresh_reviews(cx))),
                )
            })
            .when(active, |row| {
                row.child(
                    Button::new("cancel-review")
                        .label("Cancel")
                        .secondary()
                        .compact()
                        .on_click(cx.listener(move |app, _, _, cx| {
                            app.run_review(ReviewAction::Cancel(cancel.clone()), cx)
                        })),
                )
            })
            .when(
                !active && review.status != "completed" && review.total > 0,
                |row| {
                    row.child(
                        Button::new("resume-review")
                            .label("Resume")
                            .primary()
                            .compact()
                            .disabled(self.reviews.loading)
                            .on_click(cx.listener(move |app, _, _, cx| {
                                app.run_review(ReviewAction::Resume(resume.clone()), cx)
                            })),
                    )
                },
            );
        for (key, label, csv) in [
            ("export-review-md", "Markdown", false),
            ("export-review-csv", "CSV", true),
        ] {
            let review_id = id.clone();
            actions = actions.child(
                Button::new(key)
                    .label(label)
                    .tooltip(format!("Export the full review as {label}"))
                    .accessibility_label(format!("Export the full review as {label}"))
                    .compact()
                    .secondary()
                    .disabled(review.completed == 0)
                    .on_click(cx.listener(move |app, _, _, cx| {
                        app.export_review(review_id.clone(), csv, cx)
                    })),
            );
        }
        actions = actions.child(
            Button::new("delete-review")
                .label("Delete")
                .compact()
                .ghost()
                .disabled(active || self.reviews.loading)
                .on_click(cx.listener(move |app, _, window, cx| {
                    app.open_confirmation(
                        "Delete review?".into(),
                        "This permanently removes the saved comparison. Original documents stay in the library.".into(),
                        ConfirmationAction::Review(id.clone()),
                        window, cx,
                    );
                })),
        );
        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .flex_wrap()
                    .gap_1()
                    .child(
                        Button::new("all-reviews")
                            .ghost()
                            .compact()
                            .label("All reviews")
                            .on_click(cx.listener(|app, _, _, cx| app.open_review_selection(cx))),
                    )
                    .child(actions),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .flex_wrap()
                    .gap_2()
                    .child(
                        div()
                            .text_size(px(19.))
                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                            .whitespace_normal()
                            .child(review.title().to_owned()),
                    )
                    .child(div().text_color(muted()).text_size(px(13.)).child(format!(
                        "{} of {} reviewed · {}",
                        review.completed,
                        review.total,
                        humanize_key(&review.status)
                    ))),
            )
            .when_some(review.error.clone(), |p, error| {
                p.child(div().text_color(yellow()).child(error))
            })
    }
}
