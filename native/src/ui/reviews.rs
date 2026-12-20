//! A compact matrix shows one group of documents at a time. The selected
//! cell uses the same immutable evidence view as a citation in an answer.
use super::*;
use crate::api::reviews::{Review, ReviewAction};
mod compare;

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

impl NativeApp {
    pub(super) fn refresh_reviews(&mut self, cx: &mut Context<Self>) {
        if let Some(review) = &self.reviews.current {
            self.run_review(ReviewAction::Inspect(review.id.clone()), cx);
            return;
        }
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.reviews()).await;
                let _ = this.update(cx, |app, cx| {
                    match result {
                        Ok(history) => {
                            app.reviews.recent = history;
                            app.reviews.error = None;
                        }
                        Err(err) => app.reviews.error = Some(err.to_string()),
                    }
                    cx.notify();
                });
            },
        )
        .detach();
    }

    fn run_review(&mut self, action: ReviewAction, cx: &mut Context<Self>) {
        let api = self.api.clone();
        let state = &mut self.reviews;
        state.generation = state.generation.wrapping_add(1);
        state.loading = true;
        state.error = None;
        let generation = state.generation;
        cx.spawn(async move|this:gpui_kit::WeakEntity<Self>,cx:&mut gpui_kit::AsyncApp|{
            let result=smol::unblock(move||api.review(action)).await;
            let _=this.update(cx,|app,cx|{
                let state=&mut app.reviews;
                if generation!=state.generation{return;}
                state.loading=false;
                match result {
                    Ok(review)=>{
                        let active=review.active();
                        let id=review.id.clone();
                        if state.current.as_ref().is_none_or(|old|old.id!=id) {
                            state.view = Default::default();
                        }
                        state.view.refresh(&review);
                        state.current=Some(review);
                        if active {
                            cx.spawn(async move |this:gpui_kit::WeakEntity<Self>,cx:&mut gpui_kit::AsyncApp|{
                                smol::Timer::after(Duration::from_millis(1200)).await;
                                let _=this.update(cx,|app,cx|{
                                    if app.right_open && app.panel==Panel::Reviews && app.reviews.generation==generation {
                                        app.run_review(ReviewAction::Inspect(id),cx);
                                    }
                                });
                            }).detach();
                        }
                    }
                    Err(err)=>state.error=Some(err.to_string()),
                }
                cx.notify();
            });
        }).detach();
        cx.notify();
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
        self.reviews.generation = self.reviews.generation.wrapping_add(1);
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.delete_review(&id)).await;
                let _ = this.update(cx, |app, cx| match result {
                    Ok(_) => {
                        app.reviews.current = None;
                        app.reviews.loading = false;
                        app.refresh_reviews(cx);
                        cx.notify();
                    }
                    Err(err) => app.notify(err.to_string(), red(), cx),
                });
            },
        )
        .detach();
    }

    pub(super) fn render_reviews(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let state = &self.reviews;
        let mut panel = div()
            .flex()
            .flex_col()
            .gap_3()
            .when_some(state.error.clone(), |p, error| {
                p.child(div().text_color(red()).child(error))
            });
        let Some(review) = &state.current else {
            let count = self
                .research
                .scope_count(&self.data)
                .ok()
                .flatten()
                .unwrap_or(0);
            panel=panel.child(div().text_color(text()).text_size(px(17.)).child("Compare documents"))
                .child(div().text_color(muted()).child("Select indexed files or a collection. This saves a local review of methods, findings and limitations using excerpts from those files."))
                .child(Input::new(&self.inputs.get(InputTarget::ReviewQuestion)).id("review-focus"))
                .child(Button::new("start-review").primary()
                    .label(if count==0 {"Select documents first".into()} else {format!("Review {count} documents")})
                    .disabled(count==0||state.loading||self.research.private)
                    .on_click(cx.listener(|app,_,_,cx|{
                        if let Ok(Some(ids))=app.research.document_ids(&app.data) {
                            let question=app.input_text(InputTarget::ReviewQuestion,cx);
                            app.run_review(ReviewAction::Start(ids,question),cx);
                        }
                    })))
                .when(self.research.private,|p|p.child(div().text_color(yellow()).child("Leave private chat to save a new review.")))
                .child(div().text_color(muted()).child("Recent reviews"));
            for recent in &state.recent {
                let id = recent.id.clone();
                let question = if recent.question.is_empty() {
                    "All topics".into()
                } else {
                    clamp_text(&recent.question, 18)
                };
                panel = panel.child(
                    Button::new(format!("review-{id}"))
                        .secondary()
                        .label(format!(
                            "{question} · {}/{} · {}",
                            recent.completed, recent.total, recent.status
                        ))
                        .disabled(state.loading)
                        .on_click(cx.listener(move |app, _, _, cx| {
                            app.run_review(ReviewAction::Inspect(id.clone()), cx)
                        })),
                );
            }
            return panel;
        };
        let id = review.id.clone();
        let cancel = id.clone();
        let resume = id.clone();
        let csv = id.clone();
        let md = id.clone();
        let active = review.active();
        panel=panel.child(Button::new("all-reviews").ghost().compact().label("All reviews").on_click(cx.listener(|app,_,_,cx|{
            app.reviews.generation=app.reviews.generation.wrapping_add(1);
            app.reviews.current=None;
            app.reviews.loading=false;
            app.refresh_reviews(cx);
            cx.notify();
        })))
        .child(div().text_size(px(17.)).child(if review.question.is_empty() {"All topics".into()} else {review.question.clone()}))
        .child(format!("{} of {} reviewed · {}",review.completed,review.total,review.status))
        .when_some(review.error.clone(),|p,error|p.child(div().text_color(yellow()).child(error)))
        .child(div().flex().flex_wrap().gap_1()
            .when(active,|row|row.child(Button::new("cancel-review").label("Cancel").secondary().compact()
                .on_click(cx.listener(move|app,_,_,cx|app.run_review(ReviewAction::Cancel(cancel.clone()),cx)))))
            .when(!active && review.status!="completed",|row|row.child(Button::new("resume-review").label("Resume").primary().compact().disabled(state.loading)
                .on_click(cx.listener(move |app,_,_,cx|app.run_review(ReviewAction::Resume(resume.clone()),cx)))))
            .child(Button::new("export-review-md").label("Markdown").compact().secondary().disabled(review.completed==0)
                .on_click(cx.listener(move|app,_,_,cx|app.export_review(md.clone(),false,cx))))
            .child(Button::new("export-review-csv").label("CSV").compact().secondary().disabled(review.completed==0)
                .on_click(cx.listener(move|app,_,_,cx|app.export_review(csv.clone(),true,cx))))
            .child(Button::new("delete-review").label("Delete").compact().ghost().disabled(active)
                .on_click(cx.listener(move|app,_,window,cx|app.open_confirmation("Delete review?".into(),"This permanently removes the saved comparison. Original documents stay in the library.".into(),ConfirmationAction::Review(id.clone()),window,cx)))))
        .child(self.comparison_controls(review, cx));
        let view = &state.view;
        let count = view.visible.len();
        if count == 0 && !review.rows.is_empty() {
            return panel.child(
                div()
                    .text_color(muted())
                    .child("No papers match this filter."),
            );
        }
        if count > PAGE {
            panel = panel.child(
                div()
                    .flex()
                    .gap_1()
                    .items_center()
                    .child(
                        Button::new("review-prev")
                            .label("Previous")
                            .compact()
                            .secondary()
                            .disabled(view.first == 0)
                            .on_click(cx.listener(|app, _, _, cx| {
                                app.reviews.view.first =
                                    app.reviews.view.first.saturating_sub(PAGE);
                                app.reviews.view.expanded = None;
                                cx.notify();
                            })),
                    )
                    .child(format!(
                        "{}–{} of {}",
                        view.first + 1,
                        (view.first + PAGE).min(count),
                        count
                    ))
                    .child(
                        Button::new("review-next")
                            .label("Next")
                            .compact()
                            .secondary()
                            .disabled(view.first + PAGE >= count)
                            .on_click(cx.listener(|app, _, _, cx| {
                                app.reviews.view.first += PAGE;
                                app.reviews.view.expanded = None;
                                cx.notify();
                            })),
                    ),
            );
        }
        for &i in view.visible.iter().skip(view.first).take(PAGE) {
            let row = &review.rows[i];
            let mut card = div()
                .flex()
                .flex_col()
                .gap_1()
                .p_2()
                .rounded_lg()
                .bg(panel_2())
                .child(row.doc_name.clone());
            for (column, label) in COLUMNS {
                if view.topic.is_some_and(|topic| topic != column) {
                    continue;
                }
                let Some(cell) = row.cells.get(column) else {
                    continue;
                };
                let open = view.topic.is_some() || view.expanded == Some((i, column));
                let status = match cell.status.as_str() {
                    "sufficient" => "Evidence found",
                    "missing" => "Missing",
                    "conflicting" => "Conflict",
                    "partial" => "Partial",
                    _ => "Unchecked",
                };
                if view.topic.is_some() {
                    let color = match cell.status.as_str() {
                        "sufficient" => green(),
                        "conflicting" => red(),
                        _ => yellow(),
                    };
                    card = card.child(
                        div()
                            .text_size(px(12.))
                            .text_color(color)
                            .child(format!("{label} · {status}")),
                    );
                } else {
                    card = card.child(
                        Button::new(format!("review-cell-{i}-{column}"))
                            .label(format!("{label} · {status}"))
                            .compact()
                            .aria_expanded(open)
                            .with_variant(if open {
                                ButtonVariant::Primary
                            } else {
                                ButtonVariant::Secondary
                            })
                            .disabled(cell.evidence.is_empty())
                            .on_click(cx.listener(move |app, _, _, cx| {
                                app.reviews.view.expanded = (!open).then_some((i, column));
                                cx.notify();
                            })),
                    );
                }
                if open {
                    for (j, source) in cell.evidence.iter().enumerate() {
                        card = card.child(self.evidence_card(
                            source,
                            &format!("review-{i}-{column}-{j}"),
                            cx,
                        ));
                    }
                }
            }
            panel = panel.child(card);
        }
        panel
    }
}
