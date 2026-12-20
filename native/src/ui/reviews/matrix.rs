//! Render topics as rows so the same question lines up across studies.
//! Full evidence is revealed below the row instead of squeezing a source
//! inspector into each column.
use super::*;
use crate::api::reviews::ReviewCell;
use gpui_kit::TestSupportExt;

fn cell_label(cell: Option<&ReviewCell>) -> (&'static str, gpui_kit::Rgba) {
    match cell.map(|c| c.status.as_str()) {
        Some("sufficient") if cell.is_some_and(|c| c.evidence.is_empty()) => {
            ("Excerpt unavailable", muted())
        }
        Some("sufficient") => ("Excerpt found", green()),
        Some("conflicting") => ("Possible conflict", red()),
        Some("partial") => ("Partial evidence", yellow()),
        Some("missing") => ("No matching excerpt", yellow()),
        _ => ("Unchecked", muted()),
    }
}

impl NativeApp {
    fn paper_heading(
        &self,
        index: usize,
        paper: &ReviewRow,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let current = paper.version().is_some_and(|pin| pin.matches(&self.data));
        let view = &self.reviews.view;
        let mut heading = div().flex().items_center().justify_between().gap_1().child(
            div()
                .text_size(px(12.))
                .text_color(muted())
                .child(format!("Paper {}", index + 1)),
        );
        if view.can_keep_paper() {
            let held = view.reference == Some(index);
            let (action, hint, style) = if held {
                (
                    "Release",
                    "Restore the original order",
                    ButtonVariant::Secondary,
                )
            } else {
                (
                    "Keep in view",
                    "Keep this paper first as you browse. Changing filters releases it.",
                    ButtonVariant::Ghost,
                )
            };
            heading = heading.child(
                Button::new(format!("review-keep-{index}"))
                    .compact()
                    .label(action)
                    .aria_selected(held)
                    .accessibility_label(format!("{action} · {}", paper.doc_name))
                    .tooltip(hint)
                    .with_variant(style)
                    .on_click(cx.listener(move |app, _, _, cx| {
                        app.reviews.view.toggle_reference(index);
                        cx.notify();
                    })),
            );
        }
        div()
            .id(SharedString::from(format!("review-paper-{index}")))
            .test_support()
            .role(gpui_kit::Role::Group)
            .aria_label(format!("Paper {} · {}", index + 1, paper.doc_name))
            .min_w_0()
            .flex()
            .flex_col()
            .gap_1()
            .child(heading)
            .child(
                div()
                    .text_size(px(15.))
                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                    .whitespace_normal()
                    .child(paper.doc_name.clone()),
            )
            .when(!current, |title| {
                title.child(
                    div()
                        .text_size(px(12.))
                        .text_color(yellow())
                        .child("Saved version · current file unavailable or changed"),
                )
            })
    }

    pub(in crate::ui) fn review_shortcut(
        &mut self,
        event: &KeyDownEvent,
        cx: &mut Context<Self>,
    ) -> bool {
        let modifiers = &event.keystroke.modifiers;
        if !self.right_open
            || self.panel != Panel::Reviews
            || self.reviews.current.is_none()
            || !modifiers.alt
            || modifiers.control
            || modifiers.shift
        {
            return false;
        }
        let forward = match event.keystroke.key.as_str() {
            "left" => false,
            "right" => true,
            _ => return false,
        };
        self.move_review_page(forward, cx);
        cx.stop_propagation();
        true
    }

    fn move_review_page(&mut self, forward: bool, cx: &mut Context<Self>) {
        let view = &mut self.reviews.view;
        let old = view.first;
        view.move_page(forward);
        if view.first != old {
            self.details_scroll
                .set_offset(gpui_kit::point(px(0.), px(0.)));
            cx.notify();
        }
    }

    fn paper_navigation(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let view = &self.reviews.view;
        let start = view.first + 1;
        let end = view.first + view.page().len() - usize::from(view.reference.is_some());
        let range = match view.reference {
            Some(index) => {
                let others = view.visible.len() - 1;
                let position = if start == end {
                    start.to_string()
                } else {
                    format!("{start}–{end}")
                };
                format!("Paper {} with {position} of {others} others", index + 1)
            }
            None => format!("Papers {start}–{end} of {}", view.visible.len()),
        };
        div()
            .flex()
            .items_center()
            .flex_wrap()
            .gap_2()
            .child(
                Button::new("review-prev")
                    .label("Previous")
                    .accessibility_label("Previous papers")
                    .tooltip("Previous papers · Alt + Left")
                    .compact()
                    .secondary()
                    .disabled(view.first == 0)
                    .on_click(cx.listener(|app, _, _, cx| app.move_review_page(false, cx))),
            )
            .child(
                div()
                    .id("review-page-position")
                    .test_support()
                    .role(gpui_kit::Role::Status)
                    .aria_label(format!("Showing {range}"))
                    .text_color(muted())
                    .child(range),
            )
            .child(
                Button::new("review-next")
                    .label("Next")
                    .accessibility_label("Next papers")
                    .tooltip("Next papers · Alt + Right")
                    .compact()
                    .secondary()
                    .disabled(!view.has_next())
                    .on_click(cx.listener(|app, _, _, cx| app.move_review_page(true, cx))),
            )
    }

    pub(super) fn review_matrix(&self, review: &Review, cx: &mut Context<Self>) -> gpui_kit::Div {
        let view = &self.reviews.view;
        let mut grid = div().flex().flex_col().gap_2();
        if view.visible.is_empty() {
            return grid.child(
                div()
                    .text_color(muted())
                    .child("No papers match this filter. Choose All to see every paper."),
            );
        }
        if view.first != 0 || view.has_next() {
            grid = grid.child(self.paper_navigation(cx));
        }
        let topics = COLUMNS
            .into_iter()
            .filter(|(key, _)| view.topic.is_none_or(|topic| topic == *key));
        if view.stacked() {
            for index in view.page() {
                let paper = &review.rows[index];
                let mut group = div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(self.paper_heading(index, paper, cx));
                for topic in topics.clone() {
                    group = group.child(self.review_cell(index, paper, topic, cx));
                    if view.expanded == Some((index, topic.0)) {
                        group = group.child(self.review_excerpts(index, paper, topic.0, cx));
                    }
                }
                grid = grid.child(group);
            }
            return grid;
        }

        let mut headings = div().flex().gap_2();
        for index in view.page() {
            headings = headings.child(div().flex_1().min_w_0().px_2().child(self.paper_heading(
                index,
                &review.rows[index],
                cx,
            )));
        }
        grid = grid.child(headings);
        for topic in topics {
            let mut row = div().flex().gap_2();
            for index in view.page() {
                row = row.child(
                    self.review_cell(index, &review.rows[index], topic, cx)
                        .flex_1()
                        .min_w_0(),
                );
            }
            grid = grid
                .child(
                    div()
                        .text_color(orange_light())
                        .text_size(px(14.))
                        .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                        .child(topic.1),
                )
                .child(row);
            if let Some((index, column)) = view.expanded.filter(|(_, column)| *column == topic.0) {
                grid = grid.child(self.review_excerpts(index, &review.rows[index], column, cx));
            }
        }
        grid
    }

    fn review_cell(
        &self,
        index: usize,
        paper: &ReviewRow,
        (column, title): (&'static str, &'static str),
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let view = &self.reviews.view;
        let open = view.expanded == Some((index, column));
        let cell = paper.cells.get(column);
        let (status, color) = cell_label(cell);
        let evidence = cell.map_or(&[][..], |cell| cell.evidence.as_slice());
        let label = if view.stacked() {
            format!("{title} · {status}")
        } else {
            status.to_owned()
        };
        let mut header = div()
            .min_h(px(28.))
            .flex()
            .flex_wrap()
            .gap_1()
            .items_center()
            .justify_between()
            .child(
                div()
                    .id(SharedString::from(format!(
                        "review-status-{index}-{column}"
                    )))
                    .test_support()
                    .role(gpui_kit::Role::Label)
                    .aria_label(format!("{} · {title} · {status}", paper.doc_name))
                    .text_size(px(13.))
                    .text_color(color)
                    .child(label),
            );
        if !evidence.is_empty() {
            let action = if open { "Hide details" } else { "Show details" };
            header = header.child(
                Button::new(format!("review-cell-{index}-{column}"))
                    .compact()
                    .aria_expanded(open)
                    .accessibility_label(format!("{action} · {title} · {}", paper.doc_name))
                    .label(action)
                    .with_variant(if open {
                        ButtonVariant::Secondary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .on_click(cx.listener(move |app, _, _, cx| {
                        app.reviews.view.expanded = (!open).then_some((index, column));
                        cx.notify();
                    })),
            );
        }
        let mut card = div()
            .flex()
            .flex_col()
            .gap_1()
            .rounded_lg()
            .bg(panel_2())
            .p_2()
            .child(header);
        if evidence.is_empty()
            && cell.is_some_and(|c| matches!(c.status.as_str(), "conflicting" | "partial"))
        {
            return card.child(
                div()
                    .text_size(px(13.))
                    .text_color(muted())
                    .child("Excerpt unavailable in this review."),
            );
        }
        if !view.side_by_side() && view.topic.is_none() {
            return card;
        }
        for source in evidence {
            let location = source.location();
            let reference = if location.is_empty() {
                source.label()
            } else {
                format!("{} · {}", source.label(), clamp_text(&location, 52))
            };
            let quote = if view.topic.is_some() {
                source.quote().to_string()
            } else {
                clamp_text(source.quote(), 180)
            };
            card = card
                .child(
                    div()
                        .text_size(px(self.reading_size))
                        .whitespace_normal()
                        .child(quote),
                )
                .child(
                    div()
                        .text_size(px(12.))
                        .text_color(muted())
                        .child(reference),
                );
        }
        card
    }

    fn review_excerpts(
        &self,
        index: usize,
        paper: &ReviewRow,
        column: &str,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let mut details = div().flex().flex_col().gap_2();
        if let Some(cell) = paper.cells.get(column) {
            for (j, source) in cell.evidence.iter().enumerate() {
                details = details.child(self.evidence_card(
                    source,
                    &format!("review-{index}-{column}-{j}"),
                    cx,
                ));
            }
        }
        details
    }
}
