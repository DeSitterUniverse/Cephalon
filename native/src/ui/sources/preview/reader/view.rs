//! The toolbar remains available during rendering and failures. The PDF and
//! saved evidence scroll independently, including at high magnification.
use super::*;
use gpui_kit::assets::IconName;

fn toolbar_row() -> gpui_kit::Div {
    div()
        .flex()
        .flex_none()
        .items_center()
        .gap_2()
        .px_3()
        .h(px(ROW_HEIGHT))
        .bg(panel())
        .border_b_1()
        .border_color(line())
}

impl NativeApp {
    fn reader_title(
        &self,
        source: &SourceChunk,
        preview: &PagePreview,
        show_excerpt: bool,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let cited = preview.target == PreviewTarget::Passage;
        let highlighted =
            matches!(&preview.state, PreviewState::Ready(page) if page.region.is_some());
        let loading = matches!(preview.state, PreviewState::Loading);
        toolbar_row()
            .child(
                Button::new(if loading {
                    "cancel-page"
                } else {
                    "collapse-page"
                })
                .label(if loading {
                    "Cancel preview"
                } else {
                    "Back to excerpt"
                })
                .compact()
                .secondary()
                .tooltip("Return to the saved quote · Esc")
                .on_click(cx.listener(|app, _, window, cx| {
                    app.close_reader(cx);
                    app.focus.focus(window, cx);
                })),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_size(px(15.))
                    .child(format!("{} · {}", source.label(), source.doc_name)),
            )
            .when(!cited || highlighted, |row| {
                row.child(
                    Button::new(if cited { "page-jump" } else { "page-return" })
                        .label(if cited {
                            "Jump to highlight"
                        } else {
                            "Return to citation"
                        })
                        .compact()
                        .secondary()
                        .tooltip("Show the cited passage on its page · Alt + J")
                        .on_click(cx.listener(|app, _, window, cx| app.jump_to_region(window, cx))),
                )
            })
            .child(
                Button::new("page-toggle-excerpt")
                    .label(if show_excerpt {
                        "Hide excerpt"
                    } else {
                        "Show excerpt"
                    })
                    .tooltip("Show the saved text and related figures alongside the PDF")
                    .aria_expanded(show_excerpt)
                    .compact()
                    .ghost()
                    .on_click(cx.listener(move |app, _, _, cx| {
                        if let Some(reader) = app
                            .evidence
                            .preview
                            .as_mut()
                            .and_then(|p| p.reader.as_mut())
                        {
                            reader.settings.show_excerpt = Some(!show_excerpt);
                            cx.notify();
                        }
                    })),
            )
    }

    fn reader_controls(
        &self,
        preview: &PagePreview,
        zoom: Zoom,
        layout: Option<&PageLayout>,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let current = preview.request.page_number;
        let page_label = match preview.page_count {
            Some(count) => format!("Page {current} of {count}"),
            None => format!("Page {current}"),
        };
        let status = match &preview.state {
            PreviewState::Ready(page) => page.description(&preview.target),
            PreviewState::Loading => "Rendering…",
            PreviewState::Failed(_) => "Preview unavailable",
        };
        let nav_button =
            |id: &'static str, movement, icon, label: &'static str, tooltip: &'static str| {
                Button::new(id)
                    .icon(icon)
                    .accessibility_label(label)
                    .tooltip(tooltip)
                    .compact()
                    .secondary()
                    .disabled(preview.destination(movement).is_none())
                    .on_click(cx.listener(move |app, _, _, cx| app.turn_page(movement, cx)))
            };
        let row = toolbar_row()
            .child(nav_button(
                "page-previous",
                PageMove::Previous,
                IconName::ChevronLeft,
                "Previous PDF page",
                "Previous page · Page Up",
            ))
            .child(
                div()
                    .id("page-position")
                    .test_support()
                    .role(gpui_kit::Role::Status)
                    .aria_label(format!("{page_label} · {status}"))
                    .text_size(px(13.))
                    .child(page_label),
            )
            .child(nav_button(
                "page-next",
                PageMove::Next,
                IconName::ChevronRight,
                "Next PDF page",
                "Next page · Page Down",
            ))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_size(px(13.))
                    .text_color(orange_light())
                    .child(status),
            );
        let Some(layout) = layout else { return row };
        let fit = |id: &'static str, label: &'static str, tooltip: &'static str, mode, command| {
            Button::new(id)
                .label(label)
                .tooltip(tooltip)
                .compact()
                .aria_selected(zoom == mode)
                .with_variant(if zoom == mode {
                    ButtonVariant::Secondary
                } else {
                    ButtonVariant::Ghost
                })
                .on_click(cx.listener(move |app, _, _, cx| app.zoom_page(command, cx)))
        };
        row.child(
            Button::new("page-zoom-out")
                .label("−")
                .compact()
                .secondary()
                .accessibility_label("Zoom out")
                .tooltip("Zoom out · Ctrl + minus")
                .disabled(layout.scale <= MIN_ZOOM)
                .on_click(cx.listener(|app, _, _, cx| app.zoom_page(ZoomCommand::Step(-1), cx))),
        )
        .child(
            div()
                .id("page-zoom-level")
                .test_support()
                .role(gpui_kit::Role::Status)
                .aria_label(format!("{:.0}% of available width", layout.scale * 100.))
                .text_size(px(13.))
                .text_color(muted())
                .child(format!("{:.2}×", layout.scale)),
        )
        .child(
            Button::new("page-zoom-in")
                .label("+")
                .compact()
                .secondary()
                .accessibility_label("Zoom in")
                .tooltip("Zoom in · Ctrl + plus")
                .disabled(layout.scale >= MAX_ZOOM)
                .on_click(cx.listener(|app, _, _, cx| app.zoom_page(ZoomCommand::Step(1), cx))),
        )
        .child(fit(
            "page-zoom-fit",
            "Fit width",
            "Fit width · Ctrl + 0",
            Zoom::Width,
            ZoomCommand::FitWidth,
        ))
        .child(fit(
            "page-fit-whole",
            "Fit page",
            "Fit whole page · Ctrl + 9",
            Zoom::Page,
            ZoomCommand::FitPage,
        ))
    }

    fn reader_excerpt(
        &self,
        source: &SourceChunk,
        passages: &Passages<'_>,
        preview: &PagePreview,
        reader: &Reader,
        width: Pixels,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let selected = passages.selected();
        let mut content = div().flex().flex_col().p_3().gap_3().child(
            div()
                .flex()
                .justify_between()
                .items_center()
                .child(
                    div()
                        .text_size(px(14.))
                        .text_color(orange_light())
                        .child("Saved excerpt"),
                )
                .child(
                    Button::new("reader-copy")
                        .label("Copy quote")
                        .compact()
                        .secondary()
                        .tooltip("Copy the selected excerpt · Alt + C")
                        .disabled(selected.text.is_empty())
                        .on_click(cx.listener(|app, _, _, cx| app.copy_passage(cx))),
                ),
        );
        if let Some(answer) = self.selected_answer().filter(|a| a.sources.len() > 1) {
            if let Some(current) = self.evidence.current_index(answer) {
                content = content.child(self.source_navigation(current, answer.sources.len(), cx));
            }
        }
        content = content
            .when(passages.items.len() > 1, |content| {
                content.child(self.passage_navigation(passages, cx))
            })
            .child(
                div()
                    .text_size(px(13.))
                    .text_color(muted())
                    .whitespace_normal()
                    .child(source.passage_location(passages, true)),
            )
            .child(self.saved_excerpt("reader-quote", selected.text.to_owned()))
            .when_some(
                self.figure_controls(source, selected, &preview.target, cx),
                |content, controls| content.child(controls),
            )
            .when_some(self.render_local_vision(cx), |content, vision| {
                content.child(vision)
            });
        div()
            .id("reader-excerpt")
            .w(width)
            .flex_none()
            .h_full()
            .border_l_1()
            .border_color(line())
            .bg(panel())
            .overflow_y_scroll()
            .track_scroll(&reader.excerpt_scroll)
            .child(content)
            .scrollbar(&reader.excerpt_scroll, ScrollbarAxis::Vertical)
    }

    fn reader_canvas(
        &self,
        preview: &PagePreview,
        reader: &Reader,
        viewport: Size<Pixels>,
        layout: Option<&PageLayout>,
        cx: &mut Context<Self>,
    ) -> gpui_kit::AnyElement {
        let layer = div().flex_1().min_w_0().min_h_0();
        let (PreviewState::Ready(page), Some(layout)) = (&preview.state, layout) else {
            let message = match &preview.state {
                PreviewState::Failed(message) => message.clone(),
                _ => format!(
                    "Rendering page {} on this device…",
                    preview.request.page_number
                ),
            };
            return layer
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap_3()
                .p_3()
                .child(
                    div()
                        .id("reader-message")
                        .test_support()
                        .role(gpui_kit::Role::Status)
                        .aria_label(message.clone())
                        .text_size(px(14.))
                        .whitespace_normal()
                        .text_color(muted())
                        .child(message),
                )
                .when(matches!(preview.state, PreviewState::Failed(_)), |layer| {
                    layer.child(
                        Button::new("retry-reader")
                            .label("Retry page")
                            .secondary()
                            .on_click(cx.listener(|app, _, _, cx| app.request_page_preview(cx))),
                    )
                })
                .into_any_element();
        };
        if reader.scroll.bounds().size.width == px(0.) {
            reader.reveal(page, viewport);
        }
        layer
            .id("pdf-reader-scroll")
            .overflow_scroll()
            .track_scroll(&reader.scroll)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_center()
                    .w((layout.image.width + px(2. * GUTTER)).max(viewport.width))
                    .h((layout.image.height + px(2. * GUTTER)).max(viewport.height))
                    .child(
                        img(page.image.clone())
                            .id("pdf-reader-image")
                            .flex_none()
                            .w(layout.image.width)
                            .h(layout.image.height),
                    ),
            )
            .scrollbar(&reader.scroll, ScrollbarAxis::Both)
            .into_any_element()
    }

    pub(in crate::ui) fn render_page_reader(
        &self,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Option<gpui_kit::Div> {
        let preview = self.evidence.preview.as_ref()?;
        let reader = preview.reader.as_ref()?;
        let (_, source) = self.preview_source()?;
        let passages = source.passages(self.evidence.passage);
        let ocr = passages.ocr_notice(source, true);
        let window_size = window.viewport_size();
        let rail = reader.excerpt_width(window_size.width);
        let rows = if ocr.is_some() { 3. } else { 2. };
        let viewport = size(
            (window_size.width - rail.unwrap_or_default()).max(px(1.)),
            (window_size.height - px(ROW_HEIGHT * rows)).max(px(1.)),
        );
        let zoom = reader.settings.zoom;
        let layout = match &preview.state {
            PreviewState::Ready(page) => Some(PageLayout::new(page, viewport, zoom)),
            _ => None,
        };
        let body = div()
            .flex()
            .flex_1()
            .min_h_0()
            .min_w_0()
            .child(self.reader_canvas(preview, reader, viewport, layout.as_ref(), cx))
            .when_some(rail, |body, width| {
                body.child(self.reader_excerpt(source, &passages, preview, reader, width, cx))
            });
        Some(
            div()
                .size_full()
                .flex()
                .flex_col()
                .bg(bg())
                .text_color(text())
                .child(self.reader_title(source, preview, rail.is_some(), cx))
                .child(self.reader_controls(preview, zoom, layout.as_ref(), cx))
                .when_some(ocr, |view, notice| {
                    view.child(toolbar_row().child(ocr_warning("reader-ocr", notice)))
                })
                .child(body),
        )
    }
}
