//! A single, in-memory page belongs to one citation. Neither the image source
//! nor its filename is ever interpreted as a URL or opened by the frontend.
use super::*;
use crate::api::{PagePreviewRequest, PreviewPng};
use gpui_kit::component::scroll::{ScrollableElement, ScrollbarAxis};
use gpui_kit::{img, point, RenderImage};
use std::io::Cursor;

pub(super) struct PagePreview {
    request: Arc<PagePreviewRequest>,
    answer_id: Option<String>,
    chunk_id: String,
    state: PreviewState,
}

enum PreviewState {
    Loading,
    Failed(String),
    Ready(Page),
}

struct Page {
    image: Arc<RenderImage>,
    highlighted: bool,
    reader: Option<Reader>,
}

#[derive(Default)]
struct Reader {
    zoom_step: u8,
    scroll: ScrollHandle,
}

impl Reader {
    const MAX_STEP: u8 = 6;

    fn scale(&self) -> f32 {
        1. + self.zoom_step as f32 * 0.25
    }

    fn zoom(&mut self, delta: i8) {
        let old = self.scale();
        self.zoom_step = if delta == 0 {
            0
        } else {
            self.zoom_step
                .saturating_add_signed(delta)
                .min(Self::MAX_STEP)
        };
        let offset = self.scroll.offset();
        let ratio = self.scale() / old;
        self.scroll
            .set_offset(point(offset.x * ratio, offset.y * ratio));
    }
}

fn valid_region(bounds: Option<&[f64]>) -> Option<[f64; 4]> {
    let region: [f64; 4] = bounds?.try_into().ok()?;
    let [x0, y0, x1, y1] = region;
    (region.iter().all(|v| v.is_finite() && *v >= 0.) && x1 > x0 && y1 > y0).then_some(region)
}

impl SourceChunk {
    pub(super) fn page_region(&self) -> Option<[f64; 4]> {
        let table = self.table_id.is_some()
            || self.block_type.as_deref() == Some("table")
            || matches!(self.source_kind.as_deref(), Some("cell" | "table"));
        let text_bounds = valid_region(self.bounding_box.as_deref());
        let table_bounds = valid_region(self.table_bounding_box.as_deref());
        if table {
            table_bounds.or(text_bounds)
        } else {
            text_bounds.or(table_bounds)
        }
    }

    fn page_request(&self, document: &Document) -> Option<PagePreviewRequest> {
        if self.doc_id != document.id
            || !document.current()
            || self.version_state(Some(document)) != "current"
        {
            return None;
        }
        let pdf = if document.path.is_empty() {
            document.kind.as_deref().is_some_and(|kind| {
                matches!(
                    kind.to_ascii_lowercase().as_str(),
                    "pdf" | ".pdf" | "application/pdf"
                )
            }) || document.name.to_ascii_lowercase().ends_with(".pdf")
        } else {
            std::path::Path::new(&document.path)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("pdf"))
        };
        if !pdf {
            return None;
        }
        Some(PagePreviewRequest {
            doc_id: self.doc_id.clone(),
            document_version: self
                .document_version
                .clone()
                .filter(|v| !v.trim().is_empty())?,
            index_generation: self.provenance["index_generation"]
                .as_str()
                .map(str::to_owned),
            page_number: self.page_number.filter(|page| *page > 0)?,
            bounding_box: self.page_region(),
        })
    }
}

fn decode_page(png: PreviewPng) -> Result<(Arc<RenderImage>, bool), String> {
    let mut reader =
        image::ImageReader::with_format(Cursor::new(png.bytes), image::ImageFormat::Png);
    let mut limits = image::Limits::default();
    // The local renderer produces at most 1,600 px per side. Bound decoded
    // memory separately from the transport limit, including compressed images.
    limits.max_image_width = Some(2048);
    limits.max_image_height = Some(2048);
    limits.max_alloc = Some(32 * 1024 * 1024);
    reader.limits(limits);
    let mut pixels = reader
        .decode()
        .map_err(|_| "This page image is invalid or too large.".to_owned())?
        .into_rgba8();
    // GPUI expects a BGRA buffer.
    for pixel in pixels.pixels_mut() {
        pixel.0.swap(0, 2);
    }
    let image = RenderImage::new(vec![image::Frame::new(pixels)]);
    Ok((Arc::new(image), png.highlighted))
}

fn preview_error(error: ApiError) -> String {
    match error.status {
        Some(409 | 404) => {
            "The cited revision is no longer available. The saved quote is still shown.".into()
        }
        Some(422) => "The page or region could not be verified for this PDF.".into(),
        Some(429) => "The PDF renderer is busy. Try again in a moment.".into(),
        Some(504) => "The PDF took too long to render.".into(),
        _ => format!("Could not preview this page. {}", error.message),
    }
}

impl Page {
    fn caption(&self, page_number: i64) -> String {
        let region = if self.highlighted {
            "Cited region highlighted"
        } else {
            "Page only · No highlight"
        };
        format!("Page {page_number} · {region}")
    }
}

impl NativeApp {
    fn pdf_request(&self, source: &SourceChunk) -> Option<PagePreviewRequest> {
        source.page_request(self.data.document(&source.doc_id)?)
    }

    fn preview_source(&self) -> Option<(&ChatMessage, &SourceChunk)> {
        if self.boot != BootState::Ready || !self.right_open || self.panel != Panel::Sources {
            return None;
        }
        let answer = self.selected_answer()?;
        let source = answer.sources.get(self.evidence.current_index(answer))?;
        Some((answer, source))
    }

    fn request_page_preview(&mut self, cx: &mut Context<Self>) {
        let Some((answer, source)) = self.preview_source() else {
            return;
        };
        let Some(request) = self.pdf_request(source) else {
            return;
        };
        if self
            .evidence
            .preview
            .as_ref()
            .is_some_and(|p| !matches!(p.state, PreviewState::Failed(_)))
        {
            return;
        }
        let request = Arc::new(request);
        self.evidence.preview = Some(PagePreview {
            request: request.clone(),
            answer_id: answer.id.clone(),
            chunk_id: source.chunk_id.clone(),
            state: PreviewState::Loading,
        });

        let api = self.api.clone();
        let work = request.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || {
                    let png = api.page_preview(&work).map_err(preview_error)?;
                    decode_page(png)
                })
                .await;
                let _ = this.update(cx, |app, cx| {
                    app.reconcile_page_preview(cx);
                    // Opening the same citation again still creates a new request.
                    let Some(preview) = app
                        .evidence
                        .preview
                        .as_mut()
                        .filter(|p| Arc::ptr_eq(&p.request, &request))
                    else {
                        return;
                    };
                    preview.state = match result {
                        Ok((image, highlighted)) => PreviewState::Ready(Page {
                            image,
                            highlighted,
                            reader: None,
                        }),
                        Err(error) => PreviewState::Failed(error),
                    };
                    cx.notify();
                });
            },
        )
        .detach();
        cx.notify();
    }

    pub(in crate::ui) fn clear_page_preview(&mut self, cx: &mut Context<Self>) {
        if let Some(PagePreview {
            state: PreviewState::Ready(page),
            ..
        }) = self.evidence.preview.take()
        {
            // GPUI temporarily removes the active window from App during an update.
            cx.defer(move |cx| cx.drop_image(page.image, None));
        }
    }

    pub(in crate::ui) fn reconcile_page_preview(&mut self, cx: &mut Context<Self>) {
        let Some(preview) = self.evidence.preview.as_ref() else {
            return;
        };
        let current = self.preview_source().is_some_and(|(answer, source)| {
            answer.id == preview.answer_id
                && source.chunk_id == preview.chunk_id
                && self.pdf_request(source).as_ref() == Some(&*preview.request)
        });
        if !current {
            self.clear_page_preview(cx);
        }
    }

    fn ready_page_mut(&mut self) -> Option<&mut Page> {
        match &mut self.evidence.preview.as_mut()?.state {
            PreviewState::Ready(page) => Some(page),
            _ => None,
        }
    }

    fn set_page_reader(&mut self, open: bool, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(page) = self.ready_page_mut() {
            page.reader = open.then(Reader::default);
            self.focus.focus(window, cx);
            cx.notify();
        }
    }

    fn zoom_page(&mut self, step: i8, cx: &mut Context<Self>) {
        if let Some(reader) = self.ready_page_mut().and_then(|p| p.reader.as_mut()) {
            reader.zoom(step);
            cx.notify();
        }
    }

    pub(in crate::ui) fn handle_page_reader_key(
        &mut self,
        event: &KeyDownEvent,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some(page) = self.ready_page_mut() else {
            return false;
        };
        let Some(reader) = page.reader.as_mut() else {
            return false;
        };
        let offset = reader.scroll.offset();
        let modifiers = &event.keystroke.modifiers;
        let step = px(64.);
        match event.keystroke.key.as_str() {
            "escape" => page.reader = None,
            "=" | "+" if modifiers.control => reader.zoom(1),
            "-" if modifiers.control => reader.zoom(-1),
            "0" if modifiers.control => reader.zoom(0),
            "left" if !modifiers.alt => reader.scroll.set_offset(point(offset.x + step, offset.y)),
            "right" if !modifiers.alt => reader.scroll.set_offset(point(offset.x - step, offset.y)),
            "up" => reader.scroll.set_offset(point(offset.x, offset.y + step)),
            "down" => reader.scroll.set_offset(point(offset.x, offset.y - step)),
            _ => return false,
        }
        cx.stop_propagation();
        cx.notify();
        true
    }

    pub(super) fn render_page_preview(
        &self,
        source: &SourceChunk,
        cx: &mut Context<Self>,
    ) -> Option<gpui_kit::Div> {
        let request = self.pdf_request(source)?;
        let mut pane = div().flex().flex_col().gap_2();
        let state = self.evidence.preview.as_ref().map(|preview| &preview.state);
        let mut actions = div().flex().items_center().flex_wrap().gap_1();
        match state {
            Some(PreviewState::Ready(page)) => {
                pane = pane
                    .child(
                        div()
                            .text_color(orange_light())
                            .text_size(px(13.))
                            .child(page.caption(request.page_number)),
                    )
                    .child(
                        div().bg(panel_3()).rounded_lg().p_2().child(
                            img(page.image.clone())
                                .id("pdf-thumbnail")
                                .w_full()
                                .h(px(216.)),
                        ),
                    );
                actions = actions.child(
                    Button::new("expand-page")
                        .label("Expand page")
                        .compact()
                        .secondary()
                        .on_click(
                            cx.listener(|app, _, window, cx| app.set_page_reader(true, window, cx)),
                        ),
                );
            }
            Some(PreviewState::Loading) => {
                actions = actions.child(
                    div()
                        .text_color(muted())
                        .text_size(px(13.))
                        .child(format!("Loading page {}…", request.page_number)),
                );
            }
            failed => {
                if let Some(PreviewState::Failed(message)) = failed {
                    pane = pane.child(
                        div()
                            .text_color(yellow())
                            .text_size(px(13.))
                            .child(message.clone()),
                    );
                }
                let label = if failed.is_some() {
                    "Retry preview".to_string()
                } else {
                    format!("Preview PDF page {}", request.page_number)
                };
                actions = actions.child(
                    Button::new("preview-page")
                        .label(label)
                        .tooltip("Render the cited PDF revision on this device")
                        .secondary()
                        .compact()
                        .on_click(cx.listener(|app, _, _, cx| app.request_page_preview(cx))),
                );
            }
        }
        if state.is_some() {
            actions = actions.child(
                Button::new("hide-page")
                    .label("Hide preview")
                    .ghost()
                    .compact()
                    .on_click(cx.listener(|app, _, _, cx| {
                        app.clear_page_preview(cx);
                        cx.notify();
                    })),
            );
        }
        Some(pane.child(actions))
    }

    pub(in crate::ui) fn render_page_reader(
        &self,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Option<gpui_kit::Div> {
        let preview = self.evidence.preview.as_ref()?;
        let PreviewState::Ready(page) = &preview.state else {
            return None;
        };
        let reader = page.reader.as_ref()?;
        let (_, source) = self.preview_source()?;
        let width = (window.viewport_size().width - px(32.))
            .max(px(1.))
            .min(px(1200.))
            * reader.scale();
        let title = format!("{} · {}", source.label(), clamp_text(&source.doc_name, 60));
        let controls = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap_1()
            .child(
                Button::new("collapse-page")
                    .label("Back to excerpt")
                    .secondary()
                    .tooltip("Return to the saved quote · Esc")
                    .on_click(
                        cx.listener(|app, _, window, cx| app.set_page_reader(false, window, cx)),
                    ),
            )
            .child(
                Button::new("page-zoom-out")
                    .label("−")
                    .secondary()
                    .accessibility_label("Zoom out")
                    .tooltip("Zoom out · Ctrl + minus")
                    .disabled(reader.zoom_step == 0)
                    .on_click(cx.listener(|app, _, _, cx| app.zoom_page(-1, cx))),
            )
            .child(
                Button::new("page-zoom-fit")
                    .label(if reader.zoom_step == 0 {
                        "Fit width".to_string()
                    } else {
                        format!("{}%", 100 + u16::from(reader.zoom_step) * 25)
                    })
                    .ghost()
                    .tooltip("Fit width · Ctrl + 0")
                    .on_click(cx.listener(|app, _, _, cx| app.zoom_page(0, cx))),
            )
            .child(
                Button::new("page-zoom-in")
                    .label("+")
                    .secondary()
                    .accessibility_label("Zoom in")
                    .tooltip("Zoom in · Ctrl + plus")
                    .disabled(reader.zoom_step == Reader::MAX_STEP)
                    .on_click(cx.listener(|app, _, _, cx| app.zoom_page(1, cx))),
            );
        let header = div()
            .flex()
            .items_center()
            .flex_wrap()
            .justify_between()
            .p_3()
            .gap_2()
            .bg(panel())
            .child(
                div().flex().flex_col().min_w_0().child(title).child(
                    div()
                        .text_color(orange_light())
                        .text_size(px(13.))
                        .child(page.caption(preview.request.page_number)),
                ),
            )
            .child(controls);
        let content = div()
            .id("pdf-reader-scroll")
            .flex_1()
            .min_h_0()
            .min_w_0()
            .overflow_scroll()
            .track_scroll(&reader.scroll)
            .child(
                div()
                    .flex()
                    .justify_center()
                    .min_w_full()
                    .w(width + px(32.))
                    .p(px(16.))
                    .child(
                        img(page.image.clone())
                            .id("pdf-reader-image")
                            .flex_none()
                            .w(width),
                    ),
            )
            .scrollbar(&reader.scroll, ScrollbarAxis::Both);
        Some(
            div()
                .size_full()
                .flex()
                .flex_col()
                .bg(bg())
                .text_color(text())
                .child(header)
                .child(content),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn current_pdf() -> (SourceChunk, Document) {
        let document = Document {
            id: "paper".into(),
            path: "study.PDF".into(),
            status: "ready".into(),
            chunks: 1,
            content_hash: Some("v1".into()),
            ..Default::default()
        };
        let source = SourceChunk {
            doc_id: document.id.clone(),
            document_version: document.content_hash.clone(),
            page_number: Some(4),
            provenance: json!({"index_generation": null}),
            ..Default::default()
        };
        (source, document)
    }

    #[test]
    fn only_current_versioned_pdf_pages_can_be_requested() {
        let (source, document) = current_pdf();
        let request = source.page_request(&document).unwrap();
        assert_eq!(
            json!(request),
            json!({
                "page_number": 4, "index_generation": null, "document_version": "v1", "bounding_box": null
            })
        );
        for replacement in [
            Document {
                path: "study.docx".into(),
                ..document.clone()
            },
            Document {
                stale_embedding: true,
                ..document.clone()
            },
            Document {
                content_hash: Some("v2".into()),
                ..document.clone()
            },
            Document {
                status: "failed".into(),
                ..document.clone()
            },
        ] {
            assert!(source.page_request(&replacement).is_none());
        }
        for old in [
            SourceChunk {
                page_number: Some(0),
                ..source.clone()
            },
            SourceChunk {
                version_status: Some("unavailable".into()),
                ..source.clone()
            },
            SourceChunk {
                version_status: Some("changed".into()),
                ..source.clone()
            },
            SourceChunk {
                document_version: None,
                ..source.clone()
            },
        ] {
            assert!(old.page_request(&document).is_none());
        }
    }

    #[test]
    fn legacy_and_reindexed_citations_cannot_borrow_a_new_generation() {
        let (mut source, mut document) = current_pdf();
        source.version_status = Some("current".into());
        assert!(source.page_request(&document).is_some());
        source.provenance = json!({});
        assert_eq!(source.version_state(Some(&document)), "unverified_index");
        assert!(source.page_request(&document).is_none());
        document.active_generation = Some("new".into());
        assert!(source.page_request(&document).is_none());
        source.provenance = json!({"index_generation":"old"});
        assert_eq!(source.version_state(Some(&document)), "reindexed");
        assert!(source.page_request(&document).is_none());
        source.provenance = json!({"index_generation":"new"});
        assert_eq!(
            source.page_request(&document).unwrap().index_generation,
            document.active_generation
        );
    }

    #[test]
    fn table_highlights_prefer_table_bounds_and_reject_invalid_coordinates() {
        let (mut source, document) = current_pdf();
        source.bounding_box = Some(vec![1., 2., 3., 4.]);
        source.table_bounding_box = Some(vec![10., 20., 30., 40.]);
        assert_eq!(source.page_region(), Some([1., 2., 3., 4.]));
        source.source_kind = Some("cell".into());
        assert_eq!(
            source.page_request(&document).unwrap().bounding_box,
            Some([10., 20., 30., 40.])
        );
        source.table_bounding_box = Some(vec![4., 2., 3., 4.]);
        assert_eq!(source.page_region(), Some([1., 2., 3., 4.]));
        source.bounding_box = Some(vec![f64::NAN, 2., 3., 4.]);
        assert_eq!(source.page_request(&document).unwrap().bounding_box, None);
    }

    #[test]
    fn preview_is_bounded_bgra_and_uses_the_renderers_highlight_flag() {
        let png = |width, highlighted| {
            let mut encoded = Cursor::new(Vec::new());
            image::RgbaImage::from_pixel(width, 1, image::Rgba([7, 10, 240, 255]))
                .write_to(&mut encoded, image::ImageFormat::Png)
                .unwrap();
            PreviewPng {
                bytes: encoded.into_inner(),
                highlighted,
            }
        };
        for flag in [true, false] {
            let (image, highlighted) = decode_page(png(1, flag)).unwrap();
            assert_eq!(image.as_bytes(0), Some(&[240, 10, 7, 255][..]));
            let page = Page {
                image,
                highlighted,
                reader: None,
            };
            assert_eq!(page.caption(4).contains("Cited region highlighted"), flag);
            assert_eq!(page.caption(4).contains("No highlight"), !flag);
        }
        assert!(decode_page(png(2049, false)).is_err());
        assert!(decode_page(PreviewPng {
            bytes: b"not an image".to_vec(),
            highlighted: false
        })
        .is_err());
    }
}
