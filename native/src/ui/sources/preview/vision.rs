//! Local vision requires a separate confirmation for every highlighted crop.
//! Scope all results to the preview identity, even on a repeat of the same page.
use super::*;
use crate::api::VisionTarget;

pub(super) struct Reading {
    target: VisionTarget,
    result: Option<Result<String, &'static str>>,
}

fn failure(status: Option<u16>) -> &'static str {
    match status {
        Some(404 | 409) => "The cited version has changed. Reopen the current document.",
        Some(422) => "The highlighted region could not be isolated safely.",
        Some(429) => "The local vision model is busy. Try again shortly.",
        Some(503) => "The local vision configuration has changed. Refresh index health.",
        _ => "No reading was available. Check the local vision server.",
    }
}

impl NativeApp {
    fn vision_target(&self) -> Option<VisionTarget> {
        let preview = self.evidence.preview.as_ref()?;
        let PreviewState::Ready(page) = &preview.state else {
            return None;
        };
        // Rendering a page alone is insufficient. Require the server to have
        // returned a usable highlight in this exact preview before any sharing.
        if matches!(preview.target, PreviewTarget::Page(_)) {
            return None;
        }
        page.region?;
        preview.request.bounding_box?;
        self.data.health.as_ref()?.local_vision.as_ref()?.target()
    }

    fn confirm_region(&self, window: &mut Window, cx: &mut Context<Self>) {
        let (Some(target), Some(preview)) = (self.vision_target(), &self.evidence.preview) else {
            return;
        };
        let request = preview.request.clone();
        let crop = match preview.target {
            PreviewTarget::Passage => "highlighted crop",
            PreviewTarget::Figure(_) => "highlighted figure crop",
            PreviewTarget::Page(_) => return,
        };
        let message = format!(
            "Send the {crop} on page {} to {} at 127.0.0.1:{}? The server on this device may log or relay it. Cephalon keeps this reading in the preview only. Always check it against the PDF.",
            request.page_number, target.model, target.port
        );
        let app = cx.weak_entity();
        window.open_alert_dialog(cx, move |dialog, _, _| {
            let app = app.clone();
            let request = request.clone();
            let target = target.clone();
            dialog
                .title("Read the highlighted region?")
                .description(message.clone())
                .confirm()
                .ok_text("Send crop once")
                .cancel_text("Cancel")
                .on_ok(move |_, _, cx| {
                    let _ = app.update(cx, |app, cx| {
                        app.submit_region(request.clone(), target.clone(), cx);
                    });
                    true
                })
        });
    }

    fn submit_region(
        &mut self,
        request: Arc<PagePreviewRequest>,
        target: VisionTarget,
        cx: &mut Context<Self>,
    ) {
        self.reconcile_page_preview(cx);
        if self.vision_target().as_ref() != Some(&target) {
            self.notify(
                "The selection or vision server changed. Review the current preview.",
                yellow(),
                cx,
            );
            return;
        }
        let Some(preview) = self
            .evidence
            .preview
            .as_mut()
            .filter(|p| Arc::ptr_eq(&p.request, &request))
        else {
            return;
        };
        if preview
            .vision
            .as_ref()
            .is_some_and(|reading| reading.result.is_none())
        {
            return;
        }
        preview.vision = Some(Reading {
            target: target.clone(),
            result: None,
        });
        let api = self.api.clone();
        let work = request.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.read_region(&work, &target))
                    .await
                    .map_err(|e| failure(e.status));
                let _ = this.update(cx, |app, cx| {
                    app.reconcile_page_preview(cx);
                    if let Some(reading) = app
                        .evidence
                        .preview
                        .as_mut()
                        .filter(|p| Arc::ptr_eq(&p.request, &request))
                        .and_then(|p| p.vision.as_mut())
                    {
                        reading.result = Some(result);
                        cx.notify();
                    }
                });
            },
        )
        .detach();
        cx.notify();
    }

    pub(super) fn render_local_vision(&self, cx: &mut Context<Self>) -> Option<gpui_kit::Div> {
        let target = self.vision_target()?;
        let reading = self.evidence.preview.as_ref()?.vision.as_ref();
        let busy = reading.is_some_and(|r| r.result.is_none());
        let result = reading
            .filter(|r| r.target == target)
            .and_then(|r| r.result.as_ref());
        let mut panel = div()
            .rounded_lg()
            .bg(panel_2())
            .flex()
            .flex_col()
            .gap_2()
            .p_2();
        let mut row = div().flex().flex_wrap().items_center().gap_1();
        if let Some(Ok(text)) = result {
            row = row
                .child(div().text_size(px(12.)).text_color(yellow()).child(format!(
                    "Unverified reading · {}",
                    clamp_text(&target.model, 42)
                )))
                .child(
                    Button::new("discard-reading")
                        .ghost()
                        .compact()
                        .label("Discard")
                        .on_click(cx.listener(|app, _, _, cx| {
                            if let Some(preview) = &mut app.evidence.preview {
                                preview.vision = None;
                                cx.notify();
                            }
                        })),
                );
            // Plain text only. A model-generated link or citation never becomes
            // an interactive part of the answer or the export.
            return Some(
                panel.child(row).child(
                    div()
                        .id("region-interpretation")
                        .max_h(px(168.))
                        .overflow_y_scroll()
                        .text_size(px(13.))
                        .child(text.clone()),
                ),
            );
        }
        if let Some(Err(error)) = result {
            panel = panel.child(div().text_size(px(12.)).text_color(yellow()).child(*error));
        }
        Some(
            panel.child(
                row.child(
                    Button::new("read-region")
                        .secondary()
                        .compact()
                        .label(if busy {
                            "Reading image…"
                        } else {
                            "Read region…"
                        })
                        .tooltip("Ask a vision model on this device about the highlighted crop")
                        .disabled(busy)
                        .on_click(cx.listener(|app, _, window, cx| app.confirm_region(window, cx))),
                )
                .child(
                    div()
                        .text_size(px(12.))
                        .text_color(muted())
                        .child("Local vision"),
                ),
            ),
        )
    }
}
