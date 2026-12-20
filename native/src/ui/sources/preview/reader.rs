//! Reader controls never change the saved source. Only selecting an excerpt or
//! a verified figure can attach a crop. Browsing another page clears it.
use super::*;
use gpui_kit::{size, Size};

#[cfg(test)]
mod tests;
mod view;

const GUTTER: f32 = 16.;
const ROW_HEIGHT: f32 = 44.;
const MIN_ZOOM: f32 = 0.25;
const MAX_ZOOM: f32 = 3.;

#[derive(Clone, Copy, Default, PartialEq)]
enum Zoom {
    #[default]
    Width,
    Page,
    /// Multiples of the available width, independent of the PDF raster density.
    Manual(f32),
}

#[derive(Clone, Copy, Default)]
pub(super) struct ReaderSettings {
    zoom: Zoom,
    show_excerpt: Option<bool>,
}

#[derive(Default)]
pub(super) struct Reader {
    pub(super) settings: ReaderSettings,
    scroll: ScrollHandle,
    excerpt_scroll: ScrollHandle,
}

struct PageLayout {
    scale: f32,
    image: Size<Pixels>,
}

impl PageLayout {
    fn new(page: &Page, viewport: Size<Pixels>, zoom: Zoom) -> Self {
        let raw = page.image.size(0);
        let aspect = raw.height.0 as f32 / raw.width.0 as f32;
        let width = (viewport.width - px(2. * GUTTER)).max(px(1.));
        let height = (viewport.height - px(2. * GUTTER)).max(px(1.));
        let scale = match zoom {
            Zoom::Width => 1.,
            Zoom::Page => (f32::from(height) / (f32::from(width) * aspect)).min(1.),
            Zoom::Manual(scale) => scale,
        };
        Self {
            scale,
            image: size(width * scale, width * scale * aspect),
        }
    }

    fn step(&self, delta: i8) -> Zoom {
        let next = (self.scale + f32::from(delta) * 0.25).clamp(MIN_ZOOM, MAX_ZOOM);
        if next == 1. {
            Zoom::Width
        } else {
            Zoom::Manual(next)
        }
    }
}

impl Reader {
    pub(super) fn new(settings: ReaderSettings) -> Self {
        Self {
            settings,
            ..Default::default()
        }
    }

    fn excerpt_width(&self, width: Pixels) -> Option<Pixels> {
        self.settings
            .show_excerpt
            .unwrap_or(width >= px(1000.))
            .then(|| (width * 0.30).clamp(px(276.), px(360.)))
    }

    fn reveal(&self, page: &Page, viewport: Size<Pixels>) {
        let Some([left, top, _, _]) = page.region else {
            self.scroll.set_offset(point(px(0.), px(0.)));
            return;
        };
        // The renderer has already accounted for the PDF coordinate system.
        // Both axes scale by the same factor in the displayed PNG.
        let image = PageLayout::new(page, viewport, self.settings.zoom).image;
        let factor = f32::from(image.width) / page.image.size(0).width.0 as f32;
        let offset = |pixel: u32, extent: Pixels, visible: Pixels| {
            let limit = (visible - extent - px(2. * GUTTER)).min(px(0.));
            px(40. - pixel as f32 * factor).clamp(limit, px(0.))
        };
        self.scroll.set_offset(point(
            offset(left, image.width, viewport.width),
            offset(top, image.height, viewport.height),
        ));
    }

    fn change_zoom(&mut self, page: &Page, command: ZoomCommand) {
        let viewport = self.scroll.bounds().size;
        let layout = PageLayout::new(page, viewport, self.settings.zoom);
        let ZoomCommand::Step(delta) = command else {
            self.settings.zoom = match command {
                ZoomCommand::FitPage => Zoom::Page,
                _ => Zoom::Width,
            };
            self.reveal(page, viewport);
            return;
        };
        if (layout.scale <= MIN_ZOOM && delta < 0) || (layout.scale >= MAX_ZOOM && delta > 0) {
            return;
        }
        self.settings.zoom = layout.step(delta);
        let next = PageLayout::new(page, viewport, self.settings.zoom);
        let offset = self.scroll.offset();
        // Preserve the point under the viewport centre across both panned
        // and centred pages. A smaller page has no scrollable range.
        let centre = |pos: Pixels, before: Pixels, after: Pixels, visible: Pixels| {
            let old_range = (before + px(2. * GUTTER) - visible).max(px(0.));
            let new_range = (after + px(2. * GUTTER) - visible).max(px(0.));
            ((pos + old_range * 0.5) * (next.scale / layout.scale) - new_range * 0.5)
                .clamp(-new_range, px(0.))
        };
        self.scroll.set_offset(point(
            centre(
                offset.x,
                layout.image.width,
                next.image.width,
                viewport.width,
            ),
            centre(
                offset.y,
                layout.image.height,
                next.image.height,
                viewport.height,
            ),
        ));
    }
}

#[derive(Clone, Copy)]
enum ZoomCommand {
    Step(i8),
    FitWidth,
    FitPage,
}

#[derive(Clone, Copy)]
enum PageMove {
    Previous,
    Next,
    First,
    Last,
}

impl PagePreview {
    fn destination(&self, movement: PageMove) -> Option<i64> {
        let count = self.page_count?;
        let current = self.request.page_number;
        if matches!(self.state, PreviewState::Loading) {
            return None;
        }
        let number = match movement {
            PageMove::Previous => current.checked_sub(1)?,
            PageMove::Next => current.checked_add(1)?,
            PageMove::First => 1,
            PageMove::Last => count,
        };
        ((1..=count).contains(&number) && number != current).then_some(number)
    }
}

impl NativeApp {
    fn turn_page(&mut self, movement: PageMove, cx: &mut Context<Self>) {
        let Some(number) = self
            .evidence
            .preview
            .as_ref()
            .and_then(|p| p.destination(movement))
        else {
            return;
        };
        let Some((_, source)) = self.preview_source() else {
            return;
        };
        let target = if source.passages(self.evidence.passage).selected().page == Some(number) {
            PreviewTarget::Passage
        } else {
            PreviewTarget::Page(number)
        };
        self.request_preview(target, cx);
    }

    pub(in crate::ui) fn jump_to_region(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(preview) = self.evidence.preview.as_ref() else {
            return;
        };
        let Some(reader) = preview.reader.as_ref() else {
            return;
        };
        // The return button disappears during navigation. Keep the keyboard
        // inside the reader so arrow keys pan the newly displayed page.
        self.focus.focus(window, cx);
        if preview.target != PreviewTarget::Passage {
            self.request_preview(PreviewTarget::Passage, cx);
        } else if let PreviewState::Ready(page) = &preview.state {
            reader.reveal(page, reader.scroll.bounds().size);
            cx.notify();
        }
    }

    fn zoom_page(&mut self, command: ZoomCommand, cx: &mut Context<Self>) {
        if let Some(PagePreview {
            reader: Some(reader),
            state: PreviewState::Ready(page),
            ..
        }) = self.evidence.preview.as_mut()
        {
            reader.change_zoom(page, command);
            cx.notify();
        }
    }

    pub(in crate::ui) fn handle_page_reader_key(
        &mut self,
        event: &KeyDownEvent,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some(reader) = self
            .evidence
            .preview
            .as_mut()
            .and_then(|p| p.reader.as_mut())
        else {
            return false;
        };
        let offset = reader.scroll.offset();
        let modifiers = &event.keystroke.modifiers;
        if modifiers.alt || modifiers.platform {
            return false;
        }
        let step = px(64.);
        match (event.keystroke.key.as_str(), modifiers.control) {
            // Show the underlying Sources panel or the field about to take focus.
            ("k" | "l" | "2", true) => {
                self.close_reader(cx);
                return false;
            }
            ("escape", _) => self.close_reader(cx),
            ("=" | "+", true) => self.zoom_page(ZoomCommand::Step(1), cx),
            ("-", true) => self.zoom_page(ZoomCommand::Step(-1), cx),
            ("0", true) => self.zoom_page(ZoomCommand::FitWidth, cx),
            ("9", true) => self.zoom_page(ZoomCommand::FitPage, cx),
            ("pageup", false) => self.turn_page(PageMove::Previous, cx),
            ("pagedown", false) => self.turn_page(PageMove::Next, cx),
            ("home", false) => self.turn_page(PageMove::First, cx),
            ("end", false) => self.turn_page(PageMove::Last, cx),
            ("left", false) => reader.scroll.set_offset(point(offset.x + step, offset.y)),
            ("right", false) => reader.scroll.set_offset(point(offset.x - step, offset.y)),
            ("up", false) => reader.scroll.set_offset(point(offset.x, offset.y + step)),
            ("down", false) => reader.scroll.set_offset(point(offset.x, offset.y - step)),
            _ => return false,
        }
        cx.stop_propagation();
        cx.notify();
        true
    }
}
