//! Scroll long scientific blocks without requiring a mouse or trackpad.
use super::*;
use gpui_kit::component::scroll::ScrollableElement;
use gpui_kit::{App, KeyDownEvent, ScrollHandle, Window};

pub(super) struct WideBlock {
    pub id: String,
    pub kind: &'static str,
    pub body: gpui_kit::Div,
}

impl IntoElement for WideBlock {
    type Element = gpui_kit::ViewElement<Self>;

    fn into_element(self) -> Self::Element {
        gpui_kit::ViewElement::new(self)
    }
}

impl gpui_kit::RenderOnce for WideBlock {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        // Keep the position through a redraw but release it when the list row
        // leaves the viewport. A long chat never accumulates handles.
        let state = window.use_keyed_state(self.id.clone(), cx, |_, cx| {
            (ScrollHandle::new(), cx.focus_handle().tab_stop(true))
        });
        let (scroll, focus) = state.read(cx).clone();
        let pan = scroll.clone();
        div()
            .id(self.id)
            .test_support()
            .track_focus(&focus)
            .role(gpui_kit::Role::Group)
            .aria_label(format!(
                "{} · Left and Right to scroll, Home and End to jump",
                self.kind
            ))
            .min_w_0()
            .w_full()
            .border_1()
            .border_color(gpui_kit::transparent_black())
            .focus_visible(|style| style.border_color(theme_link()))
            .on_key_down(move |event: &KeyDownEvent, window, cx| {
                let modifiers = &event.keystroke.modifiers;
                if modifiers.control || modifiers.alt || modifiers.platform || modifiers.shift {
                    return;
                }
                let max = pan.max_offset().x;
                if max <= px(0.) {
                    return;
                }
                let offset = pan.offset();
                let x = match event.keystroke.key.as_str() {
                    "left" => offset.x + px(80.),
                    "right" => offset.x - px(80.),
                    "home" => px(0.),
                    "end" => -max,
                    _ => return,
                };
                pan.set_offset(gpui_kit::point(x.clamp(-max, px(0.)), offset.y));
                window.refresh();
                cx.stop_propagation();
            })
            // Keep the focus border outside the viewport. Otherwise the
            // scrollbar counts the border as overflow at fractional scale.
            .child(
                div()
                    .id("viewport")
                    .flex()
                    .min_w_0()
                    .w_full()
                    .pb_2()
                    .track_scroll(&scroll)
                    .overflow_x_scroll()
                    .child(self.body.id("wide-content").test_support())
                    .horizontal_scrollbar(&scroll),
            )
    }
}
