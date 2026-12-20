//! Native GPUI view rendering for this part of the workbench.

use super::*;

impl NativeApp {
    pub(super) fn render_right_panel(
        &mut self,
        width: f32,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let content = match self.panel {
            Panel::History => self.render_history(cx),
            Panel::Imports => self.render_imports(cx),
            Panel::Search => self.render_search(cx),
            Panel::Export => self.render_export_panel(cx),
            Panel::Reviews => self.render_reviews(width, cx),
            Panel::Report => self.render_report(cx),
            Panel::Document => self.render_document(cx),
            Panel::Sources => self.render_sources(cx),
            Panel::Settings => self.render_settings(cx),
            Panel::Trace => self.render_trace(cx),
            Panel::Health => self.render_health(cx),
            Panel::Evaluation => self.render_evaluation(cx),
            Panel::Support => self.render_support(cx),
        };
        div()
            .w(px(width))
            .flex_none()
            .h_full()
            .p_3()
            .flex()
            .flex_col()
            .gap_2()
            .bg(panel())
            .border_l_1()
            .border_color(line())
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(16.))
                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                            .text_color(text())
                            .child(self.panel.title()),
                    )
                    .child(
                        Button::new("close-details")
                            .icon(gpui_kit::assets::IconName::X)
                            .accessibility_label("Close inspector")
                            .tooltip("Close · Esc")
                            .compact()
                            .ghost()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.right_open = false;
                                cx.notify();
                            })),
                    ),
            )
            .when(self.panel == Panel::Settings, |panel| {
                panel.child(self.settings_tabs(cx))
            })
            .child(if self.panel == Panel::History {
                content.into_any_element()
            } else {
                div()
                    .id("right-panel-scroll")
                    .track_scroll(&self.details_scroll)
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .child(content)
                    .into_any_element()
            })
    }

    pub(super) fn render_boot(&mut self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let retry = if self.boot == BootState::Failed {
            Button::new("boot-retry")
                .label("Retry backend")
                .primary()
                .on_click(cx.listener(|this, _, _, cx| this.retry_backend(cx)))
                .into_any_element()
        } else {
            div()
                .id("boot-loading-status")
                .flex_none()
                .px_2()
                .py_1()
                .text_size(px(12.))
                .text_color(faint())
                .child("Waiting for local backend…")
                .into_any_element()
        };
        let mut card = div()
            .w(px(540.))
            .p_6()
            .bg(panel_2())
            .border_1()
            .border_color(line())
            .rounded_sm()
            .flex()
            .flex_col()
            .gap_3()
            .child(
                div()
                    .text_size(px(24.))
                    .text_color(text())
                    .child("Cephalon"),
            )
            .child(
                div()
                    .text_color(if self.boot == BootState::Failed {
                        red()
                    } else {
                        yellow()
                    })
                    .child(self.boot_status.clone()),
            );
        if let Some(error) = &self.boot_error {
            card = card.child(
                div()
                    .p_3()
                    .bg(panel_3())
                    .border_1()
                    .border_color(line())
                    .text_color(red())
                    .child(error.clone()),
            );
        }
        card = card.child(retry);
        div()
            .size_full()
            .relative()
            .flex()
            .items_center()
            .justify_center()
            .bg(bg())
            .child(card)
    }

    pub(super) fn render_shell(
        &mut self,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let viewport_width = window.viewport_size().width;
        let mode = layout_mode(viewport_width);
        if self.layout != mode && mode != LayoutMode::Wide && self.right_open {
            self.left_open = false;
        }
        self.layout = mode;
        let compact = compact_navigation(viewport_width);
        let narrow = mode == LayoutMode::Narrow;
        let library_width = if compact { 276. } else { 298. };
        let right_width = if !narrow
            && matches!(
                self.panel,
                Panel::Sources | Panel::Support | Panel::Reviews | Panel::Export | Panel::Report
            ) {
            let library = if self.left_open && mode == LayoutMode::Wide {
                library_width
            } else {
                0.
            };
            let navigation = navigation::rail_width(compact);
            let available = f32::from(viewport_width) - library - navigation;
            (available * 0.44).min(available - 540.).min(720.)
        } else if viewport_width < px(1200.) {
            342.
        } else if viewport_width < px(1640.) {
            372.
        } else {
            420.
        };
        let mut body = div()
            .relative()
            .flex()
            .flex_1()
            .min_h_0()
            .min_w_0()
            .child(self.render_nav(compact, cx));
        if self.left_open && mode == LayoutMode::Wide {
            body = body.child(self.render_library(library_width, cx));
        }
        let comparison = self.review_expanded();
        if comparison {
            let library = if self.left_open && mode == LayoutMode::Wide {
                library_width
            } else {
                0.
            };
            let width = f32::from(viewport_width) - library - navigation::rail_width(compact);
            body = body.child(self.render_right_panel(width, cx));
        } else {
            body = body.child(self.render_chat(cx));
            if self.right_open && !narrow {
                body = body.child(self.render_right_panel(right_width, cx));
            }
        }
        if self.left_open && mode != LayoutMode::Wide {
            body = body.child(
                div()
                    .absolute()
                    .top_0()
                    .left(px(navigation::rail_width(compact)))
                    .h_full()
                    .shadow_lg()
                    .occlude()
                    .child(self.render_library(library_width, cx)),
            );
        } else if self.right_open && narrow && !comparison {
            body = body.child(
                div()
                    .absolute()
                    .top_0()
                    .right_0()
                    .h_full()
                    .shadow_lg()
                    .occlude()
                    .child(self.render_right_panel(right_width, cx)),
            );
        }
        let model_name = self
            .data
            .models
            .active_model
            .as_deref()
            .or_else(|| self.data.server.as_ref().map(|s| s.model_name.as_str()))
            .filter(|name| !name.trim().is_empty())
            .unwrap_or(if self.managed_chat() {
                self.local_model().name()
            } else {
                "Chat model"
            });
        let remote = self.remote_destination();
        let connection = if let Some(host) = remote.as_ref() {
            format!("Remote · {host} · {model_name}")
        } else {
            format!("{model_name} · {}", self.model_status.label())
        };
        let library_label = if self.left_open {
            "Hide library"
        } else {
            "Show library"
        };
        let details_label = if self.right_open {
            "Hide inspector"
        } else {
            "Show inspector"
        };
        let topbar = div()
            .w_full()
            .h(px(50.))
            .flex_none()
            .px_3()
            .flex()
            .items_center()
            .gap_2()
            .bg(panel_2())
            .border_b_1()
            .border_color(line())
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .pr_2()
                    .text_size(px(18.))
                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                    .text_color(orange_light())
                    .child(gpui_kit::assets::IconName::Layers)
                    .child("Cephalon"),
            )
            .child(
                Button::new("toggle-library")
                    .icon(gpui_kit::assets::IconName::PanelLeft)
                    .aria_expanded(self.left_open)
                    .accessibility_label(library_label)
                    .tooltip(format!("{library_label} · Ctrl + K to search"))
                    .ghost()
                    .when(!compact, |button| button.label("Library"))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.left_open = !this.left_open;
                        if this.left_open && this.layout != LayoutMode::Wide {
                            this.right_open = false;
                        }
                        cx.notify();
                    })),
            )
            .child(
                Button::new("new-chat")
                    .icon(gpui_kit::assets::IconName::Plus)
                    .label("New chat")
                    .tooltip("New chat · Ctrl + N")
                    .secondary()
                    .on_click(cx.listener(|app, _, _, cx| app.new_conversation(cx))),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .justify_end()
                    .items_center()
                    .gap_2()
                    .when(
                        !compact && self.event_status != EventStatus::Connected,
                        |status| {
                            status.child(
                                div()
                                    .text_size(px(12.))
                                    .text_color(self.event_status.color())
                                    .child(match self.event_status {
                                        EventStatus::Connected => "Live",
                                        EventStatus::Reconnecting => "Reconnecting",
                                        EventStatus::Offline => "Disconnected",
                                        EventStatus::Connecting => "Connecting",
                                    }),
                            )
                        },
                    )
                    .child(
                        div()
                            .min_w_0()
                            .truncate()
                            .text_size(px(13.))
                            .text_color(if remote.is_some() {
                                yellow()
                            } else {
                                self.model_status.color()
                            })
                            .child(connection),
                    ),
            )
            .child(
                Button::new("connect-model")
                    .label(self.model_action_label())
                    .disabled(self.chat_model.busy() || self.is_typing)
                    .secondary()
                    .tooltip(self.model_action_hint())
                    .on_click(cx.listener(|app, _, _, cx| app.connect_model(cx))),
            )
            .child(
                Button::new("toggle-details")
                    .icon(gpui_kit::assets::IconName::PanelRight)
                    .aria_expanded(self.right_open)
                    .tooltip(details_label)
                    .accessibility_label(details_label)
                    .ghost()
                    .on_click(cx.listener(|app, _, _, cx| {
                        app.right_open = !app.right_open;
                        if app.right_open && app.layout != LayoutMode::Wide {
                            app.left_open = false;
                        }
                        if app.right_open && app.panel == Panel::Reviews {
                            app.refresh_reviews(cx);
                        }
                        cx.notify();
                    })),
            );
        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(bg())
            .text_color(text())
            .text_size(px(15.))
            .child(topbar)
            .child(body)
    }
}
