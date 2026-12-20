//! Shared destinations for the labeled rail, keyboard shortcuts and search.
use super::*;
use gpui_kit::assets::IconName;
use gpui_kit::component::command::{Command, CommandItem, CommandState};

// Keep document-specific panels in the command palette and alongside their data.
const PRIMARY: [(Panel, &str, IconName, &str); 5] = [
    (Panel::History, "Chats", IconName::MessagesSquare, "1"),
    (Panel::Sources, "Sources", IconName::BookOpen, "2"),
    (Panel::Support, "Support", IconName::ShieldCheck, "3"),
    (Panel::Reviews, "Reviews", IconName::BookMarked, "4"),
    (Panel::Report, "Report", IconName::NotebookPen, "5"),
];

const TOOLS: [(Panel, IconName, &str); 8] = [
    (Panel::Imports, IconName::Import, "files jobs progress"),
    (
        Panel::Document,
        IconName::FileText,
        "metadata notes extraction",
    ),
    (Panel::Search, IconName::TextSearch, "keyword text"),
    (Panel::Export, IconName::Copy, "copy save feedback"),
    (Panel::Trace, IconName::Layers, "debug query"),
    (Panel::Health, IconName::Activity, "diagnostics database"),
    (
        Panel::Evaluation,
        IconName::ChartColumn,
        "benchmark metrics",
    ),
    (
        Panel::Settings,
        IconName::Settings,
        "model appearance provider preferences",
    ),
];

pub(super) fn rail_width(compact: bool) -> f32 {
    if compact {
        70.
    } else {
        78.
    }
}

fn rail_button(
    label: &'static str,
    icon: IconName,
    tip: String,
    active: bool,
    unsaved: bool,
) -> Button {
    Button::new(format!("nav-{}", label.to_ascii_lowercase()))
        .accessibility_label(tip.clone())
        .tooltip(tip)
        .aria_selected(active)
        .with_variant(if active {
            ButtonVariant::Secondary
        } else {
            ButtonVariant::Ghost
        })
        .w_full()
        .h(px(52.))
        .p_0()
        .child(
            div()
                .flex()
                .flex_col()
                .items_center()
                .gap_1()
                .text_size(px(11.))
                .line_height(px(14.))
                .font_weight(gpui_kit::FontWeight::MEDIUM)
                .text_color(if active { orange_light() } else { muted() })
                .child(icon)
                .child(if unsaved { "Report •" } else { label }),
        )
}

impl NativeApp {
    pub(super) fn render_nav(&self, compact: bool, cx: &mut Context<Self>) -> gpui_kit::Div {
        let mut rail = div()
            .w(px(rail_width(compact)))
            .h_full()
            .flex_none()
            .py_2()
            .px_1()
            .flex()
            .flex_col()
            .items_center()
            .gap_1()
            .bg(panel_2())
            .border_r_1()
            .border_color(line());
        for (panel, label, icon, key) in PRIMARY {
            let active = self.right_open && self.panel == panel;
            let unsaved = panel == Panel::Report && self.report_unsaved();
            let indicator = if unsaved { " (unsaved)" } else { "" };
            let tip = format!("{}{indicator} · Ctrl + {key}", panel.title());
            rail = rail.child(
                rail_button(label, icon, tip, active, unsaved)
                    .on_click(cx.listener(move |app, _, _, cx| app.choose_panel(panel, cx))),
            );
        }
        let settings = self.right_open && self.panel == Panel::Settings;
        let tool = self.right_open && !settings && TOOLS.iter().any(|(p, _, _)| *p == self.panel);
        rail.child(div().my_1().h(px(1.)).w(px(30.)).bg(line()))
            .child(
                rail_button(
                    "Tools",
                    IconName::Search,
                    "Find a tool · Ctrl + P".into(),
                    tool,
                    false,
                )
                .on_click(cx.listener(|app, _, window, cx| app.open_tools(window, cx))),
            )
            .child(div().flex_1())
            .child(
                rail_button(
                    "Settings",
                    IconName::Settings,
                    "Settings · Ctrl + ,".into(),
                    settings,
                    false,
                )
                .on_click(cx.listener(|app, _, _, cx| app.choose_panel(Panel::Settings, cx))),
            )
    }

    pub(super) fn open_tools(&self, window: &mut Window, cx: &mut Context<Self>) {
        let state = cx.new(|cx| CommandState::new(window, cx));
        let app = cx.weak_entity();
        let command = state.clone();
        window.open_dialog(cx, move |dialog, window, _| {
            let app = app.clone();
            let tools = TOOLS.iter().map(|(panel, icon, keywords)| {
                CommandItem::new()
                    .icon(*icon)
                    .label(panel.title())
                    .keywords(keywords.split_whitespace())
            });
            let primary = PRIMARY.iter().map(|(panel, _, icon, key)| {
                CommandItem::new()
                    .icon(*icon)
                    .label(format!("{}    ·    Ctrl + {key}", panel.title()))
            });
            let height = (f32::from(window.viewport_size().height) * 0.49).min(400.);
            dialog
                .title("Workspace tools")
                .width(px(480.))
                .margin_top(px(44.))
                .child(
                    Command::new(&command)
                        .aria_label("Search workspace tools")
                        .placeholder("Find a panel, model settings or diagnostics…")
                        .max_h(px(height))
                        .items(tools.chain(primary))
                        .on_confirm(move |index, window, cx| {
                            let panel = TOOLS
                                .iter()
                                .map(|item| item.0)
                                .chain(PRIMARY.iter().map(|item| item.0))
                                .nth(index.row);
                            if let Some(panel) = panel {
                                window.close_dialog(cx);
                                let _ = app.update(cx, |app, cx| app.open_destination(panel, cx));
                            }
                        }),
                )
                .child(
                    div()
                        .text_size(px(12.))
                        .text_color(muted())
                        .child("↑ ↓  Navigate     Enter  Open     Esc  Clear or close"),
                )
        });
        state.update(cx, |state, cx| state.focus(window, cx));
    }

    fn open_destination(&mut self, panel: Panel, cx: &mut Context<Self>) {
        if panel == Panel::Export {
            let answer = self.selected_answer().and_then(|a| a.id.clone());
            if self.selected_answer().is_some_and(|a| !a.streaming)
                && (self.panel != Panel::Export || answer != self.selected_answer_id)
            {
                self.preview_answer(answer, cx);
                return;
            }
        }
        self.choose_panel(panel, cx);
    }

    pub(super) fn panel_shortcut(
        &mut self,
        key: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if key == "p" {
            self.open_tools(window, cx);
        } else if key == "," {
            self.choose_panel(Panel::Settings, cx);
        } else if let Some((panel, ..)) = PRIMARY.iter().find(|(_, _, _, k)| *k == key) {
            self.choose_panel(*panel, cx);
        } else {
            return false;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui_kit::AssetSource;

    #[test]
    fn every_navigation_icon_is_bundled() {
        for icon in PRIMARY
            .iter()
            .map(|e| e.2)
            .chain(TOOLS.iter().map(|e| e.1))
            .chain([
                IconName::Search,
                IconName::PanelLeft,
                IconName::PanelRight,
                IconName::X,
                IconName::Plus,
                IconName::Square,
                IconName::SquareCheck,
                IconName::FolderOpen,
            ])
        {
            let path = icon.path();
            assert!(
                crate::workbench_assets::WorkbenchAssets
                    .load(&path)
                    .unwrap()
                    .is_some(),
                "{path}"
            );
        }
    }
}
