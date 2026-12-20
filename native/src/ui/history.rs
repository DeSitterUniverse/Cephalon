//! Saved, archived and temporary chats. Drafts are kept in memory only.
use super::*;
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct History {
    pub(super) archived: bool,
    pub(super) drafts: HashMap<String, String>,
}

impl NativeApp {
    pub(super) fn switch_chat(
        &mut self,
        id: Option<String>,
        private: bool,
        cx: &mut Context<Self>,
    ) {
        if self.is_typing {
            self.stop_query(cx);
        }
        self.conversation_request_generation = self.conversation_request_generation.wrapping_add(1);
        if !self.research.private {
            if let Some(previous) = self.selected_conversation.take() {
                let draft = self.input_text(InputTarget::Composer, cx);
                if draft.is_empty() {
                    self.history.drafts.remove(&previous);
                } else {
                    self.history.drafts.insert(previous, draft);
                }
            }
        }
        self.research.review_versions = None;
        self.research.private = private;
        self.data.conversation = None;
        self.selected_answer_id = None;
        self.clear_page_preview(cx);
        self.evidence = Default::default();
        self.outputs = Default::default();
        self.set_input_text(InputTarget::Correction, "", cx);
        self.selected_conversation = id;
        self.messages.clear();
        self.recover_draft = None;
        self.chat_scroll.reset(0);
        let draft = self
            .selected_conversation
            .as_ref()
            .and_then(|id| self.history.drafts.remove(id))
            .unwrap_or_default();
        self.set_input_text(InputTarget::Composer, draft, cx);
        self.set_input_text(InputTarget::RenameChat, "", cx);
        self.panel = Panel::History;
        if self.layout == LayoutMode::Narrow {
            self.right_open = false;
        }
        if self.history.archived {
            self.history.archived = false;
            self.refresh_conversations(cx);
        }
        cx.notify();
    }

    fn set_archived(&mut self, id: String, archive: bool, cx: &mut Context<Self>) {
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let target = id.clone();
                let result = smol::unblock(move || api.set_archived(&target, archive)).await;
                let _ = this.update(cx, |this, cx| match result {
                    Ok(_) => {
                        if archive && this.selected_conversation.as_deref() == Some(&id) {
                            this.switch_chat(None, false, cx);
                        }
                        this.notify(
                            if archive {
                                "Chat archived."
                            } else {
                                "Chat restored."
                            },
                            green(),
                            cx,
                        );
                        this.refresh_conversations(cx);
                    }
                    Err(err) => this.notify(err.to_string(), red(), cx),
                });
            },
        )
        .detach();
    }

    pub(super) fn render_history(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let archived = self.history.archived;
        let mut panel = div()
            .flex()
            .flex_col()
            .gap_3()
            .child(
                div()
                    .flex()
                    .gap_1()
                    .flex_wrap()
                    .child(
                        Button::new("history-new")
                            .primary()
                            .label("New chat")
                            .on_click(cx.listener(|app, _, _, cx| app.new_conversation(cx))),
                    )
                    .child(
                        Button::new("private-chat")
                            .secondary()
                            .label("Private chat")
                            .tooltip(
                                "Exclude this conversation from saved chats, memory and traces",
                            )
                            .on_click(cx.listener(|app, _, _, cx| app.switch_chat(None, true, cx))),
                    ),
            )
            .child(
                div()
                    .flex()
                    .justify_between()
                    .items_center()
                    .child(
                        div()
                            .text_size(px(14.))
                            .text_color(text())
                            .child(if archived {
                                "Archived chats"
                            } else {
                                "Recent chats"
                            }),
                    )
                    .child(
                        Button::new("toggle-archive")
                            .ghost()
                            .compact()
                            .label(if archived {
                                "Back to recent"
                            } else {
                                "View archive"
                            })
                            .on_click(cx.listener(|app, _, _, cx| {
                                app.history.archived = !app.history.archived;
                                app.data.conversations.clear();
                                app.refresh_conversations(cx);
                                cx.notify();
                            })),
                    ),
            );
        if self.data.conversations.is_empty() {
            panel = panel.child(div().text_color(muted()).child(if archived {
                "No archived chats."
            } else {
                "Your saved chats will appear here."
            }));
        }
        for chat in &self.data.conversations {
            let title = if chat.title.trim().is_empty() {
                "Untitled chat".to_owned()
            } else {
                chat.title.clone()
            };
            let id = chat.id.clone();
            let archive_id = id.clone();
            let delete_id = id.clone();
            let selected = self.selected_conversation.as_deref() == Some(&id);
            let action = if archived { "Restore" } else { "Archive" };
            let mut row = div()
                .w_full()
                .p_2()
                .flex()
                .flex_col()
                .gap_1()
                .rounded_lg()
                .border_1()
                .border_color(if selected { orange() } else { line() })
                .bg(if selected { panel_3() } else { panel_2() })
                .child(
                    Button::new(format!("history-{id}"))
                        .label(clamp_text(&title, 30))
                        .tooltip(title.clone())
                        .aria_selected(selected)
                        .ghost()
                        .disabled(archived)
                        .on_click(cx.listener(move |app, _, _, cx| {
                            app.select_conversation(id.clone(), cx)
                        })),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .flex_wrap()
                        .gap_1()
                        .child(
                            Button::new(format!("archive-{archive_id}"))
                                .label(action)
                                .compact()
                                .secondary()
                                .accessibility_label(format!("{action} {title}"))
                                .disabled(selected && self.is_typing)
                                .on_click(cx.listener(move |app, _, _, cx| {
                                    app.set_archived(archive_id.clone(), !archived, cx)
                                })),
                        )
                        .child(
                            Button::new(format!("delete-chat-{delete_id}"))
                                .label("Delete")
                                .compact()
                                .ghost()
                                .accessibility_label(format!("Permanently delete {title}"))
                                .disabled(selected && self.is_typing)
                                .on_click(cx.listener(move |app, _, window, cx| {
                                    app.ask_delete_conversation(
                                        delete_id.clone(),
                                        title.clone(),
                                        window,
                                        cx,
                                    )
                                })),
                        ),
                );
            if selected && !archived {
                row = row
                    .child(Input::new(&self.inputs.get(InputTarget::RenameChat)).id("rename-chat"))
                    .child(
                        Button::new("save-chat-name")
                            .label("Rename")
                            .compact()
                            .secondary()
                            .on_click(cx.listener(|this, _, _, cx| this.rename_conversation(cx))),
                    );
                if self.data.conversation.as_ref().is_some_and(|c| c.has_more) {
                    row = row.child(
                        Button::new("load-older-messages")
                            .label("Load older messages")
                            .secondary()
                            .disabled(self.is_typing)
                            .on_click(cx.listener(|app, _, _, cx| app.load_older_messages(cx))),
                    );
                }
            }
            panel = panel.child(row);
        }
        panel
    }
}
