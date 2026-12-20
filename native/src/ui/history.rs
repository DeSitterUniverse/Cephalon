//! Saved, archived and temporary chats. Drafts are kept in memory only.
use super::*;
use crate::api::ConversationTitles;
use std::collections::{HashMap, HashSet};

#[derive(Default)]
pub(super) struct History {
    pub(super) archived: bool,
    pub(super) drafts: HashMap<String, Draft>,
    unsent: Option<Draft>,
    pub(super) loading: bool,
    pub(super) load_failed: bool,
    pub(super) list_failed: bool,
    pub(super) titles_loading: bool,
    older_failed: bool,
    title_before: Option<(i64, String)>,
}

#[derive(Default)]
pub(super) struct Draft {
    text: String,
    interrupted: std::collections::VecDeque<String>,
}

impl History {
    pub(super) fn has_unsent_chat(&self) -> bool {
        self.unsent.is_some()
    }
}

impl NativeApp {
    pub(super) fn switch_chat(
        &mut self,
        id: Option<String>,
        private: bool,
        cx: &mut Context<Self>,
    ) {
        // Capture both buffers before Stop schedules an editor update. A delayed
        // restore must never put a private question into another conversation.
        let mut interrupted = std::mem::take(&mut self.interrupted_drafts);
        if let Some(pending) = self
            .pending_turn
            .as_mut()
            .and_then(session::PendingTurn::take_draft)
        {
            interrupted.push_front(pending);
        }
        if self.is_typing {
            self.stop_query(cx);
        }
        self.conversation_request_generation = self.conversation_request_generation.wrapping_add(1);
        self.history.loading = false;
        self.history.load_failed = false;
        if !self.research.private {
            let draft = Draft {
                text: self.input_text(InputTarget::Composer, cx),
                interrupted,
            };
            if !draft.text.is_empty() || !draft.interrupted.is_empty() {
                if let Some(previous) = self.selected_conversation.take() {
                    self.history.drafts.insert(previous, draft);
                } else {
                    self.history.unsent = Some(draft);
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
        self.chat_scroll.reset(0);
        let mut draft = match &self.selected_conversation {
            _ if private => None,
            Some(id) => self.history.drafts.remove(id),
            None => self.history.unsent.take(),
        }
        .unwrap_or_default();
        if draft.text.is_empty() {
            draft.text = draft.interrupted.pop_front().unwrap_or_default();
        }
        self.interrupted_drafts = draft.interrupted;
        self.set_input_text(InputTarget::Composer, draft.text, cx);
        self.set_input_text(InputTarget::RenameChat, "", cx);
        self.panel = Panel::History;
        if self.layout == LayoutMode::Narrow {
            self.right_open = false;
        }
        if self.layout != LayoutMode::Wide {
            self.left_open = false;
        }
        if self.history.archived {
            self.history.archived = false;
            self.replace_title_page(ConversationTitles::default());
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

    pub(super) fn replace_title_page(&mut self, page: ConversationTitles) {
        self.data.conversations.clear();
        self.history.title_before = None;
        self.history.list_failed = false;
        self.append_title_page(page);
    }

    fn append_title_page(&mut self, mut page: ConversationTitles) {
        // Advance from the actual response, even when some rows overlap.
        // A repeated or reversed cursor must never start an endless loop.
        let next = page
            .conversations
            .last()
            .filter(|_| page.has_more)
            .map(|chat| (chat.updated_at, chat.id.clone()));
        let invalid = match (&self.history.title_before, &next) {
            (_, None) => page.has_more,
            (Some(previous), Some(next)) => next >= previous,
            (None, Some(_)) => false,
        };
        if invalid {
            if self.history.title_before.is_some() {
                self.history.older_failed = true;
            } else {
                self.history.list_failed = true;
            }
            return;
        }
        self.history.older_failed = false;
        let known: HashSet<_> = self
            .data
            .conversations
            .iter()
            .map(|chat| chat.id.as_str())
            .collect();
        let mut incoming = HashSet::new();
        page.conversations
            .retain(|chat| !known.contains(chat.id.as_str()) && incoming.insert(chat.id.clone()));
        self.data.conversations.extend(page.conversations);
        self.history.title_before = next;
    }

    fn load_older_chats(&mut self, cx: &mut Context<Self>) {
        if self.history.titles_loading || self.history.list_failed {
            return;
        }
        let Some((updated_at, id)) = self.history.title_before.clone() else {
            return;
        };
        self.history.titles_loading = true;
        self.history.older_failed = false;
        let generation = self.conversations_refresh_generation;
        let archived = self.history.archived;
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || {
                    api.conversation_titles(archived, Some((updated_at, &id)))
                })
                .await;
                let _ = this.update(cx, |app, cx| {
                    app.finish_older_chats(generation, archived, result);
                    cx.notify();
                });
            },
        )
        .detach();
        cx.notify();
    }

    fn finish_older_chats(
        &mut self,
        generation: u64,
        archived: bool,
        result: Result<ConversationTitles, ApiError>,
    ) {
        if generation != self.conversations_refresh_generation || archived != self.history.archived
        {
            return;
        }
        self.history.titles_loading = false;
        match result {
            Ok(page) => self.append_title_page(page),
            Err(_) => self.history.older_failed = true,
        }
    }

    pub(super) fn render_history(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let archived = self.history.archived;
        let filter = self
            .input_text(InputTarget::ChatFilter, cx)
            .trim()
            .to_lowercase();
        let mut panel = div()
            .h_full()
            .min_h_0()
            .flex()
            .flex_col()
            .gap_2()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        Button::new("private-chat")
                            .secondary()
                            .label("Private chat")
                            .tooltip(
                                "Exclude this conversation from saved chats, memory and traces",
                            )
                            .on_click(cx.listener(|app, _, _, cx| app.switch_chat(None, true, cx))),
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
                                app.replace_title_page(ConversationTitles::default());
                                app.set_input_text(InputTarget::ChatFilter, "", cx);
                                app.refresh_conversations(cx);
                                cx.notify();
                            })),
                    ),
            )
            .child(
                Input::new(&self.inputs.get(InputTarget::ChatFilter))
                    .id("chat-filter")
                    .aria_label("Filter loaded chat titles"),
            );
        if self.history.list_failed {
            panel = panel.child(
                Button::new("retry-chat-list")
                    .secondary()
                    .label("Chats unavailable · Retry")
                    .disabled(self.history.titles_loading)
                    .on_click(cx.listener(|app, _, _, cx| app.refresh_conversations(cx))),
            );
        }
        if !archived && self.selected_conversation.is_some() {
            panel = panel.child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(
                        div().min_w_0().flex_1().child(
                            Input::new(&self.inputs.get(InputTarget::RenameChat))
                                .id("rename-chat")
                                .aria_label("Current chat title"),
                        ),
                    )
                    .child(
                        Button::new("save-chat-name")
                            .label("Rename")
                            .compact()
                            .secondary()
                            .on_click(cx.listener(|app, _, _, cx| app.rename_conversation(cx))),
                    ),
            );
            if self.data.conversation.as_ref().is_some_and(|c| c.has_more) {
                panel = panel.child(
                    Button::new("load-older-messages")
                        .label("Load older messages")
                        .secondary()
                        .disabled(self.is_typing)
                        .on_click(cx.listener(|app, _, _, cx| app.load_older_messages(cx))),
                );
            }
        }
        let chats = &self.data.conversations;
        let filtered = (!filter.is_empty()).then(|| {
            chats
                .iter()
                .enumerate()
                .filter_map(|(i, chat)| chat.title.to_lowercase().contains(&filter).then_some(i))
                .collect::<Vec<_>>()
        });
        let count = filtered.as_ref().map_or(chats.len(), Vec::len);
        let heading = if archived { "Archive" } else { "Recent" };
        let summary = if filter.is_empty() {
            format!("{heading} · {count} loaded")
        } else {
            format!("{heading} · {count} of {} loaded", chats.len())
        };
        let mut toolbar = div()
            .flex()
            .items_center()
            .justify_between()
            .flex_wrap()
            .gap_1()
            .child(div().text_size(px(13.)).text_color(muted()).child(summary));
        if self.history.title_before.is_some() && !self.history.list_failed {
            let (id, label) = if self.history.older_failed {
                ("retry-older-chats", "Retry older chats")
            } else if self.history.titles_loading {
                ("load-older-chats", "Loading chats…")
            } else {
                ("load-older-chats", "Load older chats")
            };
            toolbar = toolbar.child(
                Button::new(id)
                    .compact()
                    .secondary()
                    .label(label)
                    .disabled(self.history.titles_loading)
                    .on_click(cx.listener(|app, _, _, cx| app.load_older_chats(cx))),
            );
        }
        panel = panel.child(toolbar);
        if count == 0 {
            if self.history.list_failed {
                return panel;
            }
            return panel.child(div().py_3().text_size(px(14.)).text_color(muted()).child(
                if self.history.titles_loading {
                    "Loading chats…"
                } else if !filter.is_empty() {
                    "No matching titles in the loaded chats."
                } else if archived {
                    "No archived chats."
                } else {
                    "Your saved chats will appear here."
                },
            ));
        }
        let view = cx.entity();
        panel.child(
            gpui_kit::uniform_list("chat-history", count, move |range, _, cx| {
                view.update(cx, |app, cx| {
                    range
                        .filter_map(|i| {
                            let index = filtered.as_ref().map_or(i, |indices| indices[i]);
                            app.data
                                .conversations
                                .get(index)
                                .map(|chat| app.history_row(chat, cx))
                        })
                        .collect::<Vec<_>>()
                })
            })
            .flex_1()
            .min_h_0()
            .w_full(),
        )
    }

    fn history_row(&self, chat: &Conversation, cx: &mut Context<Self>) -> gpui_kit::Div {
        let archived = self.history.archived;
        let title = if chat.title.trim().is_empty() {
            "Untitled chat"
        } else {
            &chat.title
        };
        let id = chat.id.clone();
        let archive_id = id.clone();
        let delete_id = id.clone();
        let delete_title = title.to_owned();
        let selected = self.selected_conversation.as_deref() == Some(&id);
        let action = if archived { "Restore" } else { "Archive" };
        div().w_full().h(px(76.)).pb_1().child(
            div()
                .w_full()
                .h_full()
                .p_1()
                .flex()
                .flex_col()
                .gap_1()
                .rounded_md()
                .when(selected, |row| {
                    row.bg(panel_2()).border_l_2().border_color(orange())
                })
                .child(
                    Button::new(format!("history-{id}"))
                        .w_full()
                        .justify_start()
                        .child(div().flex_1().min_w_0().truncate().child(title.to_owned()))
                        .accessibility_label(title.to_owned())
                        .tooltip(title.to_owned())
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
                        .gap_1()
                        .child(
                            Button::new(format!("archive-{archive_id}"))
                                .label(action)
                                .compact()
                                .ghost()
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
                                        delete_title.clone(),
                                        window,
                                        cx,
                                    )
                                })),
                        ),
                ),
        )
    }
}

#[cfg(test)]
mod tests;
