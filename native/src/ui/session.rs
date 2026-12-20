//! A turn is provisional until its stream finishes. Retrying never edits the
//! original answer, later turns, or the text currently being composed.
use super::*;

#[derive(Debug)]
pub(super) struct PendingTurn {
    pub(super) prompt: String,
    pub(super) regenerate_message_id: Option<String>,
    pub(super) result_chat: Option<String>,
    draft: Option<String>,
    history_end: Option<usize>,
    prior_selection: Option<String>,
    prior_scroll: Option<gpui_kit::ListOffset>,
}

impl PendingTurn {
    pub(super) fn new(prompt: String, draft: String) -> Self {
        Self {
            prompt,
            draft: Some(draft),
            prior_scroll: None,
            regenerate_message_id: None,
            result_chat: None,
            history_end: None,
            prior_selection: None,
        }
    }

    pub(super) fn take_draft(&mut self) -> Option<String> {
        self.draft.take()
    }

    fn for_answer(messages: &[ChatMessage], answer_id: &str) -> Option<Self> {
        let answer = messages.iter().position(|message| {
            message.id.as_deref() == Some(answer_id)
                && message.role == "assistant"
                && !message.streaming
                && !message.error
        })?;
        let index = messages[..answer].iter().rposition(|m| m.role == "user")?;
        Some(Self {
            prompt: messages[index].raw_content.clone(),
            draft: None,
            prior_scroll: None,
            regenerate_message_id: Some(answer_id.to_owned()),
            result_chat: None,
            history_end: Some(index),
            prior_selection: None,
        })
    }

    pub(super) fn remember_position(
        &mut self,
        selection: Option<String>,
        scroll: &gpui_kit::ListState,
    ) {
        self.prior_selection = selection;
        self.prior_scroll = (!scroll.is_following_tail()).then(|| scroll.logical_scroll_top());
    }

    pub(super) fn history(&self, messages: &[ChatMessage]) -> Vec<Message> {
        messages
            .iter()
            .take(self.history_end.unwrap_or(messages.len()))
            .filter(|message| !message.streaming && !message.error)
            .map(|message| Message {
                role: message.role.clone(),
                content: message.content.clone(),
            })
            .collect()
    }

    fn rollback(self, messages: &mut Vec<ChatMessage>) -> Option<String> {
        let provisional = if self.regenerate_message_id.is_some() {
            1
        } else {
            2
        };
        messages.truncate(messages.len().saturating_sub(provisional));
        self.draft
    }
}

impl NativeApp {
    pub(super) fn regenerate_message(&mut self, answer_id: &str, cx: &mut Context<Self>) {
        if self.research.private {
            return;
        }
        if let Some(turn) = PendingTurn::for_answer(&self.messages, answer_id) {
            self.send_turn(turn, cx);
        } else {
            self.notify(
                "Load the original question to regenerate this answer.",
                yellow(),
                cx,
            );
        }
    }

    pub(super) fn finish_turn(&mut self, failed: bool, cx: &mut Context<Self>) {
        let Some(turn) = self.pending_turn.take() else {
            return;
        };
        if !failed {
            if let Some(id) = turn.result_chat {
                if turn.regenerate_message_id.is_some() {
                    // Hide subsequent turns immediately while the complete branch loads.
                    let response = self.messages.pop();
                    self.messages.truncate(turn.history_end.unwrap_or(0) + 1);
                    self.messages.extend(response);
                    self.data.conversation = None;
                    self.notify(
                        "New branch created. Your original chat is unchanged.",
                        green(),
                        cx,
                    );
                }
                self.selected_conversation = Some(id);
            }
            return;
        }
        let error = self
            .messages
            .last()
            .filter(|m| m.error)
            .map(|m| m.error_detail.clone().unwrap_or_else(|| m.content.clone()));
        self.selected_answer_id = turn.prior_selection.clone();
        if let Some(anchor) = turn.prior_scroll {
            self.chat_scroll.pause_following_tail();
            self.chat_scroll.scroll_to(anchor);
        }
        if let Some(draft) = turn.rollback(&mut self.messages) {
            if self.input_text(InputTarget::Composer, cx).is_empty() {
                self.set_input_text(InputTarget::Composer, draft, cx);
            } else {
                self.interrupted_drafts.push_front(draft);
            }
        }
        if let Some(message) = error {
            self.notify(message, red(), cx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::StoredMessage;

    fn turn(id: &str, role: &str) -> ChatMessage {
        ChatMessage::from(&StoredMessage {
            id: id.into(),
            role: role.into(),
            content: id.into(),
            ..Default::default()
        })
    }

    #[test]
    fn retry_is_scoped_to_id_and_excludes_the_repeated_prompt_and_later_turns() {
        let mut messages = vec![
            turn("q0", "user"),
            turn("a0", "assistant"),
            turn("q1", "user"),
            turn("a1", "assistant"),
            turn("q2", "user"),
            turn("a2", "assistant"),
        ];
        let retry = PendingTurn::for_answer(&messages, "a1").unwrap();
        assert_eq!(retry.prompt, "q1");
        assert_eq!(retry.regenerate_message_id.as_deref(), Some("a1"));
        assert_eq!(retry.history(&messages).len(), 2);
        assert!(PendingTurn::for_answer(&messages, "missing").is_none());
        assert!(PendingTurn::for_answer(&messages, "q1").is_none());
        assert_eq!(messages.len(), 6);
        messages.push(turn("temporary", "assistant"));
        assert_eq!(retry.rollback(&mut messages), None);
        assert_eq!(messages.len(), 6);
        assert_eq!(messages.last().unwrap().content, "a2");
        let next = PendingTurn::new("new".into(), " new ".into());
        assert!(next.regenerate_message_id.is_none());
        messages.push(turn("new", "user"));
        messages.push(turn("partial", "assistant"));
        assert_eq!(next.rollback(&mut messages).as_deref(), Some(" new "));
        assert_eq!(messages.len(), 6);
    }
}
