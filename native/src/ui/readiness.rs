//! The workspace, the chat server and each retrieval runtime have independent lifecycles.
use super::*;
use crate::api::FixedModelInfo;

pub(super) fn workspace_ready(health: &HealthResponse) -> bool {
    health.service == "cephalon"
        && health.api_version == 1
        && health.startup_error.is_none()
        && matches!(health.status.as_str(), "ok" | "ready" | "degraded")
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum RuntimeState {
    Unknown,
    Missing,
    Starting,
    Offline,
    Unverified,
    Ready,
}

impl RuntimeState {
    pub(super) fn of(model: Option<&FixedModelInfo>) -> Self {
        let Some(model) = model else {
            return Self::Unknown;
        };
        if !model.installed {
            return Self::Missing;
        }
        if !model.verified {
            return Self::Unverified;
        }
        match model.runtime.as_ref().map(|r| r.status.as_str()) {
            Some("starting") => Self::Starting,
            Some("running") => Self::Ready,
            Some(_) => Self::Offline,
            None => Self::Unknown,
        }
    }

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Unknown => "Status unavailable",
            Self::Missing => "Setup needed",
            Self::Starting => "Starting",
            Self::Offline => "Offline",
            Self::Unverified => "Verification failed",
            Self::Ready => "Running · verified",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Capabilities {
    pub(super) embedding: RuntimeState,
    pub(super) reranking: RuntimeState,
    pub(super) current: usize,
    pub(super) stale: usize,
    reindex_required: bool,
}

impl WorkspaceData {
    pub(super) fn capabilities(&self) -> Capabilities {
        let stack = self.retrieval.as_ref();
        let current = self.index().current_count();
        let stale = self.index().stale;
        Capabilities {
            reindex_required: stack.is_some_and(|s| s.reindex_required),
            embedding: RuntimeState::of(stack.and_then(|s| s.embedder.as_ref())),
            reranking: RuntimeState::of(stack.and_then(|s| s.reranker.as_ref())),
            current,
            stale,
        }
    }
}

impl Capabilities {
    pub(super) fn retrieval_label(self) -> &'static str {
        match self.embedding {
            RuntimeState::Ready
                if self.current == 0 && (self.stale > 0 || self.reindex_required) =>
            {
                "Reindex required"
            }
            RuntimeState::Ready if self.current == 0 => "No indexed documents",
            RuntimeState::Ready if self.reranking != RuntimeState::Ready => "Without reranking",
            RuntimeState::Ready if self.stale > 0 => "Current documents only",
            RuntimeState::Ready => "Ready",
            RuntimeState::Starting => "Embedder starting",
            RuntimeState::Missing => "Set up embeddings",
            _ => "Embeddings unavailable",
        }
    }

    pub(super) fn ready(self) -> bool {
        self.embedding == RuntimeState::Ready && self.current > 0
    }

    pub(super) fn color(self) -> gpui_kit::Rgba {
        if self.ready() && self.reranking == RuntimeState::Ready && self.stale == 0 {
            green()
        } else {
            yellow()
        }
    }

    pub(super) fn summary(self) -> gpui_kit::Div {
        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(detail_line(
                "Retrieval",
                self.retrieval_label(),
                self.color(),
            ))
            .child(detail_line("Embeddings", self.embedding.label(), text()))
            .child(detail_line("Reranking", self.reranking.label(), text()))
            .child(detail_line(
                "Library",
                &format!("{} current · {} stale", self.current, self.stale),
                text(),
            ))
    }
}

impl NativeApp {
    pub(super) fn send_blocker(&self) -> Option<&'static str> {
        if self.history.loading {
            return Some("Loading this conversation…");
        }
        if self.history.load_failed && self.messages.is_empty() {
            return Some("Reload this chat before continuing, or start a new one.");
        }
        if self.data.settings.is_none() {
            return Some("Settings unavailable. Check the local service.");
        }
        if self.chat_model.busy() {
            return Some("Waiting for the chat model…");
        }
        if self.local_model_missing() {
            return Some("Set up the local model in Settings to start chatting.");
        }
        if self.cloud_key_missing() {
            return Some("Add your provider’s API key in Settings to connect.");
        }
        if self.model_status != ModelStatus::Connected || self.data.models.active_model.is_none() {
            return Some(if self.managed_chat() {
                "Start your local model to send a question."
            } else {
                "Connect a chat model to send a question."
            });
        }
        if !self.destination_confirmed() {
            return Some("Review the remote server in Settings before sending questions.");
        }
        if self.research.scope == Scope::Chat {
            if self.response_effort == Effort::Research {
                return Some(
                    "Choose a document scope for Research, or use another mode for chat only.",
                );
            }
            return self
                .data
                .settings
                .as_ref()
                .is_some_and(|s| s.evidence_required)
                .then_some("Choose a document scope when evidence is required.");
        }
        if let Err(reason) = self.research.scope_count(&self.data) {
            return Some(reason);
        }
        let retrieval = self.data.capabilities();
        (!retrieval.ready()).then_some(retrieval.retrieval_label())
    }

    pub(super) fn render_welcome(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let capabilities = self.data.capabilities();
        let chat_only = self.research.scope == Scope::Chat;
        let (heading, detail, next) = if !chat_only
            && self.rows.load_failed
            && self.data.documents.is_empty()
        {
            (
                "Library unavailable",
                "Cephalon could not load the document list. Retry the connection to the local service.",
                Button::new("first-use-retry").label("Reload library")
                    .on_click(cx.listener(|app,_,_,cx| app.refresh_documents(cx))),
            )
        } else if chat_only && self.send_blocker().is_none() {
            (
                "Start a conversation",
                "Chat only skips document retrieval. Choose Library or Selected for answers grounded in your papers.",
                Button::new("first-use-chat").label("Write a message")
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.inputs.composer.read(cx).focus_handle(cx).focus(window,cx);
                    })),
            )
        } else if !chat_only && capabilities.embedding != RuntimeState::Ready {
            (
                "Set up local retrieval",
                "Check the embedding model in Settings to start asking questions about documents.",
                Button::new("first-use-setup")
                    .label("Review setup")
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.choose_panel(Panel::Settings, cx);
                        this.settings_section = settings::Section::Library;
                    })),
            )
        } else if !chat_only && self.imports.active_count() > 0 && capabilities.current == 0 {
            (
                "Indexing your documents",
                "Check each file’s progress, cancel an import or retry failed files.",
                Button::new("first-use-queue")
                    .label("View imports")
                    .on_click(cx.listener(|app, _, _, cx| app.choose_panel(Panel::Imports, cx))),
            )
        } else if !chat_only && capabilities.current == 0 && capabilities.stale > 0 {
            (
                "Refresh your library",
                "The documents in this library need a new index before they can be cited.",
                Button::new("first-use-reindex")
                    .label("Reindex stale documents")
                    .on_click(cx.listener(|this, _, _, cx| this.run_reindex(true, cx))),
            )
        } else if !chat_only && capabilities.current == 0 {
            (
                "Start a research library",
                "Drop files here or choose a document. Cephalon builds a local index and keeps your original files in place.",
                Button::new("first-use-import").label("Choose a document")
                    .on_click(cx.listener(|this, _, _, cx| this.select_and_ingest(false, false, cx))),
            )
        } else if self.model_status != ModelStatus::Connected && self.managed_chat() {
            (if self.local_model_missing() {"Set up your local model"} else {"Start your local chat model"},
             "Your chosen chat model runs on this device. You can browse the library and search document text while it is offline.",
             Button::new("first-use-connect").label(self.model_action_label()).disabled(self.chat_model.busy())
                .on_click(cx.listener(|app,_,_,cx|app.connect_model(cx))))
        } else if self.model_status != ModelStatus::Connected && self.cloud_chat() {
            (
                "Connect your cloud model",
                "Choose a model and enter your API key in Settings. Retrieval stays on this device.",
                Button::new("first-use-connect").label(self.model_action_label())
                    .disabled(self.chat_model.busy())
                    .on_click(cx.listener(|app, _, _, cx| app.connect_model(cx))),
            )
        } else if self.model_status != ModelStatus::Connected {
            (
                "Connect a chat model",
                "Start your llama.cpp server and check the endpoint in Settings. You can already browse indexed documents.",
                Button::new("first-use-connect").label("Connect model")
                    .on_click(cx.listener(|this, _, _, cx| this.connect_model(cx))),
            )
        } else {
            (
                "What would you like to find?",
                "Ask about your documents. Select a citation to read the passage behind an answer.",
                Button::new("first-use-example").label("Try a question")
                    .on_click(cx.listener(|this, _, window, cx| {
                        if this.input_text(InputTarget::Composer, cx).trim().is_empty() {
                            this.set_input_text(InputTarget::Composer, "What are the main findings and their limitations? Cite the relevant passages.", cx);
                        }
                        this.inputs.composer.read(cx).focus_handle(cx).focus(window, cx);
                    })),
            )
        };
        div()
            .flex()
            .flex_col()
            .items_start()
            .p_5()
            .gap_3()
            .max_w(px(540.))
            .child(div().text_size(px(12.)).text_color(orange_light()).child(
                if self.remote_destination().is_some() {
                    "REMOTE CHAT"
                } else {
                    "LOCAL RESEARCH"
                },
            ))
            .child(
                div()
                    .text_size(px(26.))
                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                    .line_height(px(33.))
                    .text_color(text())
                    .child(heading),
            )
            .child(
                div()
                    .text_color(muted())
                    .line_height(px(self.reading_size * 1.55))
                    .child(detail),
            )
            .child(next.primary())
            .when(
                self.history.list_failed && !(self.right_open && self.panel == Panel::History),
                |card| {
                    card.child(
                        Button::new("welcome-retry-chats")
                            .secondary()
                            .label("Saved chats unavailable · Retry")
                            .disabled(self.history.titles_loading)
                            .on_click(cx.listener(|app, _, _, cx| app.refresh_conversations(cx))),
                    )
                },
            )
            .when(
                !chat_only && !self.rows.load_failed && capabilities.current == 0,
                |card| {
                    card.child(
                    div()
                        .w_full()
                        .mt_4()
                        .pt_3()
                        .border_t_1()
                        .border_color(line())
                        .flex()
                        .flex_col()
                        .gap_2()
                        .child(
                            div()
                                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                .child("Once your papers are ready"),
                        )
                        .children(
                            [
                                (
                                    gpui_kit::assets::IconName::BookOpen,
                                    "Open a citation to check the passage on the original page.",
                                ),
                                (
                                    gpui_kit::assets::IconName::BookMarked,
                                    "Select papers in Library to compare findings and gaps.",
                                ),
                                (
                                    gpui_kit::assets::IconName::NotebookPen,
                                    "Collect the evidence in an editable Markdown report.",
                                ),
                            ]
                            .into_iter()
                            .map(|(icon, tip)| {
                                div()
                                    .flex()
                                    .gap_2()
                                    .items_start()
                                    .text_color(muted())
                                    .text_size(px(14.))
                                    .child(icon)
                                    .child(div().flex_1().min_w_0().child(tip))
                            }),
                        ),
                )
                },
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn degraded_profile_opens_the_editor_but_fails_closed_for_retrieval() {
        let mut health: HealthResponse = serde_json::from_value(json!({
            "service": "cephalon", "api_version": 1, "status": "degraded",
            "retrieval_error": "Missing model",
            "retrieval_stack": {"embedder": {"installed": false}, "reindex_required": false}
        }))
        .unwrap();
        assert!(workspace_ready(&health));
        let data = WorkspaceData {
            retrieval: health.retrieval_stack.take(),
            ..Default::default()
        };
        assert!(!data.capabilities().ready());
        assert_eq!(data.capabilities().embedding, RuntimeState::Missing);
        health.startup_error = Some("Cannot open database".into());
        assert!(!workspace_ready(&health));
        health.startup_error = None;
        health.service = "other".into();
        assert!(!workspace_ready(&health));
    }

    #[test]
    fn index_freshness_and_model_availability_are_independent() {
        let mut data = WorkspaceData::default();
        assert_eq!(data.capabilities().embedding, RuntimeState::Unknown);
        data.retrieval = Some(serde_json::from_value(json!({
            "embedder": {"installed": true, "verified": true, "runtime": {"status": "starting"}},
            "reranker": {"installed": true, "verified": true, "runtime": {"status": "error"}},
            "reindex_required": true,
        })).unwrap());
        let mut document = Document {
            status: "ready".into(),
            chunks: 5,
            ..Default::default()
        };
        data.documents.push(document.clone());
        data.document_index.take();
        assert!(!data.capabilities().ready());
        data.retrieval
            .as_mut()
            .unwrap()
            .embedder
            .as_mut()
            .unwrap()
            .runtime
            .as_mut()
            .unwrap()
            .status = "running".into();
        document.stale_embedding = true;
        data.documents.push(document);
        data.document_index.take();
        assert!(data.capabilities().ready());
        assert_eq!(data.capabilities().retrieval_label(), "Without reranking");
        data.documents.remove(0);
        data.document_index.take();
        assert_eq!(data.capabilities().retrieval_label(), "Reindex required");
        assert!(!data.capabilities().ready());
    }
}
