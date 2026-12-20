//! Chat engines are independent of document retrieval. Viewing the workspace
//! or changing the preferred engine must never download or launch a model.
use super::*;
use crate::api::ChatApi;

mod cloud;

pub(super) const QWEN_NAME: &str = "Qwen3.5 4B Q5_K_M";
const INSTALL: &str = "python scripts/setup_retrieval_models.py qwen";
const INSTALL_RUNTIME: &str = "python scripts/setup_retrieval_models.py llama";

fn setup_commands(backend: Option<&LlamaBackendStatus>) -> String {
    match backend.map(|s| (s.model_installed, s.runtime_installed)) {
        Some((Some(true), Some(false))) => INSTALL_RUNTIME.into(),
        Some((Some(false), Some(true))) => INSTALL.into(),
        _ => format!("{INSTALL_RUNTIME}\n{INSTALL}"),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ModelAction {
    Start,
    Stop,
    Save,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Editor {
    Local,
    Server(ChatApi),
}

impl Editor {
    fn cloud(self) -> bool {
        matches!(self, Self::Server(ChatApi::OpenAi | ChatApi::Compatible))
    }
}

#[derive(Default)]
pub(super) struct ChatModel {
    editor: Option<Editor>,
    pending: Option<ModelAction>,
    error: Option<String>,
}

impl ChatModel {
    pub(super) fn busy(&self) -> bool {
        self.pending.is_some()
    }

    pub(super) fn stopping(&self) -> bool {
        self.pending == Some(ModelAction::Stop)
    }
}

impl NativeApp {
    pub(super) fn managed_chat(&self) -> bool {
        self.data
            .server
            .as_ref()
            .map(|s| s.managed)
            .or_else(|| self.chat_backend().and_then(|s| s.managed))
            .unwrap_or(true)
    }

    fn chat_backend(&self) -> Option<&LlamaBackendStatus> {
        self.data.models.llama_backend.as_ref().or_else(|| {
            self.data
                .health
                .as_ref()
                .and_then(|h| h.llama_backend.as_ref())
        })
    }

    fn saved_editor(&self) -> Editor {
        if self.managed_chat() {
            return Editor::Local;
        }
        Editor::Server(
            self.data
                .server
                .as_ref()
                .map(|s| s.api_format)
                .unwrap_or_default(),
        )
    }

    fn editor(&self) -> Editor {
        self.chat_model
            .editor
            .unwrap_or_else(|| self.saved_editor())
    }

    pub(super) fn cloud_chat(&self) -> bool {
        self.saved_editor().cloud()
    }

    pub(super) fn cloud_key_missing(&self) -> bool {
        self.cloud_chat() && self.chat_backend().and_then(|s| s.api_key_set) != Some(true)
    }

    fn destination_url(&self) -> Option<&str> {
        // A status update can precede the corresponding settings event.
        // While connected, describe the live destination even in that gap.
        let active = self
            .data
            .models
            .active_model
            .as_ref()
            .and_then(|_| self.chat_backend()?.server_url.as_deref());
        active.or_else(|| self.data.server.as_ref().map(|s| s.server_url.as_str()))
    }

    pub(super) fn remote_destination(&self) -> Option<String> {
        settings::remote_host(self.destination_url()?)
            .ok()
            .flatten()
    }

    pub(super) fn destination_confirmed(&self) -> bool {
        let Some(url) = self.destination_url() else {
            return true;
        };
        match settings::remote_host(url) {
            Ok(None) => true,
            Ok(Some(_)) => self
                .data
                .server
                .as_ref()
                .is_some_and(|s| s.allow_remote && s.server_url == url),
            Err(_) => false,
        }
    }

    pub(super) fn qwen_missing(&self) -> bool {
        self.managed_chat()
            && self.chat_backend().is_some_and(|s| {
                s.managed != Some(false)
                    && (s.server_status.as_deref() == Some("missing")
                        || s.model_installed == Some(false)
                        || s.runtime_installed == Some(false))
            })
    }

    fn qwen_running(&self) -> bool {
        self.managed_chat()
            && self.chat_backend().is_some_and(|s| {
                s.managed == Some(true) && s.server_status.as_deref() == Some("ok")
            })
    }

    pub(super) fn model_action_label(&self) -> &'static str {
        if self.chat_model.stopping() {
            "Stopping…"
        } else if self.chat_model.pending == Some(ModelAction::Save) {
            "Saving…"
        } else if self.chat_model.pending == Some(ModelAction::Start)
            || self
                .chat_backend()
                .is_some_and(|b| b.server_status.as_deref() == Some("starting"))
        {
            if self.managed_chat() {
                "Starting…"
            } else {
                "Connecting…"
            }
        } else if self.qwen_missing() {
            "Set up Qwen"
        } else if self.cloud_key_missing() {
            "Add API key"
        } else if self.model_status == ModelStatus::Connected
            && self.data.models.active_model.is_some()
        {
            "Model"
        } else if self.managed_chat() {
            "Start Qwen"
        } else {
            "Connect"
        }
    }

    pub(super) fn model_action_hint(&self) -> &'static str {
        if self.qwen_missing() {
            "View the local setup command"
        } else if self.cloud_key_missing() {
            "Enter the provider key for this session in Settings"
        } else if self.model_status == ModelStatus::Connected {
            "Review chat settings"
        } else if self.managed_chat() {
            "Start the recommended Qwen model on this device"
        } else {
            "Connect to the saved server"
        }
    }

    fn fill_server_inputs(&mut self, server: &LlamaServerSettings, cx: &mut Context<Self>) {
        self.set_input_text(InputTarget::ServerUrl, server.server_url.clone(), cx);
        self.set_input_text(InputTarget::ModelName, server.model_name.clone(), cx);
        self.set_input_text(
            InputTarget::ContextTokens,
            server
                .context_tokens
                .map(|n| n.to_string())
                .unwrap_or_default(),
            cx,
        );
    }

    pub(super) fn apply_server_settings(
        &mut self,
        server: LlamaServerSettings,
        cx: &mut Context<Self>,
    ) {
        // Status refreshes must not replace a new provider's unsaved fields.
        if self.chat_model.editor.is_none() && self.data.server.as_ref() != Some(&server) {
            self.fill_server_inputs(&server, cx);
        }
        self.data.server = Some(server);
    }

    fn choose_chat_editor(&mut self, editor: Editor, cx: &mut Context<Self>) {
        if self.editor() != editor {
            if let Editor::Server(format) = editor {
                let settings = self
                    .data
                    .server
                    .clone()
                    .filter(|s| !s.managed && s.api_format == format)
                    .unwrap_or_else(|| match format {
                        ChatApi::LlamaCpp => LlamaServerSettings {
                            server_url: "http://127.0.0.1:8080".into(),
                            ..Default::default()
                        },
                        _ => cloud::defaults(format),
                    });
                self.fill_server_inputs(&settings, cx);
            }
        }
        self.chat_model.editor = Some(editor);
        cx.notify();
    }

    fn editor_buttons(
        &self,
        options: impl IntoIterator<Item = (Editor, &'static str, &'static str)>,
        busy: bool,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let mut choices = div().flex().flex_wrap().gap_1();
        for (option, id, label) in options {
            let selected = self.editor() == option;
            choices = choices.child(
                Button::new(id)
                    .compact()
                    .label(label)
                    .aria_selected(selected)
                    .disabled(busy)
                    .with_variant(if selected {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Secondary
                    })
                    .on_click(cx.listener(move |app, _, _, cx| app.choose_chat_editor(option, cx))),
            );
        }
        choices
    }

    pub(super) fn render_chat_settings(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let managed = self.managed_chat();
        let editor = self.editor();
        let cloud = if editor.cloud() {
            editor
        } else if self.cloud_chat() {
            self.saved_editor()
        } else {
            Editor::Server(ChatApi::OpenAi)
        };
        let editing_current = editor == self.saved_editor();
        let busy = self.chat_model.busy() || self.is_typing;
        let choices = self.editor_buttons(
            [
                (Editor::Local, "choose-qwen", "Local Qwen"),
                (
                    Editor::Server(ChatApi::LlamaCpp),
                    "choose-external",
                    "External server",
                ),
                (cloud, "choose-cloud", "Cloud API"),
            ],
            busy,
            cx,
        );
        let mut card = div()
            .p_3()
            .bg(panel_2())
            .rounded_lg()
            .flex()
            .flex_col()
            .gap_2()
            .child(div().text_size(px(16.)).child("Chat model"))
            .child(choices);
        if editor.cloud() {
            card = card.child(self.cloud_settings(editing_current, busy, cx));
        } else if editor == Editor::Server(ChatApi::LlamaCpp) {
            card = card
                .child(div().text_color(muted()).text_size(px(12.)).child(
                    "Use your own llama.cpp server. Saving a remote address requires confirmation.",
                ))
                .child(Input::new(&self.inputs.get(InputTarget::ServerUrl)).id("server-url"))
                .child(Input::new(&self.inputs.get(InputTarget::ModelName)).id("model-name"))
                .child(div().id("server-context").child(NumberInput::new(
                    &self.inputs.get(InputTarget::ContextTokens),
                )))
                .child(
                    Button::new("save-server")
                        .label("Save external endpoint")
                        .secondary()
                        .disabled(busy)
                        .on_click(
                            cx.listener(|app, _, window, cx| app.save_server_settings(window, cx)),
                        ),
                );
            if editing_current && !self.data.models.models.is_empty() {
                card = card.child(div().text_size(px(12.)).text_color(muted()).child(format!(
                    "Available models · {}",
                    self.data.models.models.join(", ")
                )));
            }
        } else {
            card = card
                .child(div().text_color(orange_light()).child(QWEN_NAME))
                .child(div().text_color(muted()).text_size(px(12.)).child(
                    "Recommended · 8,192 context tokens. Starts on demand and runs on this device.",
                ));
            if !managed {
                card = card.child(
                    Button::new("restore-qwen")
                        .label("Reset to recommended Qwen")
                        .primary()
                        .disabled(busy)
                        .on_click(cx.listener(|app, _, _, cx| {
                            app.commit_server_settings(
                                LlamaServerSettings {
                                    managed: true,
                                    ..Default::default()
                                },
                                None,
                                cx,
                            )
                        })),
                );
            } else {
                let backend = self.chat_backend();
                let status = backend
                    .and_then(|s| s.server_status.as_deref())
                    .unwrap_or(self.model_status.label());
                card = card.child(detail_line(
                    "Local server",
                    &humanize_key(status),
                    self.model_status.color(),
                ));
                if self.qwen_missing() {
                    let missing = match backend.map(|s| (s.model_installed, s.runtime_installed)) {
                        Some((Some(true), Some(false))) => "Install the local runtime.",
                        Some((Some(false), Some(true))) => "Install the Qwen model.",
                        _ => "Install Qwen and its local runtime.",
                    };
                    let commands = setup_commands(backend);
                    let instructions =
                        "Run setup from the project folder, then check the installation.";
                    card = card
                        .child(div().text_color(yellow()).child(missing))
                        .child(
                            div()
                                .text_color(muted())
                                .text_size(px(12.))
                                .child(instructions),
                        )
                        .child(
                            div()
                                .rounded_lg()
                                .p_2()
                                .bg(panel_3())
                                .text_size(px(12.))
                                .child(commands.clone()),
                        )
                        .child(
                            Button::new("copy-qwen-command")
                                .label("Copy setup")
                                .secondary()
                                .on_click(cx.listener(move |app, _, _, cx| {
                                    cx.write_to_clipboard(gpui_kit::ClipboardItem::new_string(
                                        commands.clone(),
                                    ));
                                    app.notify("Setup copied.", green(), cx);
                                })),
                        )
                        .child(
                            Button::new("check-qwen")
                                .label("Check installation")
                                .secondary()
                                .on_click(cx.listener(|app, _, _, cx| {
                                    app.refresh_server_and_models(cx);
                                    app.refresh_health(cx);
                                })),
                        );
                }
            }
        }
        if editing_current && !self.qwen_missing() {
            if self.cloud_key_missing() {
                card =
                    card.child(div().text_size(px(12.)).text_color(yellow()).child(
                        "Add a key to connect. Cephalon forgets it when you close the app.",
                    ));
            } else if self.model_status == ModelStatus::Connected
                && self.data.models.active_model.is_some()
            {
                let context = self
                    .data
                    .models
                    .active_context_tokens
                    .map(|n| format!(" · {n} context tokens"))
                    .unwrap_or_default();
                card = card.child(
                    div()
                        .text_color(green())
                        .child(format!("Connected{context}")),
                );
            } else {
                card = card.child(
                    Button::new("load-model")
                        .label(self.model_action_label())
                        .tooltip(self.model_action_hint())
                        .primary()
                        .disabled(busy || self.model_status == ModelStatus::Connecting)
                        .on_click(cx.listener(|app, _, _, cx| app.connect_model(cx))),
                );
            }
            if self.qwen_running() {
                card = card.child(
                    Button::new("stop-qwen")
                        .label(if self.chat_model.stopping() {
                            "Stopping…"
                        } else {
                            "Stop Qwen"
                        })
                        .tooltip("Free the local model’s memory. You can start Qwen again here.")
                        .compact()
                        .secondary()
                        .disabled(busy || self.model_status == ModelStatus::Connecting)
                        .on_click(cx.listener(|app, _, _, cx| app.stop_qwen(cx))),
                );
            }
            if let Some(error) = self
                .chat_model
                .error
                .as_ref()
                .or_else(|| self.chat_backend().and_then(|s| s.server_error.as_ref()))
            {
                card = card.child(
                    div()
                        .text_color(red())
                        .text_size(px(12.))
                        .child(error.clone()),
                );
            }
        } else if !editing_current {
            let current = if managed {
                "Local Qwen remains selected until you save."
            } else if self.cloud_chat() {
                "The saved API remains active until you switch models."
            } else {
                "Your llama.cpp server remains selected until you save."
            };
            card = card.child(div().text_color(muted()).text_size(px(12.)).child(current));
        }
        card
    }

    pub(super) fn save_server_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Editor::Server(api_format) = self.editor() else {
            return;
        };
        let value = self.input_text(InputTarget::ContextTokens, cx);
        let context_tokens = match value.trim() {
            "" => None,
            raw => match raw.parse::<i64>() {
                Ok(n @ 4096..=1_000_000) => Some(n),
                _ => {
                    self.notify(
                        "Enter a context between 4,096 and 1,000,000 tokens.",
                        yellow(),
                        cx,
                    );
                    return;
                }
            },
        };
        let mut settings = LlamaServerSettings {
            managed: false,
            api_format,
            allow_remote: false,
            server_url: self.input_text(InputTarget::ServerUrl, cx).trim().into(),
            model_name: self.input_text(InputTarget::ModelName, cx).trim().into(),
            context_tokens,
        };
        if settings.cloud_api() {
            self.review_cloud_settings(settings, window, cx);
            return;
        }
        match settings::remote_host(&settings.server_url) {
            Err(message) => self.notify(message, yellow(), cx),
            Ok(None) => self.commit_server_settings(settings, None, cx),
            Ok(Some(host)) => {
                settings.allow_remote = true;
                let warning=format!(
                    "Cephalon will send questions, chat history, filenames and retrieved excerpts to {}. This includes private chats. Only continue if you trust this server.",
                    settings.server_url
                );
                self.open_confirmation(
                    format!("Allow remote processing on {host}?"),
                    warning,
                    ConfirmationAction::Remote(settings),
                    window,
                    cx,
                );
            }
        }
    }

    pub(super) fn commit_server_settings(
        &mut self,
        settings: LlamaServerSettings,
        api_key: Option<String>,
        cx: &mut Context<Self>,
    ) {
        if self.chat_model.busy() || self.is_typing {
            return;
        }
        self.chat_model.pending = Some(ModelAction::Save);
        self.chat_model.error = None;
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result =
                    smol::unblock(move || api.update_server_settings(&settings, api_key)).await;
                let _ = this.update(cx, |app, cx| {
                    app.chat_model.pending = None;
                    match result {
                        Ok(settings) => {
                            let managed = settings.managed;
                            let cloud = settings.cloud_api();
                            app.chat_model.editor = None;
                            app.apply_server_settings(settings, cx);
                            app.data.models = ModelsResponse::default();
                            app.model_status = ModelStatus::Offline;
                            app.notify(
                                if managed {
                                    "Local Qwen selected. Start it when you are ready."
                                } else if cloud {
                                    "Cloud settings saved. Select Connect to check the model."
                                } else {
                                    "External endpoint saved."
                                },
                                green(),
                                cx,
                            );
                            app.refresh_server_and_models(cx);
                            app.refresh_health(cx);
                        }
                        Err(error) => app.notify(error.to_string(), red(), cx),
                    }
                    cx.notify();
                });
            },
        )
        .detach();
        cx.notify();
    }

    fn stop_qwen(&mut self, cx: &mut Context<Self>) {
        if !self.qwen_running()
            || self.editor() != Editor::Local
            || self.chat_model.busy()
            || self.is_typing
            || self.model_status == ModelStatus::Connecting
        {
            return;
        }
        self.chat_model.pending = Some(ModelAction::Stop);
        self.chat_model.error = None;
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.unload_model()).await;
                let _ = this.update(cx, |app, cx| {
                    app.chat_model.pending = None;
                    match result {
                        Ok(()) => {
                            app.mark_qwen_stopped();
                            app.notify("Qwen stopped.", green(), cx);
                        }
                        Err(error) => {
                            app.chat_model.error = Some(error.to_string());
                            app.notify(error.to_string(), red(), cx);
                        }
                    }
                    // Also reconcile a conflict if the server changed outside this window.
                    app.refresh_server_and_models(cx);
                    app.refresh_health(cx);
                    cx.notify();
                });
            },
        )
        .detach();
        cx.notify();
    }

    fn mark_qwen_stopped(&mut self) {
        let mut backend = self.chat_backend().cloned().unwrap_or_default();
        backend.server_status = Some("stopped".into());
        backend.server_available = Some(false);
        backend.connection_status = Some("offline".into());
        backend.server_error = None;
        self.model_status = ModelStatus::Offline;
        self.data.models.active_model = None;
        self.data.models.active_context_tokens = None;
        self.data.models.llama_backend = Some(backend.clone());
        if let Some(health) = self.data.health.as_mut() {
            health.active_model = None;
            health.active_context_tokens = None;
            health.llama_backend = Some(backend);
            health.last_model_error = None;
            health.last_model_load_error = None;
        }
    }

    pub(super) fn connect_model(&mut self, cx: &mut Context<Self>) {
        if self.chat_model.busy() || self.is_typing {
            return;
        }
        if self.qwen_missing()
            || self.cloud_key_missing()
            || self.model_status == ModelStatus::Connected
        {
            self.choose_chat_editor(self.saved_editor(), cx);
            self.choose_panel(Panel::Settings, cx);
            return;
        }
        let managed = self.managed_chat();
        let cloud = self.cloud_chat();
        self.chat_model.pending = Some(ModelAction::Start);
        self.chat_model.error = None;
        self.data.models.active_model = None;
        self.model_status = ModelStatus::Connecting;
        self.notify(
            if managed {
                "Starting local Qwen…"
            } else if cloud {
                "Checking the API connection…"
            } else {
                "Connecting to llama.cpp…"
            },
            yellow(),
            cx,
        );
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.load_model()).await;
                let _ = this.update(cx, |app, cx| {
                    app.chat_model.pending = None;
                    match result {
                        Ok(response) => {
                            app.model_status = model_status_from_parts(
                                response.active_model.as_deref(),
                                response.llama_backend.as_ref(),
                            );
                            let name = response.active_model.as_deref().unwrap_or(if managed {
                                QWEN_NAME
                            } else if cloud {
                                "the cloud API"
                            } else {
                                "llama.cpp"
                            });
                            let context = response
                                .active_context_tokens
                                .map(|n| format!(" · {n} context tokens"))
                                .unwrap_or_default();
                            app.notify(format!("Connected to {name}{context}."), green(), cx);
                            app.data.models.active_model = response.active_model;
                            app.data.models.active_context_tokens = response.active_context_tokens;
                            app.data.models.llama_backend = response.llama_backend;
                        }
                        Err(error) => {
                            app.data.models.active_model = None;
                            app.model_status = ModelStatus::Offline;
                            app.chat_model.error = Some(error.to_string());
                            app.notify(error.to_string(), red(), cx);
                        }
                    }
                    app.refresh_server_and_models(cx);
                    app.refresh_health(cx);
                    cx.notify();
                });
            },
        )
        .detach();
        cx.notify();
    }
}
