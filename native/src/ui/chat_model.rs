//! Chat engines are independent of document retrieval. Viewing the workspace
//! or changing the preferred engine must never download or launch a model.
use super::*;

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

#[derive(Default)]
pub(super) struct ChatModel {
    external_editor: Option<bool>,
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
        } else if self.model_status == ModelStatus::Connected {
            "Review chat settings"
        } else if self.managed_chat() {
            "Start the recommended Qwen model on this device"
        } else {
            "Connect to the saved server"
        }
    }

    fn choose_chat_editor(&mut self, external: bool, cx: &mut Context<Self>) {
        if external && self.managed_chat() && self.chat_model.external_editor != Some(true) {
            self.set_input_text(InputTarget::ModelName, "", cx);
            self.set_input_text(InputTarget::ContextTokens, "", cx);
        }
        self.chat_model.external_editor = Some(external);
        cx.notify();
    }

    pub(super) fn render_chat_settings(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let managed = self.managed_chat();
        let external = self.chat_model.external_editor.unwrap_or(!managed);
        let busy = self.chat_model.busy() || self.is_typing;
        let mut choices = div().flex().flex_wrap().gap_1();
        for (is_external, label) in [(false, "Local Qwen"), (true, "External server")] {
            let selected = external == is_external;
            choices = choices.child(
                Button::new(if is_external {
                    "choose-external"
                } else {
                    "choose-qwen"
                })
                .label(label)
                .aria_selected(selected)
                .disabled(busy)
                .with_variant(if selected {
                    ButtonVariant::Primary
                } else {
                    ButtonVariant::Secondary
                })
                .on_click(
                    cx.listener(move |app, _, _, cx| app.choose_chat_editor(is_external, cx)),
                ),
            );
        }
        let mut card = div()
            .p_3()
            .bg(panel_2())
            .rounded_lg()
            .flex()
            .flex_col()
            .gap_2()
            .child(div().text_size(px(16.)).child("Chat model"))
            .child(choices);
        if external {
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
            if !managed && !self.data.models.models.is_empty() {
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
        let editing_current = external != managed;
        if editing_current && !self.qwen_missing() {
            if self.model_status == ModelStatus::Connected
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
            } else {
                "Your external server remains selected until you reset."
            };
            card = card.child(div().text_color(muted()).text_size(px(12.)).child(current));
        }
        card
    }

    pub(super) fn save_server_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let value = self.input_text(InputTarget::ContextTokens, cx);
        let context_tokens = match value.trim() {
            "" => None,
            raw => match raw.parse::<i64>() {
                Ok(n @ 4096..=1_000_000) => Some(n),
                _ => {
                    self.notify(
                        "Enter a context between 4,096 and 1,000,000 tokens or leave it blank.",
                        yellow(),
                        cx,
                    );
                    return;
                }
            },
        };
        let mut settings = LlamaServerSettings {
            managed: false,
            allow_remote: false,
            server_url: self.input_text(InputTarget::ServerUrl, cx).trim().into(),
            model_name: self.input_text(InputTarget::ModelName, cx).trim().into(),
            context_tokens,
        };
        match settings::remote_host(&settings.server_url) {
            Err(message) => self.notify(message, yellow(), cx),
            Ok(None) => self.commit_server_settings(settings, cx),
            Ok(Some(host)) => {
                settings.allow_remote = true;
                let warning=format!(
                    "Cephalon will send prompts, chat history and retrieved excerpts to {}. This includes private chats. Only continue if you trust this server.",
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
                let result = smol::unblock(move || api.update_server_settings(&settings)).await;
                let _ = this.update(cx, |app, cx| {
                    app.chat_model.pending = None;
                    match result {
                        Ok(settings) => {
                            let managed = settings.managed;
                            app.data.server = Some(settings);
                            app.data.models = ModelsResponse::default();
                            app.model_status = ModelStatus::Offline;
                            app.chat_model.external_editor = None;
                            app.notify(
                                if managed {
                                    "Local Qwen selected. Start it when you are ready."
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
            || self.chat_model.external_editor == Some(true)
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
        if self.qwen_missing() || self.model_status == ModelStatus::Connected {
            self.chat_model.external_editor = None;
            self.choose_panel(Panel::Settings, cx);
            return;
        }
        let managed = self.managed_chat();
        self.chat_model.pending = Some(ModelAction::Start);
        self.chat_model.error = None;
        self.data.models.active_model = None;
        self.model_status = ModelStatus::Connecting;
        self.notify(
            if managed {
                "Starting local Qwen…"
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
