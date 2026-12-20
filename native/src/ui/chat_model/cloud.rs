//! Credential entry belongs to the confirmation for a single destination.
//! Neither the persistent form nor its undo history should contain the key.
use super::*;

const OPENAI_BASE: &str = "https://api.openai.com/v1";
const TERRA: &str = "gpt-6.1-terra";
const SOL: &str = "gpt-6.2-sol";

pub(super) fn defaults(format: ChatApi) -> LlamaServerSettings {
    let mut settings = LlamaServerSettings {
        api_format: format,
        context_tokens: Some(32_768),
        ..Default::default()
    };
    if format == ChatApi::OpenAi {
        settings.server_url = OPENAI_BASE.into();
        settings.model_name = TERRA.into();
    }
    settings
}

fn validated_base(settings: &mut LlamaServerSettings) -> Result<String, &'static str> {
    if settings.model_name.is_empty()
        || settings.model_name.chars().count() > 160
        || settings.model_name.contains(char::is_control)
    {
        return Err("Enter a model ID of up to 160 characters.");
    }
    if settings.context_tokens.is_none() {
        return Err("Set the provider’s context limit in tokens.");
    }
    if settings.api_format == ChatApi::OpenAi {
        settings.server_url = OPENAI_BASE.into();
    }
    if !settings.server_url.is_ascii()
        || settings.server_url.contains('%')
        || settings
            .server_url
            .split('/')
            .any(|s| matches!(s, "." | ".."))
    {
        return Err("Use a plain ASCII API base without URL escapes or relative path segments.");
    }
    let url = settings::server_url(&settings.server_url)?;
    let host = url.host_str().ok_or("Enter the provider’s API base URL.")?;
    let remote = !settings::loopback(host);
    if remote && url.scheme() != "https" {
        return Err("Use HTTPS for a remote API. HTTP is only allowed on this device.");
    }
    let path = url.path().trim_end_matches('/').to_ascii_lowercase();
    if path.ends_with("/chat/completions")
        || path.ends_with("/responses")
        || path.ends_with("/models")
    {
        return Err("Use the API base URL, such as https://provider.example/v1.");
    }
    // Confirm exactly the same normalized destination we will submit.
    settings.server_url = url.as_str().trim_end_matches('/').into();
    if path.is_empty() {
        settings.server_url.push_str("/v1");
    }
    settings.allow_remote = remote;
    Ok(host.into())
}

fn caption(label: &'static str) -> gpui_kit::Div {
    div().text_size(px(12.)).text_color(muted()).child(label)
}

impl NativeApp {
    pub(super) fn cloud_settings(
        &self,
        editing_current: bool,
        busy: bool,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let providers = self.editor_buttons(
            [
                (Editor::Server(ChatApi::OpenAi), "choose-openai", "OpenAI"),
                (
                    Editor::Server(ChatApi::Compatible),
                    "choose-compatible",
                    "Compatible API",
                ),
            ],
            busy,
            cx,
        );
        let mut form = div().flex().flex_col().gap_2().child(providers);
        if self.editor() == Editor::Server(ChatApi::OpenAi) {
            let mut presets = div().flex().flex_wrap().gap_1();
            for (id, label, model) in [("preset-terra", "Terra", TERRA), ("preset-sol", "Sol", SOL)]
            {
                presets = presets.child(
                    Button::new(id)
                        .compact()
                        .secondary()
                        .label(label)
                        .tooltip(model)
                        .disabled(busy)
                        .on_click(cx.listener(move |app, _, _, cx| {
                            app.set_input_text(InputTarget::ModelName, model, cx);
                        })),
                );
            }
            form = form.child(caption(OPENAI_BASE)).child(presets);
        } else {
            form = form
                .child(caption(
                    "OpenAI-compatible base URL, including /v1 if required",
                ))
                .child(
                    Input::new(&self.inputs.get(InputTarget::ServerUrl))
                        .id("server-url")
                        .aria_label("API base URL")
                        .disabled(busy),
                );
        }
        let review = if editing_current && !self.cloud_key_missing() {
            "Update model or key…"
        } else {
            "Review and enter key…"
        };
        let model = Input::new(&self.inputs.get(InputTarget::ModelName))
            .id("model-name")
            .aria_label("API model ID")
            .disabled(busy);
        let limit = NumberInput::new(&self.inputs.get(InputTarget::ContextTokens)).disabled(busy);
        let disclosure = "Search stays local. The provider receives questions, chat context and selected excerpts. API charges may apply.";
        form.child(caption("Model ID"))
            .child(model)
            .child(caption("Context limit in tokens"))
            .child(div().id("server-context").child(limit))
            .child(caption(disclosure))
            .child(
                Button::new("review-cloud")
                    .label(review)
                    .secondary()
                    .disabled(busy)
                    .on_click(
                        cx.listener(|app, _, window, cx| app.save_server_settings(window, cx)),
                    ),
            )
    }

    pub(super) fn review_cloud_settings(
        &mut self,
        mut settings: LlamaServerSettings,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let host = match validated_base(&mut settings) {
            Ok(host) => host,
            Err(message) => {
                self.notify(message, yellow(), cx);
                return;
            }
        };
        let message = format!(
            "Use {} at {}? This provider receives your API key, questions, chat history, filenames and retrieved excerpts, including in private chats. API usage may incur charges. Cephalon keeps the key in memory for this session.",
            settings.model_name, settings.server_url
        );
        let key = cx.new(|cx| {
            InputState::new(window, cx)
                .masked(true)
                .placeholder("API key for this provider")
        });
        let app = cx.weak_entity();
        window.open_alert_dialog(cx, move |dialog, _, _| {
            let app = app.clone();
            let settings = settings.clone();
            let entry = key.clone();
            let clear = key.clone();
            dialog
                .title(format!("Allow access to {host}?"))
                .description(message.clone())
                .child(
                    Input::new(&key)
                        .id("cloud-key")
                        .aria_label("Session API key"),
                )
                .confirm()
                .ok_text("Allow and save")
                .cancel_text("Cancel")
                .on_ok(move |_, window, cx| {
                    let value = entry.read(cx).value();
                    let secret = value.trim();
                    if secret.is_empty()
                        || secret.len() > 4096
                        || !secret.bytes().all(|b| b.is_ascii_graphic())
                    {
                        entry.read(cx).focus_handle(cx).focus(window, cx);
                        let _ = app.update(cx, |app, cx| {
                            app.notify("Enter an API key without spaces.", yellow(), cx)
                        });
                        return false;
                    }
                    let _ = app.update(cx, |app, cx| {
                        app.commit_server_settings(settings.clone(), Some(secret.into()), cx);
                    });
                    true
                })
                .on_close(move |_, window, cx| {
                    clear.update(cx, |field, cx| field.set_value("", window, cx));
                })
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_openai_preset_always_uses_the_official_destination() {
        let mut settings = defaults(ChatApi::OpenAi);
        settings.server_url = "https://other.example/v1".into();
        assert_eq!(validated_base(&mut settings).unwrap(), "api.openai.com");
        assert_eq!(settings.server_url, OPENAI_BASE);
        assert!(settings.allow_remote);
    }

    #[test]
    fn compatible_bases_preserve_provider_paths_and_require_remote_tls() {
        let mut settings = defaults(ChatApi::Compatible);
        settings.model_name = "example/model".into();
        for (input, normalized, remote) in [
            ("http://[::1]:8000", "http://[::1]:8000/v1", false),
            (
                "http://127.0.0.2:3000/v1/",
                "http://127.0.0.2:3000/v1",
                false,
            ),
            (
                "https://Example.org/team/V2/",
                "https://example.org/team/V2",
                true,
            ),
        ] {
            settings.server_url = input.into();
            validated_base(&mut settings).unwrap();
            assert_eq!(settings.server_url, normalized);
            assert_eq!(settings.allow_remote, remote);
        }
        for invalid in [
            "http://provider.example/v1",
            "https://name:key@provider.example",
            "https://provider.example/v1?token=secret",
            "https://provider.example/v1#fragment",
            "https://provider.example/../v1",
            "https://provider.example/%20",
            "https://provider.example/v1/chat/completions/",
            "https://provider.example/v1/responses",
            "https://provider.example/v1/Models",
        ] {
            settings.server_url = invalid.into();
            assert!(validated_base(&mut settings).is_err(), "{invalid}");
        }
    }
}
