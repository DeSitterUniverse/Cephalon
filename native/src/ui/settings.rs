//! Native GPUI view rendering for this part of the workbench.

use super::*;

pub(super) fn server_url(value: &str) -> Result<reqwest::Url, &'static str> {
    if value.contains(|c: char| c.is_whitespace() || c.is_control() || c == '\\') {
        return Err("Enter a server URL without spaces or backslashes.");
    }
    let url = reqwest::Url::parse(value).map_err(|_| "Enter a valid server URL.")?;
    if !matches!(url.scheme(), "http" | "https")
        || url.port() == Some(0)
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err("Use an HTTP or HTTPS address without credentials, a query or a fragment.");
    }
    Ok(url)
}

pub(super) fn remote_host(url: &str) -> Result<Option<String>, &'static str> {
    let url = server_url(url)?;
    let host = url.host_str().ok_or("Enter a server address.")?;
    Ok((!loopback(host)).then(|| host.to_owned()))
}

pub(super) fn loopback(host: &str) -> bool {
    host == "localhost"
        || host
            .trim_matches(['[', ']'])
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Section {
    #[default]
    Chat,
    Library,
    Workspace,
    Advanced,
}

impl NativeApp {
    pub(super) fn render_fixed_model(
        &mut self,
        kind: &str,
        label: &str,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let info = self.data.retrieval.as_ref().and_then(|status| {
            if kind == "embedder" {
                status.embedder.clone()
            } else {
                status.reranker.clone()
            }
        });
        let runtime = RuntimeState::of(info.as_ref());
        let state = runtime.label();
        let state_color = if runtime == RuntimeState::Ready {
            green()
        } else {
            yellow()
        };
        let kind_verify = kind.to_string();
        let kind_open = kind.to_string();
        let kind_delete = kind.to_string();
        div()
            .p_2()
            .flex()
            .flex_col()
            .gap_1()
            .bg(panel_2())
            .border_1()
            .border_color(line())
            .rounded_sm()
            .child(div().text_color(text()).child(label.to_string()))
            .child(
                div()
                    .text_size(px(11.))
                    .text_color(state_color)
                    .child(state),
            )
            .child(if let Some(model) = info {
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .text_size(px(11.))
                    .text_color(muted())
                    .child(format!(
                        "{}{}",
                        model.name,
                        if model.kind.is_empty() {
                            String::new()
                        } else {
                            format!(" · {}", model.kind)
                        }
                    ))
                    .child(format!(
                        "Backend · {}",
                        model.selected_backend.as_deref().unwrap_or("not selected")
                    ))
                    .child(if kind == "embedder" {
                        format!(
                            "{} dimensions · {} · {} · {}",
                            model.dimension.unwrap_or_default(),
                            model.precision.as_deref().unwrap_or("unknown precision"),
                            model.pooling.as_deref().unwrap_or("unknown pooling"),
                            model
                                .runtime
                                .as_ref()
                                .and_then(|runtime| runtime.device.as_deref())
                                .unwrap_or("device unavailable")
                        )
                    } else {
                        format!(
                            "{} · {} · listwise · {}",
                            model.score_type.as_deref().unwrap_or("unknown score"),
                            model.precision.as_deref().unwrap_or("unknown precision"),
                            model
                                .runtime
                                .as_ref()
                                .and_then(|runtime| runtime.device.as_deref())
                                .unwrap_or("device unavailable")
                        )
                    })
                    .when_some(
                        model.runtime.as_ref().and_then(|runtime| runtime.pid),
                        |row, pid| row.child(format!("Process {pid}")),
                    )
                    .child(
                        model
                            .runtime
                            .as_ref()
                            .and_then(|runtime| {
                                runtime
                                    .last_error
                                    .as_ref()
                                    .or(runtime.last_failure.as_ref())
                            })
                            .or(model.error.as_ref())
                            .cloned()
                            .unwrap_or_default(),
                    )
            } else {
                div()
                    .text_size(px(11.))
                    .text_color(muted())
                    .child("No model metadata available")
            })
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_1()
                    .child(
                        Button::new(format!("verify-{kind}"))
                            .label("Verify")
                            .secondary()
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.verify_fixed_model(kind_verify.clone(), cx)
                            })),
                    )
                    .child(
                        Button::new(format!("open-{kind}"))
                            .label("Open folder")
                            .secondary()
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.open_fixed_model(kind_open.clone(), cx)
                            })),
                    )
                    .child(
                        Button::new(format!("delete-model-{kind}"))
                            .label("Delete")
                            .secondary()
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.ask_delete_model(kind_delete.clone(), window, cx)
                            })),
                    ),
            )
    }

    pub(super) fn settings_tabs(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let mut tabs = div()
            .flex()
            .items_center()
            .flex_wrap()
            .gap_1()
            .pb_1()
            .flex_none();
        for (section, label) in [
            (Section::Chat, "Model"),
            (Section::Library, "Index"),
            (Section::Workspace, "Workspace"),
            (Section::Advanced, "Advanced"),
        ] {
            let selected = self.settings_section == section;
            tabs = tabs.child(
                Button::new(format!("settings-{}", label.to_lowercase()))
                    .label(label)
                    .compact()
                    .aria_selected(selected)
                    .with_variant(if selected {
                        ButtonVariant::Secondary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .on_click(cx.listener(move |app, _, _, cx| {
                        app.settings_section = section;
                        app.details_scroll.set_offset(Default::default());
                        cx.notify();
                    })),
            );
        }
        tabs
    }

    pub(super) fn render_settings(&mut self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let content = div().flex().flex_col().gap_3();
        match self.settings_section {
            Section::Chat => content.child(self.render_chat_settings(cx))
                .child(detail_line("HTTP API", self.api.base_url(), faint())),
            Section::Workspace => content
            .child(
                div()
                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                    .child("Appearance"),
            )
            .child(
                div()
                    .flex()
                    .gap_1()
                    .child(
                        Button::new("theme-black").aria_selected(!theme::graphite())
                            .label("Black")
                            .with_variant(if !theme::graphite() {
                                ButtonVariant::Primary
                            } else {
                                ButtonVariant::Secondary
                            })
                            .on_click(cx.listener(|this, _, _, cx| this.set_theme(false, cx))),
                    )
                    .child(
                        Button::new("theme-graphite").aria_selected(theme::graphite())
                            .label("Graphite")
                            .with_variant(if theme::graphite() {
                                ButtonVariant::Primary
                            } else {
                                ButtonVariant::Secondary
                            })
                            .on_click(cx.listener(|this, _, _, cx| this.set_theme(true, cx))),
                    ),
            )
            .child(div().flex().items_center().flex_wrap().gap_2()
                .child(Button::new("smaller-type").secondary().label("A−").accessibility_label("Decrease text size").tooltip("Ctrl + minus")
                    .on_click(cx.listener(|app,_,_,cx|app.update_text_size(-1.,cx))))
                .child(Button::new("reset-type").ghost().label(format!("{} px",self.reading_size)).tooltip("Reset · Ctrl + 0")
                    .on_click(cx.listener(|app,_,_,cx|app.update_text_size(0.,cx))))
                .child(Button::new("larger-type").secondary().label("A+").accessibility_label("Increase text size").tooltip("Ctrl + plus")
                    .on_click(cx.listener(|app,_,_,cx|app.update_text_size(1.,cx)))))
            .child(div().text_color(muted()).text_size(px(12.)).child("Ctrl + P  All tools   ·   Ctrl + 1–5  Main panels\nCtrl + K  Search   ·   Ctrl + L  Composer\nCtrl + N  New chat   ·   Ctrl + .  Stop\nCtrl + S  Save report   ·   Esc  Close\nAlt + ← / →  Browse evidence or reviews"))
            .child(self.storage_summary(cx)),
            Section::Library => content
            .child(
                div()
                    .text_size(px(12.))
                    .text_color(muted())
                    .child("Retrieval models"),
            )
            .child(div().text_size(px(12.)).text_color(muted()).child(
                "Install models explicitly using the guide in docs/rag/operations.md. Restart after setup, then reindex stale documents."))
            .child(Button::new("refresh-runtimes").label("Check live status").secondary()
                .on_click(cx.listener(|this, _, _, cx| this.refresh_health(cx))))
            .child(self.render_fixed_model("embedder", "Embedder", cx))
            .child(self.render_fixed_model("reranker", "Reranker", cx))
            .child(
                div()
                    .flex()
                    .gap_1()
                    .child(
                        Button::new("reindex-stale")
                            .label("Reindex stale")
                            .secondary()
                            .on_click(cx.listener(|this, _, _, cx| this.run_reindex(true, cx))),
                    )
                    .child(
                        Button::new("reindex-all")
                            .label("Reindex all")
                            .secondary()
                            .on_click(cx.listener(|this, _, _, cx| this.run_reindex(false, cx))),
                    ),
            )
            .child(self.data.capabilities().summary())
            .child(if let Some(progress) = &self.data.reindex_progress {
                let total = progress.total.max(1);
                let run = progress
                    .run_id
                    .as_deref()
                    .map(|id| format!(" · run {id}"))
                    .unwrap_or_default();
                div()
                    .text_size(px(11.))
                    .text_color(if progress.reindex_required {
                        yellow()
                    } else {
                        muted()
                    })
                    .child(format!(
                        "Reindex: {} · {}/{} processed · {} succeeded · {} failed · {} stale{}",
                        progress.status,
                        progress.processed,
                        total,
                        progress.succeeded,
                        progress.failed,
                        progress.stale_document_count,
                        run
                    ))
            } else {
                div()
                    .text_size(px(11.))
                    .text_color(faint())
                    .child("Reindex progress unavailable")
            }),
            Section::Advanced => self.advanced_settings(cx),
        }
    }

    fn advanced_settings(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let settings = self.data.settings.clone().unwrap_or_default();
        let toggles = [
            (
                "evidence_required",
                "Evidence required",
                settings.evidence_required,
            ),
            (
                "conversation_memory",
                "Conversation memory",
                settings.conversation_memory,
            ),
            (
                "trace_persistence",
                "Persist retrieval traces",
                settings.trace_persistence,
            ),
            (
                "hierarchical_context",
                "Hierarchical context",
                settings.hierarchical_context,
            ),
            (
                "layout_evidence",
                "Layout evidence",
                settings.layout_evidence,
            ),
            (
                "evidence_ledger",
                "Evidence ledger",
                settings.evidence_ledger,
            ),
            (
                "coverage_selection",
                "Coverage selection",
                settings.coverage_selection,
            ),
            ("gap_retrieval", "Gap retrieval", settings.gap_retrieval),
            (
                "verified_answer_repair",
                "Verified answer repair",
                settings.verified_answer_repair,
            ),
        ];
        let mut toggle_list = div().flex().flex_col().gap_1();
        for (name, label, enabled) in toggles {
            let name_owned = name.to_string();
            toggle_list = toggle_list.child(
                Switch::new(format!("toggle-{name}"))
                    .label(label)
                    .checked(enabled)
                    .on_change(cx.listener(move |this, _, _, cx| {
                        this.toggle_rag_setting(name_owned.clone(), cx)
                    })),
            );
        }
        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(
                div()
                    .text_size(px(12.))
                    .text_color(muted())
                    .child("Pipeline switches"),
            )
            .child(toggle_list)
            .child(
                div()
                    .text_size(px(12.))
                    .text_color(muted())
                    .child("Retrieval and chunking"),
            )
            .child(self.rag_input(InputTarget::RagTopK, "rag-top-k", "Top K", cx))
            .child(self.rag_input(
                InputTarget::RagRerankTopN,
                "rag-rerank-top-n",
                "Rerank top N",
                cx,
            ))
            .child(self.rag_input(
                InputTarget::RagMaxTokens,
                "rag-max-tokens",
                "Answer max tokens",
                cx,
            ))
            .child(self.rag_input(
                InputTarget::RagTemperature,
                "rag-temperature",
                "Temperature",
                cx,
            ))
            .child(self.rag_input(
                InputTarget::RagParentTargetTokens,
                "rag-parent-target",
                "Parent target tokens",
                cx,
            ))
            .child(self.rag_input(
                InputTarget::RagParentMaxTokens,
                "rag-parent-max",
                "Parent max tokens",
                cx,
            ))
            .child(self.rag_input(
                InputTarget::RagChildTargetTokens,
                "rag-child-target",
                "Child target tokens",
                cx,
            ))
            .child(self.rag_input(
                InputTarget::RagChildMaxTokens,
                "rag-child-max",
                "Child max tokens",
                cx,
            ))
            .child(self.rag_input(
                InputTarget::RagChildOverlapTokens,
                "rag-child-overlap",
                "Child overlap tokens",
                cx,
            ))
            .child(self.rag_input(
                InputTarget::RagContextTokens,
                "rag-context-tokens",
                "Retrieval context tokens",
                cx,
            ))
            .child(self.rag_input(
                InputTarget::RagMinConfidence,
                "rag-min-confidence",
                "No-answer min confidence",
                cx,
            ))
            .child(self.rag_input(
                InputTarget::RagMinRerankScore,
                "rag-min-rerank",
                "No-answer min rerank",
                cx,
            ))
            .child(self.rag_input(
                InputTarget::RagMinVectorScore,
                "rag-min-vector",
                "No-answer min vector",
                cx,
            ))
            .child(self.rag_input(
                InputTarget::RagMinSourceCount,
                "rag-min-source-count",
                "No-answer min sources",
                cx,
            ))
            .child(
                Button::new("save-retrieval-settings")
                    .label("Save retrieval settings")
                    .primary()
                    .on_click(cx.listener(|this, _, _, cx| this.save_rag_settings(cx))),
            )
    }
}
