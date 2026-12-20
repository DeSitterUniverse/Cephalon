//! Native GPUI view rendering for this part of the workbench.

use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Verdict {
    Supported,
    Partial,
    Conflict,
    Missing,
    Unsupported,
    Unverified,
}

impl Verdict {
    fn for_claim(claim: &Value, sources: &[SourceChunk]) -> Self {
        let mut ids = claim["source_ids"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .peekable();
        let available = ids.peek().is_some()
            && ids
                .all(|id| !id.trim().is_empty() && sources::citation_index(sources, id).is_some())
            && !claim["invalid_source_ids"]
                .as_array()
                .is_some_and(|ids| !ids.is_empty());
        match value_string(claim, &["entailment_status", "status"]).as_deref() {
            Some("contradicted") => Self::Conflict,
            Some("citation_missing" | "uncited") => Self::Missing,
            Some("unsupported") => Self::Unsupported,
            Some("entailed" | "supported" | "partially_entailed" | "weak") if !available => {
                Self::Missing
            }
            Some("entailed" | "supported") => Self::Supported,
            Some("partially_entailed" | "weak") => Self::Partial,
            _ => Self::Unverified,
        }
    }

    fn presentation(self) -> (&'static str, gpui_kit::Rgba) {
        match self {
            Self::Supported => ("Supported", green()),
            Self::Partial => ("Partly supported", yellow()),
            Self::Conflict => ("Conflicting evidence", red()),
            Self::Missing => ("Missing citation", yellow()),
            Self::Unsupported => ("Unsupported", red()),
            Self::Unverified => ("Not verified", muted()),
        }
    }
}

// The strongest passage can support the claim even when another cited
// passage does not. Never transfer that verdict to the other links.
fn citation_label(id: &str, support: &Value) -> String {
    let status = support
        .get(id)
        .or_else(|| support.get(id.to_ascii_uppercase()))
        .and_then(Value::as_str);
    match status {
        Some("unsupported") => format!("Read {id} · Unsupported"),
        Some("weak") => format!("Read {id} · Weak support"),
        Some("supported") => format!("Read {id} · Supported"),
        _ => format!("Read {id}"),
    }
}

impl ChatMessage {
    fn checked_claims(&self) -> Option<&[Value]> {
        let support = self.support.as_ref()?;
        support["claim_validation"]["claims"]
            .as_array()
            .or_else(|| support["claims"].as_array())
            .filter(|v| !v.is_empty())
            .map(Vec::as_slice)
    }

    pub(super) fn support_summary(&self) -> Option<String> {
        let claims = self.checked_claims()?;
        let verified = claims
            .iter()
            .filter(|claim| Verdict::for_claim(claim, &self.sources) == Verdict::Supported)
            .count();
        let truncated = self
            .support
            .as_ref()
            .is_some_and(|s| s["claim_validation"]["truncated"].as_bool() == Some(true));
        Some(format!(
            "{verified}/{} supported{}",
            claims.len(),
            if truncated { " · partial check" } else { "" }
        ))
    }
}

impl NativeApp {
    pub(super) fn render_trace(&mut self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let mut list = div().flex().flex_col().gap_1();
        for trace in &self.data.traces {
            let id = trace.query_id.clone();
            list = list.child(
                Button::new(format!("trace-{}", trace.query_id))
                    .label(format!(
                        "{} · {} ms · {}",
                        trace.raw_query,
                        trace
                            .total_ms
                            .map(|ms| format!("{ms:.1}"))
                            .unwrap_or_else(|| "?".into()),
                        trace.created_at
                    ))
                    .with_variant(
                        if self
                            .data
                            .selected_trace
                            .as_ref()
                            .and_then(|t| t["query_id"].as_str())
                            == Some(&trace.query_id)
                        {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Secondary
                        },
                    )
                    .on_click(cx.listener(move |this, _, _, cx| this.load_trace(id.clone(), cx))),
            );
        }
        if let Some(trace) = &self.data.selected_trace {
            list = list.child(
                div()
                    .p_2()
                    .bg(panel_3())
                    .border_1()
                    .border_color(line())
                    .text_size(px(11.))
                    .text_color(muted())
                    .child(diagnostic_value("Trace details", trace)),
            );
        }
        div()
            .flex()
            .flex_col()
            .gap_2()
            .flex_1()
            .child(
                Button::new("refresh-traces")
                    .label("Refresh traces")
                    .secondary()
                    .on_click(cx.listener(|this, _, _, cx| this.refresh_traces(cx))),
            )
            .child(list)
    }

    pub(super) fn render_health(&mut self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let mut panel = div().flex().flex_col().gap_2().flex_1();
        if let Some(health) = &self.data.health {
            panel = panel
                .child(detail_line(
                    "Backend",
                    &health.status,
                    status_color(&health.status),
                ))
                .child(detail_line(
                    "Active model",
                    health.active_model.as_deref().unwrap_or("none"),
                    text(),
                ))
                .child(detail_line(
                    "Engines",
                    if health.engines_ready {
                        "ready"
                    } else {
                        "unavailable"
                    },
                    if health.engines_ready {
                        green()
                    } else {
                        yellow()
                    },
                ));
            if let Some(context_tokens) = health.active_context_tokens {
                panel = panel.child(detail_line(
                    "Context",
                    &format!("{context_tokens} tokens"),
                    muted(),
                ));
            }
            if let Some(error) = &health.last_model_load_error {
                panel = panel.child(
                    div()
                        .p_2()
                        .bg(panel_3())
                        .text_color(red())
                        .child(format!("Model load: {error}")),
                );
            }
            if let Some(error) = &health.last_model_error {
                panel = panel.child(
                    div()
                        .p_2()
                        .bg(panel_3())
                        .text_color(red())
                        .child(format!("Model request: {error}")),
                );
            }
            if let Some(error) = &health.retrieval_error {
                panel = panel.child(
                    div()
                        .p_2()
                        .bg(panel_3())
                        .text_color(red())
                        .child(error.clone()),
                );
            }
            if let Some(llama) = &health.llama_backend {
                panel = panel
                    .child(detail_line(
                        "Chat provider",
                        llama
                            .backend_label
                            .as_deref()
                            .unwrap_or(if self.managed_chat() {
                                self.local_model().name()
                            } else {
                                "External server"
                            }),
                        muted(),
                    ))
                    .child(detail_line(
                        "Server",
                        if llama.server_available == Some(true) {
                            "available"
                        } else {
                            "unavailable"
                        },
                        if llama.server_available == Some(true) {
                            green()
                        } else {
                            yellow()
                        },
                    ))
                    .child(detail_line(
                        "Connection",
                        llama.connection_status.as_deref().unwrap_or("unknown"),
                        status_color(llama.connection_status.as_deref().unwrap_or("unknown")),
                    ))
                    .child(detail_line(
                        "Server URL",
                        llama.server_url.as_deref().unwrap_or("not configured"),
                        muted(),
                    ))
                    .child(detail_line(
                        "Configured model",
                        llama.model_name.as_deref().unwrap_or("not selected"),
                        muted(),
                    ));
                if let Some(error) = &llama.server_error {
                    panel = panel.child(
                        div()
                            .p_2()
                            .bg(panel_3())
                            .text_color(red())
                            .child(error.clone()),
                    );
                }
            }
            panel = panel.child(self.data.capabilities().summary());
        }
        if let Some(index) = &self.data.index_health {
            panel = panel
                .child(div().text_size(px(12.)).text_color(muted()).child("Index"))
                .child(detail_line(
                    "Documents",
                    &index.document_count.to_string(),
                    text(),
                ))
                .child(detail_line(
                    "Chunks",
                    &index.chunk_count.to_string(),
                    text(),
                ))
                .child(detail_line(
                    "Embedded",
                    &index.embedded_chunk_count.to_string(),
                    text(),
                ))
                .child(detail_line(
                    "Stale",
                    &index.stale_document_count.to_string(),
                    if index.stale_document_count == 0 {
                        green()
                    } else {
                        yellow()
                    },
                ))
                .child(detail_line(
                    "Failed",
                    &index.failed_ingestion_count.to_string(),
                    if index.failed_ingestion_count == 0 {
                        green()
                    } else {
                        red()
                    },
                ))
                .child(detail_line(
                    "Index size",
                    &format_bytes(index.index_size_bytes),
                    muted(),
                ))
                .child(detail_line(
                    "Average chunk",
                    &format!("{:.1} chars", index.average_chunk_length),
                    muted(),
                ))
                .child(detail_line(
                    "Duplicate rate",
                    &format!("{:.1}%", index.duplicate_chunk_rate * 100.0),
                    muted(),
                ));
        }
        panel
            .child(
                Button::new("refresh-health")
                    .label("Refresh health")
                    .secondary()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.refresh_health(cx);
                        this.refresh_index_health(cx);
                    })),
            )
            .child(
                Button::new("export-metrics")
                    .label("Export metrics")
                    .secondary()
                    .on_click(cx.listener(|this, _, _, cx| this.export_metrics(cx))),
            )
    }

    pub(super) fn render_evaluation(&mut self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let mut runs = div().flex().flex_col().gap_1();
        for run in &self.data.eval_runs {
            runs = runs.child(
                div()
                    .p_2()
                    .bg(panel_2())
                    .border_1()
                    .border_color(line())
                    .rounded_sm()
                    .child(format!(
                        "{} · top_k {} · {} · created {}",
                        run.pipeline,
                        run.top_k,
                        if run.id.is_empty() { "manual" } else { &run.id },
                        run.created_at
                    ))
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(muted())
                            .child(diagnostic_value("Aggregate", &run.aggregate)),
                    ),
            );
        }
        div()
            .flex()
            .flex_col()
            .gap_2()
            .flex_1()
            .child(Input::new(&self.inputs.get(InputTarget::EvalQuestion)).id("eval-question"))
            .child(Input::new(&self.inputs.get(InputTarget::EvalDocument)).id("eval-document"))
            .child(
                Button::new("run-eval")
                    .label("Run evaluation")
                    .primary()
                    .on_click(cx.listener(|this, _, _, cx| this.run_eval(cx))),
            )
            .child(
                div()
                    .text_size(px(12.))
                    .text_color(muted())
                    .child("Saved runs"),
            )
            .child(runs)
    }

    pub(super) fn render_support(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let mut panel = div().flex().flex_col().gap_3();
        let Some(answer) = self.selected_answer() else {
            return panel.child("Select an answer to inspect its claims.");
        };
        if let Some(research) = self.research_evidence(answer, cx) {
            panel = panel.child(research);
        }
        let Some(support) = &answer.support else {
            return panel.child("No claim checks are available for this answer.");
        };
        let validation = &support["claim_validation"];
        let Some(claims) = answer.checked_claims() else {
            return panel
                .child("No individual claims were checked.")
                .child(diagnostic_value("Support record", support));
        };
        panel = panel
            .child(
                div()
                    .text_size(px(18.))
                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                    .child(answer.support_summary().unwrap_or_default()),
            )
            .child(div().text_size(px(13.)).text_color(muted()).child(
                "These checks are automated. Read the cited passages to verify each claim.",
            ));
        if validation["truncated"].as_bool() == Some(true) {
            panel = panel.child(
                div()
                    .text_color(yellow())
                    .child("Only part of this answer was checked."),
            );
        }
        for (i, claim) in claims.iter().enumerate() {
            let (label, color) = Verdict::for_claim(claim, &answer.sources).presentation();
            let mut card = div()
                .border_l_2()
                .border_color(color)
                .rounded_md()
                .p_3()
                .bg(panel_2())
                .flex()
                .flex_col()
                .gap_2()
                .child(
                    div()
                        .text_color(color)
                        .text_size(px(13.))
                        .child(format!("{} · {label}", i + 1)),
                )
                .child(
                    div()
                        .text_color(text())
                        .child(value_string(claim, &["text"]).unwrap_or_default()),
                )
                .when_some(value_string(claim, &["reason"]), |row, reason| {
                    row.child(div().text_color(muted()).text_size(px(12.)).child(reason))
                });
            let mut links = div().flex().flex_wrap().gap_1();
            for id in claim["source_ids"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
            {
                if id.is_empty() || sources::citation_index(&answer.sources, id).is_none() {
                    links = links.child(
                        div()
                            .text_color(yellow())
                            .text_size(px(13.))
                            .child(format!("{} · excerpt unavailable", clamp_text(id, 32))),
                    );
                    continue;
                }
                let label = citation_label(id, &claim["source_support"]);
                let marker = id.to_owned();
                let answer_id = answer.id.clone();
                let context =
                    value_string(claim, &["text"]).unwrap_or_else(|| format!("Claim {}", i + 1));
                links = links.child(
                    Button::new(format!("claim-{i}-{id}"))
                        .compact()
                        .secondary()
                        .label(label)
                        .tooltip("Open the saved excerpt and preview the matching PDF page when available")
                        .on_click(cx.listener(move |app, _, _, cx| {
                            app.inspect_evidence(marker.clone(), answer_id.clone(), context.clone(), cx)
                        })),
                );
            }
            if claim["invalid_source_ids"]
                .as_array()
                .is_some_and(|v| !v.is_empty())
            {
                card = card.child(
                    div()
                        .text_color(red())
                        .child("A referenced source is missing."),
                );
            }
            panel = panel.child(card.child(links));
        }
        panel
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn citation_verdicts_are_independent_within_a_claim() {
        let support = json!({"S1":"supported","S2":"unsupported","S3":"weak"});
        assert_eq!(citation_label("S1", &support), "Read S1 · Supported");
        assert_eq!(citation_label("S2", &support), "Read S2 · Unsupported");
        assert_eq!(citation_label("S3", &support), "Read S3 · Weak support");
        assert_eq!(citation_label("S4", &support), "Read S4");
    }

    #[test]
    fn unsupported_source_ids_cannot_inflate_verified_counts() {
        let saved = [SourceChunk {
            source_id: Some("S1".into()),
            ..Default::default()
        }];
        let mut claim = json!({"entailment_status":"entailed", "source_ids":["S1"]});
        assert_eq!(Verdict::for_claim(&claim, &saved), Verdict::Supported);
        assert_eq!(Verdict::for_claim(&claim, &[]), Verdict::Missing);
        claim["invalid_source_ids"] = json!(["S2"]);
        assert_eq!(Verdict::for_claim(&claim, &saved), Verdict::Missing);
        claim["entailment_status"] = json!("contradicted");
        assert_eq!(Verdict::for_claim(&claim, &saved), Verdict::Conflict);
        assert_eq!(Verdict::for_claim(&json!({}), &saved), Verdict::Unverified);
    }
}
