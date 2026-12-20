//! Per-answer research context. Retain the projected user-facing fields only.
//! Retrieval and generation metadata arrive independently over the stream.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Effort {
    Quick,
    Balanced,
    Thorough,
    Research,
}

impl Effort {
    const ALL: [Self; 4] = [Self::Quick, Self::Balanced, Self::Thorough, Self::Research];

    pub(super) fn key(self) -> &'static str {
        match self {
            Self::Quick => "quick",
            Self::Balanced => "balanced",
            Self::Thorough => "thorough",
            Self::Research => "research",
        }
    }

    fn depth(self) -> &'static str {
        match self {
            Self::Quick => "low",
            Self::Balanced => "medium",
            Self::Thorough | Self::Research => "high",
        }
    }

    fn hint(self) -> &'static str {
        match self {
            Self::Quick => "Use a shallow search for a concise answer",
            Self::Balanced => "Use standard retrieval for everyday questions",
            Self::Thorough => "Allow a follow-up search and check the draft",
            Self::Research => "Check evidence across studies and investigate gaps. Additional model calls may cost more.",
        }
    }
}

pub(super) fn phase_label(event: &Value) -> String {
    let phase = event["phase"].as_str().unwrap_or("answering");
    match phase {
        "routing" => "Choosing whether to search documents…",
        "retrieving" => "Retrieving relevant context…",
        "research_planning" => "Planning the evidence search…",
        "research_searching" => {
            let mut progress = "Searching for evidence".to_owned();
            if let (Some(round), Some(limit)) = (event["round"].as_u64(), event["limit"].as_u64()) {
                progress.push_str(&format!(" · {round} of {limit}"));
            }
            if let Some(target) = event["target"].as_str().filter(|s| !s.trim().is_empty()) {
                progress.push_str(&format!(" · {}", clamp_text(target.trim(), 72)));
            }
            return progress;
        }
        "research_synthesis" => "Comparing findings and conditions…",
        "deterministic_table" => "Checking table cells…",
        "reviewed" => "Draft reviewed",
        "verified" => "Draft checks complete",
        "drafting" => "Drafting an answer…",
        "validating" => "Checking citations and claims…",
        "refining" => "Refining the answer…",
        "answering" => "Writing the answer…",
        "evidence_required" => "Evidence check complete",
        _ => "Working…",
    }
    .into()
}

#[derive(Clone, Debug, Default)]
pub(super) struct AnswerDetails {
    model: Option<String>,
    retrieval_ms: Option<f64>,
    generation_ms: Option<f64>,
    calls: Option<u64>,
    input_tokens: Option<u64>,
    research: Option<Investigation>,
}

#[derive(Clone, Debug)]
struct Investigation {
    status: String,
    rounds: usize,
    studies: Vec<Study>,
    contrasts: Vec<Contrast>,
}

#[derive(Clone, Debug)]
struct Study {
    title: String,
    cells: Vec<Reading>,
}

#[derive(Clone, Debug)]
struct Reading {
    topic: String,
    status: String,
    sources: Vec<String>,
}

#[derive(Clone, Debug)]
struct Contrast {
    reason: String,
    conditions: String,
    sources: Vec<String>,
}

fn source_ids(value: &Value) -> Vec<String> {
    value["source_ids"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
        .collect()
}

impl Reading {
    fn presentation(&self) -> (&'static str, gpui_kit::Rgba) {
        match self.status.as_str() {
            "located" if self.sources.is_empty() => ("Passage unavailable", muted()),
            "located" => ("Passage found", link()),
            "partial" => ("Partial match", yellow()),
            "missing" => ("No passage found", yellow()),
            "conflicting" => ("Possible conflict", red()),
            _ => ("Unchecked", muted()),
        }
    }
}

impl Investigation {
    fn read(record: &Value) -> Option<Self> {
        let status = record["status"].as_str()?.to_owned();
        let rounds = record["rounds"].as_array().map_or(0, Vec::len);
        let studies = record["studies"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|study| {
                let title = study["title"].as_str()?.to_owned();
                let cells = study["cells"]
                    .as_object()?
                    .iter()
                    .map(|(topic, cell)| Reading {
                        topic: match topic.as_str() {
                            "method" => "Methods".into(),
                            "result" => "Findings".into(),
                            "limitation" => "Limitations".into(),
                            _ => humanize_key(topic),
                        },
                        status: cell["status"].as_str().unwrap_or("unchecked").into(),
                        sources: source_ids(cell),
                    })
                    .collect();
                Some(Study { title, cells })
            })
            .collect();
        let contrasts = record["contrasts"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|contrast| {
                Some(Contrast {
                    reason: contrast["reason"].as_str()?.to_owned(),
                    conditions: contrast["conditions"].as_str().unwrap_or_default().into(),
                    sources: source_ids(contrast),
                })
            })
            .collect();
        Some(Self {
            status,
            rounds,
            studies,
            contrasts,
        })
    }

    fn overview(&self) -> String {
        let followups = match self.rounds {
            1 => "1 follow-up".into(),
            n => format!("{n} follow-ups"),
        };
        if self.studies.is_empty() {
            return followups;
        }
        let gaps = self
            .studies
            .iter()
            .flat_map(|study| &study.cells)
            .filter(|reading| reading.status == "missing")
            .count();
        let gaps = if gaps == 1 {
            "1 gap".into()
        } else {
            format!("{gaps} gaps")
        };
        let contrasts = match self.contrasts.len() {
            0 => String::new(),
            1 => " · 1 comparison to check".into(),
            n => format!(" · {n} comparisons to check"),
        };
        let studies = match self.studies.len() {
            1 => "1 study".into(),
            n => format!("{n} studies"),
        };
        format!("{studies} · {gaps}{contrasts} · {followups}")
    }

    // Study titles survive history pruning even if a passage does not. Use
    // them only when each marker maps unambiguously to a different study.
    fn contrast_title(&self, contrast: &Contrast) -> Option<String> {
        let [left, right] = contrast.sources.as_slice() else {
            return None;
        };
        let identify = |id: &String| {
            let mut matches = self
                .studies
                .iter()
                .filter(|study| study.cells.iter().any(|cell| cell.sources.contains(id)));
            let study = matches.next()?;
            matches.next().is_none().then_some(study.title.as_str())
        };
        let left = identify(left)?;
        let right = identify(right)?;
        (left != right).then(|| format!("{left} and {right}"))
    }

    fn status_label(&self) -> &'static str {
        match self.status.as_str() {
            "complete" => "Search complete",
            "unresolved" => "Open questions",
            "followups_disabled" => "Follow-ups disabled",
            "study_limit" => "Select up to 10 studies for individual coverage",
            "structured" => "Structured lookup",
            "budget" => "Search limit reached",
            "timeout" => "Time limit reached",
            "unavailable" => "Follow-up unavailable",
            _ => "Status unavailable",
        }
    }
}

impl AnswerDetails {
    pub(super) fn from_meta(meta: Option<&Value>, model: Option<String>) -> Self {
        let mut details = Self {
            model,
            ..Default::default()
        };
        if let Some(meta) = meta {
            details.update(meta);
        }
        details
    }

    pub(super) fn update(&mut self, meta: &Value) {
        self.retrieval_ms = meta["retrieval_latency_ms"].as_f64().or(self.retrieval_ms);
        self.generation_ms = meta["generation_latency_ms"]
            .as_f64()
            .or(self.generation_ms);
        self.calls = meta["completion_call_count"].as_u64().or(self.calls);
        if let Some(passes) = meta["prompt_packing"]["passes"]
            .as_array()
            .filter(|p| !p.is_empty())
        {
            // These are prompt counts. Output token reservations are not usage.
            self.input_tokens = passes.iter().try_fold(0_u64, |total, pass| {
                total.checked_add(pass["input_tokens"].as_u64()?)
            });
        }
        if let Some(details) = Investigation::read(&meta["evidence_ledger"]["research"]) {
            self.research = Some(details);
        }
    }

    pub(super) fn has_research(&self) -> bool {
        self.research.is_some()
    }

    pub(super) fn summary(&self) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(model) = self.model.as_deref().filter(|s| !s.is_empty()) {
            parts.push(clamp_text(model, 42));
        }
        if let Some(ms) = self.retrieval_ms {
            parts.push(format!("Search {:.1} s", ms / 1_000.));
        }
        if let Some(ms) = self.generation_ms {
            parts.push(format!("Answer {:.1} s", ms / 1_000.));
        }
        if let Some(count) = self.calls {
            parts.push(match count {
                0 => "No model calls".to_string(),
                1 => "1 model call".to_string(),
                _ => format!("{count} model calls"),
            });
        }
        if let Some(tokens) = self.input_tokens {
            parts.push(format!("~{tokens} input tokens"));
        }
        if let Some(report) = &self.research {
            parts.push(report.overview());
        }
        (!parts.is_empty()).then(|| parts.join(" · "))
    }
}

impl NativeApp {
    pub(super) fn effort_choices(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let mut modes = div().flex().flex_wrap().items_center().gap_1();
        for effort in Effort::ALL {
            let active = self.response_effort == effort;
            modes = modes.child(
                Button::new(format!("effort-{}", effort.key()))
                    .compact()
                    .aria_selected(active)
                    .label(humanize_key(effort.key()))
                    .tooltip(effort.hint())
                    .disabled(self.is_typing)
                    .with_variant(if active {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .on_click(cx.listener(move |app, _, _, cx| {
                        app.response_effort = effort;
                        if !app.research.advanced {
                            app.retrieval_scope = effort.depth().into();
                        }
                        cx.notify();
                    })),
            );
        }
        modes
    }

    fn evidence_links(
        &self,
        answer: &ChatMessage,
        ids: &[String],
        key: &str,
        context: &str,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let mut links = div().flex().flex_wrap().items_center().gap_1();
        for (index, id) in ids.iter().enumerate() {
            let Some(source) = answer
                .sources
                .iter()
                .find(|s| s.source_id.as_ref() == Some(id))
            else {
                links = links.child(
                    div()
                        .text_size(px(12.))
                        .text_color(muted())
                        .child(format!("{id} unavailable")),
                );
                continue;
            };
            let marker = id.clone();
            let answer_id = answer.id.clone();
            let text = context.to_owned();
            links = links.child(
                Button::new(format!("{key}-{index}"))
                    .compact()
                    .secondary()
                    .label(format!("Read {id}"))
                    .accessibility_label(format!("Read {id} for {context}"))
                    .tooltip(
                        [source.doc_name.clone(), source.location()]
                            .into_iter()
                            .filter(|part| !part.is_empty())
                            .collect::<Vec<_>>()
                            .join(" · "),
                    )
                    .on_click(cx.listener(move |app, _, _, cx| {
                        app.inspect_evidence(marker.clone(), answer_id.clone(), text.clone(), cx)
                    })),
            );
        }
        links
    }

    pub(super) fn research_evidence(
        &self,
        answer: &ChatMessage,
        cx: &mut Context<Self>,
    ) -> Option<gpui_kit::Div> {
        let report = answer.details.research.as_ref()?;
        let mut panel = div()
            .flex()
            .flex_col()
            .gap_2()
            .child(
                div()
                    .text_size(px(17.))
                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                    .child(format!("Research · {}", report.status_label())),
            )
            .child(div().text_color(muted()).text_size(px(13.)).child(report.overview()))
            .when(!report.studies.is_empty(), |panel| panel.child(
                div().text_size(px(12.)).text_color(muted()).child(
                    "These passages are search matches. Check the original text for support. Chat history keeps cited passages only.",
                ),
            ));
        for (i, contrast) in report.contrasts.iter().enumerate() {
            panel = panel.child(
                div()
                    .p_3()
                    .rounded_lg()
                    .bg(panel_2())
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .text_size(px(12.))
                            .text_color(yellow())
                            .child("Check comparability"),
                    )
                    .when_some(report.contrast_title(contrast), |card, title| {
                        card.child(
                            div()
                                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                .child(title),
                        )
                    })
                    .child(contrast.reason.clone())
                    .when(!contrast.conditions.is_empty(), |row| {
                        row.child(div().text_color(muted()).child(contrast.conditions.clone()))
                    })
                    .child(self.evidence_links(
                        answer,
                        &contrast.sources,
                        &format!("contrast-{i}"),
                        &contrast.reason,
                        cx,
                    )),
            );
        }
        for (i, study) in report.studies.iter().enumerate() {
            let mut card = div()
                .rounded_lg()
                .bg(panel_2())
                .p_3()
                .flex()
                .flex_col()
                .gap_2()
                .child(
                    div()
                        .text_size(px(14.))
                        .text_color(text())
                        .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                        .child(study.title.clone()),
                )
                .when(study.cells.is_empty(), |card| {
                    card.child(div().text_color(muted()).child("No topics checked."))
                });
            for (j, cell) in study.cells.iter().enumerate() {
                let context = format!("{} · {}", study.title, cell.topic);
                let (label, color) = cell.presentation();
                card = card.child(
                    div()
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .gap_1()
                        .child(
                            div()
                                .text_size(px(13.))
                                .text_color(color)
                                .child(format!("{} · {label}", cell.topic)),
                        )
                        .child(self.evidence_links(
                            answer,
                            &cell.sources,
                            &format!("study-{i}-{j}"),
                            &context,
                            cx,
                        )),
                );
            }
            panel = panel.child(card);
        }
        Some(panel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn late_verification_preserves_research_and_counts_only_prompt_tokens() {
        let mut details = AnswerDetails::from_meta(
            Some(&json!({
                "retrieval_latency_ms": 1550,
                "evidence_ledger": {"research":{
                    "status":"complete", "rounds":[{"target":"do not retain"}],
                    "studies":[{"title":"Study", "cells":{"method":{"status":"missing"}}}],
                    "contrasts":[{"reason":"Different endpoints", "source_ids":["S1", "S2"]}]
                }}
            })),
            None,
        );
        details.update(&json!({
            "completion_call_count":2, "generation_latency_ms":3710,
            "prompt_packing":{"passes":[
                {"input_tokens":89, "output_tokens":4096},
                {"input_tokens":91, "output_tokens":1024}
            ]}
        }));
        assert!(details.has_research());
        let summary = details.summary().unwrap();
        assert!(summary.contains("Search 1.6 s · Answer 3.7 s · 2 model calls · ~180 input tokens"));
        assert!(!summary.contains("4096"));
        assert!(!format!("{details:?}").contains("do not retain"));
        let report = details.research.unwrap();
        assert_eq!(report.rounds, 1);
        assert_eq!(report.contrasts[0].sources, ["S1", "S2"]);
        assert_eq!(report.studies[0].cells[0].status, "missing");
    }

    #[test]
    fn passage_matches_and_missing_topics_are_distinct_from_claim_verdicts() {
        let mut report = Investigation::read(&json!({
            "status": "unresolved",
            "studies": [
                {"title":"Study A","cells":{"result":{"status":"located","source_ids":["S1"]}}},
                {"title":"Study B","cells":{
                    "method":{"status":"missing"},
                    "result":{"status":"located","source_ids":["S2"]}
                }}
            ],
            "contrasts":[{"source_ids":["S1", "S2"], "reason":"Different counts"}]
        }))
        .unwrap();
        assert_eq!(report.studies[0].cells[0].presentation().0, "Passage found");
        assert_eq!(
            report.studies[1].cells[0].presentation().0,
            "No passage found"
        );
        assert!(report
            .overview()
            .contains("2 studies · 1 gap · 1 comparison to check"));
        assert_eq!(
            report.contrast_title(&report.contrasts[0]).as_deref(),
            Some("Study A and Study B"),
        );
        report.studies[0].cells[0].sources.push("S2".into());
        assert!(report.contrast_title(&report.contrasts[0]).is_none());
        report.studies[0].cells[0].sources.clear();
        assert_eq!(
            report.studies[0].cells[0].presentation().0,
            "Passage unavailable"
        );
    }

    #[test]
    fn research_progress_displays_bounded_round_and_target() {
        assert_eq!(
            phase_label(
                &json!({"phase":"research_searching","round":2, "limit":4, "target":"Study A"})
            ),
            "Searching for evidence · 2 of 4 · Study A"
        );
        assert_eq!(
            phase_label(&json!({"phase":"research_synthesis"})),
            "Comparing findings and conditions…"
        );
        assert_eq!(
            phase_label(&json!({"phase":"validating"})),
            "Checking citations and claims…"
        );
    }
}
