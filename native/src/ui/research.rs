//! Explicit research scope. A changed or empty selection must never widen a query.
use super::*;
use crate::api::ExpectedDocumentVersion;
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub(super) const COMPARISON_SIZE: std::ops::RangeInclusive<usize> = 2..=10;

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) enum Scope {
    #[default]
    Library,
    Selected,
    Collection(String),
    Chat,
}

#[derive(Default)]
pub(super) struct Research {
    pub(super) scope: Scope,
    pub(super) selected: BTreeSet<String>,
    /// Review snapshots survive prompt edits and retries. Never refresh them
    /// from the live library, even if the replacement has the same ID.
    pub(super) review_versions: Option<Vec<ExpectedDocumentVersion>>,
    pub(super) advanced: bool,
    pub(super) private: bool,
    pub(super) memory: Option<bool>,
    pub(super) keyword: KeywordSearch,
}

#[derive(Default)]
pub(super) struct KeywordSearch {
    query: String,
    generation: u64,
    pub(super) loading: bool,
    results: Vec<SourceChunk>,
    pub(super) error: Option<String>,
}

impl Document {
    pub(super) fn current(&self) -> bool {
        !self.stale_embedding && self.status == "ready" && self.chunks > 0
    }
}

impl ExpectedDocumentVersion {
    pub(super) fn matches(&self, data: &WorkspaceData) -> bool {
        !self.document_id.trim().is_empty()
            && !self.content_hash.trim().is_empty()
            && !self.active_generation.trim().is_empty()
            && data.document(&self.document_id).is_some_and(|document| {
                document.current()
                    && document.content_hash.as_ref() == Some(&self.content_hash)
                    && document.active_generation.as_ref() == Some(&self.active_generation)
            })
    }
}

/// Rebuild once per library update. Rendering a chat token should not walk all
/// documents or allocate a complete vector of IDs to decide whether Send works.
#[derive(Debug, Default)]
pub(super) struct DocumentIndex {
    positions: HashMap<String, usize>,
    current: usize,
    pub(super) with_notes: usize,
    pub(super) stale: usize,
    pub(super) collections: BTreeMap<String, Collection>,
}

#[derive(Debug, Default)]
pub(super) struct Collection {
    pub(super) current: usize,
    total: usize,
}

impl WorkspaceData {
    pub(super) fn document(&self, id: &str) -> Option<&Document> {
        let position = *self.index().positions.get(id)?;
        self.documents.get(position).filter(|doc| doc.id == id)
    }

    pub(super) fn index(&self) -> &DocumentIndex {
        self.document_index.get_or_init(|| {
            let mut index = DocumentIndex::default();
            for (position, document) in self.documents.iter().enumerate() {
                index.positions.insert(document.id.clone(), position);
                let current = document.current();
                index.current += usize::from(current);
                index.with_notes += usize::from(document.note_count() > 0);
                if document.stale_embedding {
                    index.stale += 1;
                }
                for tag in &document.tags {
                    let collection = index.collections.entry(tag.clone()).or_default();
                    collection.total += 1;
                    collection.current += usize::from(current);
                }
            }
            index
        })
    }
}

impl DocumentIndex {
    pub(super) fn current_count(&self) -> usize {
        self.current
    }
}

impl Research {
    pub(super) fn scope_count(&self, data: &WorkspaceData) -> Result<Option<usize>, &'static str> {
        if let Some(versions) = &self.review_versions {
            if self.scope != Scope::Selected
                || !COMPARISON_SIZE.contains(&versions.len())
                || !self
                    .selected
                    .iter()
                    .eq(versions.iter().map(|v| &v.document_id))
                || versions.iter().any(|v| !v.matches(data))
            {
                return Err("Reviewed papers changed. Refresh the review or change the selection.");
            }
            return Ok(Some(versions.len()));
        }
        let count = match &self.scope {
            Scope::Library | Scope::Chat => return Ok(None),
            Scope::Selected => {
                if self
                    .selected
                    .iter()
                    .any(|id| !data.document(id).is_some_and(Document::current))
                {
                    return Err(
                        "A selected document is missing or stale. Update the selection or reindex.",
                    );
                }
                self.selected.len()
            }
            Scope::Collection(tag) => data.index().collections.get(tag).map_or(0, |c| c.current),
        };
        if count == 0 {
            return Err("Choose at least one indexed document.");
        }
        Ok(Some(count))
    }

    fn can_use_memory(&self, effort: Effort) -> bool {
        !self.private && self.scope == Scope::Library && effort != Effort::Research
    }

    fn uses_memory(&self, settings: &RagSettings, effort: Effort) -> bool {
        self.can_use_memory(effort) && self.memory.unwrap_or(settings.conversation_memory)
    }

    pub(super) fn request_settings(&self, settings: &RagSettings, effort: Effort) -> RagSettings {
        let mut settings = settings.clone();
        settings.conversation_memory = self.uses_memory(&settings, effort);
        if effort == Effort::Research {
            settings.evidence_required = true;
        }
        if self.private {
            settings.trace_persistence = false;
        }
        settings
    }

    pub(super) fn toggle(&mut self, id: String) {
        self.review_versions = None;
        if !self.selected.remove(&id) {
            self.selected.insert(id);
        }
        self.scope = Scope::Selected;
    }

    pub(super) fn clear_selection(&mut self) {
        self.review_versions = None;
        self.selected.clear();
    }

    pub(super) fn document_ids(
        &self,
        data: &WorkspaceData,
    ) -> Result<Option<Vec<String>>, &'static str> {
        self.scope_count(data)?;
        Ok(match &self.scope {
            Scope::Chat | Scope::Library => None,
            Scope::Selected => Some(self.selected.iter().cloned().collect()),
            Scope::Collection(tag) => Some(
                data.documents
                    .iter()
                    .filter(|d| d.current() && d.tags.contains(tag))
                    .map(|d| d.id.clone())
                    .collect(),
            ),
        })
    }
}

impl NativeApp {
    pub(super) fn set_scope(&mut self, scope: Scope, cx: &mut Context<Self>) {
        if self.research.scope != scope {
            self.research.review_versions = None;
        }
        self.research.scope = scope;
        if self.research.scope == Scope::Selected && self.research.selected.is_empty() {
            self.left_open = true;
            if self.layout != LayoutMode::Wide {
                self.right_open = false;
            }
        }
        cx.notify();
    }

    pub(super) fn render_scope(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let research = &self.research;
        let mut row = div().flex().flex_wrap().items_center().gap_1();
        let mut scopes = vec![
            (Scope::Library, "Library".to_owned()),
            (
                Scope::Selected,
                if research.review_versions.is_some() {
                    format!("Selected · {} pinned", research.selected.len())
                } else {
                    format!("Selected · {}", research.selected.len())
                },
            ),
            (Scope::Chat, "Chat only".to_owned()),
        ];
        if let Scope::Collection(tag) = &research.scope {
            scopes.push((research.scope.clone(), format!("#{}", clamp_text(tag, 24))));
        }
        for (i, (target, label)) in scopes.into_iter().enumerate() {
            let active = research.scope == target;
            row = row.child(
                Button::new(format!("scope-{i}"))
                    .label(label)
                    .compact()
                    .with_variant(if active {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .aria_selected(active)
                    .when(target == Scope::Selected && research.review_versions.is_some(), |button| {
                        button.tooltip("Using the reviewed versions. Changing scope, selection or chat releases the pins.")
                    })
                    .on_click(
                        cx.listener(move |this, _, _, cx| this.set_scope(target.clone(), cx)),
                    ),
            );
        }
        let can_use_memory = research.can_use_memory(self.response_effort);
        let uses_memory = self
            .data
            .settings
            .as_ref()
            .is_some_and(|s| research.uses_memory(s, self.response_effort));
        row = row
            .child(div().flex_1())
            .child(
                Button::new("scope-memory")
                    .compact()
                    .ghost()
                    .label(if uses_memory {
                        "Memory on"
                    } else {
                        "Memory off"
                    })
                    .tooltip(if can_use_memory {
                        "Include previous conversations in library search"
                    } else if self.response_effort == Effort::Research {
                        "Research uses document evidence only"
                    } else {
                        "Conversation search is limited to the full library"
                    })
                    .disabled(!can_use_memory)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.research.memory = Some(!uses_memory);
                        cx.notify();
                    })),
            )
            .child(
                Button::new("advanced-search")
                    .compact()
                    .ghost()
                    .label("Advanced")
                    .aria_expanded(research.advanced)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.research.advanced = !this.research.advanced;
                        cx.notify();
                    })),
            );
        let mut controls = div().flex().flex_col().gap_1().child(row);
        if research.advanced {
            let mut advanced = div().flex().flex_wrap().gap_1().items_center().child(
                div()
                    .text_size(px(12.))
                    .text_color(muted())
                    .child("Search depth"),
            );
            for depth in ["auto", "low", "medium", "high"] {
                let selected = self.retrieval_scope == depth;
                advanced = advanced.child(
                    Button::new(format!("depth-{depth}"))
                        .compact()
                        .label(humanize_key(depth))
                        .aria_selected(selected)
                        .with_variant(if selected {
                            ButtonVariant::Secondary
                        } else {
                            ButtonVariant::Ghost
                        })
                        .disabled(research.scope == Scope::Chat)
                        .on_click(cx.listener(move |app, _, _, cx| {
                            app.retrieval_scope = depth.into();
                            cx.notify();
                        })),
                );
            }
            controls = controls.child(advanced);
        }
        if let Scope::Collection(tag) = &research.scope {
            let collection = self.data.index().collections.get(tag);
            let total = collection.map_or(0, |c| c.total);
            let ready = collection.map_or(0, |c| c.current);
            controls = controls.child(div().text_size(px(12.)).text_color(muted()).child(format!(
                "{} of {} documents available in #{tag}",
                ready, total
            )));
        }
        controls
    }

    pub(super) fn search_text(&mut self, cx: &mut Context<Self>) {
        let query = self.input_text(InputTarget::Search, cx).trim().to_owned();
        if query.is_empty() {
            self.notify("Enter words to search the indexed text.", yellow(), cx);
            return;
        }
        let state = &mut self.research.keyword;
        state.generation = state.generation.wrapping_add(1);
        let generation = state.generation;
        state.query = query.clone();
        state.results.clear();
        state.loading = true;
        state.error = None;
        self.choose_panel(Panel::Search, cx);
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.keyword_search(&query)).await;
                let _ = this.update(cx, |this, cx| {
                    let state = &mut this.research.keyword;
                    if state.generation != generation {
                        return;
                    }
                    state.loading = false;
                    match result {
                        Ok(results) => state.results = results,
                        Err(err) => state.error = Some(err.to_string()),
                    }
                    cx.notify();
                });
            },
        )
        .detach();
    }

    pub(super) fn render_search(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let state = &self.research.keyword;
        let mut panel = div()
            .flex()
            .flex_col()
            .gap_3()
            .child(
                div()
                    .text_color(text())
                    .text_size(px(18.))
                    .child(state.query.clone()),
            )
            .child(
                div()
                    .text_color(muted())
                    .text_size(px(12.))
                    .child("Local keyword search · indexed documents only · no model used"),
            );
        if state.loading {
            return panel.child("Searching…");
        }
        if let Some(error) = &state.error {
            return panel.child(div().text_color(red()).child(error.clone()));
        }
        if state.results.is_empty() {
            return panel.child("No matching text. Try a shorter phrase.");
        }
        for (index, source) in state.results.iter().enumerate() {
            let doc = source.doc_id.clone();
            let quote = source
                .evidence_text
                .clone()
                .unwrap_or_else(|| source.snippet.clone());
            let page = source
                .page_number
                .map(|p| format!(" · p. {p}"))
                .unwrap_or_default();
            panel = panel.child(
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .p_3()
                    .bg(panel_2())
                    .rounded_lg()
                    .child(
                        div()
                            .text_color(orange_light())
                            .child(format!("{}{page}", source.doc_name)),
                    )
                    .child(div().text_color(text()).child(quote.clone()))
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap_2()
                            .child(
                                Button::new(format!("result-preview-{index}"))
                                    .secondary()
                                    .label("Inspect")
                                    .on_click(cx.listener(move |app, _, _, cx| {
                                        app.select_document(doc.clone(), cx)
                                    })),
                            )
                            .child(
                                Button::new(format!("result-copy-{index}"))
                                    .ghost()
                                    .label("Copy text")
                                    .on_click(cx.listener(move |_, _, _, cx| {
                                        cx.write_to_clipboard(gpui_kit::ClipboardItem::new_string(
                                            quote.clone(),
                                        ))
                                    })),
                            ),
                    ),
            );
        }
        panel
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_chats_never_request_memory_or_trace_storage() {
        let mut research = Research {
            private: true,
            ..Default::default()
        };
        let settings = RagSettings {
            conversation_memory: true,
            trace_persistence: true,
            ..Default::default()
        };
        let private = research.request_settings(&settings, Effort::Balanced);
        assert!(!private.conversation_memory && !private.trace_persistence);
        research.private = false;
        let study = research.request_settings(&settings, Effort::Research);
        assert!(!study.conversation_memory && study.evidence_required);
        assert!(
            research
                .request_settings(&settings, Effort::Balanced)
                .conversation_memory
        );
        research.scope = Scope::Selected;
        let selected = research.request_settings(&settings, Effort::Balanced);
        assert!(!selected.conversation_memory && selected.trace_persistence);
        assert!(settings.conversation_memory);
    }

    #[test]
    fn removing_the_last_selected_document_never_silently_broadens_scope() {
        let mut research = Research::default();
        let mut data = WorkspaceData {
            documents: vec![Document {
                id: "a".into(),
                status: "ready".into(),
                chunks: 1,
                tags: vec!["methods".into()],
                ..Default::default()
            }],
            ..Default::default()
        };
        assert_eq!(research.document_ids(&data), Ok(None));
        research.toggle("a".into());
        assert_eq!(research.document_ids(&data), Ok(Some(vec!["a".into()])));
        data.documents[0].stale_embedding = true;
        data.document_index.take();
        assert!(research.document_ids(&data).is_err());
        research.toggle("a".into());
        assert!(research.document_ids(&data).is_err());
        research.scope = Scope::Collection("methods".into());
        assert!(research.document_ids(&data).is_err());
        data.documents[0].stale_embedding = false;
        data.document_index.take();
        assert_eq!(research.document_ids(&data), Ok(Some(vec!["a".into()])));
    }
}
