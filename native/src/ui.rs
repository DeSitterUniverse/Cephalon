use crate::api::{
    merge_conversation_messages, ApiClient, ApiError, Conversation, Document, EventStreamEvent,
    EventStreamRefresh, FixedRetrievalStatus, HealthResponse, IndexHealth, IngestResponse,
    LlamaBackendStatus, LlamaServerSettings, Message, ModelsResponse, QueryEvent, QueryRequest,
    RagSettings, ReindexProgress, RetrievalTraceSummary, SourceChunk,
};
use crate::backend::BackendService;
use async_channel::{Receiver, Sender};
use gpui_kit::component::input::{Input, InputEvent, InputState, NumberInput, TextareaState};
use gpui_kit::component::{
    button::{Button, ButtonVariant, ButtonVariants},
    dialog::DialogButtonProps,
    notification::{Notification, NotificationType},
    switch::Switch,
    Disableable, WindowExt,
};
use gpui_kit::prelude::*;
use gpui_kit::{
    actions, div, px, AnyWindowHandle, App, AppContext, Context, Entity, ExternalPaths,
    FocusHandle, Focusable, KeyBinding, KeyDownEvent, ParentElement, PathPromptOptions,
    ScrollHandle, SharedString, Subscription, Window,
};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

mod app;
mod chat;
mod diagnostics;
mod document;
mod history;
mod jobs;
mod research;
mod reviews;
use research::Scope;
#[cfg(test)]
mod kit_input_tests;
mod layout;
mod library;
mod markdown;
mod outputs;
mod readiness;
use readiness::{workspace_ready, RuntimeState};
mod session;
mod settings;
mod sources;
mod theme;
pub(crate) fn init_theme(cx: &mut App) {
    theme::apply_to_kit(cx);
}
use layout::{compact_navigation, layout_mode, LayoutMode};
use markdown::visible_answer;
use theme::*;

actions!([FocusNext, FocusPrevious, Submit]);

pub(crate) fn bind_form_keys(cx: &mut App) {
    cx.bind_keys([
        KeyBinding::new("ctrl-enter", Submit, Some("Input")),
        // Kit's editor still binds Tab for indentation in ordinary fields.
        KeyBinding::new("tab", FocusNext, Some("Input")),
        KeyBinding::new("shift-tab", FocusPrevious, Some("Input")),
    ]);
}

fn selected_request_is_current(
    request_generation: u64,
    current_generation: u64,
    expected_id: &str,
    selected_id: Option<&str>,
) -> bool {
    request_generation == current_generation && selected_id == Some(expected_id)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Panel {
    History,
    Imports,
    Search,
    Export,
    Reviews,
    Document,
    Sources,
    Settings,
    Trace,
    Health,
    Evaluation,
    Support,
}

impl Panel {
    fn title(self) -> &'static str {
        match self {
            Self::History => "Chats",
            Self::Imports => "Import queue",
            Self::Search => "Search results",
            Self::Export => "Feedback and export",
            Self::Reviews => "Collection reviews",
            Self::Document => "Document",
            Self::Sources => "Sources",
            Self::Settings => "Settings",
            Self::Trace => "Retrieval trace",
            Self::Health => "Index health",
            Self::Evaluation => "Evaluation",
            Self::Support => "Answer support",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum InputTarget {
    Correction,
    ReviewQuestion,
    Composer,
    Search,
    ServerUrl,
    ModelName,
    ContextTokens,
    EvalQuestion,
    EvalDocument,
    RenameChat,
    RenameDocument,
    Tag,
    RagTopK,
    RagRerankTopN,
    RagMaxTokens,
    RagTemperature,
    RagParentTargetTokens,
    RagParentMaxTokens,
    RagChildTargetTokens,
    RagChildMaxTokens,
    RagChildOverlapTokens,
    RagContextTokens,
    RagMinConfidence,
    RagMinRerankScore,
    RagMinVectorScore,
    RagMinSourceCount,
}

struct InputEntities {
    composer: Entity<TextareaState>,
    fields: std::collections::HashMap<InputTarget, Entity<InputState>>,
}

impl InputEntities {
    fn new(window: &mut Window, cx: &mut Context<NativeApp>) -> Self {
        let composer = cx.new(|cx| {
            TextareaState::new(window, cx)
                .auto_grow(1, 5)
                .placeholder("Ask Cephalon about your documents…")
        });
        let mut fields = std::collections::HashMap::new();
        for (target, placeholder) in [
            (InputTarget::Correction, "Optional correction"),
            (InputTarget::ReviewQuestion, "Optional keywords"),
            (InputTarget::Search, "Filter or press Enter to search…"),
            (InputTarget::ServerUrl, "http://127.0.0.1:8080"),
            (InputTarget::ModelName, "Model name"),
            (InputTarget::ContextTokens, "Context tokens"),
            (InputTarget::EvalQuestion, "Evaluation question"),
            (InputTarget::EvalDocument, "Expected document id"),
            (InputTarget::RenameChat, "Chat title"),
            (InputTarget::RenameDocument, "Document name"),
            (InputTarget::Tag, "Add a tag"),
            (InputTarget::RagTopK, "Top K"),
            (InputTarget::RagRerankTopN, "Rerank top N"),
            (InputTarget::RagMaxTokens, "Answer max tokens"),
            (InputTarget::RagTemperature, "Temperature"),
            (InputTarget::RagParentTargetTokens, "Parent target"),
            (InputTarget::RagParentMaxTokens, "Parent max"),
            (InputTarget::RagChildTargetTokens, "Child target"),
            (InputTarget::RagChildMaxTokens, "Child max"),
            (InputTarget::RagChildOverlapTokens, "Child overlap"),
            (InputTarget::RagContextTokens, "Retrieval context"),
            (InputTarget::RagMinConfidence, "Min confidence"),
            (InputTarget::RagMinRerankScore, "Min rerank"),
            (InputTarget::RagMinVectorScore, "Min vector"),
            (InputTarget::RagMinSourceCount, "Min source count"),
        ] {
            fields.insert(
                target,
                cx.new(|cx| {
                    let state = InputState::new(window, cx).placeholder(placeholder);
                    match target {
                        InputTarget::RagTemperature
                        | InputTarget::RagMinConfidence
                        | InputTarget::RagMinRerankScore
                        | InputTarget::RagMinVectorScore => state.step(0.01),
                        InputTarget::ContextTokens
                        | InputTarget::RagTopK
                        | InputTarget::RagRerankTopN
                        | InputTarget::RagMaxTokens
                        | InputTarget::RagParentTargetTokens
                        | InputTarget::RagParentMaxTokens
                        | InputTarget::RagChildTargetTokens
                        | InputTarget::RagChildMaxTokens
                        | InputTarget::RagChildOverlapTokens
                        | InputTarget::RagContextTokens
                        | InputTarget::RagMinSourceCount => state.step(1.),
                        _ => state,
                    }
                }),
            );
        }
        Self { composer, fields }
    }

    fn get(&self, target: InputTarget) -> Entity<InputState> {
        self.fields
            .get(&target)
            .expect("single-line input target")
            .clone()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BootState {
    Starting,
    Ready,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EventStatus {
    Connecting,
    Connected,
    Reconnecting,
    Offline,
}

impl EventStatus {
    fn color(self) -> gpui_kit::Rgba {
        match self {
            Self::Connected => green(),
            Self::Connecting | Self::Reconnecting => yellow(),
            Self::Offline => red(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelStatus {
    Offline,
    Connecting,
    Connected,
}

impl ModelStatus {
    fn label(self) -> &'static str {
        match self {
            Self::Offline => "offline",
            Self::Connecting => "connecting",
            Self::Connected => "connected",
        }
    }

    fn color(self) -> gpui_kit::Rgba {
        match self {
            Self::Connected => green(),
            Self::Connecting => yellow(),
            Self::Offline => red(),
        }
    }
}

#[derive(Debug, Clone)]
struct ChatMessage {
    id: Option<String>,
    role: String,
    content: String,
    raw_content: String,
    markdown: std::cell::OnceCell<Vec<markdown::MarkdownNode>>,
    sources: Vec<SourceChunk>,
    support: Option<Value>,
    reranker_degraded: bool,
    streaming: bool,
    error: bool,
    error_detail: Option<String>,
}

impl From<&crate::api::StoredMessage> for ChatMessage {
    fn from(message: &crate::api::StoredMessage) -> Self {
        Self {
            id: Some(message.id.clone()),
            role: message.role.clone(),
            content: visible_answer(&message.content),
            raw_content: message.content.clone(),
            markdown: Default::default(),
            sources: message.sources.clone(),
            reranker_degraded: message
                .meta
                .as_ref()
                .and_then(|meta| meta["reranker_degraded"].as_bool())
                .unwrap_or(false),
            support: message
                .meta
                .as_ref()
                .and_then(|meta| meta.get("support").cloned()),
            streaming: false,
            error: false,
            error_detail: None,
        }
    }
}

fn find_selected_answer<'a>(
    messages: &'a [ChatMessage],
    id: Option<&str>,
) -> Option<&'a ChatMessage> {
    match id {
        Some(id) => messages
            .iter()
            .find(|message| message.id.as_deref() == Some(id)),
        None => messages
            .iter()
            .rev()
            .find(|message| message.role == "assistant"),
    }
}

fn drain_query_tokens(rx: &Receiver<QueryEvent>, text: &mut String) -> Option<QueryEvent> {
    while let Ok(event) = rx.try_recv() {
        if let QueryEvent::Token(next) = event {
            text.push_str(&next);
        } else {
            return Some(event);
        }
    }
    None
}

fn next_response_effort(current: &str) -> &'static str {
    match current {
        "quick" => "balanced",
        "balanced" => "thorough",
        _ => "quick",
    }
}

#[derive(Debug, Clone)]
enum ConfirmationAction {
    Document(String),
    Conversation(String),
    Model(String),
    Remote(LlamaServerSettings),
    Review(String),
}

#[derive(Debug, Default)]
struct WorkspaceData {
    document_index: std::cell::OnceCell<research::DocumentIndex>,
    health: Option<HealthResponse>,
    models: ModelsResponse,
    documents: Vec<Document>,
    conversations: Vec<Conversation>,
    conversation: Option<Conversation>,
    settings: Option<RagSettings>,
    server: Option<LlamaServerSettings>,
    retrieval: Option<FixedRetrievalStatus>,
    index_health: Option<IndexHealth>,
    traces: Vec<RetrievalTraceSummary>,
    selected_trace: Option<Value>,
    eval_runs: Vec<crate::api::EvalRun>,
    reindex_progress: Option<ReindexProgress>,
}

pub struct NativeApp {
    window_handle: AnyWindowHandle,
    api: ApiClient,
    backend: Arc<BackendService>,
    stop: Arc<AtomicBool>,
    focus: FocusHandle,
    boot: BootState,
    boot_status: String,
    boot_error: Option<String>,
    data: WorkspaceData,
    research: research::Research,
    imports: jobs::ImportQueue,
    history: history::History,
    rows: library::LibraryRows,
    panel: Panel,
    layout: LayoutMode,
    reading_size: f32,
    left_open: bool,
    right_open: bool,
    event_status: EventStatus,
    model_status: ModelStatus,
    status_filter: String,
    selected_document: Option<String>,
    selected_conversation: Option<String>,
    selected_answer_id: Option<String>,
    evidence: sources::Evidence,
    outputs: outputs::Outputs,
    reviews: reviews::Reviews,
    retrieval_scope: String,
    response_effort: String,
    response_phase: String,
    messages: Vec<ChatMessage>,
    is_typing: bool,
    query_stop: Option<Arc<AtomicBool>>,
    query_request_id: Option<String>,
    chat_scroll: gpui_kit::ListState,
    details_scroll: ScrollHandle,
    pending_turn: Option<session::PendingTurn>,
    recover_draft: Option<String>,
    inputs: InputEntities,
    _search_subscription: Subscription,
    documents_refresh_generation: u64,
    conversations_refresh_generation: u64,
    settings_refresh_generation: u64,
    server_refresh_generation: u64,
    retrieval_refresh_generation: u64,
    health_refresh_generation: u64,
    eval_refresh_generation: u64,
    traces_refresh_generation: u64,
    conversation_request_generation: u64,
    trace_request_generation: u64,
    query_generation: u64,
}

#[derive(Debug)]
struct Snapshot {
    health: HealthResponse,
    models: ModelsResponse,
    documents: Vec<Document>,
    conversations: Vec<Conversation>,
    settings: Option<RagSettings>,
    server: Option<LlamaServerSettings>,
    retrieval: Option<FixedRetrievalStatus>,
    conversation: Option<Conversation>,
}

impl NativeApp {
    fn selected_answer(&self) -> Option<&ChatMessage> {
        find_selected_answer(&self.messages, self.selected_answer_id.as_deref())
    }

    pub fn new(
        api: ApiClient,
        backend: Arc<BackendService>,
        stop: Arc<AtomicBool>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let mut app = Self::workspace(api, backend, stop, window, cx);
        app.start_boot(cx);
        app.start_event_stream(cx);
        app
    }

    fn workspace(
        api: ApiClient,
        backend: Arc<BackendService>,
        stop: Arc<AtomicBool>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let window_handle = window.window_handle();
        let focus = cx.focus_handle();
        let inputs = InputEntities::new(window, cx);
        let search_subscription = cx.subscribe_in(
            &inputs.get(InputTarget::Search),
            window,
            |this, _, event: &InputEvent, _, cx| {
                if matches!(event, InputEvent::PressEnter { .. }) {
                    this.search_text(cx);
                }
                if matches!(event, InputEvent::Change) {
                    cx.notify();
                }
            },
        );
        let layout = layout_mode(window.viewport_size().width);
        Self {
            window_handle,
            api,
            backend,
            stop,
            focus,
            boot: BootState::Starting,
            boot_status: "Starting local service…".into(),
            boot_error: None,
            data: WorkspaceData::default(),
            research: research::Research::default(),
            imports: jobs::ImportQueue::default(),
            history: history::History::default(),
            rows: library::LibraryRows::default(),
            panel: Panel::History,
            layout,
            reading_size: 15.,
            left_open: layout == LayoutMode::Wide,
            right_open: layout != LayoutMode::Narrow,
            event_status: EventStatus::Connecting,
            model_status: ModelStatus::Connecting,
            status_filter: "all".into(),
            selected_document: None,
            selected_conversation: None,
            selected_answer_id: None,
            evidence: sources::Evidence::default(),
            outputs: outputs::Outputs::default(),
            reviews: reviews::Reviews::default(),
            retrieval_scope: "medium".into(),
            response_effort: "balanced".into(),
            response_phase: String::new(),
            messages: Vec::new(),
            is_typing: false,
            query_stop: None,
            query_request_id: None,
            chat_scroll: gpui_kit::ListState::new(0, gpui_kit::ListAlignment::Top, px(192.)),
            details_scroll: ScrollHandle::new(),
            pending_turn: None,
            recover_draft: None,
            inputs,
            _search_subscription: search_subscription,
            documents_refresh_generation: 0,
            conversations_refresh_generation: 0,
            settings_refresh_generation: 0,
            server_refresh_generation: 0,
            retrieval_refresh_generation: 0,
            health_refresh_generation: 0,
            eval_refresh_generation: 0,
            traces_refresh_generation: 0,
            conversation_request_generation: 0,
            trace_request_generation: 0,
            query_generation: 0,
        }
    }

    fn input_text(&self, target: InputTarget, cx: &App) -> String {
        if target == InputTarget::Composer {
            self.inputs.composer.read(cx).value().to_string()
        } else {
            self.inputs.get(target).read(cx).value().to_string()
        }
    }

    fn set_input_text(
        &mut self,
        target: InputTarget,
        value: impl Into<String>,
        cx: &mut Context<Self>,
    ) {
        self.update_input_text(target, value.into(), false, cx);
    }

    fn set_unfocused_input_text(
        &mut self,
        target: InputTarget,
        value: impl Into<String>,
        cx: &mut Context<Self>,
    ) {
        self.update_input_text(target, value.into(), true, cx);
    }

    fn update_input_text(
        &mut self,
        target: InputTarget,
        value: String,
        only_if_unfocused: bool,
        cx: &mut Context<Self>,
    ) {
        let window_handle = self.window_handle;
        if target == InputTarget::Composer {
            let input = self.inputs.composer.clone();
            cx.defer(move |cx| {
                let _ = cx.update_window(window_handle, |_, window, cx| {
                    if !only_if_unfocused || !input.read(cx).focus_handle(cx).is_focused(window) {
                        input.update(cx, |input, cx| input.set_value(value, window, cx));
                    }
                });
            });
        } else {
            let input = self.inputs.get(target);
            cx.defer(move |cx| {
                let _ = cx.update_window(window_handle, |_, window, cx| {
                    if !only_if_unfocused || !input.read(cx).focus_handle(cx).is_focused(window) {
                        input.update(cx, |input, cx| input.set_value(value, window, cx));
                    }
                });
            });
        }
    }

    fn rag_input(
        &self,
        target: InputTarget,
        id: &'static str,
        label: &'static str,
        _cx: &mut Context<Self>,
    ) -> gpui_kit::component::form::Form {
        gpui_kit::component::form::h_form().child(
            gpui_kit::component::form::field().label(label).child(
                div()
                    .id(id)
                    .child(NumberInput::new(&self.inputs.get(target))),
            ),
        )
    }

    fn sync_rag_inputs(&mut self, settings: &RagSettings, cx: &mut Context<Self>) {
        for target in rag_input_targets() {
            let value = rag_setting_value(settings, target);
            self.set_unfocused_input_text(target, value, cx);
        }
    }

    fn start_boot(&mut self, cx: &mut Context<Self>) {
        let api = self.api.clone();
        let backend = self.backend.clone();
        let selected_conversation = self.selected_conversation.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || {
                    backend.start().map_err(|message| ApiError {
                        status: None,
                        message,
                    })?;
                    let started = Instant::now();
                    loop {
                        let status = match api.health() {
                            Ok(health) if workspace_ready(&health) => {
                                let snapshot =
                                    load_snapshot(&api, health, selected_conversation.as_deref())?;
                                return Ok(snapshot);
                            }
                            Ok(health) => health
                                .startup_error
                                .unwrap_or_else(|| "The local service is still starting.".into()),
                            Err(error) => error.to_string(),
                        };
                        if started.elapsed() > Duration::from_secs(30) {
                            return Err(ApiError {
                                status: None,
                                message: status,
                            });
                        }
                        std::thread::sleep(Duration::from_millis(650));
                    }
                })
                .await;
                let _ = this.update(&mut *cx, |this, cx| {
                    match result {
                        Ok(snapshot) => {
                            this.boot = BootState::Ready;
                            this.boot_status = "Local service ready".into();
                            this.boot_error = None;
                            this.apply_snapshot(snapshot, cx);
                        }
                        Err(error) => {
                            this.boot = BootState::Failed;
                            this.boot_status = "Local backend is unavailable.".into();
                            this.boot_error = Some(error.to_string());
                        }
                    }
                    cx.notify();
                });
            },
        )
        .detach();
    }

    fn start_event_stream(&mut self, cx: &mut Context<Self>) {
        let api = self.api.clone();
        let stop = self.stop.clone();
        let (tx, rx) = async_channel::bounded(256);
        smol::spawn(async move {
            smol::unblock(move || {
                api.event_loop(&stop, |event| {
                    let _ = tx.send_blocking(event);
                });
            })
            .await;
        })
        .detach();

        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                while let Ok(event) = rx.recv().await {
                    let _ = this.update(&mut *cx, |this, cx| {
                        match event {
                            EventStreamEvent::Connected | EventStreamEvent::Heartbeat => {
                                this.event_status = EventStatus::Connected;
                                if this.boot == BootState::Ready {
                                    this.refresh_health(cx);
                                }
                            }
                            EventStreamEvent::Error(message) => {
                                this.event_status = EventStatus::Reconnecting;
                                // The event stream starts alongside backend boot and is expected
                                // to race the service becoming reachable. Keep this transport
                                // retry separate from the boot error so the loading screen stays
                                // neutral until the readiness probe has actually failed.
                                let _ = message;
                            }
                            event => {
                                this.event_status = EventStatus::Connected;
                                match event.refresh_target() {
                                    Some(EventStreamRefresh::Documents) => {
                                        this.schedule_index_refresh(cx)
                                    }
                                    Some(EventStreamRefresh::Jobs) => {
                                        if let EventStreamEvent::JobChanged(value) = &event {
                                            this.receive_job(value, cx);
                                        }
                                    }
                                    Some(EventStreamRefresh::Conversations) => {
                                        this.refresh_conversations(cx)
                                    }
                                    Some(EventStreamRefresh::Settings) => this.refresh_settings(cx),
                                    Some(EventStreamRefresh::LlamaServer) => {
                                        this.refresh_server_and_models(cx)
                                    }
                                    None => {}
                                }
                            }
                        }
                        cx.notify();
                    });
                }
                let _ = this.update(&mut *cx, |this, cx| {
                    this.event_status = EventStatus::Offline;
                    this.data.models.active_model = None;
                    this.model_status = ModelStatus::Offline;
                    cx.notify();
                });
            },
        )
        .detach();
    }

    fn refresh_documents(&mut self, cx: &mut Context<Self>) {
        self.documents_refresh_generation = self.documents_refresh_generation.wrapping_add(1);
        let generation = self.documents_refresh_generation;
        let selected_document = self.selected_document.clone();
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || {
                    let documents = api.documents()?;
                    let selected = selected_document
                        .as_deref()
                        .and_then(|id| api.document(id).ok());
                    Ok::<_, ApiError>((documents, selected))
                })
                .await;
                let _ = this.update(&mut *cx, |this, cx| {
                    if generation == this.documents_refresh_generation {
                        if let Ok((documents, selected)) = result {
                            this.data.documents = documents;
                            this.invalidate_document_views();
                            if let Some(selected) = selected {
                                if let Some(document) = this
                                    .data
                                    .documents
                                    .iter_mut()
                                    .find(|document| document.id == selected.id)
                                {
                                    *document = selected;
                                }
                            }
                        }
                    }
                    cx.notify();
                });
            },
        )
        .detach();
    }

    fn refresh_conversations(&mut self, cx: &mut Context<Self>) {
        self.conversations_refresh_generation =
            self.conversations_refresh_generation.wrapping_add(1);
        let generation = self.conversations_refresh_generation;
        let archived = self.history.archived;
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || {
                    if archived {
                        api.archived_conversations()
                    } else {
                        api.conversations()
                    }
                })
                .await;
                let _ = this.update(&mut *cx, |this, cx| {
                    if generation == this.conversations_refresh_generation {
                        match result {
                            Ok(conversations) => this.data.conversations = conversations,
                            Err(err) => this.notify(err.to_string(), red(), cx),
                        }
                    }
                    cx.notify();
                });
            },
        )
        .detach();
    }

    fn refresh_retrieval_status(&mut self, cx: &mut Context<Self>) {
        self.retrieval_refresh_generation = self.retrieval_refresh_generation.wrapping_add(1);
        let generation = self.retrieval_refresh_generation;
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.fixed_retrieval_status()).await;
                let _ = this.update(&mut *cx, |this, cx| {
                    if generation == this.retrieval_refresh_generation {
                        if let Ok(retrieval) = result {
                            this.data.retrieval = Some(retrieval);
                        }
                    }
                    cx.notify();
                });
            },
        )
        .detach();
    }

    fn refresh_health(&mut self, cx: &mut Context<Self>) {
        self.health_refresh_generation = self.health_refresh_generation.wrapping_add(1);
        let generation = self.health_refresh_generation;
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.health()).await;
                let _ = this.update(&mut *cx, |this, cx| {
                    if generation == this.health_refresh_generation {
                        if let Ok(health) = result {
                            this.data.retrieval = health.retrieval_stack.clone();
                            this.data.models.active_model = health.active_model.clone();
                            this.data.models.active_context_tokens = health.active_context_tokens;
                            this.data.models.llama_backend = health.llama_backend.clone();
                            this.model_status = model_status_from_parts(
                                health.active_model.as_deref(),
                                health.llama_backend.as_ref(),
                            );
                            this.data.health = Some(health);
                        } else {
                            this.data.retrieval = None;
                            this.data.models.active_model = None;
                            this.model_status = ModelStatus::Offline;
                        }
                    }
                    cx.notify();
                });
            },
        )
        .detach();
    }

    fn refresh_eval_runs(&mut self, cx: &mut Context<Self>) {
        self.eval_refresh_generation = self.eval_refresh_generation.wrapping_add(1);
        let generation = self.eval_refresh_generation;
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.eval_runs()).await;
                let _ = this.update(&mut *cx, |this, cx| {
                    if generation == this.eval_refresh_generation {
                        if let Ok(runs) = result {
                            this.data.eval_runs = runs;
                        }
                    }
                    cx.notify();
                });
            },
        )
        .detach();
    }

    fn refresh_traces(&mut self, cx: &mut Context<Self>) {
        self.traces_refresh_generation = self.traces_refresh_generation.wrapping_add(1);
        let generation = self.traces_refresh_generation;
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.retrieval_traces()).await;
                let _ = this.update(&mut *cx, |this, cx| {
                    if generation == this.traces_refresh_generation {
                        if let Ok(traces) = result {
                            this.data.traces = traces;
                        }
                    }
                    cx.notify();
                });
            },
        )
        .detach();
    }

    fn refresh_settings(&mut self, cx: &mut Context<Self>) {
        self.settings_refresh_generation = self.settings_refresh_generation.wrapping_add(1);
        let generation = self.settings_refresh_generation;
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.settings()).await;
                let _ = this.update(&mut *cx, |this, cx| {
                    if generation == this.settings_refresh_generation {
                        if let Ok(settings) = result {
                            this.data.settings = Some(settings.clone());
                            this.sync_rag_inputs(&settings, cx);
                        }
                    }
                    cx.notify();
                });
            },
        )
        .detach();
    }

    fn refresh_server_and_models(&mut self, cx: &mut Context<Self>) {
        self.server_refresh_generation = self.server_refresh_generation.wrapping_add(1);
        let generation = self.server_refresh_generation;
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || {
                    let models = api.models()?;
                    let server = api.server_settings().ok();
                    Ok::<_, ApiError>((models, server))
                })
                .await;
                let _ = this.update(&mut *cx, |this, cx| {
                    if generation == this.server_refresh_generation {
                        if let Ok((models, server)) = result {
                            this.data.models = models;
                            this.model_status = model_status_from_data(
                                &this.data.models,
                                this.data.health.as_ref(),
                            );
                            this.event_status = if this.data.models.active_model.is_some() {
                                EventStatus::Connected
                            } else {
                                EventStatus::Connecting
                            };
                            if let Some(server) = server {
                                this.data.server = Some(server.clone());
                                this.set_unfocused_input_text(
                                    InputTarget::ServerUrl,
                                    server.server_url,
                                    cx,
                                );
                                this.set_unfocused_input_text(
                                    InputTarget::ModelName,
                                    server.model_name,
                                    cx,
                                );
                                this.set_unfocused_input_text(
                                    InputTarget::ContextTokens,
                                    server
                                        .context_tokens
                                        .map(|tokens| tokens.to_string())
                                        .unwrap_or_default(),
                                    cx,
                                );
                            }
                        } else {
                            this.data.models.active_model = None;
                            this.model_status = ModelStatus::Offline;
                        }
                    }
                    cx.notify();
                });
            },
        )
        .detach();
    }

    fn refresh_reindex_progress(&mut self, cx: &mut Context<Self>) {
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.reindex_progress()).await;
                let _ = this.update(&mut *cx, |this, cx| {
                    if let Ok(progress) = result {
                        this.data.reindex_progress = Some(progress);
                    }
                    cx.notify();
                });
            },
        )
        .detach();
    }

    fn refresh_index_health(&mut self, cx: &mut Context<Self>) {
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.index_health()).await;
                let _ = this.update(&mut *cx, |this, cx| {
                    if let Ok(health) = result {
                        this.data.index_health = Some(health);
                    }
                    cx.notify();
                });
            },
        )
        .detach();
    }

    fn apply_snapshot(&mut self, snapshot: Snapshot, cx: &mut Context<Self>) {
        let first_conversation = snapshot.conversations.first().map(|item| item.id.clone());
        self.data.health = Some(snapshot.health);
        self.data.models = snapshot.models;
        self.model_status = model_status_from_data(&self.data.models, self.data.health.as_ref());
        self.data.documents = snapshot.documents;
        self.invalidate_document_views();
        self.refresh_jobs(cx);
        self.data.conversations = snapshot.conversations;
        self.data.settings = snapshot.settings;
        if let Some(settings) = self.data.settings.clone() {
            self.sync_rag_inputs(&settings, cx);
        }
        self.data.server = snapshot.server;
        self.data.retrieval = snapshot.retrieval;
        self.data.conversation = snapshot.conversation;
        if let Some(server) = self.data.server.clone() {
            self.set_unfocused_input_text(InputTarget::ServerUrl, server.server_url, cx);
            self.set_unfocused_input_text(InputTarget::ModelName, server.model_name, cx);
            self.set_unfocused_input_text(
                InputTarget::ContextTokens,
                server
                    .context_tokens
                    .map(|value| value.to_string())
                    .unwrap_or_default(),
                cx,
            );
        }
        if self.selected_conversation.is_none() {
            self.selected_conversation = first_conversation;
        }
        let current_conversation = self.selected_conversation.clone();
        if let Some(conversation) = &self.data.conversation {
            if current_conversation
                .as_deref()
                .is_some_and(|id| id != conversation.id)
            {
                self.load_selected_conversation(cx);
                return;
            }
            self.selected_conversation = Some(conversation.id.clone());
            self.messages = conversation
                .messages
                .iter()
                .map(ChatMessage::from)
                .collect();
            self.set_unfocused_input_text(InputTarget::RenameChat, conversation.title.clone(), cx);
        } else if self.selected_conversation.is_some() {
            self.load_selected_conversation(cx);
        }
    }

    fn load_selected_conversation(&mut self, cx: &mut Context<Self>) {
        let Some(id) = self.selected_conversation.clone() else {
            self.messages.clear();
            self.selected_answer_id = None;
            return;
        };
        self.conversation_request_generation = self.conversation_request_generation.wrapping_add(1);
        let request_generation = self.conversation_request_generation;
        let expected_id = id.clone();
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.conversation(&id)).await;
                let _ = this.update(&mut *cx, |this, cx| {
                    if selected_request_is_current(
                        request_generation,
                        this.conversation_request_generation,
                        expected_id.as_str(),
                        this.selected_conversation.as_deref(),
                    ) {
                        if let Ok(conversation) = result {
                            // Retain older pages when a new answer has just been saved.
                            let mut conversation = conversation;
                            if let Some(current) = &this.data.conversation {
                                if current.id == conversation.id
                                    && current.messages.len() > conversation.messages.len()
                                {
                                    merge_conversation_messages(
                                        &mut conversation.messages,
                                        current,
                                    );
                                    conversation.next_before = current.next_before.clone();
                                    conversation.has_more = current.has_more;
                                }
                            }
                            this.messages = conversation
                                .messages
                                .iter()
                                .map(ChatMessage::from)
                                .collect();
                            this.set_unfocused_input_text(
                                InputTarget::RenameChat,
                                conversation.title.clone(),
                                cx,
                            );
                            this.data.conversation = Some(conversation);
                            this.chat_scroll.remeasure();
                        }
                    }
                    cx.notify();
                });
            },
        )
        .detach();
    }

    fn load_older_messages(&mut self, cx: &mut Context<Self>) {
        if self.is_typing {
            return;
        }
        let Some(conversation) = self.data.conversation.as_ref() else {
            return;
        };
        let Some(before) = conversation.next_before else {
            return;
        };
        let id = conversation.id.clone();
        let expected_id = id.clone();
        self.conversation_request_generation = self.conversation_request_generation.wrapping_add(1);
        let request_generation = self.conversation_request_generation;
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result =
                    smol::unblock(move || api.conversation_page(&id, 100, Some(before))).await;
                let _ = this.update(&mut *cx, |this, cx| {
                    if selected_request_is_current(
                        request_generation,
                        this.conversation_request_generation,
                        expected_id.as_str(),
                        this.selected_conversation.as_deref(),
                    ) {
                        if let Ok(page) = result {
                            if let Some(current) = this.data.conversation.as_mut() {
                                merge_conversation_messages(&mut current.messages, &page);
                                current.has_more = page.has_more;
                                current.next_before = page.next_before;
                            }
                            if let Some(current) = this.data.conversation.as_ref() {
                                let added =
                                    current.messages.len().saturating_sub(this.messages.len());
                                this.messages.splice(
                                    ..0,
                                    current.messages.iter().take(added).map(ChatMessage::from),
                                );
                                this.chat_scroll.splice(0..0, added);
                            }
                        }
                    }
                    cx.notify();
                });
            },
        )
        .detach();
    }

    fn notify(
        &mut self,
        message: impl Into<String>,
        color: gpui_kit::Rgba,
        cx: &mut Context<Self>,
    ) {
        let kind = if color == red() {
            NotificationType::Error
        } else if color == yellow() {
            NotificationType::Warning
        } else if color == green() {
            NotificationType::Success
        } else {
            NotificationType::Info
        };
        let note = Notification::new().message(message.into()).with_type(kind);
        let window_handle = self.window_handle;
        cx.defer(move |cx| {
            let _ = cx.update_window(window_handle, |_, window, cx| {
                window.push_notification(note, cx)
            });
        });
    }

    fn focus_next(&mut self, _: &FocusNext, window: &mut Window, cx: &mut Context<Self>) {
        traverse_form_focus(window, cx, false);
    }

    fn focus_previous(&mut self, _: &FocusPrevious, window: &mut Window, cx: &mut Context<Self>) {
        traverse_form_focus(window, cx, true);
    }

    fn handle_key(&mut self, event: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        if window.has_active_dialog(cx) {
            return;
        }
        let key = event.keystroke.key.as_str();
        let modifiers = &event.keystroke.modifiers;
        if self.right_open && self.panel == Panel::Sources && modifiers.alt {
            if matches!(key, "left" | "right") {
                self.cycle_evidence(if key == "left" { -1 } else { 1 }, cx);
                cx.stop_propagation();
                return;
            }
        }
        if modifiers.control && !modifiers.alt {
            match key {
                "k" => {
                    self.left_open = true;
                    if self.layout != LayoutMode::Wide {
                        self.right_open = false;
                    }
                    self.inputs
                        .get(InputTarget::Search)
                        .read(cx)
                        .focus_handle(cx)
                        .focus(window, cx);
                    cx.notify();
                }
                "n" => self.new_conversation(cx),
                "+" | "=" => self.update_text_size(1., cx),
                "-" => self.update_text_size(-1., cx),
                "0" => self.update_text_size(0., cx),
                "l" => self
                    .inputs
                    .composer
                    .read(cx)
                    .focus_handle(cx)
                    .focus(window, cx),
                "." if self.is_typing => self.stop_query(cx),
                _ => return,
            }
            cx.stop_propagation();
        } else if key.eq_ignore_ascii_case("escape") {
            if self.layout != LayoutMode::Wide && self.left_open {
                self.left_open = false;
            } else if self.panel == Panel::Sources && self.right_open {
                self.return_to_answer(cx);
            } else {
                self.right_open = false;
            }
            cx.notify();
        }
    }

    fn retry_backend(&mut self, cx: &mut Context<Self>) {
        self.boot = BootState::Starting;
        self.boot_status = "Retrying local backend…".into();
        self.boot_error = None;
        self.start_boot(cx);
    }

    fn select_conversation(&mut self, id: String, cx: &mut Context<Self>) {
        self.switch_chat(Some(id.clone()), false, cx);
        let title = self
            .data
            .conversations
            .iter()
            .find(|conversation| conversation.id == id)
            .map(|conversation| conversation.title.clone())
            .unwrap_or_default();
        self.set_input_text(InputTarget::RenameChat, title, cx);
        self.load_selected_conversation(cx);
        cx.notify();
    }

    fn select_document(&mut self, id: String, cx: &mut Context<Self>) {
        let name = self
            .data
            .documents
            .iter()
            .find(|document| document.id == id)
            .map(|document| document.name.clone())
            .unwrap_or_default();
        self.set_input_text(InputTarget::RenameDocument, name, cx);
        self.selected_document = Some(id.clone());
        self.choose_panel(Panel::Document, cx);
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.document(&id)).await;
                let _ = this.update(cx, |app, cx| match result {
                    Ok(full) if app.selected_document.as_ref() == Some(&full.id) => {
                        if let Some(row) = app
                            .data
                            .documents
                            .iter_mut()
                            .find(|item| item.id == full.id)
                        {
                            *row = full;
                            app.invalidate_document_views();
                            cx.notify();
                        }
                    }
                    Err(err) => app.notify(err.to_string(), red(), cx),
                    _ => {}
                });
            },
        )
        .detach();
    }

    fn open_document_path(&mut self, path: String, reveal: bool, cx: &mut Context<Self>) {
        match open_path_on_disk(&path, reveal) {
            Ok(()) => self.notify(
                if reveal {
                    "Document location opened."
                } else {
                    "Document opened."
                },
                green(),
                cx,
            ),
            Err(error) => self.notify(error, red(), cx),
        }
    }

    fn open_document_by_id(&mut self, id: String, cx: &mut Context<Self>) {
        let Some(path) = self
            .data
            .documents
            .iter()
            .find(|document| document.id == id)
            .map(|document| document.path.clone())
        else {
            self.notify(
                "The source document is no longer in the library.",
                yellow(),
                cx,
            );
            return;
        };
        self.open_document_path(path, false, cx);
    }

    fn choose_panel(&mut self, panel: Panel, cx: &mut Context<Self>) {
        self.panel = panel;
        self.details_scroll
            .set_offset(gpui_kit::point(px(0.), px(0.)));
        self.right_open = true;
        if self.layout != LayoutMode::Wide {
            self.left_open = false;
        }
        match panel {
            Panel::Settings => {
                self.refresh_retrieval_status(cx);
                self.refresh_reindex_progress(cx);
            }
            Panel::Imports => self.refresh_jobs(cx),
            Panel::Reviews => self.refresh_reviews(cx),
            Panel::Health => {
                self.refresh_health(cx);
                self.refresh_index_health(cx);
            }
            Panel::Evaluation => self.refresh_eval_runs(cx),
            Panel::Trace => self.refresh_traces(cx),
            _ => {}
        }
        cx.notify();
    }

    fn new_conversation(&mut self, cx: &mut Context<Self>) {
        // Allocate a saved conversation only when its first prompt is submitted.
        self.switch_chat(None, false, cx);
    }

    fn send_message(&mut self, cx: &mut Context<Self>) {
        let draft = self.input_text(InputTarget::Composer, cx);
        let prompt = draft.trim().to_owned();
        self.send_turn(session::PendingTurn::new(prompt, draft), cx);
    }

    fn send_turn(&mut self, mut turn: session::PendingTurn, cx: &mut Context<Self>) {
        if self.is_typing || turn.prompt.is_empty() {
            return;
        }
        if let Some(reason) = self.send_blocker() {
            self.notify(reason, yellow(), cx);
            return;
        }
        let Some(model) = self.data.models.active_model.clone() else {
            return;
        };
        let Ok(document_ids) = self.research.document_ids(&self.data) else {
            return;
        };
        let prompt = turn.prompt.clone();
        let history = turn.history(&self.messages);
        let regenerate_message_id = turn.regenerate_message_id.clone();
        let regenerate = regenerate_message_id.is_some();
        // A history read started before Send cannot replace this turn.
        self.conversation_request_generation = self.conversation_request_generation.wrapping_add(1);
        turn.remember_position(self.selected_answer_id.clone(), &self.chat_scroll);
        self.pending_turn = Some(turn);
        self.selected_answer_id = None;
        self.evidence = Default::default();
        self.query_generation = self.query_generation.wrapping_add(1);
        let request_generation = self.query_generation;
        if !regenerate || self.chat_scroll.is_following_tail() {
            self.chat_scroll.set_follow_mode(gpui_kit::FollowMode::Tail);
        }
        let assistant_id = format!("draft-{request_generation}");
        if !regenerate {
            self.messages.push(ChatMessage {
                id: None,
                role: "user".into(),
                content: prompt.clone(),
                raw_content: prompt.clone(),
                markdown: Default::default(),
                sources: Vec::new(),
                support: None,
                reranker_degraded: false,
                streaming: false,
                error: false,
                error_detail: None,
            });
        }
        self.messages.push(ChatMessage {
            id: Some(assistant_id),
            role: "assistant".into(),
            content: String::new(),
            raw_content: String::new(),
            markdown: Default::default(),
            sources: Vec::new(),
            support: None,
            reranker_degraded: false,
            streaming: true,
            error: false,
            error_detail: None,
        });
        if !regenerate {
            self.set_input_text(InputTarget::Composer, "", cx);
        }
        self.is_typing = true;
        self.response_phase = "Connecting…".into();
        let stop = Arc::new(AtomicBool::new(false));
        self.query_stop = Some(stop.clone());
        let request_id = format!("native-{}-{request_generation}", std::process::id());
        self.query_request_id = Some(request_id.clone());
        let (tx, rx): (Sender<QueryEvent>, Receiver<QueryEvent>) = async_channel::bounded(256);
        let api = self.api.clone();
        let request = QueryRequest {
            regenerate_message_id,
            prompt,
            request_id: Some(request_id),
            model,
            history,
            settings: self
                .data
                .settings
                .as_ref()
                .map(|s| self.research.request_settings(s)),
            private: self.research.private,
            document_ids,
            conversation_id: self
                .selected_conversation
                .clone()
                .filter(|_| !self.research.private),
            retrieval_scope: if self.research.scope == Scope::Chat {
                "off".into()
            } else {
                self.retrieval_scope.clone()
            },
            response_effort: self.response_effort.clone(),
        };
        smol::spawn(async move {
            smol::unblock(move || {
                let result = api.query_stream(request, &stop, |event| {
                    let _ = tx.send_blocking(event);
                });
                if let Err(error) = result {
                    let _ = tx.send_blocking(QueryEvent::Error(error.to_string()));
                }
            })
            .await;
        })
        .detach();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let mut failed = true;
                let mut pending = None;
                let mut first_token = true;
                loop {
                    let mut event = if let Some(event) = pending.take() {
                        event
                    } else if let Ok(event) = rx.recv().await {
                        event
                    } else {
                        break;
                    };
                    if let QueryEvent::Token(text) = &mut event {
                        if first_token {
                            first_token = false;
                        } else {
                            smol::Timer::after(Duration::from_millis(16)).await;
                        }
                        pending = drain_query_tokens(&rx, text);
                    }
                    let terminal = matches!(event, QueryEvent::Done | QueryEvent::Error(_));
                    failed = !matches!(event, QueryEvent::Done);
                    let _ = this.update(&mut *cx, |this, cx| {
                        if request_generation == this.query_generation {
                            this.apply_query_event(event, cx);
                        }
                    });
                    if terminal {
                        break;
                    }
                }
                let _ = this.update(&mut *cx, |this, cx| {
                    if request_generation == this.query_generation {
                        let failed = failed || this.messages.last().is_none_or(|m| m.error);
                        this.finish_turn(failed, cx);
                        this.is_typing = false;
                        this.query_stop = None;
                        this.query_request_id = None;
                        this.response_phase.clear();
                        if !this.research.private {
                            this.refresh_conversations(cx);
                        }
                        // Keep local history intact on failed, private or cancelled retries.
                        if !failed && !this.research.private {
                            this.load_selected_conversation(cx);
                        }
                    }
                    cx.notify();
                });
            },
        )
        .detach();
        cx.notify();
    }

    fn apply_query_event(&mut self, event: QueryEvent, cx: &mut Context<Self>) {
        let Some(last) = self.messages.last_mut() else {
            return;
        };
        let mut model_unavailable = false;
        match event {
            QueryEvent::Phase(phase) => self.response_phase = phase_label(&phase).into(),
            QueryEvent::Token(text) => {
                last.raw_content.push_str(&text);
                // The backend's streaming filter has already removed hidden reasoning.
                last.content.push_str(&text);
                last.markdown.take();
            }
            QueryEvent::Source(source) => {
                let source = *source;
                last.sources.push(source);
            }
            QueryEvent::Conversation(id) => {
                if !self.research.private {
                    if let Some(turn) = self.pending_turn.as_mut() {
                        turn.result_chat = Some(id);
                    }
                }
            }
            QueryEvent::Persisted(id) => {
                if self.selected_answer_id.is_some() && self.selected_answer_id == last.id {
                    self.selected_answer_id = Some(id.clone());
                }
                last.id = Some(id);
            }
            QueryEvent::AnswerMeta(meta) => {
                if let Some(support) = meta.get("support") {
                    last.support = Some(support.clone());
                }
                if let Some(degraded) = meta["reranker_degraded"].as_bool() {
                    last.reranker_degraded = degraded;
                }
            }
            QueryEvent::Error(message) => {
                model_unavailable = model_transport_error(&message);
                if last.content.is_empty() {
                    last.raw_content = message.clone();
                    last.content = message;
                } else {
                    last.error_detail = Some(message);
                }
                last.error = true;
                last.streaming = false;
            }
            QueryEvent::Done => {
                last.streaming = false;
                if last.content.trim().is_empty() {
                    last.error = true;
                    last.error_detail =
                        Some("The backend completed without a visible answer.".into());
                }
            }
        }
        if model_unavailable {
            self.data.models.active_model = None;
            self.model_status = ModelStatus::Offline;
            self.refresh_server_and_models(cx);
        }
        cx.notify();
    }

    fn stop_query(&mut self, cx: &mut Context<Self>) {
        self.query_generation = self.query_generation.wrapping_add(1);
        if let Some(stop) = &self.query_stop {
            stop.store(true, Ordering::Relaxed);
        }
        if let Some(request_id) = self.query_request_id.take() {
            let api = self.api.clone();
            smol::spawn(async move {
                let _ = smol::unblock(move || api.cancel_query(&request_id)).await;
            })
            .detach();
        }
        self.finish_turn(true, cx);
        self.is_typing = false;
        self.query_stop = None;
        self.response_phase.clear();
        cx.notify();
    }

    fn select_and_ingest(&mut self, directories: bool, force_text: bool, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: !directories,
            directories,
            multiple: !directories,
            prompt: Some(if directories {
                "Import folder".into()
            } else if force_text {
                "Import as text".into()
            } else {
                "Import documents".into()
            }),
        });
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let Some(paths) = receiver.await.ok().and_then(Result::ok).flatten() else {
                    return;
                };
                let _ = this.update(cx, |app, cx| {
                    app.ingest_paths(
                        paths
                            .iter()
                            .map(|p| p.to_string_lossy().into_owned())
                            .collect(),
                        force_text,
                        cx,
                    )
                });
            },
        )
        .detach();
    }

    fn ingest_dropped(&mut self, paths: &ExternalPaths, cx: &mut Context<Self>) {
        let paths = paths
            .paths()
            .iter()
            .map(|path| path.to_string_lossy().to_string())
            .collect::<Vec<_>>();
        self.ingest_paths(paths, false, cx);
    }

    fn ingest_paths(&mut self, paths: Vec<String>, force_text: bool, cx: &mut Context<Self>) {
        if paths.is_empty() {
            return;
        }
        self.choose_panel(Panel::Imports, cx);
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let results = smol::unblock(move || {
                    paths
                        .into_iter()
                        .map(|path| {
                            let result = api.ingest_path(&path, force_text);
                            (path, result)
                        })
                        .collect::<Vec<_>>()
                })
                .await;
                let _ = this.update(&mut *cx, |this, cx| {
                    let mut queued = 0;
                    let mut errors = Vec::new();
                    let single = results.len() == 1;
                    for (path, result) in results {
                        match result {
                            Ok(response) => {
                                queued += 1;
                                if single {
                                    this.notify(ingestion_notice(&response), green(), cx);
                                }
                            }
                            Err(error) => errors.push(format!("{}: {}", path, error)),
                        }
                    }
                    if queued > 0 && !single {
                        this.notify(format!("Queued {queued} imports."), green(), cx);
                    }
                    for error in errors {
                        this.notify(error, red(), cx);
                    }
                    this.refresh_jobs(cx);
                    this.schedule_index_refresh(cx);
                });
            },
        )
        .detach();
    }

    fn ask_delete_document(
        &mut self,
        id: String,
        name: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.open_confirmation(
            "Delete document?".into(),
            format!("Delete {name} from the library and remove its indexed content?"),
            ConfirmationAction::Document(id),
            window,
            cx,
        );
    }

    fn ask_delete_conversation(
        &mut self,
        id: String,
        title: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.open_confirmation(
            "Delete chat?".into(),
            format!("Delete {title} and its saved messages?"),
            ConfirmationAction::Conversation(id),
            window,
            cx,
        );
    }

    fn ask_delete_model(&mut self, kind: String, window: &mut Window, cx: &mut Context<Self>) {
        self.open_confirmation(
            "Delete cached model?".into(),
            format!("Remove the cached {kind} model?"),
            ConfirmationAction::Model(kind),
            window,
            cx,
        );
    }

    fn open_confirmation(
        &mut self,
        title: String,
        message: String,
        action: ConfirmationAction,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let remote = matches!(action, ConfirmationAction::Remote(_));
        let this = cx.weak_entity();
        window.open_alert_dialog(cx, move |dialog, _, _| {
            dialog
                .title(title.clone())
                .description(message.clone())
                .button_props(
                    DialogButtonProps::default()
                        .ok_text(if remote { "Allow and save" } else { "Delete" })
                        .ok_variant(if remote {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Danger
                        })
                        .cancel_text("Cancel")
                        .show_cancel(true),
                )
                .on_ok({
                    let this = this.clone();
                    let action = action.clone();
                    move |_, _, cx| {
                        let _ = this.update(cx, |app, cx| app.confirm_action(action.clone(), cx));
                        true
                    }
                })
        });
    }

    fn confirm_action(&mut self, action: ConfirmationAction, cx: &mut Context<Self>) {
        let api = self.api.clone();
        match action {
            ConfirmationAction::Remote(settings) => self.commit_server_settings(settings, cx),
            ConfirmationAction::Review(id) => self.delete_review(id, cx),
            ConfirmationAction::Document(id) => {
                cx.spawn(
                    async move |this: gpui_kit::WeakEntity<NativeApp>,
                                cx: &mut gpui_kit::AsyncApp| {
                        let result = smol::unblock(move || api.delete_document(&id)).await;
                        let _ = this.update(&mut *cx, |this, cx| match result {
                            Ok(_) => {
                                this.notify("Document deleted.", green(), cx);
                                this.selected_document = None;
                                this.refresh_documents(cx);
                                this.refresh_reindex_progress(cx);
                                this.refresh_index_health(cx);
                            }
                            Err(error) => this.notify(error.to_string(), red(), cx),
                        });
                    },
                )
                .detach();
            }
            ConfirmationAction::Conversation(id) => {
                let selected_id = id.clone();
                cx.spawn(
                    async move |this: gpui_kit::WeakEntity<NativeApp>,
                                cx: &mut gpui_kit::AsyncApp| {
                        let result = smol::unblock(move || api.delete_conversation(&id)).await;
                        let _ = this.update(&mut *cx, |this, cx| match result {
                            Ok(_) => {
                                this.notify("Chat deleted.", green(), cx);
                                if this.selected_conversation.as_deref() == Some(&selected_id) {
                                    this.switch_chat(None, false, cx);
                                }
                                this.history.drafts.remove(&selected_id);
                                this.refresh_conversations(cx);
                            }
                            Err(error) => this.notify(error.to_string(), red(), cx),
                        });
                    },
                )
                .detach();
            }
            ConfirmationAction::Model(kind) => {
                cx.spawn(
                    async move |this: gpui_kit::WeakEntity<NativeApp>,
                                cx: &mut gpui_kit::AsyncApp| {
                        let result = smol::unblock(move || api.delete_fixed_model(&kind)).await;
                        let _ = this.update(&mut *cx, |this, cx| match result {
                            Ok(_) => {
                                this.notify("Model cache removed.", green(), cx);
                                this.refresh_retrieval_status(cx);
                            }
                            Err(error) => this.notify(error.to_string(), red(), cx),
                        });
                    },
                )
                .detach();
            }
        }
    }

    fn save_server_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let mut settings = LlamaServerSettings {
            allow_remote: false,
            server_url: self
                .input_text(InputTarget::ServerUrl, cx)
                .trim()
                .to_string(),
            model_name: self
                .input_text(InputTarget::ModelName, cx)
                .trim()
                .to_string(),
            context_tokens: self
                .input_text(InputTarget::ContextTokens, cx)
                .trim()
                .parse()
                .ok(),
        };
        match settings::remote_host(&settings.server_url) {
            Err(message) => self.notify(message, yellow(), cx),
            Ok(None) => self.commit_server_settings(settings, cx),
            Ok(Some(host)) => {
                settings.allow_remote = true;
                self.open_confirmation(
                    format!("Allow remote processing on {host}?"),
                    format!("Cephalon will send prompts, chat history and retrieved document excerpts to {}. This also applies to private chats. Only continue if you trust this server.",settings.server_url),
                    ConfirmationAction::Remote(settings),window,cx);
            }
        }
    }

    fn commit_server_settings(&mut self, settings: LlamaServerSettings, cx: &mut Context<Self>) {
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.update_server_settings(&settings)).await;
                let _ = this.update(&mut *cx, |this, cx| match result {
                    Ok(settings) => {
                        this.data.server = Some(settings);
                        this.notify("Saved llama.cpp endpoint.", green(), cx);
                        this.refresh_server_and_models(cx);
                        this.refresh_health(cx);
                    }
                    Err(error) => this.notify(error.to_string(), red(), cx),
                });
            },
        )
        .detach();
    }

    fn connect_model(&mut self, cx: &mut Context<Self>) {
        let api = self.api.clone();
        self.data.models.active_model = None;
        self.model_status = ModelStatus::Connecting;
        self.notify("Connecting to external llama.cpp server…", yellow(), cx);
        cx.notify();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.load_model()).await;
                let _ = this.update(&mut *cx, |this, cx| match result {
                    Ok(response) => {
                        this.data.models.active_model = response.active_model.clone();
                        this.model_status = model_status_from_parts(
                            response.active_model.as_deref(),
                            response.llama_backend.as_ref(),
                        );
                        this.event_status = if this.data.models.active_model.is_some() {
                            EventStatus::Connected
                        } else {
                            EventStatus::Connecting
                        };
                        let model = response
                            .active_model
                            .unwrap_or_else(|| "llama.cpp server".into());
                        let backend = response
                            .llama_backend
                            .as_ref()
                            .and_then(|status| status.backend_label.as_deref())
                            .unwrap_or("external");
                        let context = response
                            .active_context_tokens
                            .map(|tokens| format!(", {tokens} context tokens"))
                            .unwrap_or_default();
                        this.notify(
                            format!("Connected to {model} via {backend}{context}."),
                            green(),
                            cx,
                        );
                        this.refresh_server_and_models(cx);
                        this.refresh_health(cx);
                    }
                    Err(error) => {
                        this.data.models.active_model = None;
                        this.model_status = ModelStatus::Offline;
                        this.notify(error.to_string(), red(), cx);
                        this.refresh_server_and_models(cx);
                        this.refresh_health(cx);
                    }
                });
            },
        )
        .detach();
    }

    fn reindex_document(&mut self, id: String, cx: &mut Context<Self>) {
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.reindex_document(&id)).await;
                let _ = this.update(&mut *cx, |this, cx| match result {
                    Ok(response) => {
                        this.notify(
                            response.message.unwrap_or_else(|| "Reindex queued.".into()),
                            green(),
                            cx,
                        );
                        this.refresh_documents(cx);
                        this.refresh_reindex_progress(cx);
                        this.refresh_index_health(cx);
                    }
                    Err(error) => this.notify(error.to_string(), red(), cx),
                });
            },
        )
        .detach();
    }

    fn run_eval(&mut self, cx: &mut Context<Self>) {
        let question = self
            .input_text(InputTarget::EvalQuestion, cx)
            .trim()
            .to_string();
        let expected_doc = self
            .input_text(InputTarget::EvalDocument, cx)
            .trim()
            .to_string();
        if question.is_empty() || expected_doc.is_empty() {
            self.notify(
                "Enter an evaluation question and expected document id.",
                yellow(),
                cx,
            );
            return;
        }
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result =
                    smol::unblock(move || api.run_manual_eval(&question, &expected_doc)).await;
                let _ = this.update(&mut *cx, |this, cx| match result {
                    Ok(_) => {
                        this.notify("Eval run saved.", green(), cx);
                        this.refresh_eval_runs(cx);
                    }
                    Err(error) => this.notify(error.to_string(), red(), cx),
                });
            },
        )
        .detach();
    }

    fn load_trace(&mut self, id: String, cx: &mut Context<Self>) {
        self.data.selected_trace = None;
        self.trace_request_generation = self.trace_request_generation.wrapping_add(1);
        let request_generation = self.trace_request_generation;
        let expected_id = id.clone();
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.retrieval_trace(&id)).await;
                let _ = this.update(&mut *cx, |this, cx| {
                    let trace_is_available = this
                        .data
                        .traces
                        .iter()
                        .any(|trace| trace.query_id == expected_id);
                    if selected_request_is_current(
                        request_generation,
                        this.trace_request_generation,
                        expected_id.as_str(),
                        trace_is_available.then_some(expected_id.as_str()),
                    ) {
                        if let Ok(trace) = result {
                            this.data.selected_trace = Some(trace);
                        }
                    }
                    cx.notify();
                });
            },
        )
        .detach();
    }
}

impl Focusable for NativeApp {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl Drop for NativeApp {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(query_stop) = &self.query_stop {
            query_stop.store(true, Ordering::Relaxed);
        }
        self.backend.shutdown();
    }
}

impl NativeApp {
    fn update_text_size(&mut self, delta: f32, cx: &mut Context<Self>) {
        self.reading_size = if delta == 0. {
            15.
        } else {
            (self.reading_size + delta).clamp(12., 24.)
        };
        self.chat_scroll.remeasure();
        cx.notify();
    }

    fn set_theme(&mut self, graphite: bool, cx: &mut Context<Self>) {
        theme::set_graphite(graphite);
        theme::apply_to_kit(cx);
        cx.notify();
    }

    fn cycle_response_effort(&mut self, cx: &mut Context<Self>) {
        self.response_effort = next_response_effort(&self.response_effort).into();
        if !self.research.advanced {
            self.retrieval_scope = match self.response_effort.as_str() {
                "quick" => "low",
                "thorough" => "high",
                _ => "medium",
            }
            .into();
        }
        cx.notify();
    }

    fn toggle_rag_setting(&mut self, name: String, cx: &mut Context<Self>) {
        let Some(settings) = &mut self.data.settings else {
            return;
        };
        match name.as_str() {
            "evidence_required" => settings.evidence_required = !settings.evidence_required,
            "conversation_memory" => {
                self.research.memory = None;
                settings.conversation_memory = !settings.conversation_memory;
            }
            "trace_persistence" => settings.trace_persistence = !settings.trace_persistence,
            "hierarchical_context" => {
                settings.hierarchical_context = !settings.hierarchical_context
            }
            "layout_evidence" => settings.layout_evidence = !settings.layout_evidence,
            "evidence_ledger" => settings.evidence_ledger = !settings.evidence_ledger,
            "coverage_selection" => settings.coverage_selection = !settings.coverage_selection,
            "gap_retrieval" => settings.gap_retrieval = !settings.gap_retrieval,
            "verified_answer_repair" => {
                settings.verified_answer_repair = !settings.verified_answer_repair
            }
            _ => return,
        }
        self.save_rag_settings(cx);
    }

    fn save_rag_settings(&mut self, cx: &mut Context<Self>) {
        let Some(mut settings) = self.data.settings.clone() else {
            return;
        };
        apply_rag_inputs(&mut settings, |target| self.input_text(target, cx));
        self.data.settings = Some(settings.clone());
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.update_settings(&settings)).await;
                let _ = this.update(cx, |this, cx| match result {
                    Ok(settings) => {
                        this.data.settings = Some(settings.clone());
                        this.sync_rag_inputs(&settings, cx);
                        this.notify(
                            "Retrieval settings saved. Reindex after changing chunk boundaries.",
                            green(),
                            cx,
                        );
                    }
                    Err(error) => this.notify(error.to_string(), red(), cx),
                });
            },
        )
        .detach();
    }

    fn run_reindex(&mut self, stale_only: bool, cx: &mut Context<Self>) {
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || {
                    if stale_only {
                        api.reindex_stale()
                    } else {
                        api.reindex_all()
                    }
                })
                .await;
                let _ = this.update(cx, |this, cx| match result {
                    Ok(response) => {
                        this.notify(
                            if response.status.is_empty() {
                                format!("Queued {} document(s) for reindexing.", response.total)
                            } else {
                                format!(
                                    "{} · queued {} document(s) for reindexing.",
                                    response.status, response.total
                                )
                            },
                            green(),
                            cx,
                        );
                        this.refresh_documents(cx);
                        this.refresh_reindex_progress(cx);
                        this.refresh_index_health(cx);
                    }
                    Err(error) => this.notify(error.to_string(), red(), cx),
                });
            },
        )
        .detach();
    }

    fn rename_document(&mut self, cx: &mut Context<Self>) {
        let Some(id) = self.selected_document.clone() else {
            return;
        };
        let name = self
            .input_text(InputTarget::RenameDocument, cx)
            .trim()
            .to_string();
        if name.is_empty() {
            return;
        }
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.rename_document(&id, &name)).await;
                let _ = this.update(cx, |this, cx| match result {
                    Ok(document) => {
                        this.set_input_text(InputTarget::RenameDocument, document.name.clone(), cx);
                        this.notify("Document renamed.", green(), cx);
                        this.refresh_documents(cx);
                    }
                    Err(error) => this.notify(error.to_string(), red(), cx),
                });
            },
        )
        .detach();
    }

    fn rename_conversation(&mut self, cx: &mut Context<Self>) {
        let Some(id) = self.selected_conversation.clone() else {
            return;
        };
        let title = self
            .input_text(InputTarget::RenameChat, cx)
            .trim()
            .to_string();
        if title.is_empty() {
            return;
        }
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.rename_conversation(&id, &title)).await;
                let _ = this.update(cx, |this, cx| match result {
                    Ok(conversation) => {
                        this.set_input_text(
                            InputTarget::RenameChat,
                            conversation.title.clone(),
                            cx,
                        );
                        this.data.conversation = Some(conversation);
                        this.notify("Chat renamed.", green(), cx);
                        this.refresh_conversations(cx);
                    }
                    Err(error) => this.notify(error.to_string(), red(), cx),
                });
            },
        )
        .detach();
    }

    fn add_tag(&mut self, cx: &mut Context<Self>) {
        let Some(id) = self.selected_document.clone() else {
            return;
        };
        let tag = self.input_text(InputTarget::Tag, cx).trim().to_string();
        if tag.is_empty() {
            return;
        }
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.add_document_tag(&id, &tag)).await;
                let _ = this.update(cx, |this, cx| match result {
                    Ok(_) => {
                        this.set_input_text(InputTarget::Tag, "", cx);
                        this.notify("Tag added.", green(), cx);
                        this.refresh_documents(cx);
                    }
                    Err(error) => this.notify(error.to_string(), red(), cx),
                });
            },
        )
        .detach();
    }

    fn remove_tag(&mut self, tag: String, cx: &mut Context<Self>) {
        let Some(id) = self.selected_document.clone() else {
            return;
        };
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.delete_document_tag(&id, &tag)).await;
                let _ = this.update(cx, |this, cx| match result {
                    Ok(_) => this.refresh_documents(cx),
                    Err(error) => this.notify(error.to_string(), red(), cx),
                });
            },
        )
        .detach();
    }

    fn verify_fixed_model(&mut self, kind: String, cx: &mut Context<Self>) {
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.verify_fixed_model(&kind)).await;
                let _ = this.update(cx, |this, cx| match result {
                    Ok(model) => {
                        this.refresh_retrieval_status(cx);
                        if model.verified {
                            this.notify("Model integrity verified.", green(), cx)
                        } else {
                            this.notify(
                                model
                                    .error
                                    .unwrap_or_else(|| "Model integrity check failed.".into()),
                                red(),
                                cx,
                            )
                        }
                    }
                    Err(error) => this.notify(error.to_string(), red(), cx),
                });
            },
        )
        .detach();
    }

    fn open_fixed_model(&mut self, kind: String, cx: &mut Context<Self>) {
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.open_fixed_model_directory(&kind)).await;
                let _ = this.update(cx, |this, cx| {
                    if let Err(error) = result {
                        this.notify(error.to_string(), red(), cx);
                    }
                });
            },
        )
        .detach();
    }

    fn export_metrics(&mut self, cx: &mut Context<Self>) {
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<NativeApp>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.export_metrics()).await;
                let _ = this.update(cx, |this, cx| match result {
                    Ok(export) if export.status == "success" => this.notify(
                        format!("Metrics exported: {}", export.path.unwrap_or_default()),
                        green(),
                        cx,
                    ),
                    Ok(export) => this.notify(
                        format!(
                            "Metrics export failed: {}",
                            export.error.unwrap_or_default()
                        ),
                        red(),
                        cx,
                    ),
                    Err(error) => this.notify(error.to_string(), red(), cx),
                });
            },
        )
        .detach();
    }
}

fn traverse_form_focus(window: &mut Window, cx: &mut App, backwards: bool) {
    let trap = gpui_kit::base::active_focus_trap(window, cx);
    let starting_focus = window.focused(cx);
    for _ in 0..100 {
        if backwards {
            window.focus_prev(cx);
        } else {
            window.focus_next(cx);
        }
        if trap
            .as_ref()
            .is_none_or(|handle| handle.contains_focused(window, cx))
        {
            return;
        }
        if window.focused(cx) == starting_focus {
            return;
        }
    }
}

fn status_filter_button(
    status: &'static str,
    selected: &str,
    cx: &mut Context<NativeApp>,
) -> Button {
    let value = status.to_string();
    Button::new(format!("status-filter-{status}"))
        .label(humanize_key(status))
        .compact()
        .aria_selected(selected == status)
        .with_variant(if selected == status {
            ButtonVariant::Primary
        } else {
            ButtonVariant::Secondary
        })
        .on_click(cx.listener(move |this, _, _, cx| {
            this.status_filter = value.clone();
            cx.notify();
        }))
}

fn detail_line(label: &str, value: &str, color: gpui_kit::Rgba) -> gpui_kit::Div {
    div()
        .flex()
        .justify_between()
        .gap_2()
        .child(
            div()
                .text_size(px(11.))
                .text_color(muted())
                .child(label.to_string()),
        )
        .child(
            div()
                .flex_1()
                .overflow_hidden()
                .truncate()
                .text_size(px(12.))
                .text_color(color)
                .child(value.to_string()),
        )
}

fn status_color(status: &str) -> gpui_kit::Rgba {
    match status {
        "ready" | "completed" | "connected" | "ok" => green(),
        "error" | "failed" | "offline" => red(),
        _ => yellow(),
    }
}

fn format_bytes(bytes: i64) -> String {
    if bytes < 1024 {
        return format!("{bytes} B");
    }
    let units = ["KB", "MB", "GB", "TB"];
    let mut value = bytes as f64;
    let mut unit = "B";
    for next in units {
        value /= 1024.0;
        unit = next;
        if value < 1024.0 {
            break;
        }
    }
    format!("{value:.1} {unit}")
}

fn ingestion_notice(response: &IngestResponse) -> String {
    let message = response.message.as_deref().unwrap_or("Ingestion queued.");
    if response.job_id.is_empty() {
        if response.status.is_empty() {
            message.to_string()
        } else {
            format!("{message} · {}", response.status)
        }
    } else {
        format!(
            "{message} · {} · job {}",
            if response.status.is_empty() {
                "queued"
            } else {
                response.status.as_str()
            },
            response.job_id
        )
    }
}

fn rag_input_targets() -> [InputTarget; 14] {
    [
        InputTarget::RagTopK,
        InputTarget::RagRerankTopN,
        InputTarget::RagMaxTokens,
        InputTarget::RagTemperature,
        InputTarget::RagParentTargetTokens,
        InputTarget::RagParentMaxTokens,
        InputTarget::RagChildTargetTokens,
        InputTarget::RagChildMaxTokens,
        InputTarget::RagChildOverlapTokens,
        InputTarget::RagContextTokens,
        InputTarget::RagMinConfidence,
        InputTarget::RagMinRerankScore,
        InputTarget::RagMinVectorScore,
        InputTarget::RagMinSourceCount,
    ]
}

fn rag_setting_value(settings: &RagSettings, target: InputTarget) -> String {
    match target {
        InputTarget::RagTopK => settings.top_k.to_string(),
        InputTarget::RagRerankTopN => settings.rerank_top_n.to_string(),
        InputTarget::RagMaxTokens => settings.max_tokens.to_string(),
        InputTarget::RagTemperature => settings.temperature.to_string(),
        InputTarget::RagParentTargetTokens => settings.parent_target_tokens.to_string(),
        InputTarget::RagParentMaxTokens => settings.parent_max_tokens.to_string(),
        InputTarget::RagChildTargetTokens => settings.child_target_tokens.to_string(),
        InputTarget::RagChildMaxTokens => settings.child_max_tokens.to_string(),
        InputTarget::RagChildOverlapTokens => settings.child_overlap_tokens.to_string(),
        InputTarget::RagContextTokens => settings.context_tokens.to_string(),
        InputTarget::RagMinConfidence => settings.no_answer_min_confidence.to_string(),
        InputTarget::RagMinRerankScore => settings.no_answer_min_rerank_score.to_string(),
        InputTarget::RagMinVectorScore => settings.no_answer_min_vector_score.to_string(),
        InputTarget::RagMinSourceCount => settings.no_answer_min_source_count.to_string(),
        _ => String::new(),
    }
}

fn apply_rag_inputs(settings: &mut RagSettings, text: impl Fn(InputTarget) -> String) {
    let integer = |target| text(target).trim().parse().ok();
    let decimal = |target| text(target).trim().parse().ok();
    if let Some(value) = integer(InputTarget::RagTopK) {
        settings.top_k = value;
    }
    if let Some(value) = integer(InputTarget::RagRerankTopN) {
        settings.rerank_top_n = value;
    }
    if let Some(value) = integer(InputTarget::RagMaxTokens) {
        settings.max_tokens = value;
    }
    if let Some(value) = decimal(InputTarget::RagTemperature) {
        settings.temperature = value;
    }
    if let Some(value) = integer(InputTarget::RagParentTargetTokens) {
        settings.parent_target_tokens = value;
    }
    if let Some(value) = integer(InputTarget::RagParentMaxTokens) {
        settings.parent_max_tokens = value;
    }
    if let Some(value) = integer(InputTarget::RagChildTargetTokens) {
        settings.child_target_tokens = value;
    }
    if let Some(value) = integer(InputTarget::RagChildMaxTokens) {
        settings.child_max_tokens = value;
    }
    if let Some(value) = integer(InputTarget::RagChildOverlapTokens) {
        settings.child_overlap_tokens = value;
    }
    if let Some(value) = integer(InputTarget::RagContextTokens) {
        settings.context_tokens = value;
    }
    if let Some(value) = decimal(InputTarget::RagMinConfidence) {
        settings.no_answer_min_confidence = value;
    }
    if let Some(value) = decimal(InputTarget::RagMinRerankScore) {
        settings.no_answer_min_rerank_score = value;
    }
    if let Some(value) = decimal(InputTarget::RagMinVectorScore) {
        settings.no_answer_min_vector_score = value;
    }
    if let Some(value) = integer(InputTarget::RagMinSourceCount) {
        settings.no_answer_min_source_count = value;
    }
}

fn clamp_text(value: &str, max_chars: usize) -> String {
    let mut text = value.chars().take(max_chars).collect::<String>();
    if value.chars().count() > max_chars {
        text.push('…');
    }
    text
}

fn value_string(value: &Value, keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|key| {
        value.get(*key).and_then(|value| match value {
            Value::String(value) if !value.is_empty() => Some(value.clone()),
            Value::Number(value) => Some(value.to_string()),
            Value::Bool(value) => Some(value.to_string()),
            _ => None,
        })
    })
}

fn diagnostic_value(title: &str, value: &Value) -> gpui_kit::Div {
    let mut panel = div()
        .flex()
        .flex_col()
        .gap_1()
        .p_2()
        .bg(panel_3())
        .border_1()
        .border_color(line())
        .rounded_sm()
        .child(
            div()
                .text_size(px(11.))
                .text_color(orange_light())
                .child(title.to_string()),
        );

    if let Value::Object(fields) = value {
        let mut displayed = 0;
        for (key, field) in fields {
            if let Some(summary) = diagnostic_summary(field) {
                panel = panel.child(detail_line(&humanize_key(key), &summary, muted()));
                displayed += 1;
            }
            if displayed >= 12 {
                break;
            }
        }
        if displayed == 0 {
            panel = panel.child(
                div()
                    .text_size(px(11.))
                    .text_color(muted())
                    .child("Structured details are available below."),
            );
        }
    } else if let Some(summary) = diagnostic_summary(value) {
        panel = panel.child(detail_line("Value", &summary, muted()));
    }

    panel.child(disclosure_value("Raw details", value))
}

fn diagnostic_summary(value: &Value) -> Option<String> {
    match value {
        Value::Null => None,
        Value::String(value) if value.is_empty() => None,
        Value::String(value) => Some(clamp_text(value, 320)),
        Value::Number(value) => Some(value.to_string()),
        Value::Bool(value) => Some(value.to_string()),
        Value::Array(values) => Some(format!("{} items", values.len())),
        Value::Object(fields) => Some(format!("{} fields", fields.len())),
    }
}

fn humanize_key(key: &str) -> String {
    key.replace(['_', '-'], " ")
        .split_whitespace()
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn render_chunk_preview(index: usize, chunk: &Value) -> gpui_kit::Div {
    let kind = value_string(chunk, &["block_type", "source_kind", "type"])
        .unwrap_or_else(|| "paragraph".into());
    let tokens = value_string(chunk, &["token_count", "tokens"])
        .map(|value| format!(" · {value} tokens"))
        .unwrap_or_default();
    let section = value_string(chunk, &["section_heading", "section", "heading"]);
    let chunk_text = value_string(chunk, &["text", "content", "chunk", "raw_text"])
        .unwrap_or_else(|| clamp_text(&pretty_value(chunk), 560));
    let mut card = div()
        .p_2()
        .bg(panel_2())
        .border_1()
        .border_color(line())
        .rounded_sm()
        .child(
            div()
                .text_size(px(11.))
                .text_color(orange_light())
                .child(format!("Chunk {} · {}{}", index + 1, kind, tokens)),
        );
    if let Some(section) = section {
        card = card.child(detail_line("Section", &section, muted()));
    }
    card.child(
        div()
            .text_size(px(11.))
            .text_color(text())
            .child(chunk_text),
    )
    .child(disclosure_value("Raw chunk details", chunk))
}

fn pretty_value(value: &Value) -> String {
    serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string())
}

fn score_badge(label: &str, value: Option<f64>) -> gpui_kit::Div {
    div()
        .px_1()
        .py(px(1.))
        .bg(panel_3())
        .rounded_sm()
        .text_size(px(10.))
        .text_color(muted())
        .child(format!(
            "{label} {}",
            value
                .map(|score| format!("{score:.3}"))
                .unwrap_or_else(|| "–".into())
        ))
}

fn disclosure_text(title: &str, value: &str) -> gpui_kit::Div {
    div()
        .p_2()
        .bg(panel_3())
        .border_1()
        .border_color(line())
        .flex()
        .flex_col()
        .gap_1()
        .child(
            div()
                .text_size(px(11.))
                .text_color(orange_light())
                .child(title.to_string()),
        )
        .child(
            div()
                .text_size(px(11.))
                .text_color(muted())
                .child(value.to_string()),
        )
}

fn disclosure_value(title: &str, value: &Value) -> gpui_kit::Div {
    disclosure_text(title, &pretty_value(value))
}

fn open_path_on_disk(path: &str, reveal: bool) -> Result<(), String> {
    let path = std::path::Path::new(path);
    if path.as_os_str().is_empty() {
        return Err("The document has no local path.".into());
    }
    #[cfg(windows)]
    {
        let mut command = std::process::Command::new("explorer.exe");
        if reveal {
            command.arg(format!("/select,{}", path.display()));
        } else {
            command.arg(path);
        }
        command
            .spawn()
            .map(|_| ())
            .map_err(|error| format!("Could not open the document: {error}"))
    }
    #[cfg(target_os = "macos")]
    {
        let mut command = std::process::Command::new("open");
        if reveal {
            command.arg("-R");
        }
        command
            .arg(path)
            .spawn()
            .map(|_| ())
            .map_err(|error| format!("Could not open the document: {error}"))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let target = if reveal {
            path.parent().unwrap_or(path)
        } else {
            path
        };
        std::process::Command::new("xdg-open")
            .arg(target)
            .spawn()
            .map(|_| ())
            .map_err(|error| format!("Could not open the document: {error}"))
    }
}

fn load_snapshot(
    api: &ApiClient,
    health: HealthResponse,
    selected_conversation: Option<&str>,
) -> Result<Snapshot, ApiError> {
    let models = api.models().unwrap_or_default();
    let documents = api.documents().unwrap_or_default();
    let conversations = api.conversations().unwrap_or_default();
    let settings = api.settings().ok();
    let server = api.server_settings().ok();
    let retrieval = health
        .retrieval_stack
        .clone()
        .or_else(|| api.fixed_retrieval_status().ok());
    let selected = selected_conversation
        .and_then(|id| api.conversation(id).ok())
        .or_else(|| {
            conversations
                .first()
                .and_then(|item| api.conversation(&item.id).ok())
        });
    Ok(Snapshot {
        health,
        models,
        documents,
        conversations,
        settings,
        server,
        retrieval,
        conversation: selected,
    })
}

fn response_phase_label(phase: &str) -> &'static str {
    match phase {
        "routing" => "Choosing whether to search documents…",
        "retrieving" => "Retrieving relevant context…",
        "drafting" => "Drafting an answer…",
        "refining" => "Refining the answer…",
        "answering" => "Writing the answer…",
        "evidence_required" => "Evidence check complete",
        _ => "Retrieving relevant context…",
    }
}

fn model_status_from_parts(
    active_model: Option<&str>,
    backend: Option<&LlamaBackendStatus>,
) -> ModelStatus {
    match backend
        .and_then(|status| status.connection_status.as_deref())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("offline") => return ModelStatus::Offline,
        Some("connecting") => return ModelStatus::Connecting,
        Some("connected") => return ModelStatus::Connected,
        _ => {}
    }
    if backend.is_some_and(|status| status.server_available == Some(false)) {
        return ModelStatus::Offline;
    }
    if active_model.is_some_and(|model| !model.trim().is_empty()) {
        return ModelStatus::Connected;
    }
    if backend.is_some_and(|status| status.server_available == Some(true)) {
        return ModelStatus::Connecting;
    }
    ModelStatus::Offline
}

fn model_status_from_data(models: &ModelsResponse, health: Option<&HealthResponse>) -> ModelStatus {
    let active_model = models
        .active_model
        .as_deref()
        .or_else(|| health.and_then(|value| value.active_model.as_deref()));
    let backend = models
        .llama_backend
        .as_ref()
        .or_else(|| health.and_then(|value| value.llama_backend.as_ref()));
    model_status_from_parts(active_model, backend)
}

fn model_transport_error(message: &str) -> bool {
    let clean = message.to_ascii_lowercase();
    clean.contains("could not reach llama.cpp server")
        || clean.contains("llama.cpp server returned http 502")
        || clean.contains("llama.cpp server returned http 503")
        || clean.contains("llama.cpp server returned http 504")
}

fn phase_label(phase: &str) -> &'static str {
    if phase == "Connecting…" {
        "Connecting…"
    } else {
        response_phase_label(phase)
    }
}

impl Render for NativeApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let mut root = if self.boot == BootState::Ready {
            self.render_shell(window, cx)
        } else {
            self.render_boot(cx)
        };
        root = root
            .track_focus(&self.focus)
            .on_action(cx.listener(|this, _: &Submit, window, cx| {
                if this
                    .inputs
                    .composer
                    .read(cx)
                    .focus_handle(cx)
                    .is_focused(window)
                {
                    this.send_message(cx);
                }
            }))
            .on_action(cx.listener(Self::focus_next))
            .on_action(cx.listener(Self::focus_previous))
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                this.handle_key(event, window, cx)
            }))
            .on_drop::<ExternalPaths>(
                cx.listener(|this, paths, _, cx| this.ingest_dropped(paths, cx)),
            );
        // GPUI Kit 1 mounts notifications, sheets and dialogs once on Root.
        root
    }
}

#[cfg(test)]
mod tests {
    use super::{
        apply_rag_inputs, drain_query_tokens, find_selected_answer, model_status_from_parts,
        model_transport_error, next_response_effort, selected_request_is_current, visible_answer,
        ChatMessage, InputTarget, ModelStatus,
    };
    use crate::api::{LlamaBackendStatus, QueryEvent, RagSettings};
    use std::collections::HashMap;

    #[test]
    fn answer_selection_survives_prepending_older_messages() {
        let answer = |id: &str| ChatMessage {
            id: Some(id.into()),
            role: "assistant".into(),
            content: id.into(),
            raw_content: id.into(),
            markdown: Default::default(),
            sources: Vec::new(),
            support: None,
            reranker_degraded: false,
            streaming: false,
            error: false,
            error_detail: None,
        };
        let mut messages = vec![answer("newer"), answer("latest")];
        assert_eq!(
            find_selected_answer(&messages, Some("newer"))
                .unwrap()
                .content,
            "newer"
        );
        messages.insert(0, answer("older"));
        assert_eq!(
            find_selected_answer(&messages, Some("newer"))
                .unwrap()
                .content,
            "newer"
        );
        assert_eq!(
            find_selected_answer(&messages, None).unwrap().content,
            "latest"
        );
        assert!(find_selected_answer(&messages, Some("missing")).is_none());
    }

    #[test]
    fn token_batch_keeps_the_next_non_token_event_in_order() {
        let (tx, rx) = async_channel::bounded(3);
        tx.try_send(QueryEvent::Token("b".into())).unwrap();
        tx.try_send(QueryEvent::Token("c".into())).unwrap();
        tx.try_send(QueryEvent::Phase("done".into())).unwrap();
        let mut text = "a".to_string();
        assert!(matches!(
            drain_query_tokens(&rx, &mut text),
            Some(QueryEvent::Phase(_))
        ));
        assert_eq!(text, "abc");
    }

    #[test]
    fn settings_drafts_change_selected_fields_without_resetting_the_rest() {
        let mut settings = RagSettings {
            top_k: 8,
            parent_target_tokens: 512,
            parent_max_tokens: 1024,
            child_target_tokens: 160,
            child_max_tokens: 320,
            child_overlap_tokens: 32,
            temperature: 0.2,
            evidence_required: true,
            ..RagSettings::default()
        };
        let untouched = settings.clone();
        let drafts = HashMap::from([
            (InputTarget::RagTopK, "24".to_string()),
            (InputTarget::RagParentTargetTokens, "768".to_string()),
            (InputTarget::RagTemperature, "0.35".to_string()),
            (InputTarget::RagChildMaxTokens, "not-a-number".to_string()),
        ]);
        apply_rag_inputs(&mut settings, |target| {
            drafts.get(&target).cloned().unwrap_or_default()
        });
        assert_eq!(settings.top_k, 24);
        assert_eq!(settings.parent_target_tokens, 768);
        assert_eq!(settings.temperature, 0.35);
        assert_eq!(settings.parent_max_tokens, untouched.parent_max_tokens);
        assert_eq!(settings.child_max_tokens, untouched.child_max_tokens);
        assert_eq!(settings.evidence_required, untouched.evidence_required);
    }

    #[test]
    fn hidden_thinking_is_removed_from_streamed_and_saved_answers() {
        assert_eq!(
            visible_answer("before<think>private reasoning</think>after"),
            "beforeafter"
        );
        assert_eq!(visible_answer("<think>still private"), "");
        assert_eq!(visible_answer("a<think>x</think>b<think>y</think>c"), "abc");
    }

    #[test]
    fn stale_selection_requests_cannot_replace_newer_results() {
        assert!(selected_request_is_current(4, 4, "new", Some("new")));
        assert!(!selected_request_is_current(3, 4, "old", Some("old")));
        assert!(!selected_request_is_current(4, 4, "old", Some("new")));
        assert!(!selected_request_is_current(4, 4, "missing", None));
    }

    #[test]
    fn response_effort_cycles_through_backend_values() {
        assert_eq!(next_response_effort("quick"), "balanced");
        assert_eq!(next_response_effort("balanced"), "thorough");
        assert_eq!(next_response_effort("thorough"), "quick");
        assert_eq!(next_response_effort("legacy"), "quick");
    }

    #[test]
    fn model_indicator_maps_offline_connecting_and_connected() {
        let offline = LlamaBackendStatus {
            server_available: Some(false),
            ..LlamaBackendStatus::default()
        };
        assert_eq!(
            model_status_from_parts(None, Some(&offline)),
            ModelStatus::Offline
        );

        let connecting = LlamaBackendStatus {
            server_available: Some(true),
            connection_status: Some("connecting".into()),
            ..LlamaBackendStatus::default()
        };
        assert_eq!(
            model_status_from_parts(None, Some(&connecting)),
            ModelStatus::Connecting
        );

        let connected = LlamaBackendStatus {
            server_available: Some(true),
            connection_status: Some("connected".into()),
            ..LlamaBackendStatus::default()
        };
        assert_eq!(
            model_status_from_parts(Some("Ling-3.0-tiny-Q6_K"), Some(&connected)),
            ModelStatus::Connected
        );
    }

    #[test]
    fn model_transport_errors_are_distinguished_from_output_errors() {
        assert!(model_transport_error(
            "HTTP 503: Could not reach llama.cpp server at http://127.0.0.1:8080"
        ));
        assert!(!model_transport_error(
            "llama.cpp returned no visible answer."
        ));
    }
}
