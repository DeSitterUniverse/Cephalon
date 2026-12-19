use super::{bind_form_keys, traverse_form_focus, FocusNext, FocusPrevious, Submit};
use gpui_kit::component::input::{Input, InputState, Textarea, TextareaState};
use gpui_kit::component::{theme::Theme, Root};
use gpui_kit::prelude::*;
use gpui_kit::test::TestWindowExt;
use gpui_kit::{div, AppContext, Context, Entity, Focusable, TestAppContext, Window, WindowHandle};

fn workspace(
    cx: &mut TestAppContext,
    width: f32,
    height: f32,
) -> (WindowHandle<Root>, Entity<super::NativeApp>) {
    cx.update(gpui_kit::init);
    cx.update(super::init_theme);
    cx.update(bind_form_keys);
    let mut app = None;
    let handle = cx.open_window(
        gpui_kit::size(gpui_kit::px(width), gpui_kit::px(height)),
        |window, cx| {
            let view = cx.new(|cx| {
                let mut state = super::NativeApp::workspace(
                    super::ApiClient::new("http://127.0.0.1:1"),
                    super::Arc::new(super::BackendService::new()),
                    super::Arc::new(super::AtomicBool::new(false)),
                    window,
                    cx,
                );
                state.boot = super::BootState::Ready;
                state.data.settings = Some(super::RagSettings::default());
                state
            });
            app = Some(view.clone());
            Root::new(view, window, cx)
        },
    );
    (handle, app.unwrap())
}

#[gpui_kit::test]
#[ignore = "requires a running authenticated external backend with an empty, offline smoke profile"]
fn authenticated_offline_workspace(cx: &mut TestAppContext) {
    // The production client wakes the GPUI executor from smol's I/O workers.
    cx.executor().allow_parking();
    assert_eq!(
        std::env::var("CEPHALON_EXTERNAL_BACKEND").as_deref(),
        Ok("1")
    );
    let api = super::ApiClient::configured();
    let health = api.health().expect("authenticated health probe");
    assert!(super::workspace_ready(&health));
    assert_eq!(health.status, "degraded");
    assert!(api.documents().unwrap().is_empty());
    assert!(api.conversations().unwrap().is_empty());
    assert!(api.jobs().unwrap().is_empty());
    assert!(api.archived_conversations().unwrap().is_empty());
    assert!(api.reviews().unwrap().is_empty());
    assert_eq!(api.storage_counts().unwrap()["messages"], 0);
    assert!(api.keyword_search("native smoke").unwrap().is_empty());
    let (window, app) = workspace(cx, 1280., 760.);
    app.update(cx, |app, cx| {
        app.api = api;
        app.boot = super::BootState::Starting;
        app.start_boot(cx);
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(40);
    while app.read_with(cx, |app, _| app.boot == super::BootState::Starting)
        && std::time::Instant::now() < deadline
    {
        cx.run_until_parked();
        std::thread::sleep(std::time::Duration::from_millis(15));
    }
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        let state = app.read(cx);
        assert_eq!(
            state.boot,
            super::BootState::Ready,
            "{:?}",
            state.boot_error
        );
        assert!(state.data.settings.is_some() && state.data.server.is_some());
        assert!(state.send_blocker().is_some());
        window.click("first-use-setup", cx);
        assert_eq!(app.read(cx).panel, super::Panel::Settings);
        window.click("toggle-library", cx);
        window.click("library-search", cx);
        window.input("native smoke", cx);
        assert_eq!(window.find("library-search").value(), Some("native smoke"));
        window.press("enter", cx);
    })
    .unwrap();
    cx.run_until_parked();
    assert_eq!(app.read_with(cx, |app, _| app.panel), super::Panel::Search);
    let end = std::time::Instant::now() + std::time::Duration::from_secs(4);
    while app.read_with(cx, |app, _| app.research.keyword.loading)
        && std::time::Instant::now() < end
    {
        cx.run_until_parked();
        std::thread::sleep(std::time::Duration::from_millis(15));
    }
    app.read_with(cx, |app, _| {
        assert!(!app.research.keyword.loading);
        assert!(
            app.research.keyword.error.is_none(),
            "{:?}",
            app.research.keyword.error
        );
    });
}

#[gpui_kit::test]
fn empty_install_shows_setup_and_keeps_grounded_send_disabled(cx: &mut TestAppContext) {
    let (handle, app) = workspace(cx, 1280., 780.);
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        assert!(window.try_find("first-use-setup").is_some());
        assert_eq!(window.find("send-query").disabled(), Some(true));
        app.update(cx, |app, cx| {
            app.data.models.active_model = Some("test model".into());
            app.model_status = super::ModelStatus::Connected;
            app.research.scope = super::Scope::Chat;
            cx.notify();
        });
        window.render_frame(cx);
        assert!(!window.find("send-query").disabled().unwrap_or(false));
        assert!(app.read(cx).send_blocker().is_none());
    })
    .unwrap();
}

#[gpui_kit::test]
fn library_virtualizes_rows_and_selection_scopes_the_next_question(cx: &mut TestAppContext) {
    let (window, app) = workspace(cx, 1720., 900.);
    cx.update_window(window.into(), |_, window, cx| {
        app.update(cx, |app, cx| {
            app.data.documents = (0..2000)
                .map(|i| super::Document {
                    id: i.to_string(),
                    name: format!("Study {i}"),
                    status: "ready".into(),
                    chunks: 3,
                    ..Default::default()
                })
                .collect();
            app.invalidate_document_views();
            cx.notify();
        });
        window.render_frame(cx);
        assert!(window.try_find("select-0").is_some());
        assert!(window.try_find("select-1999").is_none());
        window.click("select-0", cx);
        assert_eq!(app.read(cx).research.scope, super::Scope::Selected);
        window.click("clear-selection", cx);
        assert!(app
            .read(cx)
            .research
            .document_ids(&app.read(cx).data)
            .is_err());
    })
    .unwrap();
}

#[gpui_kit::test]
fn private_chat_discards_its_prompt_and_restores_saved_drafts(cx: &mut TestAppContext) {
    let (window, app) = workspace(cx, 1450., 850.);
    app.update(cx, |app, cx| {
        app.selected_conversation = Some("saved".into());
        app.set_input_text(super::InputTarget::Composer, "public draft", cx);
    });
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        assert_eq!(
            app.read(cx).input_text(super::InputTarget::Composer, cx),
            "public draft"
        );
        window.click("private-chat", cx);
        assert!(app.read(cx).research.private);
    })
    .unwrap();
    app.update(cx, |app, cx| {
        assert_eq!(app.input_text(super::InputTarget::Composer, cx), "");
        app.set_input_text(super::InputTarget::Composer, "private draft", cx);
    });
    app.update(cx, |app, cx| {
        assert_eq!(
            app.input_text(super::InputTarget::Composer, cx),
            "private draft"
        );
        app.switch_chat(Some("saved".into()), false, cx);
    });
    app.update(cx, |app, cx| {
        assert_eq!(
            app.input_text(super::InputTarget::Composer, cx),
            "public draft"
        );
        assert!(app.history.drafts.is_empty());
    });
}

#[gpui_kit::test]
fn narrow_viewport_keeps_drawers_reachable_and_shortcuts_work(cx: &mut TestAppContext) {
    let (window, app) = workspace(cx, 760., 540.);
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        assert!(window.try_find("close-library").is_none());
        assert!(window.try_find("close-details").is_none());
        window.click("toggle-library", cx);
        assert!(window.try_find("library-search").is_some());
        window.click("library-search", cx);
        window.press("escape", cx);
        assert!(!app.read(cx).left_open);
        window.click("toggle-details", cx);
        assert!(window.try_find("private-chat").is_some());
        window.click("close-details", cx);
        app.read(cx)
            .inputs
            .composer
            .read(cx)
            .focus_handle(cx)
            .focus(window, cx);
        window.press("ctrl-k", cx);
        assert!(app.read(cx).left_open);
        assert!(!app.read(cx).right_open);
    })
    .unwrap();
}

#[gpui_kit::test]
fn citation_click_opens_the_exact_answer_and_keyboard_advances_evidence(cx: &mut TestAppContext) {
    let (window, app) = workspace(cx, 1460., 900.);
    app.update(cx, |app, cx| {
        app.messages = vec![super::ChatMessage::from(&crate::api::StoredMessage {
            id: "answer".into(),
            role: "assistant".into(),
            content: "Evidence [[src:S2]]".into(),
            sources: vec![
                super::SourceChunk {
                    doc_name: "First".into(),
                    source_id: Some("S1".into()),
                    snippet: "one".into(),
                    ..Default::default()
                },
                super::SourceChunk {
                    doc_name: "Second".into(),
                    source_id: Some("S2".into()),
                    snippet: "two".into(),
                    ..Default::default()
                },
            ],
            ..Default::default()
        })];
        cx.notify();
    });
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        window.click("answer-0-0-1", cx);
        assert_eq!(app.read(cx).panel, super::Panel::Sources);
        assert_eq!(app.read(cx).selected_answer_id.as_deref(), Some("answer"));
        assert!(window.try_find("source-0").is_some());
        assert!(window.try_find("source-1").is_none());
        app.read(cx).focus_handle(cx).focus(window, cx);
        window.press("alt-right", cx);
        assert!(window.try_find("source-1").is_some());
        window.click("back-to-answer", cx);
        assert!(!app.read(cx).right_open);
    })
    .unwrap();
}

#[gpui_kit::test]
fn long_history_only_parses_visible_markdown(cx: &mut TestAppContext) {
    let (window, app) = workspace(cx, 1460., 900.);
    app.update(cx, |app, cx| {
        app.messages = (0..1000)
            .map(|i| {
                super::ChatMessage::from(&crate::api::StoredMessage {
                    id: format!("msg-{i}"),
                    role: "assistant".into(),
                    content: "A **saved** answer".into(),
                    ..Default::default()
                })
            })
            .collect();
        cx.notify();
    });
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        let count = app
            .read(cx)
            .messages
            .iter()
            .filter(|m| m.markdown.get().is_some())
            .count();
        assert!((1..50).contains(&count), "parsed {count} rows");
        assert!(app.read(cx).messages[999].markdown.get().is_some());
        assert!(app.read(cx).messages[0].markdown.get().is_none());
        assert!(window.try_find("message-copy-999").is_some());
    })
    .unwrap();
}

struct Form {
    first: Entity<InputState>,
    second: Entity<InputState>,
    composer: Entity<TextareaState>,
    submits: usize,
}

impl Render for Form {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .child(Input::new(&self.first).id("first"))
            .child(Input::new(&self.second).id("second"))
            .child(div().id("composer").child(Textarea::new(&self.composer)))
            .on_action(
                cx.listener(|_, _: &FocusNext, window, cx| traverse_form_focus(window, cx, false)),
            )
            .on_action(
                cx.listener(|_, _: &FocusPrevious, window, cx| {
                    traverse_form_focus(window, cx, true)
                }),
            )
            .on_action(cx.listener(|this, _: &Submit, _, _| this.submits += 1))
    }
}

fn form(cx: &mut TestAppContext) -> WindowHandle<Form> {
    cx.update(gpui_kit::init);
    cx.update(bind_form_keys);
    cx.add_window(|window, cx| Form {
        first: cx.new(|cx| InputState::new(window, cx)),
        second: cx.new(|cx| InputState::new(window, cx)),
        composer: cx.new(|cx| TextareaState::new(window, cx).auto_grow(1, 5)),
        submits: 0,
    })
}

#[gpui_kit::test]
fn cephalon_palette_reaches_kit_button_tokens(cx: &mut TestAppContext) {
    cx.update(gpui_kit::init);
    cx.update(super::theme::apply_to_kit);
    cx.update(|cx| {
        let theme = Theme::global(cx);
        assert_eq!(theme.tokens.button_primary.color, theme.button_primary);
        assert_eq!(
            theme.tokens.button_primary.color,
            super::theme::orange().into()
        );
    });
}

#[gpui_kit::test]
fn kit_input_keeps_unicode_in_one_editor(cx: &mut TestAppContext) {
    let handle = form(cx);
    cx.update_window(handle.into(), |_, window, cx| {
        window.click("first", cx);
        window.input("A🦀中文", cx);
        window.click("second", cx);
        window.input("é", cx);
        assert_eq!(window.find("first").value(), Some("A🦀中文"));
        assert_eq!(window.find("second").value(), Some("é"));
    })
    .unwrap();
}

#[gpui_kit::test]
fn cut_without_selection_keeps_form_value(cx: &mut TestAppContext) {
    let handle = form(cx);
    cx.update_window(handle.into(), |_, window, cx| {
        window.click("first", cx);
        window.input("keep this line", cx);
        window.press("ctrl-x", cx);
        assert_eq!(window.find("first").value(), Some("keep this line"));
    })
    .unwrap();
}

#[gpui_kit::test]
fn form_tab_traversal_and_submission(cx: &mut TestAppContext) {
    let handle = form(cx);
    let composer = handle
        .update(cx, |form, _, _| form.composer.clone())
        .unwrap();
    cx.update_window(handle.into(), |_, window, cx| {
        window.click("first", cx);
        window.press("tab", cx);
        assert_eq!(window.find("second").focused(), Some(true));
        window.press("shift-tab", cx);
        assert_eq!(window.find("first").focused(), Some(true));
        composer.read(cx).focus_handle(cx).focus(window, cx);
        window.input("line one", cx);
        window.press("ctrl-enter", cx);
    })
    .unwrap();
    handle
        .update(cx, |form, _, cx| {
            assert_eq!(form.composer.read(cx).value(), "line one");
            assert_eq!(form.submits, 1);
        })
        .unwrap();
}
