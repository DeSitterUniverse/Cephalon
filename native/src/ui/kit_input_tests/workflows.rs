//! Workflows crossing multiple panels and failure states.
use super::*;
use crate::ui::{ChatMessage, Conversation, InputTarget, Panel};
use serde_json::json;
use std::net::TcpListener;

// Opening Settings and applying the startup snapshot perform background
// requests. Answer them locally and let GPUI accept wakes from the I/O pool.
fn local_service(cx: &mut TestAppContext) -> (TcpListener, crate::api::ApiClient) {
    cx.executor().allow_parking();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let api = crate::api::ApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
    (listener, api)
}

#[gpui_kit::test]
fn long_chat_history_only_mounts_visible_rows_and_filters_unicode_titles(cx: &mut TestAppContext) {
    let (handle, app) = workspace(cx, 1440., 800.);
    app.update(cx, |app, cx| {
        app.data.conversations = (0..5000)
            .map(|index| Conversation {
                id: index.to_string(),
                title: if index == 4999 {
                    "Étude thermique".into()
                } else {
                    format!("Session {index}")
                },
                ..Default::default()
            })
            .collect();
        cx.notify();
    });
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        assert!(window.try_find("history-0").is_some());
        assert!(window.try_find("history-4999").is_none());
        window.click("chat-filter", cx);
        window.input("ÉTUDE", cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        assert!(window.try_find("history-4999").is_some());
        assert!(window.try_find("history-0").is_none());
    })
    .unwrap();
}

#[gpui_kit::test]
fn changing_chat_during_stream_preserves_both_buffers_without_private_leakage(
    cx: &mut TestAppContext,
) {
    let (_, app) = workspace(cx, 1100., 720.);
    app.update(cx, |app, cx| {
        app.selected_conversation = Some("original".into());
        app.interrupted_drafts.push_back("oldest".into());
        app.pending_turn = Some(crate::ui::session::PendingTurn::new(
            "first".into(),
            "first ".into(),
        ));
        app.is_typing = true;
        app.set_input_text(InputTarget::Composer, "next", cx);
    });
    app.update(cx, |app, cx| app.switch_chat(None, true, cx));
    app.update(cx, |app, cx| {
        assert!(!app.is_typing);
        assert_eq!(app.input_text(InputTarget::Composer, cx), "");
        assert!(app.interrupted_drafts.is_empty());
        app.set_input_text(InputTarget::Composer, "temporary", cx);
    });
    app.update(cx, |app, cx| {
        app.switch_chat(Some("original".into()), false, cx)
    });
    app.update(cx, |app, cx| {
        assert_eq!(app.input_text(InputTarget::Composer, cx), "next");
        assert_eq!(app.interrupted_drafts, ["first ", "oldest"]);
        assert!(app.history.drafts.is_empty());
    });
}

#[gpui_kit::test]
fn failed_chat_and_history_fetch_leave_independent_retries_and_keep_the_draft(
    cx: &mut TestAppContext,
) {
    let (handle, app) = workspace(cx, 1170., 720.);
    app.update(cx, |app, cx| {
        app.selected_conversation = Some("saved".into());
        app.history.list_failed = true;
        app.history.load_failed = true;
        app.set_input_text(InputTarget::Composer, "still here", cx);
        cx.notify();
    });
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        assert!(window.find("retry-chat-list").visible());
        assert!(window.find("retry-chat").visible());
        assert_eq!(window.find("send-query").disabled(), Some(true));
        assert_eq!(
            app.read(cx).input_text(InputTarget::Composer, cx),
            "still here"
        );
    })
    .unwrap();
}

#[gpui_kit::test]
fn unavailable_references_do_not_link_to_other_answers(cx: &mut TestAppContext) {
    let (handle, app) = workspace(cx, 1240., 800.);
    app.update(cx, |app, cx| {
        app.messages = vec![ChatMessage::from(&crate::api::StoredMessage {
            role: "assistant".into(),
            id: "answer".into(),
            content: "Result [[src:S9]]".into(),
            meta: Some(serde_json::json!({"support":{"claim_validation":{"claims":[
                {"text":"Result","entailment_status":"entailed","source_ids":["S9"]}
            ]}}})),
            ..Default::default()
        })];
        app.choose_panel(Panel::Support, cx);
    });
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        assert_eq!(
            app.read(cx).messages[0].support_summary().as_deref(),
            Some("0/1 supported")
        );
        assert!(window.try_find("claim-0-S9").is_none());
    })
    .unwrap();
}

#[gpui_kit::test]
fn main_controls_stay_on_screen_at_layout_and_scale_boundaries(cx: &mut TestAppContext) {
    let (listener, api) = local_service(cx);
    for (width, height, scale) in [
        (760., 540., 1.),
        (970., 540., 1.25),
        (1330., 720., 1.5),
        (1660., 960., 2.),
    ] {
        let (handle, app) = workspace(cx, width, height);
        app.update(cx, |app, cx| {
            app.api = api.clone();
            app.reading_size = 24.;
            app.research.advanced = true;
            app.history.list_failed = true;
            app.history.load_failed = true;
            app.interrupted_drafts.push_back("earlier".into());
            cx.notify();
        });
        cx.update_window(handle.into(), |_, window, cx| {
            window.set_scale_factor(scale);
            window.render_frame(cx);
            for id in [
                "nav-chats",
                "nav-report",
                "nav-settings",
                "nav-tools",
                "send-query",
                "advanced-search",
            ] {
                assert!(window.find(id).visible(), "{id} at {width} / {scale}x");
            }
            window.click("nav-settings", cx);
            window.click("settings-workspace", cx);
            assert!(window.find("theme-graphite").visible());
            window.click("settings-advanced", cx);
            assert!(window.find("toggle-evidence_required").visible());
            window.click("settings-index", cx);
            assert!(window.find("refresh-runtimes").visible());
        })
        .unwrap();
        serve_json_requests(
            cx,
            &listener,
            [
                ("GET /models/status", "200 OK", &json!({})),
                ("GET /reindex/progress", "200 OK", &json!({})),
            ],
        );
    }
}

#[gpui_kit::test]
fn initial_list_failures_are_recoverable_on_wide_and_narrow_windows(cx: &mut TestAppContext) {
    let (listener, api) = local_service(cx);
    for width in [1440., 760.] {
        let (handle, app) = workspace(cx, width, 760.);
        app.update(cx, |app, cx| {
            app.api = api.clone();
            let error = crate::api::ApiError {
                status: Some(503),
                message: "Unavailable".into(),
            };
            app.apply_snapshot(
                crate::ui::Snapshot {
                    health: Default::default(),
                    models: Default::default(),
                    documents: Err(error.clone()),
                    titles: Err(error),
                    settings: Some(Default::default()),
                    server: None,
                    retrieval: None,
                    conversation: None,
                },
                cx,
            );
            cx.notify();
        });
        cx.update_window(handle.into(), |_, window, cx| {
            window.render_frame(cx);
            assert!(window.find("first-use-retry").visible());
            assert!(window.try_find("first-use-import").is_none());
            if width > 1000. {
                assert!(window.find("retry-library").visible());
                assert!(window.find("retry-chat-list").visible());
            } else {
                assert!(window.find("welcome-retry-chats").visible());
            }
        })
        .unwrap();
        serve_json_requests(
            cx,
            &listener,
            [("GET /jobs", "200 OK", &json!({"jobs":[]}))],
        );
    }
}

#[gpui_kit::test]
fn tab_and_pan_reach_a_citation_in_the_last_table_column(cx: &mut TestAppContext) {
    let (handle, app) = workspace(cx, 1250., 790.);
    app.update(cx, |app, cx| {
        app.messages = vec![ChatMessage::from(&crate::api::StoredMessage {
            role: "assistant".into(),
            id: "answer".into(),
            content: "| A | B | C | D | E | F | G | H | I |\n|---|---|---|---|---|---|---|---|---|\n| 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | [[src:S9]] |".into(),
            sources: vec![crate::ui::SourceChunk { doc_name:"Nine".into(), source_id:Some("S9".into()), ..Default::default() }],
            ..Default::default()
        })];
        cx.notify();
    });
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        let scroll = "answer-0-0-table-scroll";
        let citation = "answer-0-0-row-1-cell-8-0";
        assert!(window.find(scroll).visible());
        app.read(cx).focus_handle(cx).focus(window, cx);
        for _ in 0..80 {
            window.press("tab", cx);
            if window.find(scroll).focused() == Some(true) {
                break;
            }
        }
        assert_eq!(window.find(scroll).focused(), Some(true));
        let start = window.find(citation).bounds().left();
        assert!(!window.find(citation).visible());
        window.press("right", cx);
        assert!(window.find(citation).bounds().left() < start);
        window.press("end", cx);
        assert!(window.find(citation).visible());
        window.press("home", cx);
        assert_eq!(window.find(citation).bounds().left(), start);
    })
    .unwrap();
}

#[gpui_kit::test]
fn code_and_equations_pan_without_resizing_the_chat(cx: &mut TestAppContext) {
    let (handle, app) = workspace(cx, 1240., 800.);
    app.update(cx, |app, cx| {
        let line = "x".repeat(250);
        app.messages = vec![ChatMessage::from(&crate::api::StoredMessage {
            role: "assistant".into(),
            id: "wide".into(),
            content: format!("~~~\n{line}\n~~~\n\n$${line}$$"),
            ..Default::default()
        })];
        cx.notify();
    });
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        for block in [
            "answer-0-0-horizontal-scroll",
            "answer-0-1-0-equation-scroll",
        ] {
            let bounds = window.find(block).bounds();
            let content = window.within(block).find("wide-content").bounds();
            assert!(content.size.width > bounds.size.width, "{block}");
            window.click(block, cx);
            window.press("end", cx);
            let end = window.within(block).find("wide-content").bounds();
            assert!(end.left() < content.left(), "{block}");
            assert!(end.right() <= bounds.right() + gpui_kit::px(1.), "{block}");
            assert_eq!(window.find(block).bounds(), bounds);
        }
    })
    .unwrap();
}
