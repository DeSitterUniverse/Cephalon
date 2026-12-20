//! Workflows crossing multiple panels and failure states.
use super::*;
use crate::ui::{ChatMessage, Conversation, InputTarget, Panel};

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
        assert!(app.recover_draft.is_none());
        app.set_input_text(InputTarget::Composer, "temporary", cx);
    });
    app.update(cx, |app, cx| {
        app.switch_chat(Some("original".into()), false, cx)
    });
    app.update(cx, |app, cx| {
        assert_eq!(app.input_text(InputTarget::Composer, cx), "next");
        assert_eq!(app.recover_draft.as_deref(), Some("first "));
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
    for (width, height, scale) in [
        (760., 540., 1.),
        (970., 540., 1.25),
        (1330., 720., 1.5),
        (1660., 960., 2.),
    ] {
        let (handle, app) = workspace(cx, width, height);
        app.update(cx, |app, cx| {
            app.reading_size = 24.;
            app.research.advanced = true;
            app.history.list_failed = true;
            app.history.load_failed = true;
            app.recover_draft = Some("earlier".into());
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
    }
}
