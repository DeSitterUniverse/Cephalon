use super::*;
use crate::ui::kit_input_tests::{serve_json_requests, wait_for_button, workspace};
use gpui_kit::test::TestWindowExt;
use gpui_kit::TestAppContext;

fn page(id: &str, updated_at: i64, has_more: bool) -> ConversationTitles {
    ConversationTitles {
        conversations: vec![Conversation {
            id: id.into(),
            title: format!("Chat {id}"),
            updated_at,
            ..Default::default()
        }],
        has_more,
    }
}

#[gpui_kit::test]
fn older_titles_retry_and_extend_a_unicode_filter_in_both_chat_lists(cx: &mut TestAppContext) {
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    server.set_nonblocking(true).unwrap();
    cx.executor().allow_parking();
    let (window, app) = workspace(cx, 1440., 800.);
    app.update(cx, |app, cx| {
        app.api = ApiClient::new(format!("http://{}", server.local_addr().unwrap()));
        app.replace_title_page(page("a+b/é", 10, true));
        cx.notify();
    });
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        window.click("chat-filter", cx);
        window.input("ÉTUDE", cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        assert!(window.try_find("history-a+b/é").is_none());
        window.click("load-older-chats", cx);
        assert!(app.read(cx).history.titles_loading);
    })
    .unwrap();
    let route = "GET /conversations?before_updated_at=10&before_id=a%2Bb%2F%C3%A9";
    serve_json_requests(
        cx,
        &server,
        [(route, "503 Unavailable", &json!({"detail":"Offline"}))],
    );
    wait_for_button(cx, window, "retry-older-chats");
    cx.update_window(window.into(), |_, window, cx| {
        assert_eq!(app.read(cx).data.conversations.len(), 1);
        window.click("retry-older-chats", cx);
    })
    .unwrap();
    let older = json!({
        "conversations": [
            {"id":"a+b/é", "title":"Overlap", "updated_at":10},
            {"id":"study", "title":"Étude thermique", "updated_at":8},
            {"id":"study", "title":"Repeated", "updated_at":8}
        ], "has_more":false
    });
    serve_json_requests(cx, &server, [(route, "200 OK", &older)]);
    wait_for_button(cx, window, "history-study");
    cx.update_window(window.into(), |_, window, cx| {
        let chats = &app.read(cx).data.conversations;
        assert_eq!(chats.len(), 2);
        assert_eq!(chats[0].title, "Chat a+b/é");
        assert_eq!(chats[1].title, "Étude thermique");
        assert!(window.try_find("load-older-chats").is_none());
        assert_eq!(window.find("chat-filter").value(), Some("ÉTUDE"));
        window.click("toggle-archive", cx);
    })
    .unwrap();
    let archive = json!({
        "conversations":[{"id":"b", "title":"Archived chat", "updated_at":4}], "has_more":true
    });
    serve_json_requests(
        cx,
        &server,
        [("GET /conversations?archived=true", "200 OK", &archive)],
    );
    wait_for_button(cx, window, "history-b");
    cx.update_window(window.into(), |_, window, cx| {
        assert!(window.try_find("history-study").is_none());
        window.click("load-older-chats", cx);
    })
    .unwrap();
    let older_archive = json!({
        "conversations":[{"id":"a", "title":"Older archive", "updated_at":4}], "has_more":false
    });
    serve_json_requests(
        cx,
        &server,
        [(
            "GET /conversations?archived=true&before_updated_at=4&before_id=b",
            "200 OK",
            &older_archive,
        )],
    );
    wait_for_button(cx, window, "history-a");
    cx.update_window(window.into(), |_, window, cx| {
        assert!(window.try_find("archive-a").is_some());
        assert!(window.try_find("load-older-chats").is_none());
        assert_eq!(app.read(cx).data.conversations.len(), 2);
    })
    .unwrap();
}

#[gpui_kit::test]
fn a_stale_page_cannot_mix_active_and_archived_chats_or_advance_a_refreshed_cursor(
    cx: &mut TestAppContext,
) {
    let (_, app) = workspace(cx, 1440., 800.);
    app.update(cx, |app, _| {
        app.replace_title_page(page("current", 10, true));
        app.history.titles_loading = true;
        app.conversations_refresh_generation = 4;
        app.finish_older_chats(3, false, Ok(page("old", 9, true)));
        app.finish_older_chats(4, true, Ok(page("archived", 8, true)));
        assert_eq!(app.data.conversations.len(), 1);
        assert!(app.history.titles_loading);
        app.finish_older_chats(4, false, Ok(page("current", 10, true)));
        assert!(app.history.older_failed);
        assert_eq!(app.history.title_before, Some((10, "current".into())));
        assert!(!app.history.titles_loading);
        app.finish_older_chats(4, false, Ok(page("alpha", 10, true)));
        assert!(!app.history.older_failed);
        assert_eq!(app.history.title_before, Some((10, "alpha".into())));
        app.replace_title_page(ConversationTitles {
            conversations: Vec::new(),
            has_more: true,
        });
        assert!(app.history.list_failed);
        assert_eq!(app.history.title_before, None);
    });
}
