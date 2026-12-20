mod workflows;

use super::{bind_form_keys, traverse_form_focus, FocusNext, FocusPrevious, Submit};
use gpui_kit::component::input::{Input, InputState, Textarea, TextareaState};
use gpui_kit::component::{theme::Theme, Root};
use gpui_kit::prelude::*;
use gpui_kit::test::TestWindowExt;
use gpui_kit::{div, AppContext, Context, Entity, Focusable, TestAppContext, Window, WindowHandle};

pub(super) fn workspace(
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
    // A disposable profile may opt in to exercising a real preference change.
    // The regular external-backend smoke check remains entirely read-only.
    if std::env::var("CEPHALON_SMOKE_RESET_MODEL").as_deref() == Ok("1") {
        cx.update_window(window.into(), |_, window, cx| {
            window.render_frame(cx);
            assert!(!app.read(cx).managed_chat());
            window.click("nav-settings", cx);
            window.click("choose-qwen", cx);
            window.click("restore-qwen", cx);
        })
        .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while app.read_with(cx, |app, _| !app.local_model_missing())
            && std::time::Instant::now() < deadline
        {
            cx.run_until_parked();
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
        cx.update_window(window.into(), |_, window, cx| {
            window.render_frame(cx);
            let state = app.read(cx);
            let server = state.api.server_settings().unwrap();
            assert!(server.managed && !server.allow_remote);
            assert_eq!(server.model_name, super::chat_model::QWEN_NAME);
            assert_eq!(server.context_tokens, Some(8192));
            assert!(state.local_model_missing());
            assert!(state.data.models.active_model.is_none());
            assert!(window.try_find("copy-model-command").is_some());
            assert!(window.try_find("server-url").is_none());
        })
        .unwrap();
    }
}

#[gpui_kit::test]
fn qwen_setup_is_explicit_and_external_servers_are_opt_in(cx: &mut TestAppContext) {
    let (window, app) = workspace(cx, 1440., 900.);
    app.update(cx,|app,cx|{
        app.data.server=Some(serde_json::from_value(serde_json::json!({
            "managed":true,"model_name":"Qwen3.5 4B Q5_K_M","server_url":"http://127.0.0.1:8080","context_tokens":8192
        })).unwrap());
        app.data.models.llama_backend=Some(serde_json::from_value(serde_json::json!({
            "managed":true,"server_status":"missing","model_installed":false,"runtime_installed":false,
        })).unwrap());
        app.model_status=super::ModelStatus::Offline;
        app.panel=super::Panel::Settings;
        cx.notify();
    });
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        assert_eq!(app.read(cx).model_action_label(), "Set up Qwen");
        assert!(window.try_find("copy-model-command").is_some());
        assert!(window.try_find("load-model").is_none());
        assert!(window.try_find("stop-local-model").is_none());
        assert!(window.try_find("server-url").is_none());
        window.click("choose-external", cx);
        assert!(window.try_find("server-url").is_some());
        assert!(
            app.read(cx).managed_chat(),
            "editing an endpoint must not commit the choice"
        );
        window.click("choose-qwen", cx);
        app.update(cx, |app, cx| {
            let backend = app.data.models.llama_backend.as_mut().unwrap();
            backend.model_installed = Some(true);
            backend.runtime_installed = Some(true);
            backend.server_status = Some("stopped".into());
            cx.notify();
        });
        window.render_frame(cx);
        assert_eq!(app.read(cx).model_action_label(), "Start Qwen");
        assert!(window.try_find("load-model").is_some());
        assert!(window.try_find("stop-local-model").is_none());
        assert!(window.try_find("copy-model-command").is_none());
        assert!(app.read(cx).data.models.active_model.is_none());
        window.click("qwen-vision", cx);
        assert!(window.try_find("apply-qwen-vision").is_some());
        assert!(window.try_find("load-model").is_none());
        assert_eq!(app.read(cx).local_model(), crate::api::ManagedModel::Qwen);
        window.click("qwen-vision", cx);
        assert!(window.try_find("apply-qwen-vision").is_none());
        assert!(window.try_find("load-model").is_some());
        app.update(cx, |app, cx| {
            app.data.server.as_mut().unwrap().managed = false;
            app.data.models.llama_backend = None;
            cx.notify();
        });
        window.render_frame(cx);
        assert_eq!(app.read(cx).model_action_label(), "Connect");
        assert!(window.try_find("restore-qwen").is_some());
        assert!(!app.read(cx).managed_chat());
        app.update(cx, |app, cx| {
            app.data.models.active_model = Some("External".into());
            app.data.models.llama_backend = Some(super::LlamaBackendStatus {
                managed: Some(false),
                server_status: Some("ok".into()),
                ..Default::default()
            });
            app.model_status = super::ModelStatus::Connected;
            cx.notify();
        });
        window.render_frame(cx);
        assert!(window.try_find("stop-local-model").is_none());
        window.click("choose-external", cx);
        assert!(window.try_find("stop-local-model").is_none());
    })
    .unwrap();
}

#[gpui_kit::test]
fn astabrief_switch_requires_an_explicit_local_selection(cx: &mut TestAppContext) {
    use crate::api::ManagedModel;
    use serde_json::json;
    use std::{io::Write, net::TcpListener};

    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    server.set_nonblocking(true).unwrap();
    cx.executor().allow_parking();
    let (handle, app) = workspace(cx, 1440., 960.);
    app.update(cx, |app, cx| {
        app.api = super::ApiClient::new(format!("http://{}", server.local_addr().unwrap()));
        app.data.server = Some(super::LlamaServerSettings {
            managed: true,
            ..Default::default()
        });
        app.panel = super::Panel::Settings;
        app.right_open = true;
        cx.notify();
    });
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        window.click("choose-astabrief", cx);
        assert_eq!(app.read(cx).local_model(), ManagedModel::Qwen);
        assert!(server.accept().is_err());
        assert!(window.try_find("load-model").is_none());
        window.click("use-astabrief", cx);
    })
    .unwrap();
    let (mut stream, request, body) = loopback_request(cx, &server);
    assert_eq!(request, "PUT /models/server");
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
        json!({"managed":true, "managed_model":"astabrief"})
    );
    let saved = json!({"managed":true, "managed_model":"astabrief", "context_tokens":8192,
        "model_name":"AstaBrief 8B Q4_K_M"});
    let response = saved.to_string();
    write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}", response.len()).unwrap();
    let missing = json!({"llama_backend":{"managed":true, "managed_model":"astabrief",
        "server_status":"missing", "model_installed":false, "runtime_installed":true}});
    serve_json_requests(
        cx,
        &server,
        [
            ("GET /health", "200 OK", &missing),
            ("GET /models", "200 OK", &missing),
            ("GET /models/server", "200 OK", &saved),
        ],
    );
    wait_for_button(cx, handle, "copy-model-command");
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        assert_eq!(app.read(cx).model_action_label(), "Set up AstaBrief");
        assert!(window.try_find("copy-model-command").is_some());
        assert!(window.try_find("load-model").is_none());
        window.click("choose-qwen", cx);
        assert!(window.try_find("restore-qwen").is_some());
        assert_eq!(app.read(cx).local_model(), ManagedModel::AstaBrief);
        assert!(server.accept().is_err());
    })
    .unwrap();
}

#[gpui_kit::test]
fn cloud_key_is_masked_and_scoped_to_the_confirmation(cx: &mut TestAppContext) {
    use gpui_kit::component::WindowExt;
    cx.update(|cx| cx.set_reduce_motion(true));
    let (window, app) = workspace(cx, 1360., 940.);
    app.update(cx, |app, cx| {
        app.data.server = Some(super::LlamaServerSettings {
            managed: true,
            ..Default::default()
        });
        app.panel = super::Panel::Settings;
        app.right_open = true;
        cx.notify();
    });
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        window.click("choose-cloud", cx);
    })
    .unwrap();
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        assert_eq!(window.find("model-name").value(), Some("gpt-6.1-terra"));
        assert!(window.try_find("server-url").is_none());
        window.click("preset-sol", cx);
    })
    .unwrap();
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        assert_eq!(window.find("model-name").value(), Some("gpt-6.2-sol"));
        window.click("review-cloud", cx);
        assert!(window.has_active_dialog(cx));
        window.click("cloud-key", cx);
        window.input("sk-only-in-this-dialog", cx);
        assert_eq!(
            window.find("cloud-key").role(),
            Some(gpui_kit::Role::PasswordInput)
        );
        assert_eq!(window.find("cloud-key").value(), None);
        window.within("dialog").click("cancel", cx);
        assert!(!window.has_active_dialog(cx));
        assert!(app.read(cx).managed_chat());

        window.click("choose-compatible", cx);
    })
    .unwrap();
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        window.click("server-url", cx);
        window.input("http://example.org/v1", cx);
        window.click("model-name", cx);
        window.input("my-model", cx);
        window.click("review-cloud", cx);
        assert!(!window.has_active_dialog(cx), "insecure endpoint");
        window.click("choose-openai", cx);
    })
    .unwrap();
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        window.click("review-cloud", cx);
        window.within("dialog").click("ok", cx);
        assert!(window.has_active_dialog(cx), "cancelled key must be gone");
        assert!(!app.read(cx).chat_model.busy());
        window.within("dialog").click("cancel", cx);
        window.click("choose-external", cx);
    })
    .unwrap();
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        assert_eq!(window.find("model-name").value(), Some(""));
        assert_eq!(
            window.find("server-url").value(),
            Some("http://127.0.0.1:8080")
        );
    })
    .unwrap();
}

pub(super) fn loopback_request(
    cx: &mut TestAppContext,
    server: &std::net::TcpListener,
) -> (std::net::TcpStream, String, Vec<u8>) {
    use std::io::{BufRead, BufReader, Read};
    use std::time::{Duration, Instant};

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        cx.run_until_parked();
        assert!(Instant::now() < deadline, "Timed out waiting for a request");
        let (stream, _) = match server.accept() {
            Ok(connection) => connection,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(5));
                continue;
            }
            Err(e) => panic!("{e}"),
        };
        // Accepted sockets can inherit the listener's nonblocking mode on Windows.
        stream.set_nonblocking(false).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut reader = BufReader::new(&stream);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let route = line
            .split_whitespace()
            .take(2)
            .collect::<Vec<_>>()
            .join(" ");
        let mut authorized = false;
        let mut size = 0;
        for header in reader.by_ref().lines() {
            let header = header.unwrap().to_lowercase();
            if header.is_empty() {
                break;
            }
            authorized |= header.starts_with("authorization: bearer ");
            if let Some(n) = header.strip_prefix("content-length:") {
                size = n.trim().parse().unwrap();
            }
        }
        assert!(authorized);
        assert!(size < 4096);
        let mut body = vec![0; size];
        reader.read_exact(&mut body).unwrap();
        return (stream, route, body);
    }
}

pub(super) fn serve_json_requests<const N: usize>(
    cx: &mut TestAppContext,
    server: &std::net::TcpListener,
    replies: [(&str, &str, &serde_json::Value); N],
) {
    use std::io::Write;
    let mut replies = std::collections::HashMap::from(
        replies.map(|(route, status, value)| (route, (status, value))),
    );
    while !replies.is_empty() {
        let (mut stream, route, request) = loopback_request(cx, server);
        if route == "POST /models/unload" {
            assert!(request.is_empty());
        }
        let (status, body) = replies
            .remove(route.as_str())
            .unwrap_or_else(|| panic!("Unexpected {route}"));
        let body = body.to_string();
        write!(stream, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
    }
}

#[gpui_kit::test]
fn a_live_destination_change_blocks_send_until_settings_agree(cx: &mut TestAppContext) {
    let (_, app) = workspace(cx, 760., 540.);
    app.update(cx, |app, _| {
        app.data.server = Some(super::LlamaServerSettings {
            server_url: "https://original.example/v1".into(),
            allow_remote: true,
            ..Default::default()
        });
        app.data.models.active_model = Some("test-model".into());
        app.model_status = super::ModelStatus::Connected;
        app.research.scope = super::Scope::Chat;
        app.data.models.llama_backend = Some(super::LlamaBackendStatus {
            server_url: Some("https://replacement.example/v1".into()),
            ..Default::default()
        });
        assert_eq!(
            app.remote_destination().as_deref(),
            Some("replacement.example")
        );
        assert!(app.send_blocker().unwrap().contains("remote server"));
        app.data.server.as_mut().unwrap().server_url = "https://replacement.example/v1".into();
        assert_eq!(app.send_blocker(), None);
    });
}

#[gpui_kit::test]
fn cloud_model_uses_one_session_key_and_reset_stays_local(cx: &mut TestAppContext) {
    use serde_json::json;
    use std::{io::Write, net::TcpListener};

    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    server.set_nonblocking(true).unwrap();
    cx.executor().allow_parking();
    cx.update(|cx| cx.set_reduce_motion(true));
    let (handle, app) = workspace(cx, 1360., 940.);
    let saved = json!({
        "managed": false, "api_format": "openai", "server_url": "https://api.openai.com/v1",
        "model_name": "gpt-6.1-terra", "context_tokens": 32768, "allow_remote": true,
    });
    let local = json!({"managed":true, "model_name":super::chat_model::QWEN_NAME});
    let offline = json!({
        "llama_backend": {"managed":false, "provider":"openai", "api_key_set":true,
            "server_url":"https://api.openai.com/v1", "connection_status":"offline"}
    });
    let online = json!({
        "active_model":"gpt-6.1-terra", "active_context_tokens":32768,
        "llama_backend":{"managed":false, "provider":"openai", "api_key_set":true,
            "server_url":"https://api.openai.com/v1", "connection_status":"connected"}
    });
    app.update(cx, |app, cx| {
        app.api = super::ApiClient::new(format!("http://{}", server.local_addr().unwrap()));
        app.apply_server_settings(serde_json::from_value(saved.clone()).unwrap(), cx);
        app.data.models.llama_backend = Some(super::LlamaBackendStatus {
            api_key_set: Some(false),
            managed: Some(false),
            ..Default::default()
        });
        app.panel = super::Panel::Settings;
        app.right_open = true;
        app.research.scope = super::Scope::Chat;
        app.research.private = true;
        cx.notify();
    });
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        assert_eq!(app.read(cx).model_action_label(), "Add API key");
        assert!(app.read(cx).send_blocker().unwrap().contains("API key"));
        let notice = window.find("chat-destination");
        assert!(notice
            .label()
            .is_some_and(|s| s.contains("Private chat") && s.contains("api.openai.com")));
        assert!(window.try_find("load-model").is_none());
        window.click("review-cloud", cx);
        window.click("cloud-key", cx);
        window.input("test-credential", cx);
        assert!(server.accept().is_err(), "a key needs explicit consent");
        window.within("dialog").click("ok", cx);
        assert!(app.read(cx).chat_model.busy());
    })
    .unwrap();

    for (route, expected_body, reply, config, status) in [
        (
            "PUT /models/server",
            {
                let mut body = saved.clone();
                body["api_key"] = json!("test-credential");
                body
            },
            &saved,
            &saved,
            &offline,
        ),
        (
            "POST /models/load",
            json!({"model":""}),
            &online,
            &saved,
            &online,
        ),
        (
            "PUT /models/server",
            json!({"managed":true}),
            &local,
            &local,
            &json!({
                "llama_backend":{"managed":true,"server_status":"stopped","connection_status":"offline"}
            }),
        ),
    ] {
        let (mut stream, request, body) = loopback_request(cx, &server);
        assert_eq!(route, request);
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
            expected_body
        );
        let response = reply.to_string();
        write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}", response.len()).unwrap();
        serve_json_requests(
            cx,
            &server,
            [
                ("GET /health", "200 OK", status),
                ("GET /models", "200 OK", status),
                ("GET /models/server", "200 OK", config),
            ],
        );
        // Saving clears the model status. GPUI can park before the HTTP
        // workers deliver the refreshed status to the UI.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            cx.run_until_parked();
            if app.read_with(cx, |app, _| app.data.models.llama_backend.is_some()) {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "Model refresh timed out"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        cx.update_window(handle.into(), |_, window, cx| {
            window.render_frame(cx);
            let state = app.read(cx);
            assert!(!state.chat_model.busy());
            assert!(!format!("{:?}", state.data).contains("test-credential"));
            if status == &offline {
                assert_eq!(state.model_action_label(), "Connect");
                assert!(state.send_blocker().is_some());
                window.click("load-model", cx);
            } else if status == &online {
                assert_eq!(
                    state.remote_destination().as_deref(),
                    Some("api.openai.com")
                );
                assert_eq!(state.model_status, super::ModelStatus::Connected);
                assert!(state.send_blocker().is_none());
                window.click("choose-qwen", cx);
                window.click("restore-qwen", cx);
            } else {
                assert!(state.managed_chat());
                assert!(state.remote_destination().is_none());
                assert!(window.try_find("chat-destination").is_none());
                assert!(state.data.models.active_model.is_none());
            }
        })
        .unwrap();
    }
}

#[gpui_kit::test]
fn local_qwen_stop_waits_for_confirmation_and_allows_restart(cx: &mut TestAppContext) {
    use serde_json::json;
    use std::net::TcpListener;

    // Serve each request from this thread so we can assert on the pending UI
    // before the API responds. This never launches a model or a real window.
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    server.set_nonblocking(true).unwrap();
    cx.executor().allow_parking();
    let (window, app) = workspace(cx, 760., 540.);
    let running = serde_json::json!({
        "active_model": super::chat_model::QWEN_NAME, "active_context_tokens": 8192,
        "llama_backend": {"managed": true, "server_status": "ok", "connection_status": "connected"}
    });
    let stopped = serde_json::json!({
        "llama_backend": {"managed": true, "server_status": "stopped", "connection_status": "offline"}
    });
    app.update(cx, |app, cx| {
        app.api = super::ApiClient::new(format!("http://{}", server.local_addr().unwrap()));
        app.data.models = serde_json::from_value(running.clone()).unwrap();
        app.data.health = Some(serde_json::from_value(running.clone()).unwrap());
        app.data.server = Some(super::LlamaServerSettings {
            managed: true,
            ..Default::default()
        });
        app.model_status = super::ModelStatus::Connected;
        app.panel = super::Panel::Settings;
        app.right_open = true;
        app.is_typing = true;
        cx.notify();
    });
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        assert_eq!(window.find("stop-local-model").disabled(), Some(true));
        app.update(cx, |app, cx| {
            app.is_typing = false;
            cx.notify();
        });
        window.render_frame(cx);
        window.click("choose-external", cx);
        assert!(window.try_find("stop-local-model").is_none());
        window.click("choose-qwen", cx);
    })
    .unwrap();

    let server_settings = json!({"managed":true});
    let unload = "POST /models/unload";
    for (action, route, status, response, expected) in [
        (
            "stop-local-model",
            unload,
            "409 Conflict",
            &json!({"detail":"Busy"}),
            &running,
        ),
        (
            "stop-local-model",
            unload,
            "200 OK",
            &json!({"status":"unexpected"}),
            &running,
        ),
        (
            "stop-local-model",
            unload,
            "200 OK",
            &json!({"status":"stopped"}),
            &stopped,
        ),
        (
            "load-model",
            "POST /models/load",
            "200 OK",
            &running,
            &running,
        ),
    ] {
        cx.update_window(window.into(), |_, window, cx| {
            window.render_frame(cx);
            window.click(action, cx);
            assert!(app.read(cx).chat_model.busy());
            assert_eq!(window.find("choose-external").disabled(), Some(true));
            if action == "stop-local-model" {
                assert_eq!(window.find("stop-local-model").disabled(), Some(true));
                assert_eq!(app.read(cx).model_status, super::ModelStatus::Connected);
                assert!(app.read(cx).data.models.active_model.is_some());
                assert_eq!(app.read(cx).model_action_label(), "Stopping…");
            }
        })
        .unwrap();

        serve_json_requests(
            cx,
            &server,
            [
                (route, status, response),
                ("GET /health", "200 OK", expected),
                ("GET /models", "200 OK", expected),
                ("GET /models/server", "200 OK", &server_settings),
            ],
        );
        cx.run_until_parked();
        cx.update_window(window.into(), |_, window, cx| {
            window.render_frame(cx);
            let state = app.read(cx);
            assert!(!state.chat_model.busy());
            if expected == &stopped {
                assert_eq!(state.model_action_label(), "Start Qwen");
                assert!(state.data.models.active_model.is_none());
                assert!(state.data.health.as_ref().unwrap().active_model.is_none());
                assert!(state.data.models.active_context_tokens.is_none());
                assert!(window.try_find("stop-local-model").is_none());
            } else {
                assert_eq!(state.model_status, super::ModelStatus::Connected);
                assert!(state.data.models.active_model.is_some());
                assert!(!window
                    .find("stop-local-model")
                    .disabled()
                    .unwrap_or_default());
            }
        })
        .unwrap();
    }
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
fn import_queue_explains_local_ocr_without_claiming_it_works(cx: &mut TestAppContext) {
    use serde_json::json;
    let (window, app) = workspace(cx, 760., 540.);
    cx.update_window(window.into(), |_, window, cx| {
        for (status, message, expected) in [
            ("disabled", None, "CEPHALON_OCR=1"),
            (
                "unavailable",
                Some("Set CEPHALON_TESSERACT_BIN."),
                "CEPHALON_TESSERACT_BIN",
            ),
            ("configured", None, "64 pages"),
        ] {
            app.update(cx, |app, cx| {
                app.panel = super::Panel::Imports;
                app.right_open = true;
                app.data.health = Some(
                    serde_json::from_value(json!({
                        "ocr":{"status":status, "message":message, "max_pages":64}
                    }))
                    .unwrap(),
                );
                cx.notify();
            });
            window.render_frame(cx);
            window.click("ocr-help", cx);
            window.click("copy-ocr-help", cx);
            let help = cx.read_from_clipboard().unwrap().text().unwrap();
            assert!(help.contains(expected), "{status} · {help}");
            window.click("ocr-help", cx);
            assert!(window.try_find("copy-ocr-help").is_none());
        }
        app.update(cx, |app, cx| {
            app.data.health = Some(super::HealthResponse::default());
            cx.notify();
        });
        window.render_frame(cx);
        assert!(window.try_find("ocr-help").is_none());
    })
    .unwrap();
}

#[gpui_kit::test]
fn refreshing_an_open_import_shows_the_published_files_extraction_notes(cx: &mut TestAppContext) {
    use serde_json::json;
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    server.set_nonblocking(true).unwrap();
    cx.executor().allow_parking();
    let (window, app) = workspace(cx, 1260., 800.);
    let mut job = json!({"id":"scan","path":"Scan.pdf","status":"running","total_files":1});
    app.update(cx, |app, cx| {
        app.api = super::ApiClient::new(format!("http://{}", server.local_addr().unwrap()));
        app.panel = super::Panel::Imports;
        app.right_open = true;
        app.receive_job(&job, cx);
        cx.notify();
    });
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        window.click("job-files-scan", cx);
    })
    .unwrap();
    let files_route = "GET /jobs/scan/files?limit=15&offset=0";
    let mut files = json!({"job_id":"scan","offset":0,"total":1,"files":[{"path":"Scan.pdf","status":"running"}]});
    serve_json_requests(cx, &server, [(files_route, "200 OK", &files)]);
    wait_for_button(cx, window, "close-files");
    cx.update_window(window.into(), |_, window, cx| {
        assert!(window.try_find("job-file-0").is_none());
        window.click("refresh-jobs", cx);
    })
    .unwrap();
    job["status"] = json!("succeeded");
    files["files"][0] = json!({"path":"Scan.pdf","status":"ready","doc_id":"mixed"});
    let docs = json!({"documents":[{"id":"mixed","name":"Scan.pdf","status":"ready","chunks":2,"parse_warning_count":1}]});
    serve_json_requests(
        cx,
        &server,
        [
            ("GET /jobs", "200 OK", &json!({"jobs":[job]})),
            (
                "GET /health",
                "200 OK",
                &json!({"ocr":{"status":"disabled","max_pages":64}}),
            ),
            ("GET /documents", "200 OK", &docs),
            (files_route, "200 OK", &files),
        ],
    );
    wait_for_button(cx, window, "review-extraction-notes");
    wait_for_button(cx, window, "job-file-0");
    cx.update_window(window.into(), |_, window, _| {
        let inspect = window.find("job-file-0");
        assert!(inspect.label().unwrap().contains("1 extraction note"));
    })
    .unwrap();
}

#[gpui_kit::test]
fn mixed_pdf_notes_are_reachable_from_imports_and_readable_pages_stay_searchable(
    cx: &mut TestAppContext,
) {
    use serde_json::json;
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    server.set_nonblocking(true).unwrap();
    cx.executor().allow_parking();
    let (window, app) = workspace(cx, 760., 540.);
    let mut mixed = json!({
        "id":"mixed", "name":"Mixed.pdf", "path":"Mixed.pdf", "chunks":3,
        "status":"ready", "parse_warning_count":72, "active_generation":"g1"
    });
    app.update(cx, |app, cx| {
        app.api = super::ApiClient::new(format!("http://{}", server.local_addr().unwrap()));
        app.panel = super::Panel::Imports;
        app.right_open = true;
        app.data.health = Some(
            serde_json::from_value(json!({
                "ocr":{"status":"disabled","max_pages":64}
            }))
            .unwrap(),
        );
        app.data.documents = serde_json::from_value(json!([
            {"id":"other","name":"Clean.pdf","chunks":4,"status":"ready"}, mixed
        ]))
        .unwrap();
        app.invalidate_document_views();
        cx.notify();
    });
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        window.click("review-extraction-notes", cx);
        assert!(window.try_find("library-other").is_none());
        assert!(window
            .find("library-mixed")
            .label()
            .unwrap()
            .contains("72 extraction notes"));
        assert!(!window.find("select-mixed").disabled().unwrap_or_default());
        window.click("library-mixed", cx);
    })
    .unwrap();
    let notes = [
        "Page 2: no native text was found. OCR is disabled.",
        "Page 3: OCR found no readable text.",
        "Page 4: OCR page limit reached.",
    ];
    mixed["parse_warnings"] = json!(notes);
    serve_json_requests(cx, &server, [("GET /documents/mixed", "200 OK", &mixed)]);
    wait_for_button(cx, window, "copy-document-notes");
    cx.update_window(window.into(), |_, window, cx| {
        window.click("copy-document-notes", cx);
        assert_eq!(
            cx.read_from_clipboard().unwrap().text().unwrap(),
            notes.join("\n")
        );
        assert!(window.find("reindex-document").visible());
        assert!(window.try_find("ocr-help").is_some());
        window.click("next-document-notes", cx);
        assert_eq!(window.find("next-document-notes").disabled(), Some(true));
        window.click("previous-document-notes", cx);
        assert_eq!(
            window.find("previous-document-notes").disabled(),
            Some(true)
        );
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
fn tool_search_respects_modal_focus_and_uses_the_filtered_destination(cx: &mut TestAppContext) {
    use gpui_kit::component::WindowExt;
    let (handle, app) = workspace(cx, 760., 540.);
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        window.press("ctrl-p", cx);
        assert!(window.has_active_dialog(cx));
        window.input("report", cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        window.press("enter", cx);
    })
    .unwrap();
    // Command dispatch is deferred until the search field releases its update lease.
    cx.run_until_parked();
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        assert!(!window.has_active_dialog(cx));
        assert_eq!(app.read(cx).panel, super::Panel::Report);
        window.press("ctrl-l", cx);
        assert!(!app.read(cx).right_open);
        window.input("My draft", cx);
        window.click("nav-tools", cx);
        window.input("diagnostics", cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        window.press("escape", cx);
        window.press("escape", cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        assert!(!window.has_active_dialog(cx));
        assert_eq!(
            app.read(cx).input_text(super::InputTarget::Composer, cx),
            "My draft"
        );
        window.press("ctrl-3", cx);
        assert_eq!(app.read(cx).panel, super::Panel::Support);
        assert!(app.read(cx).right_open);
    })
    .unwrap();
}

pub(super) fn wait_for_button(
    cx: &mut TestAppContext,
    window: WindowHandle<Root>,
    id: &'static str,
) {
    use std::time::{Duration, Instant};
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        cx.run_until_parked();
        if cx
            .update_window(window.into(), |_, window, cx| {
                window.render_frame(cx);
                window.try_find(id).is_some()
            })
            .unwrap()
        {
            break;
        }
        assert!(Instant::now() < deadline, "Expected {id}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

pub(super) fn send_page_png(mut stream: std::net::TcpStream, highlighted: bool) {
    use std::io::{Cursor, Write};
    let mut encoded = Cursor::new(Vec::new());
    image::RgbaImage::from_pixel(60, 90, image::Rgba([250, 245, 220, 255]))
        .write_to(&mut encoded, image::ImageFormat::Png)
        .unwrap();
    let png = encoded.get_ref();
    let bounds = if highlighted {
        "X-Region-Bounds: 12,60,45,80\r\n"
    } else {
        ""
    };
    write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nX-Page-Count: 10\r\nX-Region-Highlighted: {highlighted}\r\n{bounds}Content-Length: {}\r\nConnection: close\r\n\r\n",png.len()).unwrap();
    stream.write_all(png).unwrap();
}

#[gpui_kit::test]
fn filtered_review_prepares_only_current_papers_and_never_auto_sends(cx: &mut TestAppContext) {
    use serde_json::json;
    use std::io::Write;
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    server.set_nonblocking(true).unwrap();
    cx.executor().allow_parking();
    let (handle, app) = workspace(cx, 1500., 960.);
    let docs = ["b", "a", "c"];
    let mut review = json!({"id":"three", "question":"throughput", "status":"completed","completed":3, "total":3});
    let history = json!({"reviews":[review.clone()]});
    review["rows"] = json!(docs.map(|id| json!({
        "doc_id":id,"doc_name":id,"document_version":"v","index_generation":"g",
        "cells":{
            "method":{"status":"sufficient"},
            "result":{"status":if id=="c" {"sufficient"} else {"missing"}},
            "limitation":{"status":"missing"}
        }
    })));
    app.update(cx, |app, cx| {
        app.api = super::ApiClient::new(format!("http://{}", server.local_addr().unwrap()));
        app.data.documents = docs
            .map(|id| super::Document {
                id: id.into(),
                name: id.into(),
                status: "ready".into(),
                chunks: 1,
                content_hash: Some("v".into()),
                active_generation: Some("g".into()),
                ..Default::default()
            })
            .to_vec();
        app.invalidate_document_views();
        app.set_input_text(super::InputTarget::Composer, "unfinished", cx);
        app.choose_panel(super::Panel::Reviews, cx);
    });
    serve_json_requests(cx, &server, [("GET /reviews", "200 OK", &history)]);
    wait_for_button(cx, handle, "review-three");
    cx.update_window(handle.into(), |_, window, cx| {
        window.click("review-three", cx)
    })
    .unwrap();
    serve_json_requests(cx, &server, [("GET /reviews/three", "200 OK", &review)]);
    wait_for_button(cx, handle, "draft-comparison");
    cx.update_window(handle.into(), |_, window, cx| {
        window.click("review-topic-Findings", cx);
        window.click("review-filter-Gaps", cx);
        assert_eq!(
            window.find("draft-comparison").label(),
            Some("Draft comparison · 2 papers")
        );
        window.click("draft-comparison", cx);
        assert_eq!(
            app.read(cx).input_text(super::InputTarget::Composer, cx),
            "unfinished"
        );
        app.update(cx, |app, cx| {
            app.set_input_text(super::InputTarget::Composer, "", cx)
        });
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        window.click("draft-comparison", cx);
    })
    .unwrap();
    cx.run_until_parked();
    app.read_with(cx, |app, cx| {
        assert_eq!(app.response_effort, super::Effort::Research);
        assert_eq!(app.research.scope, super::Scope::Selected);
        assert_eq!(
            app.research.document_ids(&app.data),
            Ok(Some(vec!["a".into(), "b".into()]))
        );
        let question = app.input_text(super::InputTarget::Composer, cx);
        assert!(question.contains("findings") && question.contains("throughput"));
        assert!(!app.is_typing);
        assert!(server.accept().is_err());
    });

    let edited = "Compare throughput under the same conditions.";
    app.update(cx, |app, cx| {
        app.data.models.active_model = Some("local".into());
        app.model_status = super::ModelStatus::Connected;
        app.data.retrieval = Some(
            serde_json::from_value(json!({
                "embedder":{"installed":true, "verified":true, "runtime":{"status":"running"}}
            }))
            .unwrap(),
        );
        app.set_input_text(super::InputTarget::Composer, edited, cx);
    });
    // Composer edits are deferred to a window update. Dispatch Send on the
    // following event, just as a real edit followed by a click would be.
    cx.run_until_parked();
    app.update(cx, |app, cx| {
        assert_eq!(app.input_text(super::InputTarget::Composer, cx), edited);
        assert_eq!(app.send_blocker(), None);
        app.data.documents[0].active_generation = Some("reindexed".into());
        assert!(app
            .send_blocker()
            .unwrap()
            .contains("Reviewed papers changed"));
        app.send_message(cx);
        assert!(!app.is_typing);
        assert_eq!(app.input_text(super::InputTarget::Composer, cx), edited);
        app.data.documents[0].active_generation = Some("g".into());
        app.data.documents[1].content_hash = Some("replaced".into());
        assert!(app.research.document_ids(&app.data).is_err());
        app.data.documents[1].content_hash = Some("v".into());
        app.send_message(cx);
        assert!(app.is_typing);
    });
    // A change after the UI check can still be caught by the backend.
    let (mut stream, route, body) = loopback_request(cx, &server);
    assert_eq!(route, "POST /query");
    let request: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(request["prompt"], edited);
    assert_eq!(request["document_ids"], json!(["a", "b"]));
    assert_eq!(
        request["expected_document_versions"],
        json!([
            {"document_id":"a", "content_hash":"v", "active_generation":"g"},
            {"document_id":"b", "content_hash":"v", "active_generation":"g"}
        ])
    );
    let error = json!({"detail":"Reviewed papers changed"}).to_string();
    write!(stream, "HTTP/1.1 409 Conflict\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{error}", error.len()).unwrap();
    serve_json_requests(cx, &server, [("GET /conversations", "200 OK", &json!({}))]);
    app.update(cx, |app, cx| {
        assert!(!app.is_typing);
        assert_eq!(app.input_text(super::InputTarget::Composer, cx), edited);
        app.data.documents[1].content_hash = Some("replaced".into());
        assert!(app.research.document_ids(&app.data).is_err());
        app.research.toggle("a".into());
        assert!(app.research.review_versions.is_none());
        assert_eq!(
            app.research.document_ids(&app.data),
            Ok(Some(vec!["b".into()]))
        );
    });
}

#[gpui_kit::test]
fn research_requires_documents_preserves_depth_and_streams_progress(cx: &mut TestAppContext) {
    let (window, app) = workspace(cx, 760., 580.);
    app.update(cx, |app, cx| {
        app.data.models.active_model = Some("local".into());
        app.model_status = super::ModelStatus::Connected;
        app.research.scope = super::Scope::Chat;
        cx.notify();
    });
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        assert_eq!(app.read(cx).response_effort.key(), "balanced");
        window.click("effort-research", cx);
        assert_eq!(app.read(cx).response_effort.key(), "research");
        assert_eq!(app.read(cx).retrieval_scope, "high");
        assert!(app
            .read(cx)
            .send_blocker()
            .unwrap()
            .contains("document scope"));
        assert_eq!(app.read(cx).research.scope, super::Scope::Chat);
        window.click("effort-quick", cx);
        assert!(app.read(cx).send_blocker().is_none());
        assert_eq!(app.read(cx).retrieval_scope, "low");
        window.click("advanced-search", cx);
        window.click("effort-research", cx);
        assert_eq!(app.read(cx).retrieval_scope, "low");
        app.update(cx, |app, cx| {
            app.messages = vec![super::ChatMessage::from(&crate::api::StoredMessage {
                id: "answer".into(),
                role: "assistant".into(),
                ..Default::default()
            })];
            app.messages[0].streaming = true;
            app.is_typing = true;
            app.apply_query_event(
                crate::api::QueryEvent::Phase(serde_json::json!({
                    "phase":"research_searching", "round":1, "limit":3, "target":"Methods"
                })),
                cx,
            );
        });
        window.render_frame(cx);
        assert!(app.read(cx).response_phase.ends_with("1 of 3 · Methods"));
        assert_eq!(window.find("effort-balanced").disabled(), Some(true));
    })
    .unwrap();
}

#[gpui_kit::test]
fn research_inspection_tracks_the_claim_and_saved_pdf_version(cx: &mut TestAppContext) {
    use serde_json::json;
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    server.set_nonblocking(true).unwrap();
    cx.executor().allow_parking();
    let (window, app) = workspace(cx, 1512., 960.);
    app.update(cx, |app, cx| {
        app.api = super::ApiClient::new(format!("http://{}", server.local_addr().unwrap()));
        app.data.documents = vec![super::Document {
            id:"trial".into(), name:"Trial".into(), path:"Trial.pdf".into(), status:"ready".into(),
            chunks:1, content_hash: Some("saved".into()), active_generation: Some("idx".into()),
            ..Default::default()
        }];
        app.invalidate_document_views();
        app.messages = vec![super::ChatMessage::from(&crate::api::StoredMessage {
            id: "answer".into(), role: "assistant".into(), content: "Estimate [[src:S2]]".into(),
            meta: Some(json!({
                "evidence_ledger":{"research":{"status":"budget","rounds":[{}],"studies":[
                    {"title":"Trial","cells":{"result":{"status":"located","source_ids":["S2","S9"]}}}
                ]}},
                "support":{"claim_validation":{"claims":[
                    {"text":"Estimate", "entailment_status":"entailed", "source_ids":["S2"]}
                ]}}
            })),
            sources:vec![super::SourceChunk {
                doc_id:"trial".into(), doc_name:"Trial".into(), source_id:Some("S2".into()), chunk_id:"second".into(),
                page_number:Some(5), document_version:Some("saved".into()), provenance:json!({"index_generation":"idx"}),
                evidence_text:Some("Estimate".into()), bounding_box:Some(vec![1.,2.,3.,4.]), ..Default::default()
            }],
            ..Default::default()
        })];
        cx.notify();
    });
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        window.click("message-support-0", cx);
        assert!(window.try_find("study-0-0-0").is_some());
        assert!(window.try_find("study-0-0-1").is_none());
        window.click("claim-0-S2", cx);
        assert_eq!(app.read(cx).panel, super::Panel::Sources);
    })
    .unwrap();
    let (stream, route, body) = loopback_request(cx, &server);
    assert_eq!(route, "POST /documents/trial/page-preview");
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
        json!({
            "document_version":"saved","index_generation":"idx","page_number":5,"bounding_box":[1.,2.,3.,4.]
        })
    );
    send_page_png(stream, true);
    wait_for_button(cx, window, "expand-page");
    cx.update_window(window.into(), |_, window, cx| {
        window.click("back-to-support", cx);
        assert_eq!(app.read(cx).panel, super::Panel::Support);
        assert!(window.try_find("claim-0-S2").is_some());
        app.update(cx, |app, cx| {
            app.data.documents[0].active_generation = Some("changed".into());
            app.invalidate_document_views();
            cx.notify();
        });
        window.render_frame(cx);
        window.click("study-0-0-0", cx);
        assert!(window.try_find("citation-copy").is_some());
        assert!(window.try_find("preview-page").is_none());
        assert!(server.accept().is_err());
    })
    .unwrap();
}

pub(super) fn vision_workspace(
    cx: &mut TestAppContext,
    configure: impl FnOnce(&mut super::SourceChunk),
) -> (
    std::net::TcpListener,
    WindowHandle<Root>,
    Entity<super::NativeApp>,
) {
    use serde_json::json;
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    server.set_nonblocking(true).unwrap();
    cx.executor().allow_parking();
    cx.update(|cx| cx.set_reduce_motion(true));
    let (handle, app) = workspace(cx, 1420., 980.);
    app.update(cx, |app, cx| {
        app.api = super::ApiClient::new(format!("http://{}", server.local_addr().unwrap()));
        app.data.documents = vec![super::Document {
            id: "study".into(),
            name: "Study".into(),
            path: "Study.pdf".into(),
            status: "ready".into(),
            chunks: 1,
            content_hash: Some("revision".into()),
            active_generation: Some("generation".into()),
            ..Default::default()
        }];
        app.invalidate_document_views();
        app.messages = vec![super::ChatMessage::from(&crate::api::StoredMessage {
            id: "answer".into(),
            role: "assistant".into(),
            content: "Text [[src:S1]]".into(),
            sources: vec![super::SourceChunk {
                doc_id: "study".into(),
                doc_name: "Study".into(),
                source_id: Some("S1".into()),
                chunk_id: "first".into(),
                page_number: Some(2),
                document_version: Some("revision".into()),
                provenance: json!({"index_generation":"generation"}),
                evidence_text: Some("Private excerpt".into()),
                bounding_box: Some(vec![8., 16., 28., 32.]),
                ..Default::default()
            }],
            ..Default::default()
        })];
        configure(&mut app.messages[0].sources[0]);
        app.show_evidence(Some("answer".into()), 0, cx);
    });
    (server, handle, app)
}

#[gpui_kit::test]
fn local_vision_sends_only_the_confirmed_region_and_keeps_the_answer_unchanged(
    cx: &mut TestAppContext,
) {
    use gpui_kit::component::WindowExt;
    use serde_json::json;
    use std::io::Write;
    let (server, handle, app) = vision_workspace(cx, |_| {});
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        window.click("preview-page", cx);
    })
    .unwrap();
    let (stream, _, _) = loopback_request(cx, &server);
    send_page_png(stream, true);
    wait_for_button(cx, handle, "expand-page");
    cx.update_window(handle.into(), |_, window, cx| {
        assert!(window.try_find("read-region").is_none());
        app.update(cx, |app, cx| {
            app.data.health = Some(
                serde_json::from_value(json!({
                    "local_vision":{"configured":true,"model":"scientific-vision","port":8177}
                }))
                .unwrap(),
            );
            cx.notify();
        });
        window.render_frame(cx);
        window.click("read-region", cx);
        assert!(window.has_active_dialog(cx));
        window.within("dialog").click("cancel", cx);
        assert!(server.accept().is_err());
        window.click("read-region", cx);
        assert!(server.accept().is_err());
        window.within("dialog").click("ok", cx);
    })
    .unwrap();
    let (mut stream, route, body) = loopback_request(cx, &server);
    assert_eq!(route, "POST /documents/study/read-region");
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
        json!({
            "document_version":"revision","index_generation":"generation","page_number":2,
            "bounding_box":[8.,16.,28.,32.],"confirm_local":true,"expected_model":"scientific-vision","expected_port":8177
        })
    );
    let response=json!({"interpretation":"generated [[src:S7]]", "model":"scientific-vision", "verified":false,
        "page_number":2, "bounding_box":[8.,16.,28.,32.]}).to_string();
    write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}",response.len()).unwrap();
    wait_for_button(cx, handle, "discard-reading");
    cx.update_window(handle.into(), |_, window, cx| {
        assert_eq!(app.read(cx).messages[0].content, "Text [[src:S1]]");
        assert_eq!(
            app.read(cx).messages[0].sources[0].quote(),
            "Private excerpt"
        );
        window.click("hide-page", cx);
        assert!(window.try_find("discard-reading").is_none());
        assert!(window.try_find("read-region").is_none());
    })
    .unwrap();
}

#[gpui_kit::test]
fn view_figure_requires_its_own_consent_and_never_replaces_the_citation(cx: &mut TestAppContext) {
    use gpui_kit::component::WindowExt;
    use serde_json::json;
    use std::io::Write;

    let (server, handle, app) = vision_workspace(cx, |source| {
        source.provenance["evidence_spans"] = json!([{
            "resolution":"exact", "chunk_id":"first", "page_number":2,
            "evidence_start":0, "evidence_end":15, "bounding_box":[8,16,28,32]
        }]);
        source.provenance["asset_ids"] = json!(["plot"]);
        source.assets = vec![json!({
            "asset_id":"plot", "caption":"Figure 1. Throughput", "mime_type":"image/png",
            "page_number":3, "bounding_box":[80,110.5,230,340], "url":"/documents/study/assets/plot"
        })];
    });
    app.update(cx, |app, cx| {
        app.data.health = Some(
            serde_json::from_value(json!({
                "local_vision":{"configured":true,"model":"scientific-vision","port":8177}
            }))
            .unwrap(),
        );
        cx.notify();
    });
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        assert!(window.try_find("read-region").is_none());
        assert!(server.accept().is_err());
        window.click("view-figure-0", cx);
    })
    .unwrap();
    let (stream, route, body) = loopback_request(cx, &server);
    assert_eq!(route, "POST /documents/study/page-preview");
    let mut figure = json!({
        "document_version":"revision", "index_generation":"generation",
        "page_number":3, "bounding_box":[80.,110.5,230.,340.]
    });
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
        figure
    );
    send_page_png(stream, true);
    wait_for_button(cx, handle, "read-region");
    cx.update_window(handle.into(), |_, window, cx| {
        assert!(window.try_find("view-cited-page").is_some());
        assert!(server.accept().is_err());
        window.click("read-region", cx);
        assert!(window.has_active_dialog(cx));
        assert!(server.accept().is_err());
        window.within("dialog").click("ok", cx);
    })
    .unwrap();
    let (mut stream, route, body) = loopback_request(cx, &server);
    assert_eq!(route, "POST /documents/study/read-region");
    figure["confirm_local"] = json!(true);
    figure["expected_model"] = json!("scientific-vision");
    figure["expected_port"] = json!(8177);
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
        figure
    );
    let reading = json!({"interpretation":"Unverified plot", "model":"scientific-vision",
        "verified":false, "page_number":3, "bounding_box":figure["bounding_box"]})
    .to_string();
    write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reading}", reading.len()).unwrap();
    wait_for_button(cx, handle, "discard-reading");
    cx.update_window(handle.into(), |_, window, cx| {
        assert_eq!(app.read(cx).messages[0].content, "Text [[src:S1]]");
        let source = &app.read(cx).messages[0].sources[0];
        assert_eq!(source.location(), "p. 2");
        assert_eq!(source.quote(), "Private excerpt");
        window.click("view-cited-page", cx);
        assert!(window.try_find("discard-reading").is_none());
    })
    .unwrap();
    let (stream, route, body) = loopback_request(cx, &server);
    assert_eq!(route, "POST /documents/study/page-preview");
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
        json!({
            "document_version":"revision", "index_generation":"generation",
            "page_number":2, "bounding_box":[8.,16.,28.,32.]
        })
    );
    send_page_png(stream, true);
    wait_for_button(cx, handle, "read-region");
    assert!(server.accept().is_err());
}

#[gpui_kit::test]
fn report_editor_exports_and_reopens_utf8_without_mutating_chat(cx: &mut TestAppContext) {
    use std::time::{Duration, Instant, SystemTime};
    cx.executor().allow_parking();
    cx.update(|cx| cx.set_reduce_motion(true));
    let (handle, app) = workspace(cx, 1420., 980.);
    let draft = app.update(cx, |app, cx| {
        app.messages = vec![super::ChatMessage::from(&crate::api::StoredMessage {
            id: "answer".into(),
            role: "assistant".into(),
            content: "Result [[src:S1]]".into(),
            sources: vec![super::SourceChunk {
                doc_id: "study".into(),
                doc_name: "Study".into(),
                source_id: Some("S1".into()),
                page_number: Some(2),
                block_type: Some("ocr".into()),
                provenance: serde_json::json!({"ocr_regions":[{"page_number":2,"confidence":0.97}]}),
                evidence_text: Some("2 μm".into()),
                ..Default::default()
            }],
            ..Default::default()
        })];
        cx.notify();
        app.inputs.report.clone()
    });
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        let warning = window.find("message-ocr-0");
        let notice = warning.label().unwrap();
        assert!(
            notice.contains("OCR in S1") && notice.contains("numbers, signs, exponents and units")
        );
        window.click("add-report-0", cx);
        assert_eq!(app.read(cx).panel, super::Panel::Report);
        assert!(draft.read(cx).value().contains("2 μm"));
        app.update(cx, |app, cx| {
            app.show_evidence(Some("answer".into()), 0, cx)
        });
        window.render_frame(cx);
        assert!(window
            .find("citation-ocr")
            .label()
            .unwrap()
            .contains("original PDF"));
        window.click("citation-report", cx);
        assert_eq!(app.read(cx).panel, super::Panel::Report);
        draft.read(cx).focus_handle(cx).focus(window, cx);
        window.input("Café · ", cx);
        assert_eq!(app.read(cx).messages[0].content, "Result [[src:S1]]");
        window.click("report-save", cx);
    })
    .unwrap();
    let saved = draft.read_with(cx, |state, _| state.value().to_string());
    assert!(saved.contains("Café"));
    assert_eq!(
        saved
            .matches("Check numbers, signs, exponents and units against the original PDF.")
            .count(),
        2
    );
    assert!(saved.contains("[^cephalon1-1]: Study · p. 2 · Includes OCR text."));
    assert!(saved.contains("— Study · p. 2 · Includes OCR text."));
    assert!(cx.did_prompt_for_new_path());
    let nonce = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("cephalon-report-{nonce}.md"));
    cx.simulate_new_path_selection(|_| Some(path.clone()));
    let deadline = Instant::now() + Duration::from_secs(8);
    while std::fs::read_to_string(&path).ok().as_ref() != Some(&saved) {
        cx.run_until_parked();
        assert!(Instant::now() < deadline, "Save did not complete");
        std::thread::sleep(Duration::from_millis(5));
    }
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        window.click("report-clear", cx);
        window.within("dialog").click("ok", cx);
        assert!(draft.read(cx).value().is_empty());
        window.click("report-open", cx);
    })
    .unwrap();
    assert!(cx.did_prompt_for_paths());
    cx.simulate_path_prompt_response(|_| Some(vec![path.clone()]));
    let deadline = Instant::now() + Duration::from_secs(8);
    while draft.read_with(cx, |state, _| state.value().is_empty()) {
        cx.run_until_parked();
        assert!(Instant::now() < deadline, "Open did not complete");
        std::thread::sleep(Duration::from_millis(5));
    }
    std::fs::remove_file(path).unwrap();
    assert_eq!(
        draft.read_with(cx, |state, _| state.value().to_string()),
        saved
    );
    app.update(cx, |app, cx| {
        app.switch_chat(None, true, cx);
        app.choose_panel(super::Panel::Report, cx);
    });
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        assert!(window.try_find("report-save").is_none());
    })
    .unwrap();
}

#[gpui_kit::test]
fn pdf_preview_retries_in_place_and_drops_old_pages(cx: &mut TestAppContext) {
    use std::io::Write;

    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    server.set_nonblocking(true).unwrap();
    cx.executor().allow_parking();
    let (window, app) = workspace(cx, 760., 540.);
    app.update(cx, |app, cx| {
        app.api = super::ApiClient::new(format!("http://{}", server.local_addr().unwrap()));
        app.data.documents = vec![super::Document {
            id: "paper 1".into(),
            name: "Trial".into(),
            path: "Trial.PDF".into(),
            status: "ready".into(),
            chunks: 2,
            content_hash: Some("saved".into()),
            active_generation: Some("idx".into()),
            ..Default::default()
        }];
        app.invalidate_document_views();
        app.messages = vec![super::ChatMessage::from(&crate::api::StoredMessage {
            id: "answer".into(),
            role: "assistant".into(),
            content: "A [[src:S1]] B [[src:S2]]".into(),
            sources: (1..=2)
                .map(|page| super::SourceChunk {
                    rank: page,
                    source_id: Some(format!("S{page}")),
                    doc_id: "paper 1".into(),
                    doc_name: "Trial".into(),
                    chunk_id: format!("chunk-{page}"),
                    document_version: Some("saved".into()),
                    block_type: (page == 2).then(|| "ocr".into()),
                    page_number: Some(page),
                    provenance: serde_json::json!({"index_generation":"idx"}),
                    evidence_text: Some(format!("saved excerpt {page}")),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        })];
        app.show_evidence(Some("answer".into()), 0, cx);
    });
    let click = |cx: &mut TestAppContext, id: &'static str| {
        cx.update_window(window.into(), |_, window, cx| {
            window.render_frame(cx);
            window.click(id, cx);
        })
        .unwrap();
    };
    click(cx, "preview-page");
    let (delayed, route, body) = loopback_request(cx, &server);
    assert_eq!(route, "POST /documents/paper%201/page-preview");
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
        serde_json::json!({"document_version":"saved","index_generation":"idx","page_number":1,"bounding_box":null})
    );
    click(cx, "next-source");
    click(cx, "preview-page");
    let (mut failed, _, body) = loopback_request(cx, &server);
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).unwrap()["page_number"],
        2
    );
    // Page 1 arrives while page 2 is pending. It must not replace the saved
    // text or turn page 2's retry into a link to an unrelated page.
    send_page_png(delayed, false);
    write!(
        failed,
        "HTTP/1.1 409 Conflict\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
    )
    .unwrap();
    drop(failed);
    wait_for_button(cx, window, "preview-page");
    click(cx, "preview-page");
    let (stream, _, _) = loopback_request(cx, &server);
    send_page_png(stream, false);
    wait_for_button(cx, window, "expand-page");
    click(cx, "expand-page");
    cx.update_window(window.into(), |_, window, cx| {
        assert!(window
            .find("reader-ocr")
            .label()
            .unwrap()
            .contains("numbers, signs, exponents and units"));
        assert!(!window.find("page-zoom-out").disabled().unwrap_or_default());
        assert_eq!(
            window.find("page-zoom-level").label(),
            Some("100% of available width")
        );
        window.click("page-zoom-in", cx);
        assert_eq!(
            window.find("page-zoom-level").label(),
            Some("125% of available width")
        );
        window.press("ctrl-0", cx);
        assert_eq!(
            window.find("page-zoom-level").label(),
            Some("100% of available width")
        );
        window.press("escape", cx);
        assert!(window.try_find("expand-page").is_some());
        assert_eq!(
            app.read(cx).messages[0].sources[1].quote(),
            "saved excerpt 2"
        );
        app.update(cx, |app, cx| {
            app.data.documents[0].content_hash = Some("replacement".into());
            app.invalidate_document_views();
            cx.notify();
        });
        window.render_frame(cx);
        assert!(window.try_find("expand-page").is_none());
        assert!(window.try_find("preview-page").is_none());
        assert!(window.try_find("citation-copy").is_some());
    })
    .unwrap();
}

#[gpui_kit::test]
fn ocr_follows_each_saved_excerpt_and_only_current_notes_link_to_the_library(
    cx: &mut TestAppContext,
) {
    use serde_json::json;
    let (window, app) = workspace(cx, 760., 540.);
    app.update(cx, |app, cx| {
        app.data.documents = serde_json::from_value(json!([{
            "id":"paper","name":"Paper.pdf","content_hash":"v","active_generation":"g",
            "parse_warning_count":1,"status":"ready","chunks":3
        }])).unwrap();
        app.invalidate_document_views();
        let source = super::SourceChunk {
            doc_id:"paper".into(), doc_name:"Paper.pdf".into(), document_version:Some("v".into()),
            source_id:Some("S1".into()),chunk_id:"hit".into(),page_number:Some(2),
            block_type:Some("ocr".into()), evidence_text:Some("scan\ntext\npeer\n???".into()),
            provenance:json!({
                "index_generation":"g",
                "ocr_regions":[{"confidence":0.43,"page_number":2}],
                "evidence_spans":[
                    {"resolution":"exact","chunk_id":"hit","block_type":"ocr","page_number":2,"evidence_start":0,"evidence_end":4},
                    {"resolution":"exact","chunk_id":"text","block_type":"paragraph","page_number":1,"evidence_start":5,"evidence_end":9},
                    {"resolution":"exact","chunk_id":"peer","block_type":"ocr","page_number":2,"evidence_start":10,"evidence_end":14},
                    {"resolution":"ambiguous","block_type":"ocr","page_number":2,"evidence_start":15,"evidence_end":18}
                ]
            }),..Default::default()
        };
        app.messages = vec![super::ChatMessage::from(&crate::api::StoredMessage {
            id:"answer".into(), role:"assistant".into(), content:"Trial [[src:S1]]".into(),
            sources:vec![source],..Default::default()
        })];
        app.show_evidence(Some("answer".into()), 0, cx);
    });
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        app.read(cx).focus_handle(cx).focus(window, cx);
        assert!(window
            .find("citation-copy")
            .label()
            .unwrap()
            .contains("low OCR confidence"));
        assert!(window.try_find("citation-extraction-notes").is_some());
        let warning = window.find("citation-ocr");
        let notice = warning.label().unwrap();
        assert!(
            notice.contains("low OCR confidence")
                && notice.contains("numbers, signs, exponents and units")
        );
        window.press("alt-down", cx);
        assert_eq!(window.find("citation-copy").label(), Some("Copy quote"));
        assert!(window.try_find("citation-ocr").is_none());
        window.press("alt-down", cx);
        let copy = window.find("citation-copy");
        let label = copy.label().unwrap();
        assert!(label.contains("OCR") && !label.contains("low"));
        assert!(label.contains("numbers, signs, exponents and units"));
        window.press("alt-c", cx);
        assert_eq!(
            cx.read_from_clipboard().unwrap().text().as_deref(),
            Some("peer")
        );
        window.press("alt-down", cx);
        assert_eq!(window.find("citation-copy").label(), Some("Copy quote"));
        assert!(window.try_find("citation-ocr").is_none());
        app.update(cx, |app, cx| {
            app.data.documents[0].active_generation = Some("new".into());
            app.invalidate_document_views();
            cx.notify();
        });
        window.render_frame(cx);
        window.press("alt-down", cx);
        assert!(window.try_find("citation-extraction-notes").is_none());
        assert!(window
            .find("citation-copy")
            .label()
            .unwrap()
            .contains("low OCR confidence"));
    })
    .unwrap();
}

#[gpui_kit::test]
fn sibling_passages_choose_their_own_page_and_exact_clipboard_text(cx: &mut TestAppContext) {
    use serde_json::json;
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    server.set_nonblocking(true).unwrap();
    cx.executor().allow_parking();
    let (window, app) = workspace(cx, 760., 540.);
    let text = "Å🚀試\r\nβ ✓\n???\n...";
    app.update(cx,|app,cx|{
        app.api = super::ApiClient::new(format!("http://{}", server.local_addr().unwrap()));
        app.data.documents = vec![super::Document {
            id:"id".into(),name:"Report".into(),path:"report.pdf".into(),
            status:"ready".into(),chunks:3,content_hash:Some("v".into()),
            active_generation:Some("g".into()),..Default::default()
        }];
        app.invalidate_document_views();
        let source = super::SourceChunk {
            doc_id:"id".into(), doc_name:"Report".into(), document_version:Some("v".into()),
            source_id:Some("S1".into()),chunk_id:"hit".into(),page_number:Some(1),
            bounding_box:Some(vec![1.,1.,2.,2.]),evidence_text:Some(text.into()),
            provenance:json!({"index_generation":"g","evidence_spans":[
                {"resolution":"exact","chunk_id":"peer","page_number":4,"bounding_box":[4,40,55,75],"evidence_start":0,"evidence_end":3},
                {"resolution":"exact","chunk_id":"layer","block_type":"page_text","page_number":7,"evidence_start":5,"evidence_end":8},
                {"resolution":"ambiguous","page_number":1,"evidence_start":9,"evidence_end":12},
                {"resolution":"unresolved","page_number":1,"evidence_start":13,"evidence_end":16}
            ]}),..Default::default()
        };
        app.messages=vec![super::ChatMessage::from(&crate::api::StoredMessage {
            id:"answer".into(), role:"assistant".into(), content:"Trial [[src:S1]]".into(),
            sources:vec![source],..Default::default()
        })];
        app.show_evidence(Some("answer".into()),0,cx);
    });
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        app.read(cx).focus_handle(cx).focus(window, cx);
        assert!(window.try_find("passage-page-1").is_none());
        window.press("alt-c", cx);
        assert_eq!(
            cx.read_from_clipboard().unwrap().text().as_deref(),
            Some("Å🚀試")
        );
        window.click("passage-page-7", cx);
        window.click("citation-copy", cx);
        assert_eq!(
            cx.read_from_clipboard().unwrap().text().as_deref(),
            Some("β ✓")
        );
        window.click("copy-all-passages", cx);
        assert_eq!(
            cx.read_from_clipboard().unwrap().text().as_deref(),
            Some(text)
        );
        window.press("alt-down", cx);
        assert!(window.try_find("preview-page").is_none());
        window.click("next-passage", cx);
        assert!(window.try_find("preview-page").is_none());
        window.click("passage-page-4", cx);
        window.press("alt-p", cx);
    })
    .unwrap();
    let (stream, _, body) = loopback_request(cx, &server);
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
        json!({"page_number":4,"document_version":"v","index_generation":"g","bounding_box":[4.,40.,55.,75.]})
    );
    send_page_png(stream, true);
    wait_for_button(cx, window, "expand-page");
    cx.update_window(window.into(), |_, window, cx| {
        window.click("expand-page", cx);
        window.click("page-jump", cx);
        window.click("page-zoom-in", cx);
        assert_eq!(
            window.find("page-zoom-level").label(),
            Some("125% of available width")
        );
        window.press("alt-down", cx);
        assert!(window.try_find("cancel-page").is_some());
    })
    .unwrap();
    let (stream, _, body) = loopback_request(cx, &server);
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
        json!({"page_number":7,"document_version":"v","index_generation":"g","bounding_box":null})
    );
    send_page_png(stream, false);
    wait_for_button(cx, window, "collapse-page");
    cx.update_window(window.into(), |_, window, cx| {
        assert!(window.try_find("page-jump").is_none());
        assert!(!window.find("page-zoom-out").disabled().unwrap_or_default());
        window.press("escape", cx);
        window.press("alt-down", cx);
        assert!(window.try_find("expand-page").is_none());
        assert!(window.try_find("preview-page").is_none());
        window.press("alt-c", cx);
        assert_eq!(
            cx.read_from_clipboard().unwrap().text().as_deref(),
            Some("???")
        );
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
