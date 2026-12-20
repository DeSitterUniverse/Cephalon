//! Optional visual regression run with GPUI's real Windows renderer.
//! Each hidden window uses a synthetic library and never starts a backend.
use super::*;
use gpui_kit::component::Root;
use gpui_kit::{size, Bounds, WindowBounds, WindowOptions};
use std::path::PathBuf;

#[test]
#[ignore = "uses the Windows Direct3D renderer, run separately from headless tests"]
fn capture_workbench() {
    let out =
        PathBuf::from(std::env::var_os("CEPHALON_VISUAL_DIR").expect("set CEPHALON_VISUAL_DIR"));
    std::fs::create_dir_all(&out).unwrap();
    let complete = Arc::new(AtomicBool::new(false));
    let finished = complete.clone();
    gpui_kit::application()
        .with_assets(crate::workbench_assets::WorkbenchAssets)
        .run(move |cx: &mut App| {
            gpui_kit::init(cx);
            init_theme(cx);
            // Avoid sampling the system's fading scrollbar at a random opacity.
            gpui_kit::component::theme::Theme::set_scrollbar_mode(
                gpui_kit::component::scroll::ScrollbarMode::Always,
                cx,
            );
            bind_form_keys(cx);
            cx.spawn(async move |cx| {
                let mut last: Option<AnyWindowHandle> = None;
                for &(scene, width, height) in SCENES {
                    let bounds =
                        cx.update(|cx| Bounds::centered(None, size(px(width), px(height)), cx));
                    let entity = std::rc::Rc::new(std::cell::OnceCell::new());
                    let fixture = entity.clone();
                    let handle = cx
                        .open_window(
                            WindowOptions {
                                window_bounds: Some(WindowBounds::Windowed(bounds)),
                                focus: false,
                                show: false,
                                ..Default::default()
                            },
                            move |window, cx| {
                                let view = cx.new(|cx| {
                                    NativeApp::workspace(
                                        ApiClient::new("http://127.0.0.1:1"),
                                        Arc::new(BackendService::new()),
                                        Arc::new(AtomicBool::new(false)),
                                        window,
                                        cx,
                                    )
                                });
                                fixture.set(view.clone()).unwrap();
                                cx.new(|cx| Root::new(view, window, cx))
                            },
                        )
                        .await
                        .unwrap();
                    if let Some(previous) = last.replace(handle.into()) {
                        cx.update_window(previous, |_, window, _| window.remove_window())
                            .unwrap();
                    }
                    // Windows defers the initial placement of a hidden window. Wait for
                    // its actual client area before measuring the workspace.
                    cx.update_window(handle.into(), |_, window, _| {
                        window.resize(size(px(width), px(height)))
                    })
                    .unwrap();
                    let deadline = Instant::now() + Duration::from_secs(5);
                    loop {
                        smol::Timer::after(Duration::from_millis(20)).await;
                        let ready = cx
                            .update_window(handle.into(), |_, window, cx| {
                                window.bounds_changed(cx);
                                let actual = window.viewport_size();
                                (f32::from(actual.width) - width).abs() <= 1.
                                    && (f32::from(actual.height) - height).abs() <= 1.
                            })
                            .unwrap();
                        if ready {
                            break;
                        }
                        assert!(Instant::now() < deadline, "Could not size {scene}");
                    }
                    cx.update_window(handle.into(), |_, window, cx| {
                        entity
                            .get()
                            .unwrap()
                            .update(cx, |app, cx| configure(scene, app, window, cx));
                    })
                    .unwrap();
                    // Settle the editor, list heights and native dialog transitions.
                    for _ in 0..3 {
                        cx.update_window(handle.into(), |_, window, cx| {
                            window.draw(cx).clear(cx);
                        })
                        .unwrap();
                        smol::Timer::after(Duration::from_millis(120)).await;
                    }
                    cx.update_window(handle.into(), |_, window, _| {
                        let image = window.render_to_image().unwrap();
                        eprintln!(
                            "{scene}: {:?} @ {}x",
                            window.viewport_size(),
                            window.scale_factor()
                        );
                        assert!(image.width() > 650 && image.height() > 440);
                        let background = image[(0, 0)];
                        assert!(
                            image
                                .pixels()
                                .filter(|p| **p != background)
                                .take(1000)
                                .count()
                                >= 1000,
                            "Empty render for {scene}"
                        );
                        image.save(out.join(format!("{scene}.png"))).unwrap();
                    })
                    .unwrap();
                }
                finished.store(true, Ordering::Release);
                cx.update(|cx| cx.quit());
            })
            .detach();
        });
    assert!(complete.load(Ordering::Acquire));
}

const SCENES: &[(&str, f32, f32)] = &[
    ("welcome", 1440., 900.),
    ("answer", 1440., 900.),
    ("compact", 760., 540.),
    ("comparison", 1440., 900.),
    ("reader", 1280., 800.),
    ("tools", 970., 654.),
    ("report", 1440., 900.),
    ("support", 1180., 760.),
    ("settings", 970., 680.),
    ("large-text", 970., 620.),
    ("sources", 1440., 900.),
    ("dense", 760., 540.),
    ("research", 1330., 760.),
    ("compact-reader", 760., 540.),
    ("failure", 970., 610.),
    ("document", 1440., 800.),
    ("imports", 970., 640.),
    ("search", 970., 640.),
    ("export", 1180., 720.),
    ("trace", 970., 640.),
    ("health", 970., 640.),
    ("evaluation", 970., 640.),
    ("black", 1100., 720.),
];

fn configure(scene: &str, app: &mut NativeApp, window: &mut Window, cx: &mut Context<NativeApp>) {
    app.boot = BootState::Ready;
    app.event_status = EventStatus::Connected;
    app.data.retrieval = Some(
        serde_json::from_value(json!({
            "embedder": {"installed":true,"verified":true,"runtime":{"status":"running"}},
            "reranker": {"installed":true,"verified":true,"runtime":{"status":"running"}}
        }))
        .unwrap(),
    );
    app.data.settings = Some(RagSettings::default());
    app.model_status = ModelStatus::Connected;
    app.data.models.active_model = Some("Qwen3.5-4B".into());
    app.layout = layout_mode(window.viewport_size().width);
    app.left_open = app.layout == LayoutMode::Wide;
    app.right_open = app.layout != LayoutMode::Narrow && scene != "welcome";
    let page = PathBuf::from(
        std::env::var_os("CEPHALON_PREVIEW_FIXTURE").expect("run scripts/check_native_ui.py"),
    );
    if scene != "welcome" {
        seed_answer(app);
        app.set_input_text(InputTarget::RenameChat, "Thermal conductivity", cx);
    }
    match scene {
        "tools" => app.open_tools(window, cx),
        "comparison" => app.seed_review_preview(),
        "research" => {
            app.panel = Panel::Support;
            app.messages[1]
                .details
                .update(&json!({"evidence_ledger":{"research":{
                    "status":"unresolved","studies":[{"title":"Thermal transport in thin films",
                        "cells":{"result":{"status":"located","source_ids":["S1"]},
                                 "limitation":{"status":"missing"}}}]
                }}}));
        }
        "black" => app.set_theme(false, cx),
        "sources" | "reader" | "compact-reader" => {
            app.show_evidence(Some("a".into()), 0, cx);
            if scene.ends_with("reader") {
                app.seed_page_preview(std::fs::read(page).unwrap());
            }
        }
        "report" => {
            app.restore_report(page.parent().unwrap(), window, cx);
            assert!(app.report_unsaved());
            app.panel = Panel::Report;
        }
        "support" => app.panel = Panel::Support,
        "settings" => app.panel = Panel::Settings,
        "large-text" => app.reading_size = 24.,
        "dense" => {
            app.research.advanced = true;
            app.response_effort = Effort::Research;
            app.interrupted_drafts.push_back("Earlier prompt".into());
        }
        "failure" => {
            app.history.load_failed = true;
            app.history.list_failed = true;
            app.event_status = EventStatus::Reconnecting;
            app.model_status = ModelStatus::Offline;
        }
        "document" => {
            app.panel = Panel::Document;
            app.selected_document = Some("paper-0".into());
        }
        "imports" => app.panel = Panel::Imports,
        "search" => app.panel = Panel::Search,
        "export" => app.preview_answer(Some("a".into()), cx),
        "trace" => app.panel = Panel::Trace,
        "health" => app.panel = Panel::Health,
        "evaluation" => app.panel = Panel::Evaluation,
        "welcome" | "answer" | "compact" => {}
        _ => panic!("Unconfigured scene {scene}"),
    }
    cx.notify();
}

fn seed_answer(app: &mut NativeApp) {
    app.data.documents = [
        "Thermal transport in thin films",
        "Interface scattering measurements",
        "Low-temperature conductivity",
        "Phonon relaxation times",
    ]
    .iter()
    .enumerate()
    .map(|(i, title)| Document {
        id: format!("paper-{i}"),
        name: title.to_string(),
        path: format!("{title}.pdf"),
        status: "ready".into(),
        chunks: 38,
        content_hash: Some("saved".into()),
        active_generation: Some("idx".into()),
        ..Default::default()
    })
    .collect();
    app.invalidate_document_views();
    app.selected_conversation = Some("current".into());
    app.data.conversations = [
        "Thermal conductivity",
        "Effects of different substrates",
        "Methods and uncertainties",
    ]
    .iter()
    .enumerate()
    .map(|(i, title)| Conversation {
        id: if i == 0 {
            "current".into()
        } else {
            i.to_string()
        },
        title: title.to_string(),
        ..Default::default()
    })
    .collect();
    app.messages = vec![
        ChatMessage::from(&crate::api::StoredMessage { id:"q".into(), role:"user".into(), content:"How does film thickness affect thermal conductivity?".into(), ..Default::default() }),
        ChatMessage::from(&crate::api::StoredMessage {
            id:"a".into(), role:"assistant".into(),
            content:r#"**Thicker films conduct heat more efficiently** in the measured range. The conductivity nearly doubled between 50 and 200 nm. [[src:S1]]

| Thickness | Conductivity | Temperature |
| --- | --- | --- |
| 50 nm | 8.2 W/mK | 300 K |
| 200 nm | 15.6 W/mK | 300 K |

The model uses $\kappa = \frac{1}{3} C_v v^2 \tau$. Boundary scattering shortens the effective relaxation time in thinner films. [[src:S2]]"#.into(),
            meta:Some(json!({"support":{"claim_validation":{"claims":[{"text":"Conductivity increases with film thickness.", "entailment_status":"entailed", "source_ids":["S1","S2"],"source_support":{"S1":"supported","S2":"weak"}},{"text":"Boundary scattering shortens the relaxation time.", "entailment_status":"uncertain","source_ids":["S2"]}]}}})),
            sources:app.data.documents.iter().take(2).enumerate().map(|(i,doc)|SourceChunk {
                doc_id:doc.id.clone(), doc_name:doc.name.clone(), source_id:Some(format!("S{}",i+1)), chunk_id:format!("excerpt-{i}"), page_number:Some(4+i as i64),
                document_version:Some("saved".into()), provenance:json!({"index_generation":"idx"}), bounding_box:Some(vec![49.,211.,482.,253.]),
                evidence_text:Some("At 300 K, conductivity increased from 8.2 to 15.6 W/mK as film thickness increased from 50 to 200 nm.".into()), ..Default::default()
            }).collect(),
            ..Default::default()
        })
    ];
    app.chat_scroll.reset(app.messages.len());
    app.selected_answer_id = Some("a".into());
}
