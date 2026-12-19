mod api;
mod backend;
mod ui;

use backend::BackendService;
use gpui_kit::component::Root;
use gpui_kit::{px, size, App, AppContext, Bounds, WindowBounds, WindowOptions};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use ui::NativeApp;

fn main() {
    gpui_kit::application()
        .with_assets(gpui_kit::assets::Assets)
        .run(|cx: &mut App| {
            gpui_kit::init(cx);
            ui::init_theme(cx);
            ui::bind_form_keys(cx);
            let api = api::ApiClient::configured();
            let backend = Arc::new(BackendService::new());
            let stop = Arc::new(AtomicBool::new(false));
            let quit_backend = backend.clone();
            let quit_stop = stop.clone();
            let _ = cx.on_app_quit(move |_cx| {
                quit_stop.store(true, std::sync::atomic::Ordering::Relaxed);
                quit_backend.shutdown();
                async {}
            });
            let bounds = Bounds::centered(None, size(px(1660.), px(1060.)), cx);
            cx.spawn(async move |cx| {
                cx.open_window(
                    WindowOptions {
                        window_bounds: Some(WindowBounds::Windowed(bounds)),
                        window_min_size: Some(size(px(1180.), px(720.))),
                        titlebar: Some(gpui_kit::TitlebarOptions {
                            title: Some("Cephalon".into()),
                            ..Default::default()
                        }),
                        icon: application_icon(),
                        ..Default::default()
                    },
                    move |window, cx| {
                        let view = cx.new(|cx| NativeApp::new(api, backend, stop, window, cx));
                        cx.new(|cx| Root::new(view, window, cx))
                    },
                )
                .await
                .expect("failed to open Cephalon window");
            })
            .detach();
        });
}

fn application_icon() -> Option<Arc<image::RgbaImage>> {
    image::load_from_memory(include_bytes!("../../assets/cephalon.png"))
        .ok()
        .map(|image| Arc::new(image.to_rgba8()))
}
