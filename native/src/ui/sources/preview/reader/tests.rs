use super::*;
use crate::ui::kit_input_tests::{
    loopback_request, send_page_png, vision_workspace, wait_for_button,
};
use gpui_kit::{test::TestWindowExt, TestAppContext};
use std::net::{TcpListener, TcpStream};

#[test]
fn fit_width_and_page_preserve_aspect_and_reveal_the_region_at_every_scale() {
    let page = Page {
        image: Arc::new(RenderImage::new(vec![image::Frame::new(
            image::RgbaImage::new(600, 900),
        )])),
        highlighted: true,
        region: Some([10, 480, 490, 510]),
    };
    let viewport = size(px(632.), px(332.));
    let mut reader = Reader::default();
    reader.reveal(&page, viewport);
    assert_eq!(reader.scroll.offset(), point(px(0.), px(-440.)));
    reader.settings.zoom = Zoom::Manual(1.5);
    reader.reveal(&page, viewport);
    assert_eq!(reader.scroll.offset(), point(px(0.), px(-680.)));
    reader.settings.zoom = Zoom::Page;
    reader.reveal(&page, viewport);
    assert_eq!(reader.scroll.offset(), point(px(0.), px(0.)));
    let layout = PageLayout::new(&page, viewport, Zoom::Page);
    assert_eq!(layout.image, size(px(200.), px(300.)));
}

fn request(cx: &mut TestAppContext, server: &TcpListener, page: i64, region: Value) -> TcpStream {
    let (stream, route, body) = loopback_request(cx, server);
    assert_eq!(route, "POST /documents/study/page-preview");
    assert_eq!(
        serde_json::from_slice::<Value>(&body).unwrap(),
        json!({
            "document_version":"revision", "index_generation":"generation",
            "page_number":page, "bounding_box":region
        })
    );
    stream
}

#[gpui_kit::test]
fn context_pages_have_no_crop_and_return_to_the_selected_region(cx: &mut TestAppContext) {
    let (server, handle, app) = vision_workspace(cx, |_| {});
    app.update(cx, |app, cx| {
        app.data.health = Some(
            serde_json::from_value(json!({
                "local_vision":{"configured":true, "model":"vision-test", "port":8177}
            }))
            .unwrap(),
        );
        cx.notify();
    });
    let citation = json!([8., 16., 28., 32.]);
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        window.click("preview-page", cx);
    })
    .unwrap();
    send_page_png(request(cx, &server, 2, citation.clone()), true);
    wait_for_button(cx, handle, "expand-page");
    cx.update_window(handle.into(), |_, window, cx| {
        window.click("expand-page", cx);
        assert!(window
            .find("page-position")
            .label()
            .unwrap()
            .contains("Page 2 of 10"));
        assert!(window.try_find("read-region").is_some());
        window.click("page-toggle-excerpt", cx);
        assert!(window.try_find("reader-copy").is_none());
        window.click("page-toggle-excerpt", cx);
        window.click("page-zoom-in", cx);
        window.press("pagedown", cx);
        assert!(window.try_find("cancel-page").is_some());
        assert!(window.try_find("page-jump").is_none());
        assert!(window.try_find("read-region").is_none());
        assert_eq!(window.find("page-next").disabled(), Some(true));
        window.press("pagedown", cx);
    })
    .unwrap();
    // A spurious highlighted header cannot create a crop on a context page.
    send_page_png(request(cx, &server, 3, Value::Null), true);
    wait_for_button(cx, handle, "page-zoom-in");
    cx.update_window(handle.into(), |_, window, cx| {
        assert!(server.accept().is_err());
        assert!(window.try_find("read-region").is_none());
        assert!(window
            .find("page-position")
            .label()
            .unwrap()
            .contains("context only"));
        window.click("page-return", cx);
    })
    .unwrap();
    send_page_png(request(cx, &server, 2, citation), true);
    wait_for_button(cx, handle, "page-jump");
    cx.update_window(handle.into(), |_, window, cx| {
        assert!(window.try_find("read-region").is_some());
        let preview = app.read(cx).evidence.preview.as_ref().unwrap();
        assert!(preview.reader.as_ref().unwrap().settings.zoom == Zoom::Manual(1.25));
        assert_eq!(
            app.read(cx).messages[0].sources[0].quote(),
            "Private excerpt"
        );
        assert!(server.accept().is_err());
        window.press("ctrl-9", cx);
        let preview = app.read(cx).evidence.preview.as_ref().unwrap();
        assert!(preview.reader.as_ref().unwrap().settings.zoom == Zoom::Page);
        window.press("end", cx);
    })
    .unwrap();
    send_page_png(request(cx, &server, 10, Value::Null), false);
    wait_for_button(cx, handle, "page-zoom-in");
    cx.update_window(handle.into(), |_, window, cx| {
        assert_eq!(window.find("page-next").disabled(), Some(true));
        window.press("home", cx);
    })
    .unwrap();
    send_page_png(request(cx, &server, 1, Value::Null), false);
    wait_for_button(cx, handle, "page-zoom-in");
    cx.update_window(handle.into(), |_, window, cx| {
        assert_eq!(window.find("page-previous").disabled(), Some(true));
        window.press("escape", cx);
        assert!(window.try_find("preview-page").is_some());
        assert!(window.try_find("expand-page").is_none());
    })
    .unwrap();
}

#[gpui_kit::test]
fn page_errors_retry_in_the_reader_and_cancellation_ignores_late_results(cx: &mut TestAppContext) {
    use std::io::Write;
    let (server, handle, app) = vision_workspace(cx, |_| {});
    let citation = json!([8., 16., 28., 32.]);
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        window.click("preview-page", cx);
    })
    .unwrap();
    send_page_png(request(cx, &server, 2, citation.clone()), true);
    wait_for_button(cx, handle, "expand-page");
    cx.update_window(handle.into(), |_, window, cx| {
        window.click("expand-page", cx);
        window.click("page-next", cx);
    })
    .unwrap();
    let mut failed = request(cx, &server, 3, Value::Null);
    write!(
        failed,
        "HTTP/1.1 429 Too Many Requests\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
    )
    .unwrap();
    drop(failed);
    wait_for_button(cx, handle, "retry-reader");
    cx.update_window(handle.into(), |_, window, cx| {
        assert!(window
            .find("reader-message")
            .label()
            .unwrap()
            .contains("busy"));
        assert!(window.try_find("reader-copy").is_some());
        window.click("retry-reader", cx);
    })
    .unwrap();
    let delayed = request(cx, &server, 3, Value::Null);
    cx.update_window(handle.into(), |_, window, cx| {
        window.press("escape", cx);
        assert!(app.read(cx).evidence.preview.is_none());
        window.click("preview-page", cx);
    })
    .unwrap();
    let latest = request(cx, &server, 2, citation);
    send_page_png(delayed, false);
    send_page_png(latest, true);
    wait_for_button(cx, handle, "expand-page");
    cx.update_window(handle.into(), |_, window, cx| {
        window.click("expand-page", cx);
        assert!(window
            .find("page-position")
            .label()
            .unwrap()
            .contains("Page 2 of 10"));
        assert!(window.try_find("page-jump").is_some());
    })
    .unwrap();
}

#[gpui_kit::test]
fn related_figures_have_distinct_highlights_and_return_to_the_exact_excerpt(
    cx: &mut TestAppContext,
) {
    let (server, handle, app) = vision_workspace(cx, |source| {
        source.provenance["evidence_spans"] = json!([{
            "resolution":"exact", "chunk_id":"first", "page_number":2,
            "evidence_start":0, "evidence_end":15, "bounding_box":[8,16,28,32]
        }]);
        source.provenance["asset_ids"] = json!(["chart"]);
        source.assets = vec![json!({
            "asset_id":"chart", "caption":"Figure 1. Observations", "mime_type":"image/png",
            "page_number":3, "bounding_box":[80,110.5,230,340]
        })];
    });
    let citation = json!([8., 16., 28., 32.]);
    cx.update_window(handle.into(), |_, window, cx| {
        window.render_frame(cx);
        window.click("preview-page", cx);
    })
    .unwrap();
    send_page_png(request(cx, &server, 2, citation.clone()), true);
    wait_for_button(cx, handle, "expand-page");
    cx.update_window(handle.into(), |_, window, cx| {
        window.click("expand-page", cx);
        window.click("view-figure-0", cx);
        assert!(window.try_find("page-jump").is_none());
    })
    .unwrap();
    send_page_png(
        request(cx, &server, 3, json!([80., 110.5, 230., 340.])),
        true,
    );
    wait_for_button(cx, handle, "page-fit-whole");
    cx.update_window(handle.into(), |_, window, cx| {
        let status = window.find("page-position");
        assert!(status
            .label()
            .unwrap()
            .contains("Related figure highlighted"));
        assert!(window.try_find("page-return").is_some());
        assert!(window.try_find("view-cited-page").is_some());
        window.press("alt-j", cx);
    })
    .unwrap();
    send_page_png(request(cx, &server, 2, citation), true);
    wait_for_button(cx, handle, "page-jump");
    cx.update_window(handle.into(), |_, window, cx| {
        assert!(window.try_find("view-figure-0").is_some());
        assert!(window.try_find("page-return").is_none());
        assert_eq!(app.read(cx).messages[0].sources[0].location(), "p. 2");
        window.press("ctrl-l", cx);
        assert!(window.try_find("collapse-page").is_none());
        assert!(window.try_find("expand-page").is_some());
    })
    .unwrap();
}
