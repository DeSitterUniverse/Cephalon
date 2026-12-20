use super::*;
use crate::ui::kit_input_tests::workspace;
use gpui_kit::test::TestWindowExt;
use gpui_kit::TestAppContext;
use std::{fs, path::PathBuf};

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "cephalon-report-{:016x}",
            getrandom::u64().unwrap()
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn draft(&self) -> PathBuf {
        self.0.join("report-recovery/draft.md")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn recovery_is_exclusive_and_old_writes_cannot_undo_a_save_or_clear() {
    let dir = Scratch::new();
    let (store, initial) = Store::open(&dir.0).unwrap();
    assert!(initial.is_none());
    store.update(1, Some("first".into())).unwrap();
    assert!(Store::open(&dir.0).is_err());
    store.update(3, Some("Café · 2 μm".into())).unwrap();
    store.update(2, Some("late".into())).unwrap();
    drop(store);
    let (store, text) = Store::open(&dir.0).unwrap();
    assert_eq!(text.as_deref(), Some("Café · 2 μm"));
    store.update(2, None).unwrap();
    store.update(1, Some("removed".into())).unwrap();
    assert!(!dir.draft().exists());
}

#[test]
fn malformed_or_externally_modified_recovery_is_preserved() {
    let dir = Scratch::new();
    let (store, _) = Store::open(&dir.0).unwrap();
    store.update(1, Some("initial".into())).unwrap();
    fs::write(dir.draft(), b"external").unwrap();
    assert!(store.update(2, Some("next".into())).is_err());
    assert!(store.update(3, None).is_err());
    assert_eq!(fs::read(dir.draft()).unwrap(), b"external");
    fs::remove_file(dir.draft()).unwrap();
    store.update(4, None).unwrap();
    store.update(5, Some("new work".into())).unwrap();
    assert_eq!(fs::read(dir.draft()).unwrap(), b"new work");
    drop(store);
    for bad in [vec![0xff], vec![0], vec![b'A'; MAX_REPORT_BYTES + 1]] {
        fs::write(dir.draft(), &bad).unwrap();
        assert!(Store::open(&dir.0).is_err());
        assert_eq!(fs::read(dir.draft()).unwrap(), bad);
    }
}

#[test]
fn save_open_and_recovery_apply_the_same_utf8_byte_limit() {
    let dir = Scratch::new();
    let (store, _) = Store::open(&dir.0).unwrap();
    let path = dir.0.join("test.MD");
    let text = "μ".repeat(MAX_REPORT_BYTES / 2);
    let oversized = format!("{text}a");
    assert!(files::save_markdown(&path, &oversized).is_err());
    assert!(files::save_markdown(&path, "binary\0data").is_err());
    assert!(files::save_markdown(&dir.0.join("test.html"), "note").is_err());
    assert!(!path.exists());
    files::save_markdown(&path, &text).unwrap();
    assert!(files::save_markdown(&path, "replacement").is_err());
    assert_eq!(files::open_markdown(&path).unwrap(), text);
    store.update(1, Some(text.clone())).unwrap();
    assert!(store.update(2, Some(oversized)).is_err());
    assert_eq!(fs::read_to_string(dir.draft()).unwrap(), text);
    fs::write(&path, "\u{feff}Café").unwrap();
    assert_eq!(files::open_markdown(&path).unwrap(), "Café");
}

#[gpui_kit::test]
fn editing_recovers_across_panels_and_only_writes_the_shared_report(cx: &mut TestAppContext) {
    cx.executor().allow_parking();
    cx.update(|cx| cx.set_reduce_motion(true));
    let dir = Scratch::new();
    {
        let (store, _) = Store::open(&dir.0).unwrap();
        store.update(1, Some("Observation".into())).unwrap();
    }
    let (handle, app) = workspace(cx, 1420., 980.);
    cx.update_window(handle.into(), |_, window, cx| {
        app.update(cx, |app, cx| {
            assert!(app.report_state.store.is_err());
            app.restore_report(&dir.0, window, cx);
            assert!(matches!(app.report_state.autosave, Autosave::Recovered));
            assert!(app.report_unsaved());
            assert_eq!(app.inputs.report.read(cx).value().as_ref(), "Observation");
            app.append_report("2 μm", window, cx);
        });
    })
    .unwrap();
    cx.run_until_parked();
    app.update(cx, |app, cx| {
        assert!(matches!(app.report_state.autosave, Autosave::Pending));
        app.open_report(cx);
        app.switch_chat(None, true, cx);
        assert!(!app.report_unsaved());
    });
    assert!(!cx.did_prompt_for_paths());
    cx.update_window(handle.into(), |_, window, cx| {
        app.update(cx, |app, cx| {
            app.append_report("private excerpt", window, cx);
            app.save_report(cx);
        });
    })
    .unwrap();
    assert!(!cx.did_prompt_for_new_path());
    cx.executor().advance_clock(Duration::from_secs(1));
    let deadline = Instant::now() + Duration::from_secs(8);
    while app.read_with(cx, |app, _| {
        matches!(app.report_state.autosave, Autosave::Pending)
    }) {
        cx.run_until_parked();
        assert!(Instant::now() < deadline, "Autosave did not finish");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        fs::read_to_string(dir.draft()).unwrap(),
        "Observation\n\n---\n\n2 μm"
    );

    cx.update_window(handle.into(), |_, window, cx| {
        app.update(cx, |app, cx| {
            app.switch_chat(None, false, cx);
            app.append_report("final edit", window, cx);
        });
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(handle.into(), |_, window, cx| {
        app.update(cx, |app, cx| assert!(app.can_close_report(window, cx)));
        assert!(fs::read_to_string(dir.draft())
            .unwrap()
            .ends_with("final edit"));
        window.render_frame(cx);
        window.click("report-clear", cx);
        window.within("dialog").click("cancel", cx);
        assert!(dir.draft().exists());
        window.click("report-clear", cx);
        window.within("dialog").click("ok", cx);
        assert!(!dir.draft().exists());
        assert!(!app.read(cx).report_unsaved());
        assert!(app.read(cx).inputs.report.read(cx).value().is_empty());
    })
    .unwrap();
}

#[gpui_kit::test]
fn unavailable_recovery_guards_close_and_keeps_the_editor(cx: &mut TestAppContext) {
    cx.update(|cx| cx.set_reduce_motion(true));
    let (handle, app) = workspace(cx, 1420., 980.);
    cx.update_window(handle.into(), |_, window, cx| {
        app.update(cx, |app, cx| app.append_report("keep me", window, cx));
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(handle.into(), |_, window, cx| {
        app.update(cx, |app, cx| assert!(!app.can_close_report(window, cx)));
        window.render_frame(cx);
        window.within("dialog").click("cancel", cx);
        assert_eq!(
            app.read(cx).inputs.report.read(cx).value().as_ref(),
            "keep me"
        );
    })
    .unwrap();
}

#[gpui_kit::test]
fn ctrl_s_preserves_failed_cleanup_until_open_or_close_can_retry(cx: &mut TestAppContext) {
    cx.executor().allow_parking();
    cx.update(|cx| cx.set_reduce_motion(true));
    let dir = Scratch::new();
    let copy = dir.0.join("saved.md");
    {
        let (store, _) = Store::open(&dir.0).unwrap();
        store.update(1, Some("Recovered text".into())).unwrap();
    }
    let (handle, app) = workspace(cx, 1420., 980.);
    cx.update_window(handle.into(), |_, window, cx| {
        app.update(cx, |app, cx| {
            app.restore_report(&dir.0, window, cx);
            app.choose_panel(Panel::Report, cx);
        });
        window.render_frame(cx);
        app.read(cx)
            .inputs
            .report
            .read(cx)
            .focus_handle(cx)
            .focus(window, cx);
        window.press("ctrl-s", cx);
    })
    .unwrap();
    assert!(cx.did_prompt_for_new_path());
    // Simulate a cleanup conflict independently of platform file permissions.
    fs::write(dir.draft(), b"another writer").unwrap();
    cx.simulate_new_path_selection(|_| Some(copy.clone()));
    let deadline = Instant::now() + Duration::from_secs(8);
    while !app.read_with(cx, |app, _| app.report_state.cleanup_failed()) {
        cx.run_until_parked();
        assert!(
            Instant::now() < deadline,
            "Expected failed cleanup after Save as"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(fs::read(&copy).unwrap(), b"Recovered text");
    app.update(cx, |app, cx| {
        assert!(!app.report_unsaved());
        app.open_report(cx);
        assert!(app.report_state.cleanup_failed());
    });
    assert!(!cx.did_prompt_for_paths());
    cx.update_window(handle.into(), |_, window, cx| {
        app.update(cx, |app, cx| assert!(!app.can_close_report(window, cx)));
        window.render_frame(cx);
        window.within("dialog").click("cancel", cx);
        window.click("report-retry-cleanup", cx);
        assert!(app.read(cx).report_state.cleanup_failed());
    })
    .unwrap();
    assert_eq!(fs::read(dir.draft()).unwrap(), b"another writer");

    // Only the originally owned contents may be deleted by a retry.
    fs::write(dir.draft(), b"Recovered text").unwrap();
    app.update(cx, |app, cx| {
        app.open_report(cx);
        assert!(matches!(app.report_state.autosave, Autosave::Ready));
    });
    assert!(cx.did_prompt_for_paths());
    assert!(!dir.draft().exists());
    cx.simulate_path_prompt_response(|_| None);
    cx.run_until_parked();
    cx.update_window(handle.into(), |_, window, cx| {
        app.update(cx, |app, cx| app.append_report("Later work", window, cx));
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(handle.into(), |_, window, cx| {
        app.update(cx, |app, cx| assert!(app.can_close_report(window, cx)));
    })
    .unwrap();
    assert_eq!(
        fs::read_to_string(dir.draft()).unwrap(),
        "Recovered text\n\n---\n\nLater work"
    );
}

#[gpui_kit::test]
fn oversized_edits_can_be_copied_whole_and_shortening_resumes_recovery(cx: &mut TestAppContext) {
    cx.update(|cx| cx.set_reduce_motion(true));
    let dir = Scratch::new();
    let (handle, app) = workspace(cx, 1420., 980.);
    let text = format!("{}end", "µ".repeat(MAX_REPORT_BYTES / 2));
    let editor = app.read_with(cx, |app, _| app.inputs.report.clone());
    cx.update_window(handle.into(), |_, window, cx| {
        app.update(cx, |app, cx| app.restore_report(&dir.0, window, cx));
        editor.update(cx, |editor, cx| {
            editor.replace_all(text.clone(), window, cx)
        });
    })
    .unwrap();
    cx.run_until_parked();
    app.update(cx, |app, cx| {
        assert!(app.report_state.oversized());
        app.save_report(cx);
        app.copy_report(cx);
        assert_eq!(cx.read_from_clipboard().unwrap().text().unwrap(), text);
    });
    assert!(!cx.did_prompt_for_new_path());
    assert!(!dir.draft().exists());
    cx.update_window(handle.into(), |_, window, cx| {
        editor.update(cx, |editor, cx| editor.replace_all("shorter", window, cx));
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(handle.into(), |_, window, cx| {
        editor.update(cx, |editor, cx| editor.replace_all("cut\0off", window, cx));
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(handle.into(), |_, window, cx| {
        assert_eq!(editor.read(cx).value().as_ref(), "shorter");
        app.update(cx, |app, cx| {
            assert!(!app.report_state.oversized());
            assert!(app.can_close_report(window, cx));
        });
    })
    .unwrap();
    assert_eq!(fs::read(dir.draft()).unwrap(), b"shorter");
}
