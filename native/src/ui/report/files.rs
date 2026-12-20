use super::*;
use std::io::{ErrorKind, Read};

fn valid_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "md" | "markdown" | "txt"))
}

pub(super) fn validate_text(text: &str) -> Result<(), &'static str> {
    if text.len() > MAX_REPORT_BYTES {
        return Err("Reports must be 1 MiB or smaller.");
    }
    if text.contains('\0') {
        return Err("Reports cannot contain binary data.");
    }
    Ok(())
}

pub(super) fn read_text(file: impl Read) -> Result<String, &'static str> {
    let mut bytes = Vec::new();
    file.take(MAX_REPORT_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "Could not read the selected report.")?;
    if bytes.len() > MAX_REPORT_BYTES {
        return Err("Choose a report of up to 1 MiB.");
    }
    let text = String::from_utf8(bytes).map_err(|_| "Open a UTF-8 Markdown or text file.")?;
    validate_text(&text)?;
    Ok(text)
}

pub(super) fn open_markdown(path: &Path) -> Result<String, &'static str> {
    if !valid_extension(path) || !path.is_file() {
        return Err("Choose a Markdown or text file.");
    }
    let file = std::fs::File::open(path).map_err(|_| "Could not open the selected report.")?;
    let mut text = read_text(file)?;
    if text.starts_with('\u{feff}') {
        text.remove(0);
    }
    Ok(text)
}

pub(super) fn save_markdown(path: &Path, text: &str) -> Result<(), &'static str> {
    if !valid_extension(path) {
        return Err("Choose a .md, .markdown or .txt filename.");
    }
    validate_text(text)?;
    outputs::save_new(path, text).map_err(|error| match error.kind() {
        ErrorKind::AlreadyExists => "That file exists. Choose a new name to keep both copies.",
        _ => "Could not save the report. Try another location.",
    })
}

impl NativeApp {
    pub(in crate::ui) fn save_report(&mut self, cx: &mut Context<Self>) {
        if self.research.private {
            return;
        }
        let snapshot = self.inputs.report.read(cx).text().clone();
        if snapshot.len() > MAX_REPORT_BYTES {
            self.notify("Shorten the report to 1 MiB before saving.", yellow(), cx);
            return;
        }
        let text = snapshot.to_string();
        if text.trim().is_empty() {
            self.notify("Add text to the report first.", yellow(), cx);
            return;
        }
        if let Err(reason) = validate_text(&text) {
            self.notify(reason, red(), cx);
            return;
        }
        let prompt = cx.prompt_for_new_path(Path::new("."), Some("Research report.md"));
        cx.spawn(async move |this, cx| {
            let Some(path) = prompt.await.ok().and_then(Result::ok).flatten() else {
                return;
            };
            let allowed = this
                .update(cx, |app, cx| {
                    if app.research.private {
                        return false;
                    }
                    if app.inputs.report.read(cx).text() != &snapshot {
                        app.notify(
                            "The report changed. Save again to include your edits.",
                            yellow(),
                            cx,
                        );
                        return false;
                    }
                    true
                })
                .unwrap_or(false);
            if !allowed {
                return;
            }
            let result = smol::unblock(move || save_markdown(&path, &text)).await;
            let _ = this.update(cx, |app, cx| match result {
                Ok(()) if app.inputs.report.read(cx).text() == &snapshot => {
                    app.report_state.saved = snapshot;
                    app.report_state.schedule(None, cx);
                    app.notify("Report saved.", green(), cx);
                }
                Ok(()) => app.notify("Copy saved. Later edits are still unsaved.", yellow(), cx),
                Err(reason) => app.notify(reason, red(), cx),
            });
        })
        .detach();
    }

    pub(super) fn open_report(&mut self, cx: &mut Context<Self>) {
        if self.research.private {
            return;
        }
        if self.report_unsaved() {
            self.notify(
                "Save or clear your draft before opening another report.",
                yellow(),
                cx,
            );
            return;
        }
        // Opening resets the history and cancels the queued task. Finish any
        // pending cleanup first so a saved draft cannot return on restart.
        if matches!(self.report_state.autosave, Autosave::Pending) {
            if let Err(reason) = self.report_state.flush(false) {
                self.report_state.autosave = Autosave::Failed(reason);
                self.notify(reason, red(), cx);
                return;
            }
            self.report_state.autosave = Autosave::Ready;
        }
        let prompt = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Open report".into()),
        });
        let handle = self.window_handle;
        let revision = self.report_state.revision;
        cx.spawn(async move |this, cx| {
            let Some(path) = prompt
                .await
                .ok()
                .and_then(Result::ok)
                .flatten()
                .and_then(|paths| paths.into_iter().next())
            else {
                return;
            };
            let result = smol::unblock(move || open_markdown(&path)).await;
            let _ = cx.update_window(handle, |_, window, cx| {
                let _ = this.update(cx, |app, cx| {
                    if app.research.private || !app.right_open || app.panel != Panel::Report {
                        return;
                    }
                    if revision != app.report_state.revision {
                        app.notify("The draft changed. Your edits are safe.", yellow(), cx);
                        return;
                    }
                    match result {
                        Ok(text) => app.load_report(text, false, window, cx),
                        Err(reason) => app.notify(reason, red(), cx),
                    }
                });
            });
        })
        .detach();
    }
}
