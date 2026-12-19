//! Job event payloads already contain progress. Refresh expensive library
//! summaries once after a burst of completed files, never for every stage.
use super::*;
use crate::api::workbench::{ImportJob, JobFiles};

#[derive(Clone)]
struct FilePage {
    job_id: String,
    offset: usize,
    failed_only: bool,
}

#[derive(Default)]
pub(super) struct ImportQueue {
    jobs: Vec<ImportJob>,
    generation: u64,
    refresh_pending: bool,
    loading: bool,
    error: Option<String>,
    files: Option<JobFiles>,
    file_page: Option<FilePage>,
    file_generation: u64,
}

impl ImportQueue {
    pub(super) fn active_count(&self) -> usize {
        self.jobs.iter().filter(|job| job.active()).count()
    }

    fn update(&mut self, job: ImportJob) {
        self.generation = self.generation.wrapping_add(1);
        self.jobs.retain(|item| item.id != job.id);
        self.jobs.insert(0, job);
        self.jobs.truncate(100);
    }
}

impl NativeApp {
    fn show_job_files(&mut self, id: String, offset: usize, failed: bool, cx: &mut Context<Self>) {
        self.imports.file_page = Some(FilePage {
            job_id: id,
            offset,
            failed_only: failed,
        });
        self.imports.files = None;
        self.refresh_open_files(cx);
        cx.notify();
    }

    fn refresh_open_files(&mut self, cx: &mut Context<Self>) {
        if !self.right_open || self.panel != Panel::Imports {
            return;
        }
        let Some(page) = self.imports.file_page.clone() else {
            return;
        };
        let api = self.api.clone();
        self.imports.file_generation = self.imports.file_generation.wrapping_add(1);
        let generation = self.imports.file_generation;
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || {
                    api.job_files(&page.job_id, page.offset, page.failed_only)
                })
                .await;
                let _ = this.update(cx, |app, cx| {
                    if generation != app.imports.file_generation {
                        return;
                    }
                    match result {
                        Ok(files) => {
                            app.imports.files = Some(files);
                            cx.notify();
                        }
                        Err(err) => {
                            app.imports.file_page = None;
                            app.imports.files = None;
                            app.notify(err.to_string(), red(), cx);
                        }
                    }
                });
            },
        )
        .detach();
    }

    fn render_job_files(&self, files: &JobFiles, cx: &mut Context<Self>) -> gpui_kit::Div {
        let id = files.job_id.clone();
        let back = id.clone();
        let more = id.clone();
        let offset = files.offset;
        let failed = self
            .imports
            .file_page
            .as_ref()
            .is_some_and(|page| page.failed_only);
        let mut panel = div().flex().flex_col().gap_2().child(
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap_1()
                .child(
                    Button::new("files-filter")
                        .label(if failed { "All files" } else { "Failed only" })
                        .compact()
                        .secondary()
                        .on_click(cx.listener(move |app, _, _, cx| {
                            app.show_job_files(id.clone(), 0, !failed, cx)
                        })),
                )
                .child(format!("{} files", files.total))
                .child(
                    Button::new("close-files")
                        .ghost()
                        .compact()
                        .label("Hide")
                        .on_click(cx.listener(|app, _, _, cx| {
                            app.imports.files = None;
                            app.imports.file_page = None;
                            app.imports.file_generation =
                                app.imports.file_generation.wrapping_add(1);
                            cx.notify();
                        })),
                ),
        );
        for (i, file) in files.files.iter().enumerate() {
            let notes = file
                .doc_id
                .as_deref()
                .and_then(|id| self.data.document(id))
                .filter(|doc| doc.note_count() > 0)
                .map(|doc| format!("Current index · {}", doc.note_summary()));
            let name = std::path::Path::new(&file.path)
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or(&file.path);
            panel = panel.child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .p_2()
                    .bg(panel_3())
                    .rounded_lg()
                    .child(
                        div()
                            .text_size(px(12.))
                            .text_color(status_color(&file.status))
                            .child(format!("{} · {name}", file.status)),
                    )
                    .when_some(file.error.clone(), |row, error| {
                        row.child(div().text_color(red()).child(error))
                    })
                    .when_some(notes.clone(), |row, notes| {
                        row.child(div().text_size(px(12.)).text_color(yellow()).child(notes))
                    })
                    .when_some(file.doc_id.clone(), |row, id| {
                        let label = match notes {
                            Some(info) => format!("Inspect {name} · {info}"),
                            None => format!("Inspect {name}"),
                        };
                        row.child(
                            Button::new(format!("job-file-{i}"))
                                .label("Inspect")
                                .accessibility_label(label)
                                .compact()
                                .ghost()
                                .tooltip(file.path.clone())
                                .on_click(cx.listener(move |app, _, _, cx| {
                                    app.select_document(id.clone(), cx)
                                })),
                        )
                    }),
            );
        }
        panel.when(files.total > 15, |panel| {
            panel.child(
                div()
                    .flex()
                    .gap_1()
                    .child(
                        Button::new("prev-files")
                            .label("Previous")
                            .compact()
                            .secondary()
                            .disabled(offset == 0)
                            .on_click(cx.listener(move |app, _, _, cx| {
                                app.show_job_files(
                                    back.clone(),
                                    offset.saturating_sub(15),
                                    failed,
                                    cx,
                                )
                            })),
                    )
                    .child(
                        Button::new("next-files")
                            .label("Next")
                            .compact()
                            .secondary()
                            .disabled(offset + 15 >= files.total)
                            .on_click(cx.listener(move |app, _, _, cx| {
                                app.show_job_files(more.clone(), offset + 15, failed, cx)
                            })),
                    ),
            )
        })
    }
    pub(super) fn receive_job(&mut self, value: &Value, cx: &mut Context<Self>) {
        if let Ok(job) =
            serde_json::from_value::<ImportJob>(value.get("payload").unwrap_or(value).clone())
        {
            let completed = !job.active();
            // The files endpoint is a separate snapshot. Update only the
            // inspected job at completion, never on each progress event.
            if completed
                && self
                    .imports
                    .file_page
                    .as_ref()
                    .is_some_and(|page| page.job_id == job.id)
            {
                self.refresh_open_files(cx);
            }
            self.imports.update(job);
            if completed {
                self.schedule_index_refresh(cx);
            }
        } else if !self.imports.loading {
            self.refresh_jobs(cx);
        }
    }

    pub(super) fn schedule_index_refresh(&mut self, cx: &mut Context<Self>) {
        if self.imports.refresh_pending {
            return;
        }
        self.imports.refresh_pending = true;
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                smol::Timer::after(Duration::from_millis(250)).await;
                let _ = this.update(cx, |this, cx| {
                    this.imports.refresh_pending = false;
                    this.refresh_documents(cx);
                    if matches!(this.panel, Panel::Settings | Panel::Imports | Panel::Health) {
                        this.refresh_reindex_progress(cx);
                    }
                    if this.panel == Panel::Health {
                        this.refresh_index_health(cx);
                    }
                });
            },
        )
        .detach();
    }

    pub(super) fn refresh_jobs(&mut self, cx: &mut Context<Self>) {
        if self.imports.loading {
            return;
        }
        self.refresh_open_files(cx);
        self.imports.loading = true;
        let generation = self.imports.generation;
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.jobs()).await;
                let _ = this.update(cx, |this, cx| {
                    this.imports.loading = false;
                    match result {
                        Ok(mut jobs) => {
                            this.imports.error = None;
                            if generation != this.imports.generation {
                                // Keep live updates that arrived while this snapshot was in flight.
                                jobs.retain(|item| {
                                    !this.imports.jobs.iter().any(|j| j.id == item.id)
                                });
                                this.imports.jobs.extend(jobs);
                                this.imports.jobs.truncate(100);
                            } else {
                                this.imports.jobs = jobs;
                            }
                        }
                        Err(err) => this.imports.error = Some(err.to_string()),
                    }
                    cx.notify();
                });
            },
        )
        .detach();
    }

    fn change_job(&mut self, id: String, retry: bool, cx: &mut Context<Self>) {
        let api = self.api.clone();
        cx.spawn(
            async move |this: gpui_kit::WeakEntity<Self>, cx: &mut gpui_kit::AsyncApp| {
                let result = smol::unblock(move || api.change_job(&id, retry)).await;
                let _ = this.update(cx, |this, cx| {
                    if let Err(err) = result {
                        this.notify(err.to_string(), red(), cx);
                    }
                    this.refresh_jobs(cx);
                    this.schedule_index_refresh(cx);
                });
            },
        )
        .detach();
    }

    pub(super) fn render_imports(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let queue = &self.imports;
        let with_notes = self.data.index().with_notes;
        let mut panel = div()
            .flex()
            .flex_col()
            .gap_3()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(format!(
                        "{} active · {} recent",
                        queue.active_count(),
                        queue.jobs.len()
                    ))
                    .child(
                        Button::new("refresh-jobs")
                            .label("Refresh")
                            .secondary()
                            .disabled(queue.loading)
                            .on_click(cx.listener(|app, _, _, cx| {
                                app.refresh_jobs(cx);
                                app.refresh_health(cx);
                                app.refresh_documents(cx);
                            })),
                    ),
            )
            .child(self.ocr_status(cx))
            .when(with_notes > 0, |panel| {
                let noun = if with_notes == 1 { "file" } else { "files" };
                panel.child(
                    Button::new("review-extraction-notes")
                        .label(format!("Library · {with_notes} {noun} with notes"))
                        .accessibility_label(format!(
                            "Review all {with_notes} library {noun} with extraction notes"
                        ))
                        .tooltip("Show all files with extraction notes in the library")
                        .compact()
                        .secondary()
                        .on_click(cx.listener(|app, _, _, cx| {
                            app.set_input_text(InputTarget::Search, "", cx);
                            app.status_filter = "notes".into();
                            app.left_open = true;
                            if app.layout != LayoutMode::Wide {
                                app.right_open = false;
                            }
                            cx.notify();
                        })),
                )
            })
            .when_some(queue.error.clone(), |panel, err| {
                panel.child(div().text_color(red()).child(err))
            });
        if queue.jobs.is_empty() {
            return panel.child(div().text_color(muted()).child(if queue.loading {
                "Checking for imports…"
            } else {
                "Imports and reindexing jobs appear here."
            }));
        }
        let mut jobs: Vec<_> = queue.jobs.iter().collect();
        jobs.sort_by_key(|job| !job.active());
        for job in jobs {
            let id = job.id.clone();
            let loading_files = queue.files.is_none()
                && queue
                    .file_page
                    .as_ref()
                    .is_some_and(|page| page.job_id == id);
            let files_id = id.clone();
            let retry = job.retryable();
            let name = std::path::Path::new(&job.path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&job.path);
            let status = job
                .stage
                .as_deref()
                .filter(|_| job.status == "running")
                .unwrap_or(&job.status);
            let percent = job
                .stage_progress
                .filter(|_| job.status == "running")
                .map(|n| format!(" · {n}%"))
                .unwrap_or_default();
            let kind = if job.kind == "reindex" {
                "Reindex"
            } else {
                "Import"
            };
            let card = div()
                .p_3()
                .rounded_lg()
                .bg(panel_2())
                .border_1()
                .border_color(line())
                .flex()
                .flex_col()
                .gap_2()
                .child(
                    div()
                        .text_size(px(12.))
                        .text_color(status_color(&job.status))
                        .child(format!("{kind} · {status}{percent}")),
                )
                .child(div().text_color(text()).child(name.to_owned()))
                .child(div().text_size(px(12.)).text_color(muted()).child(format!(
                    "{} of {} processed · {} skipped",
                    job.processed_files, job.total_files, job.skipped_files
                )))
                .when_some(job.current_file.clone(), |card, file| {
                    card.child(div().text_size(px(12.)).text_color(muted()).child(file))
                })
                .when_some(job.error.clone(), |card, err| {
                    card.child(div().text_size(px(12.)).text_color(red()).child(err))
                })
                .child(
                    Button::new(format!("job-files-{files_id}"))
                        .label(if loading_files {
                            "Loading files…"
                        } else {
                            "Inspect files"
                        })
                        .disabled(loading_files)
                        .ghost()
                        .compact()
                        .on_click(cx.listener(move |app, _, _, cx| {
                            app.show_job_files(files_id.clone(), 0, false, cx)
                        })),
                )
                .when_some(
                    queue.files.as_ref().filter(|files| files.job_id == id),
                    |card, files| card.child(self.render_job_files(files, cx)),
                )
                .when(
                    retry || matches!(job.status.as_str(), "queued" | "running"),
                    |card| {
                        let verb = if retry { "Retry" } else { "Cancel" };
                        card.child(
                            Button::new(format!("job-{id}"))
                                .label(verb)
                                .secondary()
                                .accessibility_label(format!("{verb} {name}"))
                                .on_click(cx.listener(move |app, _, _, cx| {
                                    app.change_job(id.clone(), retry, cx)
                                })),
                        )
                    },
                );
            panel = panel.child(card);
        }
        panel
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stage_change_updates_the_existing_row() {
        let mut queue = ImportQueue::default();
        let mut job = ImportJob {
            id: "job".into(),
            status: "running".into(),
            ..Default::default()
        };
        queue.update(job.clone());
        assert_eq!(queue.active_count(), 1);
        job.status = "cancelled".into();
        queue.update(job);
        assert_eq!(queue.active_count(), 0);
        assert_eq!(queue.jobs.len(), 1);
        assert!(queue.jobs[0].retryable());
    }
}
