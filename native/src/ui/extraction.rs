//! The current OCR configuration describes a future import. A document's
//! extraction notes and a citation's origin belong to the saved index.
use super::*;
use crate::api::OcrSettings;

#[derive(Default)]
pub(super) struct ExtractionView {
    pub(super) note_page: usize,
    show_help: bool,
}

impl Document {
    pub(super) fn note_count(&self) -> usize {
        self.parse_warning_count.max(self.parse_warnings.len())
    }

    pub(super) fn note_summary(&self) -> String {
        match self.note_count() {
            1 => "1 extraction note".into(),
            n => format!("{n} extraction notes"),
        }
    }

    pub(super) fn is_pdf(&self) -> bool {
        if self.path.is_empty() {
            self.kind.as_deref().is_some_and(|kind| {
                matches!(
                    kind.to_ascii_lowercase().as_str(),
                    "pdf" | ".pdf" | "application/pdf"
                )
            }) || self.name.to_ascii_lowercase().ends_with(".pdf")
        } else {
            std::path::Path::new(&self.path)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("pdf"))
        }
    }
}

impl OcrSettings {
    fn guidance(&self) -> Option<(&'static str, String)> {
        match self.status.as_str() {
            "configured" => {
                let limit = match self.max_pages {
                    None | Some(0) => String::new(),
                    Some(1) => " for one page per PDF".into(),
                    Some(n) => format!(" for up to {n} pages per PDF"),
                };
                let help = format!(
                    "Cephalon tries local Tesseract{limit} when text is missing or damaged. \
                     Check extraction notes after import."
                );
                Some(("PDF scans · OCR configured", help))
            }
            "disabled" => Some((
                "PDF scans · OCR off",
                "Install Tesseract with English language data. Set CEPHALON_OCR=1 and restart \
                 Cephalon. Reindex existing files or retry failed imports."
                    .into(),
            )),
            "unavailable" => {
                let hint = self
                    .message
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or(
                        "Set CEPHALON_TESSERACT_BIN to the full path of the Tesseract executable.",
                    );
                Some((
                    "PDF scans · OCR unavailable",
                    format!(
                        "{hint} Restart Cephalon. Reindex existing files or retry failed imports."
                    ),
                ))
            }
            _ => None,
        }
    }
}

impl NativeApp {
    pub(super) fn extraction_notes(&self, doc: &Document, cx: &mut Context<Self>) -> gpui_kit::Div {
        const PAGE: usize = 2;
        let notes = &doc.parse_warnings;
        let total = doc.note_count();
        let page = self
            .extraction
            .note_page
            .min(notes.len().saturating_sub(1) / PAGE);
        let first = page * PAGE;
        let end = (first + PAGE).min(notes.len());
        let mut panel = div()
            .flex()
            .flex_col()
            .gap_2()
            .p_2()
            .rounded_lg()
            .bg(panel_2())
            .min_w_0()
            .text_size(px(12.))
            .child(div().text_color(yellow()).child(doc.note_summary()));
        if notes.is_empty() {
            let id = doc.id.clone();
            return panel.child(
                Button::new("load-document-notes")
                    .label("Load notes")
                    .compact()
                    .secondary()
                    .on_click(
                        cx.listener(move |app, _, _, cx| app.select_document(id.clone(), cx)),
                    ),
            );
        }
        if notes.len() < total {
            panel = panel.child(div().text_color(muted()).child(format!(
                "Showing {} of {total} notes, with the most important first.",
                notes.len()
            )));
        }
        if notes.len() > PAGE {
            panel = panel.child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .justify_between()
                    .child(
                        Button::new("previous-document-notes")
                            .icon(gpui_kit::assets::IconName::ChevronLeft)
                            .compact()
                            .secondary()
                            .disabled(page == 0)
                            .accessibility_label("Previous extraction notes")
                            .on_click(cx.listener(move |app, _, _, cx| {
                                app.extraction.note_page = page.saturating_sub(1);
                                cx.notify();
                            })),
                    )
                    .child(format!("{}–{end} of {}", first + 1, notes.len()))
                    .child(
                        Button::new("next-document-notes")
                            .icon(gpui_kit::assets::IconName::ChevronRight)
                            .compact()
                            .secondary()
                            .disabled(end >= notes.len())
                            .accessibility_label("Next extraction notes")
                            .on_click(cx.listener(move |app, _, _, cx| {
                                app.extraction.note_page = page + 1;
                                cx.notify();
                            })),
                    ),
            );
        }
        let id = doc.id.clone();
        panel
            .children(notes[first..end].iter().map(|note| {
                div()
                    .text_color(text())
                    .whitespace_normal()
                    .child(note.clone())
            }))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_1()
                    .child(self.reindex_button(&id, cx))
                    .child(
                        Button::new("copy-document-notes")
                            .label("Copy notes")
                            .tooltip("Copy every available note for this file")
                            .compact()
                            .ghost()
                            .accessibility_label(if notes.len() == 1 {
                                "Copy extraction note".to_owned()
                            } else {
                                format!("Copy {} available extraction notes", notes.len())
                            })
                            .on_click(cx.listener(move |app, _, _, cx| {
                                if let Some(doc) = app.data.document(&id) {
                                    cx.write_to_clipboard(gpui_kit::ClipboardItem::new_string(
                                        doc.parse_warnings.join("\n"),
                                    ));
                                    app.notify("Extraction notes copied.", green(), cx);
                                }
                            })),
                    ),
            )
            .when(doc.is_pdf(), |panel| {
                panel.child(self.ocr_status(cx)).child(
                    div()
                        .text_color(muted())
                        .child("Reindex to apply OCR changes to this file."),
                )
            })
    }

    pub(super) fn ocr_status(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let ocr = self
            .data
            .health
            .as_ref()
            .and_then(|health| health.ocr.as_ref());
        let Some((title, instructions)) = ocr.and_then(OcrSettings::guidance) else {
            return div()
                .text_size(px(12.))
                .text_color(muted())
                .child("PDF scans · OCR status unknown");
        };
        let configured = ocr.is_some_and(|ocr| ocr.status == "configured");
        let expanded = self.extraction.show_help;
        div()
            .flex()
            .flex_col()
            .gap_1()
            .min_w_0()
            .text_size(px(12.))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_1()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_color(if configured { text() } else { yellow() })
                            .child(title),
                    )
                    .child(
                        Button::new("ocr-help")
                            .label(if expanded {
                                "Hide"
                            } else if configured {
                                "Details"
                            } else {
                                "Setup"
                            })
                            .accessibility_label(format!("{title} · Show or hide instructions"))
                            .aria_expanded(expanded)
                            .compact()
                            .secondary()
                            .on_click(cx.listener(|app, _, _, cx| {
                                app.extraction.show_help = !app.extraction.show_help;
                                cx.notify();
                            })),
                    ),
            )
            .when(!configured, |card| {
                card.child(
                    div()
                        .text_color(muted())
                        .child("Scanned pages may be missing from search."),
                )
            })
            .when(expanded, |card| {
                card.child(
                    div()
                        .whitespace_normal()
                        .text_color(text())
                        .child(instructions.clone()),
                )
                .child(
                    Button::new("copy-ocr-help")
                        .label("Copy OCR instructions")
                        .compact()
                        .ghost()
                        .on_click(cx.listener(move |app, _, _, cx| {
                            cx.write_to_clipboard(gpui_kit::ClipboardItem::new_string(
                                instructions.clone(),
                            ));
                            app.notify("OCR instructions copied.", green(), cx);
                        })),
                )
            })
    }
}
