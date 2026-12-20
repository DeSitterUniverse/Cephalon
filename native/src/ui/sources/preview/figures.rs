//! Figures are related to a cited chunk. Their page and crop are independent
//! of the exact quoted text, which can refer to a figure on the next page.
use super::*;
use serde::Deserialize;
use std::collections::HashMap;

/// Borrow only display metadata and PDF coordinates. Never follow an asset URL.
#[derive(Deserialize)]
struct Figure<'a> {
    asset_id: &'a str,
    caption: &'a str,
    mime_type: &'a str,
    page_number: i64,
    bounding_box: [f64; 4],
}

impl SourceChunk {
    fn related_figures(&self, passage: Passage<'_>) -> Vec<Figure<'_>> {
        if !passage.anchor || passage.origin != Origin::Exact || passage.page.is_none() {
            return Vec::new();
        }
        let Some(ids) = self.provenance["asset_ids"].as_array() else {
            return Vec::new();
        };
        // A repeated ID has ambiguous coordinates. Resolve only one-to-one
        // bindings and keep the association order from the indexed chunk.
        let mut assets = HashMap::new();
        for asset in &self.assets {
            if let Some(id) = asset["asset_id"].as_str() {
                assets
                    .entry(id)
                    .and_modify(|v| *v = None)
                    .or_insert(Some(asset));
            }
        }
        ids.iter()
            .filter_map(|id| Figure::deserialize(assets.remove(id.as_str()?)??).ok())
            .filter(|figure| {
                !figure.asset_id.trim().is_empty()
                    && !figure.caption.trim().is_empty()
                    && figure.mime_type.starts_with("image/")
                    && figure.page_number > 0
                    && spans::valid_region(Some(&figure.bounding_box)).is_some()
            })
            .collect()
    }

    pub(super) fn preview_request(
        &self,
        document: &Document,
        passage: Passage<'_>,
        target: &PreviewTarget,
    ) -> Option<PagePreviewRequest> {
        let mut request = self.page_request(document, passage)?;
        match target {
            PreviewTarget::Passage => {}
            PreviewTarget::Page(number) => {
                if !(1..=crate::api::MAX_PDF_PAGES).contains(number)
                    || *number == request.page_number
                {
                    return None;
                }
                request.page_number = *number;
                request.bounding_box = None;
            }
            PreviewTarget::Figure(id) => {
                let figure = self
                    .related_figures(passage)
                    .into_iter()
                    .find(|f| f.asset_id == id)?;
                request.page_number = figure.page_number;
                request.bounding_box = Some(figure.bounding_box);
            }
        }
        Some(request)
    }
}

impl NativeApp {
    pub(super) fn figure_controls(
        &self,
        source: &SourceChunk,
        passage: Passage<'_>,
        target: &PreviewTarget,
        cx: &mut Context<Self>,
    ) -> Option<gpui_kit::Div> {
        let figures = source.related_figures(passage);
        if figures.is_empty() {
            return None;
        }
        let mut controls = div().flex().flex_col().gap_1();
        for (index, figure) in figures.into_iter().enumerate() {
            let figure_target = PreviewTarget::Figure(figure.asset_id.into());
            let (button, label, next) = if target == &figure_target {
                (
                    "view-cited-page".into(),
                    "View cited passage",
                    PreviewTarget::Passage,
                )
            } else {
                (format!("view-figure-{index}"), "View figure", figure_target)
            };
            let caption = format!(
                "p. {} · {}",
                figure.page_number,
                clamp_text(figure.caption.trim(), 100)
            );
            controls = controls.child(
                div().rounded_lg().bg(panel_2()).p_2().flex().flex_col().gap_1()
                    .child(div().text_size(px(12.)).text_color(muted()).child(caption.clone()))
                    .child(div().flex().child(
                        Button::new(button)
                            .compact()
                            .secondary()
                            .label(label)
                            .accessibility_label(format!("{label} · {caption}"))
                            .tooltip("Switch between the cited text and its related figure on this device")
                            .on_click(cx.listener(move |app, _, _, cx| {
                                app.request_preview(next.clone(), cx)
                            })),
                    )),
            );
        }
        Some(controls)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linked_figure() -> (Document, SourceChunk) {
        let document = Document {
            id: "doc".into(),
            path: "study.pdf".into(),
            status: "ready".into(),
            chunks: 1,
            content_hash: Some("v".into()),
            active_generation: Some("g".into()),
            ..Default::default()
        };
        let source = SourceChunk {
            doc_id: "doc".into(),
            chunk_id: "body".into(),
            document_version: Some("v".into()),
            page_number: Some(1),
            evidence_text: Some("See Fig. 3".into()),
            provenance: json!({
                "index_generation":"g", "asset_ids":["image"],
                "evidence_spans":[{"resolution":"exact", "chunk_id":"body", "page_number":1,
                    "evidence_start":0, "evidence_end":10, "bounding_box":[1,2,3,4]}]
            }),
            assets: vec![json!({
                "asset_id":"image", "page_number":2, "caption":"Figure 3. Effect size",
                "bounding_box":[30,40.5,320,580], "mime_type":"image/png"
            })],
            ..Default::default()
        };
        (document, source)
    }

    #[test]
    fn figure_keeps_the_document_snapshot_but_has_its_own_page_and_bounds() {
        let (mut document, source) = linked_figure();
        let passage = source.passages(None).selected();
        let target = PreviewTarget::Figure("image".into());
        let figure = source.preview_request(&document, passage, &target).unwrap();
        let citation = source
            .preview_request(&document, passage, &PreviewTarget::Passage)
            .unwrap();
        assert_eq!(figure.doc_id, citation.doc_id);
        assert_eq!(figure.document_version, citation.document_version);
        assert_eq!(figure.index_generation, citation.index_generation);
        assert_eq!(figure.page_number, 2);
        assert_eq!(figure.bounding_box, Some([30., 40.5, 320., 580.]));
        assert_eq!(citation.page_number, 1);
        assert_eq!(citation.bounding_box, Some([1., 2., 3., 4.]));
        document.active_generation = Some("later".into());
        assert!(source
            .preview_request(&document, passage, &target)
            .is_none());
    }

    #[test]
    fn browsing_a_figure_page_never_inherits_its_crop() {
        let (mut document, source) = linked_figure();
        let passage = source.passages(None).selected();
        let request = source
            .preview_request(&document, passage, &PreviewTarget::Page(2))
            .unwrap();
        assert_eq!(request.page_number, 2);
        assert_eq!(request.bounding_box, None);
        assert_eq!(request.document_version, "v");
        assert_eq!(request.index_generation.as_deref(), Some("g"));
        for invalid in [-1, 0, 1, crate::api::MAX_PDF_PAGES + 1] {
            assert!(source
                .preview_request(&document, passage, &PreviewTarget::Page(invalid))
                .is_none());
        }
        document.active_generation = Some("new".into());
        assert!(source
            .preview_request(&document, passage, &PreviewTarget::Page(2))
            .is_none());
    }

    #[test]
    fn only_well_placed_captioned_images_bound_to_the_exact_anchor_can_be_viewed() {
        let (document, source) = linked_figure();
        let available = |s: &SourceChunk| {
            s.preview_request(
                &document,
                s.passages(None).selected(),
                &PreviewTarget::Figure("image".into()),
            )
            .is_some()
        };
        assert!(available(&source));
        for (key, value) in [
            ("asset_id", json!("other")),
            ("caption", json!("  ")),
            ("caption", Value::Null),
            ("mime_type", json!("text/html")),
            ("page_number", json!(0)),
            ("bounding_box", json!([10, 40, 20, 30])),
            ("bounding_box", json!([-1, 0, 3, 5])),
            ("bounding_box", json!([1, 2, 3])),
            ("bounding_box", Value::Null),
        ] {
            let mut malformed = source.clone();
            malformed.assets[0][key] = value;
            assert!(!available(&malformed), "{key}");
        }
        for (key, value) in [
            ("chunk_id", json!("sibling")),
            ("resolution", json!("ambiguous")),
            ("resolution", json!("typed")),
            ("document_version", json!("other")),
        ] {
            let mut other = source.clone();
            other.provenance["evidence_spans"][0][key] = value;
            assert!(!available(&other), "{key}");
        }
        let mut duplicate = source.clone();
        duplicate.assets.push(source.assets[0].clone());
        assert!(!available(&duplicate));
        let mut legacy = source.clone();
        legacy.provenance = json!({"index_generation":"g","asset_ids":["image"]});
        assert!(!available(&legacy));
    }
}
