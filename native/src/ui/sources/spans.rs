//! A saved excerpt can contain text from different pages. The visible offsets
//! are Python Unicode character positions. Chunk offsets refer to a different
//! string and must never be applied to the saved quote.
use super::*;

const OCR_CHECK: &str = "Check numbers, signs, exponents and units against the original PDF.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Origin {
    Exact,
    Table,
    Ambiguous,
    Unresolved,
    Legacy,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Passage<'a> {
    pub text: &'a str,
    pub page: Option<i64>,
    pub region: Option<[f64; 4]>,
    pub origin: Origin,
    pub anchor: bool,
    ocr: bool,
}

pub(super) struct Passages<'a> {
    pub items: Vec<Passage<'a>>,
    pub current: usize,
}

impl<'a> Passages<'a> {
    pub fn selected(&self) -> Passage<'a> {
        self.items[self.current]
    }

    pub fn ocr_notice(&self, source: &SourceChunk, selected: bool) -> Option<String> {
        let shown = if selected {
            std::slice::from_ref(&self.items[self.current])
        } else {
            &self.items
        };
        if !shown.iter().any(|item| item.ocr) {
            return None;
        }
        // The saved regions describe only the retrieval hit. A sibling on
        // the same page has independent recognition quality. Match the PDF
        // parser's low-confidence threshold without scoring the quote itself.
        let low =
            shown.iter().any(|item| item.ocr && item.anchor) && source.has_low_confidence_ocr();
        let origin = if low {
            "Some lines have low OCR confidence."
        } else {
            "Includes OCR text."
        };
        Some(format!("{origin} {OCR_CHECK}"))
    }

    /// Keep pages in reading order. Two passages on one page can still have
    /// separate highlights and are individually reachable with the arrows.
    pub fn pages(&self) -> Vec<(i64, usize)> {
        let mut pages = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for (index, item) in self.items.iter().enumerate() {
            if let Some(page) = item.page.filter(|p| seen.insert(*p)) {
                pages.push((page, index));
            }
        }
        pages
    }
}

pub(super) fn valid_region(bounds: Option<&[f64]>) -> Option<[f64; 4]> {
    let region: [f64; 4] = bounds?.try_into().ok()?;
    let [x0, y0, x1, y1] = region;
    (region.iter().all(|v| v.is_finite() && *v >= 0.) && x1 > x0 && y1 > y0).then_some(region)
}

impl SourceChunk {
    pub(in crate::ui) fn quote_ocr_notice(&self) -> Option<String> {
        self.passages(None).ocr_notice(self, false)
    }

    fn has_low_confidence_ocr(&self) -> bool {
        let Some(page) = self.page_number.filter(|&p| p > 0) else {
            return false;
        };
        let Some(regions) = self.provenance["ocr_regions"].as_array() else {
            return false;
        };
        regions.iter().any(|region| {
            region["page_number"].as_i64() == Some(page)
                && region["confidence"]
                    .as_f64()
                    .is_some_and(|c| (0.0..0.6).contains(&c))
        })
    }

    pub(super) fn page_region(&self) -> Option<[f64; 4]> {
        let table = self.table_id.is_some()
            || self.block_type.as_deref() == Some("table")
            || matches!(self.source_kind.as_deref(), Some("cell" | "table"));
        let text_bounds = valid_region(self.bounding_box.as_deref());
        let table_bounds = valid_region(self.table_bounding_box.as_deref());
        if table {
            table_bounds.or(text_bounds)
        } else {
            text_bounds.or(table_bounds)
        }
    }

    pub(super) fn passages(&self, preferred: Option<usize>) -> Passages<'_> {
        let items = match self.provenance.get("evidence_spans") {
            None => vec![Passage {
                text: self.quote(),
                page: self.page_number.filter(|n| *n > 0),
                region: self.page_region(),
                origin: Origin::Legacy,
                anchor: true,
                ocr: self.block_type.as_deref() == Some("ocr"),
            }],
            Some(spans) => self.read_spans(spans).unwrap_or_else(|| {
                // The complete quote is still useful when the positions were
                // corrupted. Do not attach the original hit's page to this text.
                vec![Passage::unlocated(self.quote(), Origin::Unresolved)]
            }),
        };
        let current = preferred
            .filter(|i| *i < items.len())
            .or_else(|| items.iter().position(|item| item.page.is_some()))
            .unwrap_or(0);
        Passages { items, current }
    }

    fn read_spans(&self, spans: &Value) -> Option<Vec<Passage<'_>>> {
        let spans = spans.as_array().filter(|spans| !spans.is_empty())?;
        let text = self.evidence_text.as_deref()?;
        let mut chars = text.chars();
        let mut previous = 0;
        let mut parts = Vec::with_capacity(spans.len());
        for span in spans {
            let start = usize::try_from(span["evidence_start"].as_u64()?).ok()?;
            let end = usize::try_from(span["evidence_end"].as_u64()?).ok()?;
            if start < previous || end <= start {
                return None;
            }
            // Walk the text once. Only whitespace separators may be omitted
            // between the independently packed passages.
            for _ in previous..start {
                if !chars.next()?.is_whitespace() {
                    return None;
                }
            }
            let tail = chars.as_str();
            chars.nth(end - start - 1)?;
            let quote = &tail[..tail.len() - chars.as_str().len()];
            parts.push(Passage::from_span(self, span, quote));
            previous = end;
        }
        chars.all(char::is_whitespace).then_some(parts)
    }
}

impl<'a> Passage<'a> {
    fn unlocated(text: &'a str, origin: Origin) -> Self {
        Self {
            text,
            origin,
            page: None,
            region: None,
            anchor: false,
            ocr: false,
        }
    }

    fn from_span(source: &SourceChunk, span: &Value, text: &'a str) -> Self {
        let unresolved = Self::unlocated(text, Origin::Unresolved);
        if span
            .get("doc_id")
            .is_some_and(|id| id.as_str() != Some(&source.doc_id))
            || span
                .get("document_version")
                .is_some_and(|version| version.as_str() != source.document_version.as_deref())
        {
            return unresolved;
        }
        let origin = match span["resolution"].as_str() {
            Some("exact") => Origin::Exact,
            Some("typed") if span["table_id"].as_str() == source.table_id.as_deref() => {
                Origin::Table
            }
            Some("ambiguous") => return Self::unlocated(text, Origin::Ambiguous),
            _ => return unresolved,
        };
        let Some(chunk) = span["chunk_id"].as_str().filter(|id| !id.is_empty()) else {
            return unresolved;
        };
        let page = span["page_number"].as_i64().filter(|n| *n > 0);
        let anchor = chunk == source.chunk_id && page == source.page_number;
        let region = if page.is_none() {
            None
        } else if origin == Origin::Table && anchor {
            source.page_region()
        } else {
            // Even on the same physical page the retrieval hit can refer to
            // a different paragraph. Only use this span's own coordinates.
            span["bounding_box"].as_array().and_then(|coords| {
                let [x0, y0, x1, y1] = coords.as_slice() else {
                    return None;
                };
                valid_region(Some(&[
                    x0.as_f64()?,
                    y0.as_f64()?,
                    x1.as_f64()?,
                    y1.as_f64()?,
                ]))
            })
        };
        Self {
            text,
            origin,
            page,
            region,
            anchor,
            // An exact sibling can come from a different kind of block. Only
            // inherit missing block metadata on the original retrieval hit.
            ocr: origin == Origin::Exact
                && match span["block_type"].as_str() {
                    Some(kind) => kind == "ocr",
                    None => anchor && source.block_type.as_deref() == Some("ocr"),
                },
        }
    }

    pub fn warning(&self) -> Option<&'static str> {
        match self.origin {
            Origin::Ambiguous => {
                Some("This quote appears in several places. Its location is uncertain.")
            }
            Origin::Unresolved => Some("No exact location was found for this saved text."),
            _ => None,
        }
    }
}

impl ChatMessage {
    pub(in crate::ui) fn cited_ocr_notice(&self) -> Option<&str> {
        self.ocr_notice
            .get_or_init(|| self.compute_ocr_notice())
            .as_deref()
    }

    fn compute_ocr_notice(&self) -> Option<String> {
        // Deterministic numeric answers already carry their own scan warning.
        if self.role != "assistant"
            || self.sources.is_empty()
            || self.content.is_empty()
            || self
                .content
                .contains("Check the OCR readings against the scan")
        {
            return None;
        }
        // Most streamed answers contain no OCR. Avoid reparsing the growing
        // answer and walking all of its Unicode quote offsets for each token.
        if !self.sources.iter().any(|source| {
            source.block_type.as_deref() == Some("ocr")
                || source.provenance["evidence_spans"]
                    .as_array()
                    .is_some_and(|spans| spans.iter().any(|span| span["block_type"] == "ocr"))
        }) {
            return None;
        }
        let ids = self
            .cited_sources()
            .into_iter()
            .filter(|source| source.passages(None).items.iter().any(|item| item.ocr))
            .map(SourceChunk::label)
            .collect::<Vec<_>>();
        (!ids.is_empty()).then(|| format!("OCR in {}. {OCR_CHECK}", ids.join(", ")))
    }
}

impl NativeApp {
    fn select_passage(&mut self, index: usize, cx: &mut Context<Self>) {
        self.evidence.passage = Some(index);
        self.details_scroll
            .set_offset(gpui_kit::point(px(0.), px(0.)));
        self.refresh_passage_preview(cx);
        cx.notify();
    }

    pub(in crate::ui) fn cycle_passage(&mut self, delta: isize, cx: &mut Context<Self>) {
        let Some((_, source)) = self.preview_source() else {
            return;
        };
        let passages = source.passages(self.evidence.passage);
        if passages.items.len() > 1 {
            let next =
                (passages.current as isize + delta).rem_euclid(passages.items.len() as isize);
            self.select_passage(next as usize, cx);
        }
    }

    pub(in crate::ui) fn copy_passage(&mut self, cx: &mut Context<Self>) {
        let Some((_, source)) = self.preview_source() else {
            return;
        };
        let text = source.passages(self.evidence.passage).selected().text;
        if !text.is_empty() {
            cx.write_to_clipboard(gpui_kit::ClipboardItem::new_string(text.to_owned()));
            self.notify("Quote copied.", green(), cx);
        }
    }

    pub(super) fn passage_navigation(
        &self,
        passages: &Passages<'_>,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let mut navigation = div().flex().flex_col().gap_1().child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(
                    Button::new("previous-passage")
                        .icon(gpui_kit::assets::IconName::ChevronLeft)
                        .accessibility_label("Previous excerpt")
                        .tooltip("Previous excerpt · Alt + Up")
                        .compact()
                        .secondary()
                        .on_click(cx.listener(|app, _, _, cx| app.cycle_passage(-1, cx))),
                )
                .child(div().text_size(px(13.)).child(format!(
                    "Excerpt {} of {}",
                    passages.current + 1,
                    passages.items.len()
                )))
                .child(
                    Button::new("next-passage")
                        .icon(gpui_kit::assets::IconName::ChevronRight)
                        .accessibility_label("Next excerpt")
                        .tooltip("Next excerpt · Alt + Down")
                        .compact()
                        .secondary()
                        .on_click(cx.listener(|app, _, _, cx| app.cycle_passage(1, cx))),
                ),
        );
        let pages = passages.pages();
        if pages.len() > 1 {
            let selected = passages.selected().page;
            let center = pages
                .iter()
                .position(|(page, _)| Some(*page) == selected)
                .unwrap_or(0);
            let start = center.saturating_sub(2).min(pages.len().saturating_sub(5));
            let mut row = div().flex().flex_wrap().gap_1();
            for (page, index) in pages.into_iter().skip(start).take(5) {
                let active = Some(page) == selected;
                row = row.child(
                    Button::new(format!("passage-page-{page}"))
                        .label(format!("p. {page}"))
                        .compact()
                        .accessibility_label(format!("Read excerpt on page {page}"))
                        .tooltip(clamp_text(passages.items[index].text, 95))
                        .aria_selected(active)
                        .with_variant(if active {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Secondary
                        })
                        .on_click(cx.listener(move |app, _, _, cx| {
                            if !active {
                                app.select_passage(index, cx);
                            }
                        })),
                );
            }
            navigation = navigation.child(row);
        }
        navigation
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packed() -> SourceChunk {
        SourceChunk {
            doc_id: "paper".into(),
            document_version: Some("version".into()),
            chunk_id: "hit".into(),
            page_number: Some(1),
            heading_path: vec!["Original section".into()],
            bounding_box: Some(vec![1., 1., 2., 2.]),
            evidence_text: Some("猫🧪\r\nβ".into()),
            provenance: json!({"evidence_spans":[
                {"resolution":"exact","chunk_id":"sibling","page_number":5,"evidence_start":0,
                 "evidence_end":2,"start":302,"end":304,"bounding_box":[10,20,30,40]},
                {"resolution":"exact","chunk_id":"hit","page_number":1,"evidence_start":4,
                 "evidence_end":5,"block_type":"page_text"}
            ]}),
            ..Default::default()
        }
    }

    #[test]
    fn ocr_warnings_follow_visible_citations_without_inheriting_a_siblings_origin() {
        let answer = |source: SourceChunk, text: &str, meta: Option<Value>| {
            ChatMessage::from(&crate::api::StoredMessage {
                role: "assistant".into(),
                content: text.into(),
                sources: vec![source],
                meta,
                ..Default::default()
            })
        };
        let mut source = packed();
        source.source_id = Some("S1".into());
        source.block_type = Some("ocr".into());
        let cited = "Result [[src:S1]]";
        // Only the anchor can inherit its source's missing OCR block type.
        source.provenance["evidence_spans"][1]
            .as_object_mut()
            .unwrap()
            .remove("block_type");
        assert!(answer(source.clone(), cited, None)
            .cited_ocr_notice()
            .is_some());
        assert!(answer(source.clone(), "Result [[src:S2]]", None)
            .cited_ocr_notice()
            .is_none());
        assert!(answer(
            source.clone(),
            cited,
            Some(json!({"support":{"accounting":{"valid_source_ids":[]}}}))
        )
        .cited_ocr_notice()
        .is_none());
        assert!(answer(source.clone(), "Result [[src:S1]]\n\nCheck the OCR readings against the scan, especially signs, exponents and units.", None).cited_ocr_notice().is_none());
        source.provenance["evidence_spans"][1]["block_type"] = json!("paragraph");
        assert!(answer(source.clone(), cited, None)
            .cited_ocr_notice()
            .is_none());
        source.block_type = Some("paragraph".into());
        source.provenance["evidence_spans"][0]["block_type"] = json!("ocr");
        assert!(answer(source.clone(), cited, None)
            .cited_ocr_notice()
            .is_some());
        source.provenance["evidence_spans"][0]["resolution"] = json!("ambiguous");
        assert!(answer(source, cited, None).cited_ocr_notice().is_none());
    }

    #[test]
    fn saved_unicode_positions_are_distinct_from_chunk_positions_and_utf8_offsets() {
        let source = packed();
        let passages = source.passages(None);
        assert_eq!(passages.items[0].text, "猫🧪");
        assert_eq!(passages.items[0].region, Some([10., 20., 30., 40.]));
        assert_eq!(passages.items[1].text, "β");
        assert_eq!(passages.items[1].region, None);
        assert_eq!(source.location(), "pp. 5, 1");
        assert_eq!(source.passage_location(&passages, true), "p. 5");
        assert_eq!(
            source.passage_location(&source.passages(Some(1)), true),
            "p. 1 · Original section"
        );
    }

    #[test]
    fn malformed_or_overlapping_offsets_preserve_full_text_without_a_location() {
        for (key, bad) in [
            ("evidence_start", json!(0)),
            ("evidence_start", json!(-1)),
            ("evidence_end", json!(usize::MAX)),
            ("evidence_end", json!(4)),
            ("evidence_end", Value::Null),
        ] {
            let mut source = packed();
            source.provenance["evidence_spans"][1][key] = bad;
            let item = source.passages(None).selected();
            assert_eq!(item.text, source.quote());
            assert_eq!(
                (item.page, item.region, item.origin),
                (None, None, Origin::Unresolved)
            );
        }
    }

    #[test]
    fn ambiguous_or_cross_document_spans_never_inherit_the_retrieval_hit() {
        for (key, value) in [
            ("resolution", "ambiguous"),
            ("resolution", "unresolved"),
            ("doc_id", "different document"),
            ("document_version", "other version"),
        ] {
            let mut source = packed();
            source.provenance["evidence_spans"][0][key] = json!(value);
            let passages = source.passages(None);
            assert_eq!(passages.selected().page, Some(1));
            let first = passages.items[0];
            assert_eq!(first.text, "猫🧪");
            assert!(first.warning().is_some());
            assert!(first.page.is_none() && first.region.is_none());
        }
    }

    #[test]
    fn distinct_passages_keep_separate_regions_on_a_shared_page() {
        let mut source = packed();
        source.provenance["evidence_spans"][1]["page_number"] = json!(5);
        let passages = source.passages(Some(1));
        assert_eq!(passages.pages(), vec![(5, 0)]);
        assert_eq!(passages.current, 1);
        assert_eq!(passages.selected().region, None);
    }

    #[test]
    fn typed_evidence_can_use_only_its_own_table_region() {
        let mut source = packed();
        source.table_id = Some("table-7".into());
        source.table_bounding_box = Some(vec![10., 20., 30., 40.]);
        source.provenance["evidence_spans"] = json!([{
            "evidence_start":0,"evidence_end":5,"resolution":"typed",
            "page_number":1,"chunk_id":"hit","table_id":"table-7"
        }]);
        let item = source.passages(None).selected();
        assert_eq!(item.origin, Origin::Table);
        assert_eq!(item.region, Some([10., 20., 30., 40.]));
        source.provenance["evidence_spans"][0]["table_id"] = json!("another");
        assert_eq!(source.passages(None).selected().region, None);
    }
}
