//! Chat presentation: native CommonMark/GFM rendering, citations, and actions.

use gpui_kit::component::input::Textarea;
use gpui_kit::component::{
    button::{Button, ButtonVariants},
    Disableable,
};
use gpui_kit::prelude::*;
use gpui_kit::{div, px, Context, FontWeight, SharedString, TestSupportExt};
use pulldown_cmark::{Alignment, CodeBlockKind, HeadingLevel, Tag};

use super::markdown::{
    external_url_allowed, parse_markdown, split_citations, text_content, visible_answer,
    InlineFragment, MarkdownNode,
};
use super::theme::{
    bg, faint, green, line, link as theme_link, muted, orange, orange_light, panel_2, panel_3, red,
    text, yellow,
};
use super::{ChatMessage, NativeApp, Panel};

fn is_inline_markdown_node(node: &MarkdownNode) -> bool {
    match node {
        MarkdownNode::Text(_)
        | MarkdownNode::Code(_)
        | MarkdownNode::Html(_)
        | MarkdownNode::InlineHtml(_)
        | MarkdownNode::InlineMath(_)
        | MarkdownNode::DisplayMath(_)
        | MarkdownNode::FootnoteReference(_)
        | MarkdownNode::SoftBreak
        | MarkdownNode::HardBreak => true,
        MarkdownNode::Container { tag, .. } => matches!(
            tag,
            Tag::Emphasis
                | Tag::Strong
                | Tag::Strikethrough
                | Tag::Superscript
                | Tag::Subscript
                | Tag::Link { .. }
                | Tag::Image { .. }
        ),
        MarkdownNode::Rule | MarkdownNode::TaskListMarker(_) => false,
    }
}

pub(crate) fn code_block(id: &str, value: &str, language: &str) -> gpui_kit::Div {
    let mut block = div()
        .w_full()
        .min_w_0()
        .p_2()
        .bg(panel_3())
        .border_1()
        .border_color(line())
        .rounded_sm()
        .font_family(".ZedMono")
        .text_size(px(11.))
        .text_color(text());
    if !language.is_empty() {
        block = block.child(
            div()
                .font_family(".ZedSans")
                .text_size(px(10.))
                .text_color(muted())
                .child(language.to_string()),
        );
    }
    block.child(
        div()
            .id(SharedString::from(format!("{id}-horizontal-scroll")))
            .w_full()
            .min_w_0()
            .overflow_x_scroll()
            .whitespace_nowrap()
            .child(value.to_string()),
    )
}

impl NativeApp {
    fn render_answer_content(
        &self,
        message_index: usize,
        message: &ChatMessage,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let answer = if message.content.is_empty() && message.streaming {
            "…"
        } else {
            message.content.as_str()
        };
        let nodes = message.markdown.get_or_init(|| parse_markdown(answer));
        let mut content = div()
            .flex()
            .flex_col()
            .gap_2()
            .w_full()
            .min_w_0()
            .whitespace_normal();
        for (block_index, node) in nodes.iter().enumerate() {
            content = content.child(self.render_markdown_block(
                message_index,
                message,
                node,
                &format!("answer-{message_index}-{block_index}"),
                cx,
            ));
        }
        if answer.is_empty() {
            content = content.child(div().text_color(faint()).child(" "));
        }
        content
    }

    fn render_markdown_blocks(
        &self,
        message_index: usize,
        message: &ChatMessage,
        nodes: &[MarkdownNode],
        id_prefix: &str,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let mut blocks = div()
            .flex()
            .flex_col()
            .gap_2()
            .w_full()
            .min_w_0()
            .whitespace_normal();
        for (index, node) in nodes.iter().enumerate() {
            blocks = blocks.child(self.render_markdown_block(
                message_index,
                message,
                node,
                &format!("{id_prefix}-{index}"),
                cx,
            ));
        }
        blocks
    }

    fn render_markdown_block(
        &self,
        message_index: usize,
        message: &ChatMessage,
        node: &MarkdownNode,
        id_prefix: &str,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        match node {
            MarkdownNode::Container { tag, children } => match tag {
                Tag::Paragraph => {
                    self.render_inline_nodes(message_index, message, children, id_prefix, cx)
                }
                Tag::Heading { level, .. } => {
                    let mut heading = self
                        .render_inline_nodes(message_index, message, children, id_prefix, cx)
                        .text_color(orange_light())
                        .font_weight(FontWeight::BOLD);
                    heading = heading.text_size(px(match level {
                        HeadingLevel::H1 => 19.,
                        HeadingLevel::H2 => 17.,
                        HeadingLevel::H3 => 15.,
                        _ => 14.,
                    }));
                    heading
                }
                Tag::BlockQuote(_) => div()
                    .w_full()
                    .pl_3()
                    .border_l_2()
                    .border_color(orange())
                    .text_color(muted())
                    .child(self.render_markdown_blocks(
                        message_index,
                        message,
                        children,
                        id_prefix,
                        cx,
                    )),
                Tag::CodeBlock(kind) => {
                    let language = match kind {
                        CodeBlockKind::Fenced(value) => value.as_ref(),
                        CodeBlockKind::Indented => "",
                    };
                    code_block(id_prefix, &text_content(children), language)
                }
                Tag::HtmlBlock => code_block(id_prefix, &text_content(children), "HTML"),
                Tag::List(start) => {
                    self.render_list(message_index, message, children, *start, id_prefix, cx)
                }
                Tag::Item => {
                    self.render_markdown_blocks(message_index, message, children, id_prefix, cx)
                }
                Tag::Table(alignments) => {
                    self.render_table(message_index, message, children, alignments, id_prefix, cx)
                }
                Tag::TableHead => {
                    self.render_markdown_blocks(message_index, message, children, id_prefix, cx)
                }
                Tag::TableRow => self.render_table_row(
                    message_index,
                    message,
                    children,
                    &[],
                    false,
                    id_prefix,
                    cx,
                ),
                Tag::TableCell => {
                    self.render_inline_nodes(message_index, message, children, id_prefix, cx)
                }
                Tag::FootnoteDefinition(label) => div()
                    .w_full()
                    .p_2()
                    .bg(panel_3())
                    .border_l_2()
                    .border_color(line())
                    .text_size(px(11.))
                    .child(format!("Footnote [{label}]"))
                    .child(self.render_markdown_blocks(
                        message_index,
                        message,
                        children,
                        id_prefix,
                        cx,
                    )),
                Tag::DefinitionList
                | Tag::DefinitionListTitle
                | Tag::DefinitionListDefinition
                | Tag::MetadataBlock(_) => {
                    self.render_markdown_blocks(message_index, message, children, id_prefix, cx)
                }
                Tag::Emphasis
                | Tag::Strong
                | Tag::Strikethrough
                | Tag::Superscript
                | Tag::Subscript
                | Tag::Link { .. }
                | Tag::Image { .. } => self.render_inline_nodes(
                    message_index,
                    message,
                    std::slice::from_ref(node),
                    id_prefix,
                    cx,
                ),
            },
            MarkdownNode::Rule => div().w_full().h(px(1.)).bg(line()),
            MarkdownNode::Text(_) => self.render_inline_nodes(
                message_index,
                message,
                std::slice::from_ref(node),
                id_prefix,
                cx,
            ),
            MarkdownNode::Code(_)
            | MarkdownNode::Html(_)
            | MarkdownNode::InlineHtml(_)
            | MarkdownNode::InlineMath(_)
            | MarkdownNode::DisplayMath(_)
            | MarkdownNode::FootnoteReference(_) => div()
                .w_full()
                .min_w_0()
                .child(self.render_inline_node(message_index, message, node, id_prefix, cx)),
            MarkdownNode::SoftBreak | MarkdownNode::HardBreak => div().h(px(4.)),
            MarkdownNode::TaskListMarker(checked) => div()
                .flex_none()
                .text_color(if *checked { green() } else { muted() })
                .child(if *checked { "☑" } else { "☐" }),
        }
    }

    fn render_list(
        &self,
        message_index: usize,
        message: &ChatMessage,
        children: &[MarkdownNode],
        start: Option<u64>,
        id_prefix: &str,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let mut list = div().w_full().flex().flex_col().gap_1();
        let mut item_index = 0;
        for child in children {
            let MarkdownNode::Container {
                tag: Tag::Item,
                children: item_children,
            } = child
            else {
                continue;
            };
            let marker = match start {
                Some(number) => format!("{}.", number + item_index),
                None => "•".to_string(),
            };
            let (task_checked, item_content) = match item_children.first() {
                Some(MarkdownNode::TaskListMarker(checked)) => {
                    (Some(*checked), &item_children[1..])
                }
                _ => (None, item_children.as_slice()),
            };
            let marker = task_checked
                .map(|checked| if checked { "☑" } else { "☐" }.to_string())
                .unwrap_or(marker);
            let item_body = if item_content.iter().all(is_inline_markdown_node) {
                self.render_inline_nodes(
                    message_index,
                    message,
                    item_content,
                    &format!("{id_prefix}-item-{item_index}"),
                    cx,
                )
            } else {
                self.render_markdown_blocks(
                    message_index,
                    message,
                    item_content,
                    &format!("{id_prefix}-item-{item_index}"),
                    cx,
                )
            }
            .flex_1()
            .min_w_0();
            let item = div()
                .w_full()
                .flex()
                .items_start()
                .min_w_0()
                .gap_2()
                .child(
                    div()
                        .flex_none()
                        .w(px(20.))
                        .text_color(orange_light())
                        .child(marker),
                )
                .child(item_body);
            list = list.child(item);
            item_index += 1;
        }
        list
    }

    fn render_table(
        &self,
        message_index: usize,
        message: &ChatMessage,
        children: &[MarkdownNode],
        alignments: &[Alignment],
        id_prefix: &str,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let mut table = div()
            .w_full()
            .flex()
            .flex_col()
            .bg(panel_2())
            .border_1()
            .border_color(line())
            .rounded_sm();
        for (row_index, child) in children.iter().enumerate() {
            match child {
                MarkdownNode::Container {
                    tag: Tag::TableHead,
                    children: head_cells,
                } => {
                    table = table.child(self.render_table_row(
                        message_index,
                        message,
                        head_cells,
                        alignments,
                        true,
                        &format!("{id_prefix}-head"),
                        cx,
                    ));
                }
                MarkdownNode::Container {
                    tag: Tag::TableRow,
                    children: row_children,
                } => {
                    table = table.child(self.render_table_row(
                        message_index,
                        message,
                        row_children,
                        alignments,
                        false,
                        &format!("{id_prefix}-row-{row_index}"),
                        cx,
                    ));
                }
                _ => {}
            }
        }
        table
    }

    #[allow(clippy::too_many_arguments)] // All arguments are local rendering context; bundling them obscures the row.
    fn render_table_row(
        &self,
        message_index: usize,
        message: &ChatMessage,
        children: &[MarkdownNode],
        alignments: &[Alignment],
        header: bool,
        id_prefix: &str,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let row = if let Some(MarkdownNode::Container {
            tag: Tag::TableRow,
            children: row_children,
        }) = children.first()
        {
            row_children.as_slice()
        } else {
            children
        };
        let mut table_row = div()
            .w_full()
            .flex()
            .items_start()
            .border_b_1()
            .border_color(line())
            .px_1()
            .py(px(2.));
        for (cell_index, cell) in row.iter().enumerate() {
            let MarkdownNode::Container {
                tag: Tag::TableCell,
                children: cell_children,
            } = cell
            else {
                continue;
            };
            let mut cell_view = self.render_inline_nodes(
                message_index,
                message,
                cell_children,
                &format!("{id_prefix}-cell-{cell_index}"),
                cx,
            );
            cell_view = cell_view.flex_1().text_size(px(11.)).text_color(if header {
                orange_light()
            } else {
                text()
            });
            if let Some(alignment) = alignments.get(cell_index) {
                cell_view = match alignment {
                    Alignment::Center => cell_view.justify_center(),
                    Alignment::Right => cell_view.justify_end(),
                    Alignment::None | Alignment::Left => cell_view.justify_start(),
                };
            }
            table_row = table_row.child(cell_view);
        }
        table_row
    }

    fn render_inline_nodes(
        &self,
        message_index: usize,
        message: &ChatMessage,
        nodes: &[MarkdownNode],
        id_prefix: &str,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        self.render_inline_nodes_impl(message_index, message, nodes, id_prefix, true, cx)
    }

    fn render_inline_group(
        &self,
        message_index: usize,
        message: &ChatMessage,
        nodes: &[MarkdownNode],
        id_prefix: &str,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        self.render_inline_nodes_impl(message_index, message, nodes, id_prefix, false, cx)
    }

    fn render_inline_nodes_impl(
        &self,
        message_index: usize,
        message: &ChatMessage,
        nodes: &[MarkdownNode],
        id_prefix: &str,
        full_width: bool,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Div {
        let mut row = div()
            .min_w_0()
            .flex()
            .flex_wrap()
            .items_baseline()
            .whitespace_normal()
            .text_color(text());
        if full_width {
            row = row.w_full();
        }
        let mut child_index = 0;
        for node in nodes {
            match node {
                MarkdownNode::Text(value) => {
                    for fragment in split_citations(value) {
                        let id = format!("{id_prefix}-{child_index}");
                        row = row.child(self.render_inline_fragment(
                            message_index,
                            message,
                            fragment,
                            &id,
                            cx,
                        ));
                        child_index += 1;
                    }
                }
                _ => {
                    let id = format!("{id_prefix}-{child_index}");
                    row = row.child(self.render_inline_node(message_index, message, node, &id, cx));
                    child_index += 1;
                }
            }
        }
        row
    }

    fn render_inline_node(
        &self,
        message_index: usize,
        message: &ChatMessage,
        node: &MarkdownNode,
        id: &str,
        cx: &mut Context<Self>,
    ) -> gpui_kit::AnyElement {
        match node {
            MarkdownNode::Text(value) => div()
                .flex_initial()
                .min_w_0()
                .whitespace_normal()
                .child(value.clone())
                .into_any_element(),
            MarkdownNode::Code(value) => div()
                .flex_initial()
                .min_w_0()
                .px_1()
                .bg(panel_3())
                .rounded_sm()
                .font_family(".ZedMono")
                .text_size(px(11.))
                .child(value.clone())
                .into_any_element(),
            MarkdownNode::InlineMath(value) => code_block(id, value, "math").into_any_element(),
            MarkdownNode::DisplayMath(value) => code_block(id, value, "math").into_any_element(),
            MarkdownNode::InlineHtml(value) | MarkdownNode::Html(value) => div()
                .text_color(muted())
                .font_family(".ZedMono")
                .text_size(px(11.))
                .child(value.clone())
                .into_any_element(),
            MarkdownNode::FootnoteReference(value) => div()
                .px_1()
                .text_size(px(10.))
                .text_color(muted())
                .child(format!("[^{value}]"))
                .into_any_element(),
            MarkdownNode::SoftBreak => div().child(" ").into_any_element(),
            MarkdownNode::HardBreak => div().w_full().h(px(1.)).into_any_element(),
            MarkdownNode::TaskListMarker(checked) => div()
                .flex_none()
                .text_color(if *checked { green() } else { muted() })
                .child(if *checked { "☑" } else { "☐" })
                .into_any_element(),
            MarkdownNode::Rule => div().w_full().h(px(1.)).bg(line()).into_any_element(),
            MarkdownNode::Container { tag, children } => match tag {
                Tag::Emphasis => div()
                    .flex_initial()
                    .min_w_0()
                    .italic()
                    .child(self.render_inline_group(
                        message_index,
                        message,
                        children,
                        &format!("{id}-emphasis"),
                        cx,
                    ))
                    .into_any_element(),
                Tag::Strong => div()
                    .flex_initial()
                    .min_w_0()
                    .font_weight(FontWeight::BOLD)
                    .child(self.render_inline_group(
                        message_index,
                        message,
                        children,
                        &format!("{id}-strong"),
                        cx,
                    ))
                    .into_any_element(),
                Tag::Strikethrough => div()
                    .flex_initial()
                    .min_w_0()
                    .text_color(muted())
                    .child(self.render_inline_group(
                        message_index,
                        message,
                        children,
                        &format!("{id}-strike"),
                        cx,
                    ))
                    .into_any_element(),
                Tag::Superscript => div()
                    .flex_initial()
                    .min_w_0()
                    .text_size(px(10.))
                    .child(self.render_inline_group(
                        message_index,
                        message,
                        children,
                        &format!("{id}-sup"),
                        cx,
                    ))
                    .into_any_element(),
                Tag::Subscript => div()
                    .flex_initial()
                    .min_w_0()
                    .text_size(px(10.))
                    .child(self.render_inline_group(
                        message_index,
                        message,
                        children,
                        &format!("{id}-sub"),
                        cx,
                    ))
                    .into_any_element(),
                Tag::Link { dest_url, .. } => {
                    let safe = external_url_allowed(dest_url.as_ref());
                    let mut link = div()
                        .id(SharedString::from(id.to_string()))
                        .flex_initial()
                        .min_w_0()
                        .text_color(if safe { theme_link() } else { muted() })
                        .child(self.render_inline_group(
                            message_index,
                            message,
                            children,
                            &format!("{id}-link"),
                            cx,
                        ));
                    if safe {
                        let target = dest_url.to_string();
                        link = link
                            .cursor_pointer()
                            .underline()
                            .on_click(move |_, _, cx| cx.open_url(&target));
                    }
                    link.into_any_element()
                }
                Tag::Image { dest_url, .. } => div()
                    .flex()
                    .flex_wrap()
                    .text_color(muted())
                    .child(format!("[image: {}]", text_content(children)))
                    .child(if dest_url.is_empty() {
                        ""
                    } else {
                        " · preview unavailable"
                    })
                    .into_any_element(),
                _ => self
                    .render_markdown_blocks(message_index, message, children, id, cx)
                    .into_any_element(),
            },
        }
    }

    fn render_inline_fragment(
        &self,
        _message_index: usize,
        message: &ChatMessage,
        fragment: InlineFragment,
        id: &str,
        cx: &mut Context<Self>,
    ) -> gpui_kit::AnyElement {
        match fragment {
            InlineFragment::Text(value) => div()
                .flex_initial()
                .min_w_0()
                .whitespace_normal()
                .child(value)
                .into_any_element(),
            InlineFragment::Citation(marker) => {
                let answer_id = message.id.clone();
                let citation = marker.clone();
                Button::new(id.to_owned())
                    .compact()
                    .secondary()
                    .label(format!("[{marker}]"))
                    .accessibility_label(format!("Read cited source {marker}"))
                    .tooltip("Inspect saved evidence")
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.open_source_citation(citation.clone(), answer_id.clone(), cx)
                    }))
                    .into_any_element()
            }
        }
    }

    fn message_row(&self, index: usize, blocked: bool, cx: &mut Context<Self>) -> gpui_kit::Div {
        let Some(message) = self.messages.get(index) else {
            return div();
        };
        let user = message.role == "user";
        let message_key = message
            .id
            .clone()
            .unwrap_or_else(|| format!("draft-{index}"));
        let content = if message.content.is_empty() && message.streaming {
            "…".to_string()
        } else {
            message.content.clone()
        };
        let mut card = div()
            .id(SharedString::from(format!("message-{message_key}")))
            .text_size(px(self.reading_size))
            .line_height(px(self.reading_size * 1.5))
            .w_full()
            .p_3()
            .rounded_lg()
            .border_1()
            .border_color(if message.error { red() } else { line() })
            .bg(if user { panel_3() } else { panel_2() })
            .child(
                div()
                    .text_size(px(11.))
                    .text_color(if user { orange_light() } else { muted() })
                    .child(if user { "YOU" } else { "CEPHALON" }),
            )
            .when_some(message.cited_ocr_notice(), |card, notice| {
                card.child(super::sources::ocr_warning(
                    format!("message-ocr-{index}"),
                    notice.to_owned(),
                ))
            })
            .child(
                div()
                    .mt_2()
                    .text_color(if message.error { red() } else { text() })
                    .child(if user {
                        div().child(content)
                    } else {
                        self.render_answer_content(index, message, cx)
                    }),
            );
        if message.reranker_degraded {
            card =
                card.child(div().mt_2().text_size(px(12.)).text_color(yellow()).child(
                    "Reranking was unavailable. This answer used keyword and vector search.",
                ));
        }
        if message.streaming {
            card = card.child(
                div()
                    .text_size(px(11.))
                    .text_color(yellow())
                    .child(self.response_phase.clone()),
            );
        }
        if let Some(error_detail) = &message.error_detail {
            card = card.child(
                div()
                    .mt_2()
                    .text_size(px(11.))
                    .text_color(red())
                    .child(format!("Error: {error_detail}")),
            );
        }
        if !message.sources.is_empty() {
            let answer_id = message.id.clone();
            card = card.child(
                Button::new(format!("message-sources-{index}"))
                    .label(format!("{} sources", message.sources.len()))
                    .secondary()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.show_evidence(answer_id.clone(), 0, cx);
                    })),
            );
        }
        if message.support.is_some() || message.details.has_research() {
            let answer_id = message.id.clone();
            card = card.child(
                Button::new(format!("message-support-{index}"))
                    .label(if message.details.has_research() {
                        "Research evidence"
                    } else {
                        "Answer support"
                    })
                    .secondary()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.selected_answer_id = answer_id.clone();
                        this.choose_panel(Panel::Support, cx);
                    })),
            );
        }
        if !user && !message.streaming {
            if let Some(summary) = message.details.summary() {
                card = card.child(
                    div()
                        .mt_2()
                        .text_size(px(12.))
                        .text_color(muted())
                        .child(summary),
                );
            }
            let copy_text = message.content.clone();
            let regenerate_id = message.id.clone();
            let report_id = message.id.clone();
            let export_id = message.id.clone();
            card = card.child(
                div()
                    .flex()
                    .gap_1()
                    .flex_wrap()
                    .mt_2()
                    .when(!self.research.private && !message.error, |row| {
                        row.child(
                            Button::new(format!("add-report-{index}"))
                                .label("Add to report")
                                .compact()
                                .secondary()
                                .tooltip("Append this answer and its cited passages to an editable Markdown draft")
                                .on_click(cx.listener(move |app, _, window, cx| {
                                    app.append_answer(report_id.as_deref(), window, cx);
                                })),
                        )
                    })
                    .child(
                        Button::new(format!("message-copy-{index}"))
                            .label("Copy answer")
                            .secondary()
                            .on_click(cx.listener(move |_, _, _, cx| {
                                cx.write_to_clipboard(gpui_kit::ClipboardItem::new_string(
                                    visible_answer(&copy_text),
                                ));
                            })),
                    )
                    .child(
                        Button::new(format!("output-{index}"))
                            .label(if self.research.private {
                                "Export"
                            } else {
                                "Feedback and export"
                            })
                            .ghost()
                            .compact()
                            .on_click(cx.listener(move |app, _, _, cx| {
                                app.preview_answer(export_id.clone(), cx)
                            })),
                    )
                    .child(
                        Button::new(format!("message-regenerate-{index}"))
                            .label("Regenerate in new chat")
                            .tooltip("Fork this conversation at the original question")
                            .secondary()
                            .disabled(
                                self.research.private
                                    || self.is_typing
                                    || blocked
                                    || regenerate_id.is_none(),
                            )
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(id) = &regenerate_id {
                                    this.regenerate_message(id, cx)
                                }
                            })),
                    ),
            );
        }

        div().px_4().pb_3().w_full().child(card)
    }

    pub(super) fn render_chat(&self, cx: &mut Context<Self>) -> gpui_kit::Div {
        let title = self
            .data
            .conversations
            .iter()
            .find(|conversation| {
                self.selected_conversation.as_deref() == Some(conversation.id.as_str())
            })
            .map(|conversation| conversation.title.clone())
            .unwrap_or_else(|| "New conversation".into());
        let title = if self.research.private {
            "Private chat · local history and traces off".to_owned()
        } else {
            title
        };
        let blocker = self.send_blocker();
        let count = self.messages.len();
        let previous = self.chat_scroll.item_count();
        if count != previous {
            self.chat_scroll.splice(
                previous.min(count)..previous,
                count.saturating_sub(previous),
            );
            if previous == 0 {
                self.chat_scroll.set_follow_mode(gpui_kit::FollowMode::Tail);
            }
        }
        if self.is_typing && count > 0 {
            self.chat_scroll.remeasure_items(count - 1..count);
        }
        let view = cx.entity();
        let messages = if count == 0 {
            div()
                .id("chat-message-scroll")
                .min_h_0()
                .flex_1()
                .overflow_y_scroll()
                .child(
                    div()
                        .flex()
                        .justify_center()
                        .py_5()
                        .child(self.render_welcome(cx)),
                )
                .into_any_element()
        } else {
            div()
                .id("chat-message-scroll")
                .flex()
                .min_h_0()
                .flex_1()
                .pt_3()
                .child(
                    gpui_kit::list(self.chat_scroll.clone(), move |index, _, cx| {
                        view.update(cx, |app, cx| {
                            app.message_row(index, blocker.is_some(), cx)
                                .into_any_element()
                        })
                    })
                    .size_full(),
                )
                .into_any_element()
        };
        let composer = div().id("composer").w_full().child(
            Textarea::new(&self.inputs.composer)
                .h(px(if self.layout == super::LayoutMode::Narrow {
                    70.
                } else {
                    94.
                }))
                .aria_label("Message"),
        );
        div()
            .flex()
            .flex_col()
            .flex_1()
            .h_full()
            .min_h_0()
            .min_w_0()
            .bg(bg())
            .child(
                div()
                    .h(px(58.))
                    .px_5()
                    .flex()
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(line())
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .text_size(px(16.))
                            .text_color(text())
                            .child(title),
                    )
                    .child(
                        div()
                            .flex_none()
                            .max_w(px(300.))
                            .truncate()
                            .ml_2()
                            .text_size(px(12.))
                            .text_color(muted())
                            .child(if self.is_typing {
                                self.response_phase.clone()
                            } else {
                                if self.research.scope == super::Scope::Chat {
                                    "Chat only".into()
                                } else {
                                    self.data.capabilities().retrieval_label().into()
                                }
                            }),
                    ),
            )
            .child(messages)
            .child(
                div()
                    .p_4()
                    .flex()
                    .flex_col()
                    .flex_none()
                    .gap_2()
                    .border_t_1()
                    .border_color(line())
                    .when_some(self.remote_destination(), |footer, host| {
                        let notice = if self.research.private {
                            format!("Private chat still sends questions and context to {host}.")
                        } else {
                            format!("Questions and context go to {host}.")
                        };
                        footer.child(
                            div()
                                .id("chat-destination")
                                .test_support()
                                .role(gpui_kit::Role::Status)
                                .aria_label(notice.clone())
                                .text_size(px(12.))
                                .text_color(yellow())
                                .child(notice),
                        )
                    })
                    .when_some(blocker.filter(|_| !self.is_typing), |footer, reason| {
                        footer.child(div().text_size(px(12.)).text_color(yellow()).child(reason))
                    })
                    .when(self.recover_draft.is_some(), |footer| {
                        footer.child(
                            Button::new("recover-draft")
                                .label("Restore previous draft")
                                .secondary()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    if let Some(previous) = this.recover_draft.take() {
                                        let current =
                                            this.input_text(super::InputTarget::Composer, cx);
                                        this.recover_draft =
                                            (!current.is_empty()).then_some(current);
                                        this.set_input_text(
                                            super::InputTarget::Composer,
                                            previous,
                                            cx,
                                        );
                                    }
                                })),
                        )
                    })
                    .child(self.render_scope(cx))
                    .when(self.response_effort == super::Effort::Research && !self.is_typing && self.research.scope != super::Scope::Chat, |footer| {
                        footer.child(div().text_size(px(12.)).text_color(muted()).child(
                            if self.cloud_chat() {
                                "Research may run follow-up searches and send evidence for multiple billed calls."
                            } else {
                                "Research checks for missing evidence and disagreements. Allow extra time."
                            }
                        ))
                    })
                    .child(composer)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .flex_wrap()
                            .child(self.effort_choices(cx))
                            .child(div().flex_1())
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .text_color(muted())
                                    .child("Ctrl + Enter"),
                            )
                            .child(if self.is_typing {
                                Button::new("stop-query")
                                    .label("Stop")
                                    .secondary()
                                    .on_click(cx.listener(|this, _, _, cx| this.stop_query(cx)))
                            } else {
                                Button::new("send-query")
                                    .label("Send")
                                    .primary()
                                    .disabled(blocker.is_some())
                                    .on_click(cx.listener(|this, _, _, cx| this.send_message(cx)))
                            }),
                    ),
            )
    }
}
