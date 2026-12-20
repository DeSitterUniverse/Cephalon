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

mod overflow;
use overflow::WideBlock;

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
        .text_size(px(13.))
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
    block.child(WideBlock {
        id: format!("{id}-horizontal-scroll"),
        kind: "Code",
        body: div()
            .flex_none()
            .whitespace_nowrap()
            .child(value.to_owned()),
    })
}

/// Let the text engine wrap a whole phrase, even across strong or math spans.
/// Only interactive elements (citations, links) need independent hit targets.
#[derive(Default)]
struct Prose {
    text: String,
    spans: Vec<(std::ops::Range<usize>, gpui_kit::HighlightStyle)>,
}

impl Prose {
    fn styled(&mut self, value: &str, style: gpui_kit::HighlightStyle) {
        let start = self.text.len();
        self.text.push_str(value);
        if start != self.text.len() {
            self.spans.push((start..self.text.len(), style));
        }
    }

    fn flush(&mut self, row: gpui_kit::Div) -> gpui_kit::Div {
        if self.text.is_empty() {
            return row;
        }
        let run = std::mem::take(self);
        row.child(
            div()
                .flex_initial()
                .min_w_0()
                .whitespace_normal()
                .child(gpui_kit::StyledText::new(run.text).with_highlights(run.spans)),
        )
    }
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
            .rounded_md()
            .min_w(px(alignments.len() as f32 * self.reading_size * 7.5));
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
        div().min_w_0().w_full().child(WideBlock {
            id: format!("{id_prefix}-table-scroll"),
            kind: "Table",
            body: table.flex_none(),
        })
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
            .when(header, |row| {
                row.bg(panel_3()).font_weight(FontWeight::SEMIBOLD)
            })
            .px_1()
            .py_1();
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
            cell_view = cell_view
                .flex_1()
                .px_2()
                .text_size(px((self.reading_size - 1.).max(12.)))
                .text_color(if header { orange_light() } else { text() });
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
        let mut prose = Prose::default();
        for node in nodes {
            match node {
                MarkdownNode::Text(value) => {
                    for fragment in split_citations(value) {
                        match fragment {
                            InlineFragment::Text(text) => prose.text.push_str(&text),
                            InlineFragment::Citation(marker) => {
                                let id = format!("{id_prefix}-{child_index}");
                                row = prose
                                    .flush(row)
                                    .child(self.citation_button(message, marker, id, cx));
                            }
                        }
                        child_index += 1;
                    }
                    continue;
                }
                MarkdownNode::SoftBreak => prose.text.push(' '),
                MarkdownNode::HardBreak => prose.text.push('\n'),
                MarkdownNode::InlineMath(value) => prose.styled(
                    value,
                    gpui_kit::HighlightStyle {
                        color: Some(orange_light().into()),
                        ..Default::default()
                    },
                ),
                MarkdownNode::Container {
                    tag: Tag::Strong | Tag::Emphasis,
                    children,
                } if matches!(children.as_slice(), [MarkdownNode::Text(s)] if !s.contains("[[src:")) =>
                {
                    let strong = matches!(
                        node,
                        MarkdownNode::Container {
                            tag: Tag::Strong,
                            ..
                        }
                    );
                    prose.styled(
                        &text_content(children),
                        gpui_kit::HighlightStyle {
                            font_weight: strong.then_some(FontWeight::SEMIBOLD),
                            font_style: (!strong).then_some(gpui_kit::FontStyle::Italic),
                            ..Default::default()
                        },
                    );
                }
                _ => {
                    let id = format!("{id_prefix}-{child_index}");
                    row = prose.flush(row).child(self.render_inline_node(
                        message_index,
                        message,
                        node,
                        &id,
                        cx,
                    ));
                }
            }
            child_index += 1;
        }
        prose.flush(row)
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
            MarkdownNode::InlineMath(value) => div()
                .text_color(orange_light())
                .child(value.clone())
                .into_any_element(),
            MarkdownNode::DisplayMath(value) => WideBlock {
                id: format!("{id}-equation-scroll"),
                kind: "Equation",
                body: div()
                    .flex_none()
                    .min_w_full()
                    .px_3()
                    .py_2()
                    .rounded_md()
                    .bg(panel_2())
                    .whitespace_nowrap()
                    .text_color(orange_light())
                    .text_size(px(self.reading_size + 2.))
                    .child(value.clone()),
            }
            .into_any_element(),
            MarkdownNode::InlineHtml(value) | MarkdownNode::Html(value) => div()
                .text_color(muted())
                .font_family(".ZedMono")
                .text_size(px(11.))
                .child(value.clone())
                .into_any_element(),
            MarkdownNode::FootnoteReference(value) => div()
                .px_1()
                .text_size(px(12.))
                .text_color(theme_link())
                .child(format!("[{value}]"))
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

    fn citation_button(
        &self,
        message: &ChatMessage,
        marker: String,
        id: String,
        cx: &mut Context<Self>,
    ) -> gpui_kit::AnyElement {
        let Some(index) = super::sources::citation_index(&message.sources, &marker) else {
            return div()
                .id(id)
                .text_size(px(13.))
                .text_color(yellow())
                .child(format!(
                    "[{} · unavailable]",
                    super::clamp_text(&marker, 32)
                ))
                .into_any_element();
        };
        let source = &message.sources[index];
        let location = source.location();
        let label = if location.is_empty() {
            format!("[{}]", source.label())
        } else {
            format!(
                "[{}] · {}",
                source.label(),
                super::clamp_text(&location, 24)
            )
        };
        let description = format!("{} · {location}", source.doc_name);
        let answer_id = message.id.clone();
        Button::new(id)
            .compact()
            .secondary()
            .label(label)
            .accessibility_label(format!("Read cited source {marker} · {description}"))
            .tooltip(description)
            .on_click(cx.listener(move |this, _, _, cx| {
                this.open_source_citation(marker.clone(), answer_id.clone(), cx)
            }))
            .into_any_element()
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
            .px_4()
            .py_3()
            .rounded_lg()
            .when(message.error, |card| card.border_1().border_color(red()))
            .when(user, |card| card.bg(panel_2()))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .line_height(px(18.))
                    .text_size(px(13.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(if user { muted() } else { orange_light() })
                    .when(!user, |heading| {
                        heading.child(gpui_kit::assets::IconName::Layers)
                    })
                    .child(if user { "You" } else { "Cephalon" }),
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
        if !message.sources.is_empty()
            || message.support.is_some()
            || message.details.has_research()
        {
            let mut actions = div().flex().items_center().flex_wrap().gap_2().mt_3();
            if !message.sources.is_empty() {
                let answer_id = message.id.clone();
                let count = message.sources.len();
                actions = actions.child(
                    Button::new(format!("message-sources-{index}"))
                        .icon(gpui_kit::assets::IconName::BookOpen)
                        .label(if count == 1 {
                            "1 source".to_string()
                        } else {
                            format!("{count} sources")
                        })
                        .secondary()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.show_evidence(answer_id.clone(), 0, cx);
                        })),
                );
            }
            if message.support.is_some() || message.details.has_research() {
                let answer_id = message.id.clone();
                actions = actions.child(
                    Button::new(format!("message-support-{index}"))
                        .icon(gpui_kit::assets::IconName::ShieldCheck)
                        .label(message.support_summary().unwrap_or_else(|| {
                            if message.details.has_research() {
                                "Research evidence".into()
                            } else {
                                "Answer support".into()
                            }
                        }))
                        .tooltip("Review individual claims and missing or conflicting evidence")
                        .secondary()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.selected_answer_id = answer_id.clone();
                            this.choose_panel(Panel::Support, cx);
                        })),
                );
            }
            card = card.child(actions);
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
                                .icon(gpui_kit::assets::IconName::NotebookPen)
                                .compact()
                                .ghost()
                                .tooltip("Append this answer and its cited passages to an editable Markdown draft")
                                .on_click(cx.listener(move |app, _, window, cx| {
                                    app.append_answer(report_id.as_deref(), window, cx);
                                })),
                        )
                    })
                    .child(
                        Button::new(format!("message-copy-{index}"))
                            .label("Copy")
                            .accessibility_label("Copy answer")
                            .icon(gpui_kit::assets::IconName::Copy)
                            .compact()
                            .ghost()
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
                                "Feedback & export"
                            })
                            .ghost()
                            .compact()
                            .on_click(cx.listener(move |app, _, _, cx| {
                                app.preview_answer(export_id.clone(), cx)
                            })),
                    )
                    .child(
                        Button::new(format!("message-regenerate-{index}"))
                            .label("Regenerate")
                            .tooltip("Regenerate in a new chat from the original question")
                            .compact()
                            .ghost()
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
        let messages = if count == 0 && (self.history.loading || self.history.load_failed) {
            div()
                .flex_1()
                .min_h_0()
                .flex()
                .items_center()
                .justify_center()
                .text_color(muted())
                .child(if self.history.loading {
                    "Loading conversation…"
                } else {
                    "Chat unavailable"
                })
                .into_any_element()
        } else if count == 0 {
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
                    58.
                } else {
                    78.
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
                    .h(px(48.))
                    .flex_none()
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
                            .font_weight(FontWeight::SEMIBOLD)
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
                            } else if self.research.scope == super::Scope::Chat {
                                "Chat only".into()
                            } else if blocker.is_some() {
                                String::new()
                            } else {
                                self.data.capabilities().retrieval_label().into()
                            }),
                    ),
            )
            .when(self.history.load_failed, |body| {
                body.child(div().flex().gap_2().items_center().px_3().py_1().bg(panel_2())
                    .child(div().text_size(px(13.)).text_color(yellow()).child("Couldn’t load the latest messages."))
                    .child(Button::new("retry-chat").label("Retry").secondary().compact()
                        .disabled(self.is_typing)
                        .on_click(cx.listener(|app,_,_,cx| app.load_selected_conversation(cx)))))
            })
            .child(messages)
            .child(
                div()
                    .px_4().py_3()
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
                    .when(!self.interrupted_drafts.is_empty(), |footer| {
                        footer.child(
                            Button::new("recover-draft")
                                .label(format!("Restore previous draft · {}",self.interrupted_drafts.len()))
                                .secondary()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    if let Some(previous) = this.interrupted_drafts.pop_front() {
                                        let current =
                                            this.input_text(super::InputTarget::Composer, cx);
                                        if !current.is_empty() {
                                            this.interrupted_drafts.push_back(current);
                                        }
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
