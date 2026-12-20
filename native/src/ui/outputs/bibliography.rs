//! Export only documents actually cited. A library label is all we can
//! reliably supply as a title. Never guess authors, years, DOIs or journal.
use super::*;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

fn tex(value: &str) -> String {
    let mut output = String::new();
    for ch in value.chars() {
        match ch {
            '\\' => output.push_str("\\textbackslash{}"),
            '{' | '}' | '%' | '&' | '#' | '_' | '$' => {
                output.push('\\');
                output.push(ch);
            }
            '^' => output.push_str("\\textasciicircum{}"),
            '~' => output.push_str("\\textasciitilde{}"),
            c if c.is_control() => output.push(' '),
            c => output.push(c),
        }
    }
    output
}

pub(super) fn bibtex(answer: &ChatMessage) -> String {
    // Source tags are scoped to an answer. Preserve exact revisions, including
    // when two different papers share the same display name.
    let mut documents = BTreeMap::new();
    for source in answer.cited_sources() {
        let identity = if source.doc_id.is_empty() {
            source.chunk_id.as_str()
        } else {
            source.doc_id.as_str()
        };
        let key = (
            identity,
            source.document_version.as_deref(),
            &source.doc_name,
        );
        let locations = documents.entry(key).or_insert_with(BTreeSet::new);
        let location = source.location();
        locations.insert(if location.is_empty() {
            source.label()
        } else {
            format!("{} · {location}", source.label())
        });
    }

    let mut out = String::new();
    for (index, ((_, revision, title), locations)) in documents.into_iter().enumerate() {
        let mut notes = locations.into_iter().collect::<Vec<_>>().join(", ");
        if let Some(revision) = revision.filter(|value| !value.is_empty()) {
            notes.push_str(&format!(" · Revision {}", clamp_text(revision, 12)));
        }
        let title = if title.is_empty() {
            "Untitled document"
        } else {
            title.as_str()
        };
        writeln!(
            out,
            "@misc{{cephalon{},\n  title = {{{{{}}}}},\n  note = {{{}}}\n}}\n",
            index + 1,
            tex(title),
            tex(&notes)
        )
        .expect("writing to a String cannot fail");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bibliography_groups_by_revision_and_escapes_untrusted_names() {
        let mut message = crate::api::StoredMessage {
            content: "Text [[src:S1]] [[src:S2]] [[src:S3]]".into(),
            ..Default::default()
        };
        for rank in 1..=4 {
            message.sources.push(SourceChunk {
                doc_id: "abc".into(),
                doc_name: if rank == 4 {
                    "Unused source".into()
                } else {
                    "CO₂ & x_1% }\n@book{\\bad}".into()
                },
                page_number: Some(rank),
                source_id: Some(format!("S{rank}")),
                document_version: Some(if rank == 3 { "other" } else { "same" }.into()),
                ..Default::default()
            });
        }
        let result = bibtex(&ChatMessage::from(&message));
        assert_eq!(
            result.lines().filter(|line| line.starts_with('@')).count(),
            2
        );
        assert!(result.contains("S1 · p. 1, S2 · p. 2"));
        assert!(result.contains("S3 · p. 3 · Revision other"));
        assert!(result.contains("CO₂ \\& x\\_1\\% \\} @book\\{\\textbackslash{}bad\\}"));
        assert!(!result.contains("Unused source"));
        assert!(!result.contains("author ="));
    }
}
