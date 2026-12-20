from cephalon_core.services.citation_tags import CitationStream, expand_citations
from cephalon_core.services.claim_verification import VisibleAnswerFilter, strip_hidden_reasoning


def test_combined_tags_are_individually_openable_at_every_token_boundary():
    answer = "Acorn [[src:S1, S3]] and [[src:s98]]."
    expected = "Acorn [[src:S1]][[src:S3]] and [[src:S98]]."
    for i in range(len(answer) + 1):
        stream = VisibleAnswerFilter()
        assert stream.feed(answer[:i]) + stream.feed(answer[i:]) + stream.finish() == expected
    stream = VisibleAnswerFilter()
    assert "".join(stream.feed(char) for char in answer) + stream.finish() == expected
    assert strip_hidden_reasoning(answer) == expected


def test_malformed_groups_are_never_silently_repaired_or_dropped():
    for answer in ("[[src:S1, missing]]", "[[src:S2-S5]]", "[[wiki link]]", "A [", "[[src:S1,"):
        stream = CitationStream()
        assert "".join(stream.feed(char) for char in answer) + stream.finish() == answer
        assert expand_citations(answer) == answer


def test_thought_attributes_and_split_end_tags_never_leak_live():
    content = "A<think lang='en'>private</think>Yes."
    for i in range(len(content) + 1):
        stream = VisibleAnswerFilter()
        assert stream.feed(content[:i]) + stream.feed(content[i:]) + stream.finish() == "AYes."
