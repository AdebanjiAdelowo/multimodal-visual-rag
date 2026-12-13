import pytest

from mmrag.generate.parser_v2 import parse_response
from mmrag.generate.prompts import parse_answer
from mmrag.types import Evidence

EV = [Evidence("P1", "a", 1.0), Evidence("P2", "b", 0.5)]


def test_interleaved_blocks_preserve_both_subanswers_and_citations():
    raw = "ANSWER: first\nCITATIONS: P1\n\nANSWER: second\nCITATIONS: P2, P7"
    v2 = parse_response(raw, EV)
    assert v2.answer.text == "first\n\nsecond"
    assert v2.answer.cited_labels == ["P1", "P2"]
    assert v2.answer.invalid_citations == ["P7"]
    assert v2.answer.raw == raw and v2.status == "answered"
    assert parse_answer(raw, EV).text == "first"  # frozen production behavior


def test_post_citation_prose_and_inline_citations_are_not_discarded():
    parsed = parse_response("ANSWER: first [P2].\nCITATIONS: P1\n\nsecond [P2].", EV)
    assert "second [P2]." in parsed.answer.text
    assert parsed.answer.cited_labels == ["P2", "P1"]
    assert "content_after_citations" in parsed.flags


@pytest.mark.parametrize("raw", ["INSUFFICIENT_EVIDENCE", "ANSWER: insufficient evidence."])
def test_complete_refusal(raw):
    p = parse_response(raw + "\nCITATIONS: P1, P9", EV)
    assert p.status == "abstained" and p.answer.abstained and p.answer.text == ""
    assert p.answer.cited_page_ids == [] and p.answer.invalid_citations == ["P9"]


def test_partial_refusal_retains_content_and_is_not_a_full_abstention():
    p = parse_response("ANSWER: first\nCITATIONS: P1\n\nINSUFFICIENT_EVIDENCE", EV)
    assert p.status == "partial_refusal" and not p.answer.abstained
    assert p.answer.text == "first" and p.answer.cited_page_ids == ["a"]


def test_refusal_in_wrong_field_or_with_explanation_is_visible():
    p = parse_response("ANSWER: No.\nCITATIONS: INSUFFICIENT_EVIDENCE", EV)
    assert p.status == "partial_refusal" and p.answer.text == "No."
    assert "refusal_in_citation_field" in p.flags
    p = parse_response("Insufficient Evidence: a claimed fact", EV)
    assert p.status == "partial_refusal" and p.answer.text == "a claimed fact"


def test_code_fences_shield_headers_markers_and_page_literals():
    raw = (
        "ANSWER: Example:\n```text\nANSWER: code\nCITATIONS: P9\n"
        "INSUFFICIENT_EVIDENCE\n```\nCITATIONS: P1"
    )
    p = parse_response(raw, EV)
    assert p.status == "answered" and "ANSWER: code" in p.answer.text
    assert "INSUFFICIENT_EVIDENCE" in p.answer.text
    assert p.answer.cited_labels == ["P1"] and not p.answer.invalid_citations


def test_fenced_code_without_a_header_is_preserved():
    p = parse_response("~~~\nCITATIONS: P9\n~~~\nUseful [P2].", EV)
    assert "CITATIONS: P9" in p.answer.text
    assert p.answer.cited_labels == ["P2"]
    p = parse_response("```python\nx = 1", EV)
    assert "unclosed_code_fence" in p.flags


def test_multiline_citation_lists_deduplicate_and_cannot_swallow_prose():
    p = parse_response("ANSWER: body\nCITATIONS:\n[P1],\np2\n\nMore words.", EV)
    assert p.answer.cited_page_ids == ["a", "b"]
    assert "More words." in p.answer.text


def test_malformed_citation_content_is_retained_and_flagged():
    p = parse_response("ANSWER: body\nCITATIONS: P1 because of this fact", EV)
    assert "because of this fact" in p.answer.text
    assert "malformed_citation_field" in p.flags


def test_prose_mentions_do_not_silently_zero_an_answer():
    p = parse_response("The phrase insufficient evidence is a refusal label.", EV)
    assert p.status == "answered" and "refusal_phrase_in_prose" in p.flags
    assert parse_response("`INSUFFICIENT_EVIDENCE` is literal code.", EV).flags == []


def test_empty_and_duplicate_evidence():
    assert parse_response("", EV).status == "empty"
    assert parse_response("CITATIONS: P1", EV).answer.abstained
    with pytest.raises(ValueError, match="unique"):
        parse_response("answer", [EV[0], EV[0]])


def test_fence_on_answer_header_line_shields_literal_controls():
    p = parse_response("ANSWER: ```text\nCITATIONS: P9\nINSUFFICIENT_EVIDENCE\n```", EV)
    assert p.status == "answered" and not p.answer.invalid_citations
    assert "CITATIONS: P9" in p.answer.text


def test_embedded_explicit_refusal_is_mixed_but_inline_code_is_literal():
    p = parse_response("ANSWER: First answer. The other answer is INSUFFICIENT_EVIDENCE.", EV)
    assert p.status == "partial_refusal" and not p.answer.abstained
    assert "INSUFFICIENT_EVIDENCE" in p.answer.text
    assert "refusal_token_in_prose" in p.flags
    p = parse_response("Literal ``INSUFFICIENT_EVIDENCE`` and `[P9]`.", EV)
    assert p.status == "answered" and not p.answer.invalid_citations


def test_terminal_inline_citation_suffix_is_read_without_losing_answer_text():
    p = parse_response("ANSWER: A supported fact. CITATIONS: P2, P1", EV)
    assert p.answer.text == "A supported fact."
    assert p.answer.cited_labels == ["P2", "P1"]
    assert "inline_citation_field" in p.flags
    p = parse_response("Literal `CITATIONS: P9`.", EV)
    assert not p.answer.invalid_citations


def test_cut_off_citation_label_is_not_added_to_answer_text():
    p = parse_response("ANSWER: fact\nCITATIONS: P1, P", EV)
    assert p.answer.text == "fact" and p.answer.cited_labels == ["P1"]
    assert "malformed_citation_field" in p.flags
