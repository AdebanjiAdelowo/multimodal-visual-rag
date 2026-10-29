"""Opt-in structural parsing for saved responses; the production v1 parser is unchanged.

Protocol interleaved-v2: preserve answer blocks and post-citation prose, exclude
fenced code from control syntax, and distinguish full from mixed/partial refusal.
The latter means marker + other content, not a semantic judgment of correctness.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from mmrag.types import Answer, Evidence

VERSION = "interleaved-v2"
_HEADER = re.compile(r"^\s*(ANSWER|CITATIONS?)\s*:\s*(.*)$", re.I)
_LABEL = re.compile(r"\bP\s?(\d+)\b", re.I)
_INLINE = re.compile(r"\[P\s?(\d+)\]", re.I)
_LABEL_TOKEN = r"\[?P\s?\d+\]?"
_LABEL_LIST = re.compile(
    rf"^\s*{_LABEL_TOKEN}(?:\s*(?:[,;]|\band\b)\s*{_LABEL_TOKEN})*\s*[,;.]?\s*$", re.I
)
_REFUSAL = re.compile(r"^insufficient[_ ]evidence[.!]?\s*$", re.I)
_REFUSAL_PREFIX = re.compile(r"^insufficient[_ ]evidence\s*:\s*(.*)$", re.I)
_REFUSAL_TOKEN = re.compile(r"\binsufficient_evidence\b", re.I)
_INLINE_CODE = re.compile(r"(`+).*?\1")
_TRAILING_CITATION = re.compile(
    rf"(?<=[.!?])\s+CITATIONS?\s*:\s*({_LABEL_TOKEN}"
    rf"(?:\s*(?:[,;]|\band\b)\s*{_LABEL_TOKEN})*\s*[.;]?)\s*$",
    re.I,
)
_REFUSAL_MENTION = re.compile(r"\binsufficient[_ ]evidence\b", re.I)
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
Status = Literal["answered", "abstained", "partial_refusal", "empty"]


@dataclass
class ParsedResponse:
    answer: Answer
    status: Status
    flags: list[str]
    version: str = VERSION


def parse_response(raw: str, evidence: list[Evidence]) -> ParsedResponse:
    """Read control lines outside code fences without discarding later answer text.

    Standalone refusal markers (also in a citation field), a leading marker
    followed by a colon, and underscore-form tokens outside code are structural
    refusals. Spaced prose mentions are only flagged for review. Mixed responses keep their
    substantive text and citations, with abstained=False and status=partial_refusal.
    """
    by_label = {e.label: e.page_id for e in evidence}
    if len(by_label) != len(evidence):
        raise ValueError("Evidence labels must be unique")
    lines, labels, flags = [], [], []
    refusal = False
    in_citations = False
    fence: tuple[str, int] | None = None
    n_answers = n_citations = 0

    def flag(value: str) -> None:
        if value not in flags:
            flags.append(value)

    def collect(numbers: list[str]) -> None:
        for number in numbers:
            label = f"P{number}"
            if label not in labels:
                labels.append(label)

    def content(body: str) -> None:
        nonlocal refusal
        stripped = body.strip()
        if _REFUSAL.fullmatch(stripped):
            refusal = True
            return
        prefix = _REFUSAL_PREFIX.fullmatch(stripped)
        if prefix:
            refusal = True
            if prefix[1].strip():
                lines.append(prefix[1].strip())
            return
        masked = _INLINE_CODE.sub(lambda match: " " * len(match[0]), body)
        suffix = _TRAILING_CITATION.search(masked)
        if suffix:
            collect(_INLINE.findall(masked[: suffix.start()]))
            collect(_LABEL.findall(suffix[1]))
            flag("inline_citation_field")
            body, masked = body[: suffix.start()], masked[: suffix.start()]
        if _REFUSAL_TOKEN.search(masked):
            refusal = True
            flag("refusal_token_in_prose")
        elif _REFUSAL_MENTION.search(masked):
            flag("refusal_phrase_in_prose")
        collect(_INLINE.findall(masked))
        lines.append(body)

    for line in raw.splitlines():
        boundary = _FENCE.match(line)
        if fence:
            lines.append(line)
            if (
                boundary
                and boundary[1][0] == fence[0]
                and len(boundary[1]) >= fence[1]
                and not boundary[2].strip()
            ):
                fence = None
            continue
        if boundary:
            fence = (boundary[1][0], len(boundary[1]))
            in_citations = False
            lines.append(line)
            continue
        header = _HEADER.match(line)
        if header:
            kind, body = header[1].upper(), header[2]
            if kind == "ANSWER":
                n_answers += 1
                in_citations = False
                opening = _FENCE.match(body)
                if opening:
                    fence = (opening[1][0], len(opening[1]))
                    lines.append(body)
                else:
                    content(body)
            else:
                n_citations += 1
                in_citations = True
                if _LABEL_LIST.fullmatch(body):
                    collect(_LABEL.findall(body))
                elif body.strip():
                    if _REFUSAL.fullmatch(body.strip()):
                        flag("refusal_in_citation_field")
                    else:
                        flag("malformed_citation_field")
                        collect(_LABEL.findall(body))
                    if not re.fullmatch(r"[\sPp\d\[\],;.]+", body):
                        content(body)
                    in_citations = False
            continue
        if in_citations and _LABEL_LIST.fullmatch(line):
            collect(_LABEL.findall(line))
            continue
        if in_citations and line.strip():
            flag("content_after_citations")
            in_citations = False
        content(line)

    if fence:
        flag("unclosed_code_fence")
    if n_answers > 1:
        flag("multiple_answer_blocks")
    if n_citations > 1:
        flag("multiple_citation_blocks")
    text = "\n".join(lines).strip()
    status: Status = (
        "partial_refusal"
        if refusal and text
        else "abstained"
        if refusal
        else "answered"
        if text
        else "empty"
    )
    abstained = status in ("abstained", "empty")
    valid = [x for x in labels if x in by_label] if not abstained else []
    return ParsedResponse(
        Answer(
            raw,
            text,
            abstained,
            valid,
            [by_label[x] for x in valid],
            [x for x in labels if x not in by_label],
        ),
        status,
        flags,
    )
