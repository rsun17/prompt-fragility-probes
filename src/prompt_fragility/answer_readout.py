"""Conservative answer reading with offsets into the unchanged response text."""
from __future__ import annotations

import re

STRICT = "strict_final_v1"
NORMALIZED = "normalized_answer_v1"
POLICIES = (STRICT, NORMALIZED)

# Explicit, balanced wrappers only. No arbitrary Markdown stripping. The named
# label group always points to the original YES/NO characters.
_FIELDS = [r"Answer[ \t]*:"]
for _mark in (r"\*\*", "__"):
    _FIELDS.extend([rf"{_mark}Answer{_mark}[ \t]*:",
                    rf"{_mark}Answer[ \t]*:{_mark}"])
_LABELS = [r"(?P<label>YES|NO)", r"\*\*(?P<label>YES|NO)\*\*",
           r"__(?P<label>YES|NO)__"]
_PATTERNS = [re.compile(rf"[ \t]*{field}[ \t]*{label}[ \t]*")
             for field in _FIELDS for label in _LABELS]
for _mark in (r"\*\*", "__"):
    _PATTERNS.append(re.compile(
        rf"[ \t]*{_mark}Answer[ \t]*:[ \t]*(?P<label>YES|NO){_mark}[ \t]*"))
_TAG = re.compile(r"(?<![A-Za-z0-9])Answer(?:\*\*|__)?[ \t]*:")


def parse_normalized(response: str, *, truncated: bool = False) -> dict:
    """Read one standalone explicit field, including a finite bold whitelist.

    The field can be on any line. Bare labels, quoted or fenced answers,
    duplicate fields, extra words on the answer line and truncation fail.
    Counting tags in all contexts prevents silently selecting an answer from
    multiple fields. This may reject quoted examples alongside a final answer.
    """
    def invalid(reason):
        return {"answer": None, "error_type": reason, "span": None}

    if truncated:
        return invalid("truncated")
    tags = list(_TAG.finditer(response))
    if len(tags) > 1:
        return invalid("ambiguous")
    if not tags:
        return invalid("missing")
    offset = 0
    fence = None
    for raw_line in response.splitlines(keepends=True):
        line = raw_line.rstrip("\r\n")
        marker = re.match(r"[ \t]*(`{3,}|~{3,})", line)
        inside = fence is not None
        if marker:
            value = marker.group(1)
            if fence is None:
                fence = (value[0], len(value))
            elif value[0] == fence[0] and len(value) >= fence[1]:
                fence = None
        if offset <= tags[0].start() < offset + len(raw_line):
            if inside or marker or line.lstrip().startswith(">"):
                return invalid("missing")
            if len(re.findall(r"(?<![A-Za-z0-9])(?:YES|NO)(?![A-Za-z0-9])", line)) > 1:
                return invalid("ambiguous")
            for pattern in _PATTERNS:
                match = pattern.fullmatch(line)
                if match:
                    start, end = match.span("label")
                    return {"answer": match.group("label"), "error_type": None,
                            "span": (offset + start, offset + end)}
            return invalid("missing")
        offset += len(raw_line)
    return invalid("missing")
