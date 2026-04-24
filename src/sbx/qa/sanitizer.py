from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class SanitizeResult:
    prose: str
    flagged: list[str] = field(default_factory=list)
    discarded: bool = False


_PATTERNS = [
    re.compile(r"(?<![\w.])[+-]?\d+(?:\.\d+)?%"),        # percentages
    re.compile(r"(?<![\d.])[-+]\d{2,}(?!\d)"),           # signed odds like -150, +130
    re.compile(r"\b\d+/\d+\b"),                          # ratios 7/10
    re.compile(r"\b\d+(?:\.\d+)?u\b"),                   # unit stakes 2.0u
    re.compile(r"\b\d+\.\d{1,3}\b"),                     # bare decimals
]

_EXCLUDE = [
    re.compile(r"\b(19|20)\d{2}\b"),                     # years 1900-2099
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),                # ISO dates
    re.compile(r"\b\d{1,2}:\d{2}(?:\s?[AP]M)?\b", re.I), # times
]


def _flatten(facts: dict) -> set[str]:
    """Return every leaf-string value from facts, recursing one level into dicts."""
    allow: set[str] = set()
    for v in facts.values():
        if isinstance(v, dict):
            allow.update(str(x) for x in v.values())
        else:
            allow.add(str(v))
    return allow


def _in_excluded_region(text: str, start: int, end: int) -> bool:
    for pat in _EXCLUDE:
        for m in pat.finditer(text):
            if m.start() <= start and end <= m.end():
                return True
    return False


def _in_allowed_region(start: int, end: int, allowed_spans: list[tuple[int, int]]) -> bool:
    for a_start, a_end in allowed_spans:
        if a_start <= start and end <= a_end:
            return True
    return False


def sanitize(prose: str, numeric_facts: dict) -> SanitizeResult:
    allow = _flatten(numeric_facts)
    flagged: list[str] = []
    replacements: list[tuple[int, int, str]] = []

    # First pass: collect spans of tokens that are in the allowlist so that
    # sub-token matches by other patterns don't produce false positives.
    allowed_spans: list[tuple[int, int]] = []
    for pat in _PATTERNS:
        for m in pat.finditer(prose):
            if m.group(0) in allow:
                allowed_spans.append((m.start(), m.end()))

    for pat in _PATTERNS:
        for m in pat.finditer(prose):
            token = m.group(0)
            if token in allow:
                continue
            if _in_excluded_region(prose, m.start(), m.end()):
                continue
            if _in_allowed_region(m.start(), m.end(), allowed_spans):
                continue
            flagged.append(token)
            replacements.append((m.start(), m.end(), "⟨?⟩"))

    replacements.sort(reverse=True)
    out = prose
    for start, end, sub in replacements:
        out = out[:start] + sub + out[end:]

    discarded = False
    if len(flagged) > 3:
        discarded = True
    else:
        for f in flagged:
            if "%" in f or f.startswith("+") or f.startswith("-"):
                discarded = True
                break

    return SanitizeResult(prose=out, flagged=flagged, discarded=discarded)
