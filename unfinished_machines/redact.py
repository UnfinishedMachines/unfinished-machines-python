"""Redaction of personal data and secrets in text, by pattern.

It finds email addresses, payment card numbers (checked with the Luhn sum), US
social security numbers, phone numbers, and secrets (API keys, tokens,
passwords). It does not find names or street addresses.

The server applies the same rules when a project turns redaction on.

Every pattern here must take time in proportion to the text, whatever the text is:
this runs in your process, on the thread that sends an event, on what users type and
tools return. A pattern takes time in the square of a long run when it can start at
every character of the run and read to the run's end each time before it fails. So a
pattern below either fails within a fixed number of characters, or swallows the run
it reads, or can start only where a run starts.
"""

from __future__ import annotations

import re

SECRET = "<REDACTED_SECRET>"

# Keys with a known prefix.
_KEY = re.compile(
    r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}"
    r"|\bum_(?:wk|rk)_[A-Za-z0-9_-]{16,}"
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}"
    r"|\bxox[baprs]-[A-Za-z0-9-]{10,}"
    r"|\bAKIA[0-9A-Z]{16}\b"
)
# A JSON web token: \beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}
# As one pattern that is slow: in `eyJ-eyJ-eyJ-...` every `eyJ` is a place to start, and
# from each the run is read to its end to find that no dot follows. So it is found in two
# passes that each read the text once. A token starts at an `eyJ` with eight more of its
# characters after it, and only in a run that the two further parts follow.
_JWT_START = re.compile(r"\beyJ(?=[A-Za-z0-9_-]{8})")
_JWT_RUN = re.compile(r"(?<![A-Za-z0-9_-])[A-Za-z0-9_-]{11,}(?=(\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}))")
_BEARER = re.compile(r"\b(Bearer\s+)[A-Za-z0-9._~+/=-]{16,}")
_ASSIGNED = re.compile(
    r"(?i)\b((?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token|token)"
    r"[\"']?\s*[:=]\s*[\"']?)([^\s\"',;}]{4,})"
)
# An address is [A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}
# The look-behind lets one start only where a run of name characters starts, so a long
# run with no `@` is read once and not once from each of its characters. An address that
# starts in the middle of a run starts where another has just ended (`a@b.io_c@d.io`):
# the repeat takes those, and _emails counts them.
_EMAIL = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"(?:[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})+"
)
_CARD = re.compile(r"(?<![\w-])(?:\d[ -]?){12,18}\d(?![\w-])")
_SSN = re.compile(r"(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])")
_PHONE = re.compile(
    r"(?<![\w.-])(?:\+\d{1,3}[ .-]?)?(?:\(\d{3}\)[ .-]?|\d{3}[ .-])\d{3}[ .-]\d{4}(?![\w-])"
    r"|(?<![\w.-])\+\d{8,15}(?!\w)"
)


def _keys_and_tokens(text: str) -> str:
    """`text` with keys and JSON web tokens replaced: what one pass from the left that
    looks for a key or a token at each place would replace."""
    spans = [match.span() for match in _KEY.finditer(text)]
    if "eyJ" in text:
        starts = [match.start() for match in _JWT_START.finditer(text)]
        at = 0
        for run in _JWT_RUN.finditer(text):
            while at < len(starts) and starts[at] < run.start():
                at += 1
            while at < len(starts) and starts[at] < run.end():
                spans.append((starts[at], run.end(1)))      # from the `eyJ` to the end of the third part
                at += 1
        spans.sort()
    if not spans:
        return text
    out, done = [], 0
    for start, end in spans:
        if start >= done:           # one that starts inside the one before is not a match of its own
            out.append(text[done:start])
            out.append(SECRET)
            done = end
    out.append(text[done:])
    return "".join(out)


def _emails(match: re.Match[str]) -> str:
    return "<REDACTED_EMAIL>" * match.group().count("@")     # one `@` in each address


def _luhn(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _card(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group())
    return "<REDACTED_CARD>" if 13 <= len(digits) <= 19 and _luhn(digits) else match.group()


def redact(text: str) -> str:
    """`text` with personal data and secrets replaced by placeholders."""
    if not text:
        return text
    text = _keys_and_tokens(text)
    text = _BEARER.sub(lambda m: m.group(1) + SECRET, text)
    text = _ASSIGNED.sub(lambda m: m.group(1) + (m.group(2) if m.group(2) == SECRET else SECRET),
                         text)
    text = _EMAIL.sub(_emails, text)
    text = _CARD.sub(_card, text)
    text = _SSN.sub("<REDACTED_SSN>", text)
    return _PHONE.sub("<REDACTED_PHONE>", text)
