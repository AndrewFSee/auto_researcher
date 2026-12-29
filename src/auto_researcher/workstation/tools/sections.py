"""Where a filing's sections start and end, read from its item headings.

sentiq's archive stores a span for each section. For about one S&P 500 company in nine the
latest 10-K's MD&A span is missing or a few pages long, and nothing said so: a page header
that repeats the item's title moved the start to the last page (Mastercard, Microsoft), and
a link inside a sentence, which the text puts on a line of its own, ended the section
("the risks set forth under / Item 1A. Risk Factors", Cintas, Walmart).

A heading here is an item number at the start of a line followed by that item's own title,
not used as a reference in a sentence. Repeats of a heading are one section, which ends at
the next heading of another item; of several, as with a table of contents, the longest is
the section.
"""

from __future__ import annotations

import re

Span = tuple[int, int]


def _loose(phrase: str) -> str:
    """A phrase however the text breaks it up ("Ri / sk Factors", "Management / ' / s")."""
    return r"\s*".join(map(re.escape, phrase.replace(" ", "")))


_MDA = (_loose("management") + r"[\W_]{0,4}(?:s\s*)?" + _loose("discussion") + r"(?:\s*(?:and|&)\s*" + _loose("analysis") + ")?"
        r"(?:\s*of)?(?:\s*(?:the\s+)?(?:consolidated\s+)?" + _loose("financial condition") + r"s?)?(?:\s*(?:,|and|&))*"
        r"(?:\s*(?:the\s+)?(?:consolidated\s+)?" + _loose("results of operation") + r"s?)?"
        r"(?:\s*(?:,|and|&)\s*" + _loose("financial condition") + ")?")
# Each item's title, by the section it opens; "other" headings only end the one before.
_TITLES = {
    "business": r"(?:description\s+of\s+)?(?:our\s+)?" + _loose("business") + r"\b(?:\s+and\s+properties)?",
    "risk": _loose("risk factors"),
    "mda": _MDA,
    "market": "(?:" + _loose("quantitative") + "|" + _loose("qualitative") + r")(?:\s*and\s*(?:" + _loose("qualitative") + "|"
              + _loose("quantitative") + r"))?(?:\s*" + _loose("disclosure") + r"s?)?(?:\s*" + _loose("about") + r")?(?:\s*"
              + _loose("market") + r")?(?:\s*" + _loose("risk") + "s?)?",
    "other": r"(?:(?:consolidated|condensed|unaudited)\s+)*" + _loose("financial statements") + r"(?:\s*and\s*"
             + _loose("supplementa") + r"\w+(?:\s*" + _loose("data") + ")?)?|" + "|".join(map(_loose, (
        "unresolved", "cybersecurity", "propert", "legal proc", "mine safety", "market for", "reserved", "removed",
        "selected", "controls and", "changes in and", "other info", "directors", "executive comp", "security own",
        "certain rel", "principal acc", "exhibits", "unregistered", "defaults", "submission", "form 10-k sum"))),
}
_TITLE = {k: re.compile(rf"[^\w\n]*\s*(?:[^\w\s]\s*)*(?:{p})", re.I) for k, p in _TITLES.items()}
_ITEM = re.compile(r"^[^\S\n]*(?:part\s+[IV]+[^\S\n]*[.,:|\u2013\u2014-]*[^\S\n]*)?items?\s*(?P<n>\d{1,2}(?:\.?[ABC])?)\b"
                   r"(?:\s*(?:,|and|&)\s*(?:items?\s*)?\d{1,2}[ABC]?\b)*", re.I | re.M)
# The item numbers a title goes with. "ITEM 7 | Business Segment Operations" is a page header
# inside AIG's MD&A, "Item 1A / Cybersecurity" one inside Microsoft's risk factors.
_NUMBERS = {"business": {"1"}, "risk": {"1A"}, "mda": {"7", "2"}, "market": {"7A", "3"}}
_LONG_ITEMS = {"1", "1A", "7", "7A"}
# A sentence that runs into the item, or on from its title.
_INTO = re.compile(r"(?:[\u201c\u2018\"'(,]|\b(?:in|under|see|and|of|to|the|with|our|or|both|at|by|from|refer|per|also)"
                   r"|\S[^\n]*\bpart\s+[IV]+)\s*$", re.I)
_ON = re.compile(r"\s*(?:[,;)\u201d\u2019\"']|\.\s*[\u201d\u2019\"]|(?:of|in|to|and|for|which|that|above|below|included|"
                 r"contained|under|herein|section|is|are|as|on)\b)")
KEYS = {"10-K": {"1": "business", "1A": "risk", "7": "mda", "7A": "market"}, "10-Q": {"I-2": "mda", "II-1A": "risk"}}
# A section shorter than this is read as not found: the whole filing is searched instead.
SHORT = {"10-K": {"1A": 10_000, "7": 10_000}, "10-Q": {"I-2": 10_000}}


def headings(form: str, text: str) -> list[tuple[int, str]]:
    """(position, section) of each item heading."""
    out = []
    for m in _ITEM.finditer(text):
        number = m["n"].upper().replace(".", "")
        got = next(((k, t) for k, p in _TITLE.items() if (t := p.match(text, m.end()))), None)
        if got and (number not in _NUMBERS[got[0]] if got[0] != "other" else form == "10-K" and number in _LONG_ITEMS):
            continue
        if got and not _INTO.search(text[max(0, m.start() - 80):m.start()]) and not _ON.match(text, got[1].end()):
            out.append((m.start(), got[0]))
    return out


def locate(form: str, text: str) -> dict[str, Span]:
    """The span of each section of ``KEYS`` that has a heading."""
    runs: dict[str, Span] = {}
    found = headings(form, text)
    first = 0
    for i, (at, kind) in enumerate(found):
        if kind != found[first][1]:
            first = i
        if i + 1 == len(found) or found[i + 1][1] != kind:
            start, end = found[first][0], found[i + 1][0] if i + 1 < len(found) else len(text)
            if end - start > runs.get(kind, (0, 0))[1] - runs.get(kind, (0, 0))[0]:
                runs[kind] = (start, end)
    return {k: runs[kind] for k, kind in KEYS.get(form, {}).items() if kind in runs}
