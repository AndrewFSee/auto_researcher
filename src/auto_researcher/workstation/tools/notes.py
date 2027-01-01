"""Where each note to the financial statements starts and ends, from the notes' numbering.

Notes have no item heading of their own, and filers head them in several ways: "NOTE 12 -
LEASES", "Note 4 -" with the title on the next line, "5." above "INCOME TAXES", "(3)
Debt", "Note A", "H." above "DEBT". What they share is the order: 1, 2, 3 and so on, each at the start of a
line, with a title that is usually one of a few dozen. So the notes are the run of
numbered headings, in order, that scores best: a heading counts one, and more where its
title is a usual one. Table-of-contents rows, which follow each other with nothing between,
are left out first.
"""

from __future__ import annotations

import re

from .sections import Span, headings

# Separators a heading may have between its number and its title, which may be a line apart.
_SEP = r"[.:|)\u2013\u2014\u2010\u2011-]"
_HEAD = re.compile(
    rf"^[^\w\n(]*(?:(?:N(?:ote|\s*O\s*T\s*E)s?\s*\(?(?P<note>\d{{1,2}}|[A-Z])\b\s*(?:{_SEP}\s*)*)"
    rf"|(?:\(?(?P<bare>\d{{1,2}})\s*(?:{_SEP}\s*)+)|(?:\(?(?P<letter>[A-Z])(?:\.|\))\s*))(?P<title>[A-Z][^\n]{{2,120}})", re.M)
# A number with nothing after it ("2" above "Summary of Significant Accounting Policies"),
# which table cells also look like: read only where the other styles find few notes.
_PLAIN = re.compile(r"^[^\S\n]*(?P<bare>\d{1,2})\s+(?P<title>[A-Z][^\n]{2,120})", re.M)
# Titles of notes, as they begin or as they name their subject.
_USUAL = re.compile(
    r"polic(?:y|ies)|basis of|summary of|description of|nature of|organi[sz]ation|background|business|accounting|revenue|"
    r"receivable|inventor|propert|goodwill|intangible|acquisition|divest|discontinued|lease|debt|borrowing|financing|"
    r"derivative|hedg|fair value|financial instrument|investment|income tax|tax|pension|retirement|benefit|compensation|"
    r"equity|stock|earnings per|income per|commitment|contingenc|litigation|legal|segment|restructuring|impairment|"
    r"comprehensive|regulat|insurance|reserve|loan|deposit|securit|credit|variable interest|related.part|subsequent|"
    r"supplement|other (?:income|assets|liabilit)|accrued|asset retirement|guarant|quarterly|concentration|capital|"
    r"partnership|noncontrolling|dividend|held for sale|environmental|unearned|cash", re.I)
_END = re.compile(r"^[^\S\n]*(?:SIGNATURES?|EXHIBIT INDEX|INDEX TO EXHIBITS|SCHEDULE\s+I+\b|PART\s+II\b[^\n]{0,4}(?:OTHER INFORMATION)?"
                  r"|REPORT OF INDEPENDENT REGISTERED)[^\S\n]*[^\n]{0,60}$", re.M | re.I)
TOC_GAP = 220          # two headings this close, numbered in turn, are rows of a contents table
MIN_NOTES = 4          # a shorter run is a numbered list
FEW_NOTES = 8          # every 10-K has more; a 10-Q may not
USUAL_SHARE = 0.6       # of a run's titles; a list of table footnotes has fewer
MIN_CHARS = 5_000
LAST_NOTE = 60_000     # where nothing marks the end of the last note
_SKIP = 1.5            # what a missing number costs a run

Note = tuple[str, int, int]   # (title, start, end)


def _number(m: re.Match) -> int:
    d = m.groupdict()
    g = d.get("note") or d.get("bare") or d["letter"]
    return int(g) if g.isdigit() else ord(g) - ord("A") + 1


def _title(m: re.Match) -> str:
    g = m.groupdict()
    label = f"Note {g.get('note') or g.get('bare') or g.get('letter')}"
    name = " ".join(m["title"].split())
    # A heading whose text runs on into the note's first sentence keeps only its opening words.
    return f"{label} {name if len(name) <= 80 else name[:80].rsplit(' ', 1)[0]}"


def _run(heads: list[re.Match]) -> list[re.Match]:
    """The best-scoring run of headings numbered upwards (at most two numbers missing at once)."""
    best: list[tuple[float, int]] = []
    for i, m in enumerate(heads):
        n, w = _number(m), 3.0 if _USUAL.search(m["title"]) else 0.5
        score, back = (w if n == 1 else w - 2 * _SKIP if n <= 3 else float("-inf")), -1
        for j in range(i):
            step = n - _number(heads[j])
            # >=: of equal runs the later, which drops a contents table's leftover rows
            if 1 <= step <= 3 and (s := best[j][0] + w - _SKIP * (step - 1)) >= score:
                score, back = s, j
        best.append((score, back))
    if not best:
        return []
    at, out = max(range(len(best)), key=lambda i: best[i][0]), []
    while at >= 0:
        out.append(heads[at])
        at = best[at][1]
    return out[::-1]


def _usual(run: list[re.Match]) -> int:
    return sum(bool(_USUAL.search(m["title"])) for m in run)


def _best(every: list[re.Match], styles: tuple[str, ...] = ("note", "bare", "letter")) -> list[re.Match]:
    runs = []
    for style in styles:
        heads = [m for m in every if m[style] and _number(m) > 0]
        heads = [m for m, after in zip(heads, [*heads[1:], None])
                 if not (after and _number(after) == _number(m) + 1 and after.start() - m.start() < TOC_GAP)]
        runs.append(_run(heads))
    return max(runs, key=lambda r: (_usual(r), len(r)))


def locate_notes(form: str, text: str, taken: list[Span] | None = None) -> list[Note]:
    """(title, start, end) of each note, in order; empty where no run of notes is found.
    ``taken``: the filing's located sections. An MD&A has numbered lists and table footnotes
    of its own, so headings in them are left out, unless most of the notes are there (a
    10-K whose last item runs on into its financial pages)."""
    taken = taken or []
    every = list(_HEAD.finditer(text))
    run = _best(every)
    apart = _best([m for m in every if not any(a <= m.start() < b for a, b in taken)])
    clear = _usual(apart) >= max(MIN_NOTES, 0.6 * _usual(run))
    run = apart if clear else run
    if not clear or _usual(run) < FEW_NOTES:
        plain = _best([m for m in _PLAIN.finditer(text) if _USUAL.search(m["title"])
                       and not any(a <= m.start() < b for a, b in taken)], ("bare",))
        run = plain if _usual(plain) >= max(FEW_NOTES, 0.6 * _usual(run)) else run
    least = MIN_NOTES if form == "10-Q" and clear else FEW_NOTES
    if _usual(run) < max(least, USUAL_SHARE * len(run)):
        return []
    last = run[-1].start()
    stops = [at for at, _ in headings(form, text) if at > last] + [a for a, _ in taken if a > last]
    stops += [m.start() for m in _END.finditer(text, run[-1].end())]
    end = min([*stops, last + LAST_NOTE, len(text)])
    if end - run[0].start() < MIN_CHARS:
        return []
    starts = [m.start() for m in run] + [end]
    return [(_title(m), a, b) for m, a, b in zip(run, starts, starts[1:])]
