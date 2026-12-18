"""The review packet: what the human sees, and the actions open to them.

Each paragraph comes with the claims, quotes, metrics and context behind it, and the
flags that concern it. A blocking flag removes "approve".
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field

from . import gates
from .schemas import Claim, ContextItem, Document, DraftMemo, Flag, Metric, Request
from .state import WorkflowState

Action = Literal["approve_for_internal_use", "request_revision", "escalate", "reject"]
ALL_ACTIONS: list[Action] = ["approve_for_internal_use", "request_revision", "escalate", "reject"]


class Quote(BaseModel):
    doc_id: str
    form: str
    filed: str
    section: str | None
    quote: str
    found_by_code: bool = False   # copied from the filing by the gate for a figure the claim states


class ClaimView(BaseModel):
    id: str
    text: str
    role: str
    stance: str
    quotes: list[Quote]
    # Figures of the paragraph that nothing it cites holds, which this claim's wording
    # states but none of its quotes do.
    unquoted: list[str] = Field(default_factory=list)


class ParagraphView(BaseModel):
    ref: str
    section: str
    text: str
    claims: list[ClaimView] = Field(default_factory=list)
    metrics: list[Metric] = Field(default_factory=list)
    context: list[ContextItem] = Field(default_factory=list)
    flags: list[Flag] = Field(default_factory=list)


class ReviewPacket(BaseModel):
    request: Request
    title: str
    paragraphs: list[ParagraphView]
    omitted_claims: dict[str, str]
    dropped_claims: dict[str, str]
    gaps: list[str]
    flags: list[Flag]
    review_required: bool
    allowed_actions: list[Action]
    versions: dict[str, str]

    @property
    def blocking(self) -> list[Flag]:
        return [f for f in self.flags if f.blocking]


def _view(c: Claim, state: WorkflowState, traced: list[gates.Traced]) -> ClaimView:
    quotes = []
    added = state.claim_quotes.get(c.id, [])
    for e in c.evidence:
        d = state.documents[e.doc_id]
        quotes.append(Quote(doc_id=d.doc_id, form=d.form, filed=d.filed.isoformat(), section=d.section, quote=e.quote,
                            found_by_code=e in added))
    return ClaimView(id=c.id, text=c.text, role=c.role, stance=c.stance, quotes=quotes,
                     unquoted=gates.unquoted_stated(traced, c))


def show_value(value: float, unit: str | None) -> str:
    """A value as a memo writes it: $6.58B, 26.1x, 77.6%."""
    if unit == "usd":
        sign, v = ("-" if value < 0 else ""), abs(value)
        for scale, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
            if v >= scale:
                n = v / scale
                return f"{sign}${n:.{2 if n < 10 else 1 if n < 100 else 0}f}{suffix}"
        # Per-share amounts keep their cents: SYK's EPS gaps of $5.23 and $1.06 printed "$5".
        return f"{sign}${v:,.{2 if v < 1000 else 0}f}"
    if unit == "pct":
        n = value * 100
        return f"{n:.{2 if abs(n) < 1 else 1}f}%"
    if unit == "x":
        return f"{value:.{2 if abs(value) < 10 else 1}f}x"
    if unit == "days":
        return f"{value:,.0f} days"
    if unit == "count":
        return f"{value:,.0f}"
    return f"{value:.2f}"


# Computed ids: calculations (c1), one-offs and normalised earnings (o1, n1), and a
# valuation's figures (v1, k1g ... k3r).
_ID = re.compile(r"(?<![\w\[\"])([cnov]\d+|k\d+[gmxer])(?![\w\]\[\"])")
_DIFFERENCE = re.compile(r"\s*([cm]\d+)\s*-\s*([cm]\d+)\s*")
# A word after which a bracketed id stands for the value itself ("revenue grew (c2) from",
# "the tax rate applied is (n4), the 21% rate"), not a note on a figure before it.
_LINK = re.compile(r"\b(?:is|are|was|were|be|been|or|to|of|at|by|from|against|than|about|gives?|grew|rose|"
                   r"fell|together|brings?|would|equals?|reach(?:es|ed)?|totall?(?:ed|ing)?|as|approximately|"
                   r"roughly|nearly|around)\s+$")
# A citation in square brackets, "[c2]" or "[m14, c4]". Told to cite sources by id in
# brackets, the drafter of the fifth pass bracketed computed ids too, as values ("a change
# of [c2]") and as notes on its own figures ("4.4% [c3]"): 49 printed as bare tags.
_CITE = re.compile(r"\[([^\[\]]+)\]")
_COMPUTED = re.compile(r"[cnov]\d+|k\d+[gmxer]")
# A word after which a bracketed computed id stands where its value belongs ("a change of
# [c2]", "is [n2] against", "still [c6] times"). After anything else, a figure ("$3,655M
# [c6]"), a citation ("[b8][c6]") or a phrase ("than of sales [c1]"), it is a note on the
# sentence, and printing its value there broke the sentence (PH, SYK in the fifth pass).
_SLOT = re.compile(_LINK.pattern.replace(r"around)\s+$", r"around|change|changed|still|took|takes|absorbed)\s+\(?$"))
# A word that gives the direction of a change, after which the value is its size: "net margin
# fell c4" printed "fell -0.82 points" (PH) and "fell by c10" "fell by -$624M" (SYK).
# "by" counts only after one ("fell by"): "the market value changes by k2r" needs its sign.
_MOVE = re.compile(r"\b(?:fell|rose|grew|declined|dropped|increased|decreased|widened|narrowed|gained|lost|"
                   r"climbed|slipped)(?:\s+by)?\s+\(?$")


def show_computed(m: Metric, m_by_id: dict[str, Metric], size: bool = False) -> str:
    """A calculation's value as a memo writes it. The difference of two percentages
    or fractions (margins are kept as fractions, unit ratio) is a change in points:
    "+1.3 points", not "0.01", which is how six margin changes printed in the second
    normalised set and were marked wrong. With ``size``, the prose gives the direction
    ("fell"), so the value is printed without its sign."""
    assert m.value is not None
    v = abs(m.value) if size else m.value
    d = _DIFFERENCE.fullmatch(m.source.removeprefix("calculation: "))
    if d and m.unit in ("pct", "ratio") and all(
            (x := m_by_id.get(i)) is not None and x.unit in ("pct", "ratio") and x.value is not None
            and abs(x.value) <= 1.5 for i in d.groups()):
        n = v * 100
        return f"{n:{'' if size else '+'}.{2 if abs(n) < 1 else 1}f} points"
    return show_value(v, m.unit)


def _put_value(m: Metric, m_by_id: dict[str, Metric], text: str, start: int, end: int) -> tuple[int, int, str]:
    """The edit that puts ``m``'s value in place of text[start:end]. After a word that gives
    the direction ("fell"), the value is its size; "c4 times net income" would print
    "1.04x times" (CTAS, INTU, LOW, MCK in the fourth pass), so "times" goes."""
    shown = show_computed(m, m_by_id, size=bool(_MOVE.search(text, 0, start)))
    if shown.endswith("x") and text.startswith(" times", end):
        end += len(" times")
    if shown.endswith(" points") and text.startswith(" in percentage points", end):
        end += len(" in percentage points")       # "a rise of [c1] in percentage points" (INTU)
    return start, end, shown


def _cite_edits(text: str, computed: set[str], stated: Callable[[str, int, int], bool],
                put: Callable[[str, int, int], tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """The edits for computed ids inside square-bracket citations. An id the sentence states
    as a figure is dropped from its citation, as is an id that follows a figure of the
    drafter's; an id that stands where the value belongs ("a change of [c2]") is replaced by
    the value, with the citation's other ids kept after it. A citation left empty goes."""
    edits = []
    for b in _CITE.finditer(text):
        ids = [x.strip() for x in b.group(1).split(",")]
        if not any(x in computed for x in ids):
            continue
        s, e = b.span()
        keep = [x for x in ids if x not in computed]
        value = [x for x in ids if x in computed and not stated(x, s, e)]
        if value and _SLOT.search(text, 0, s):
            vs, ve, shown = put(value[0], s, e)
            rest = f" [{', '.join(keep)}]" if keep else ""
            edits.append((vs, ve, shown + rest))
        elif keep:
            edits.append((s, e, f"[{', '.join(keep)}]"))
        else:
            edits.append((s - (text[s - 1:s] == " "), e, ""))
    return edits


def print_values(memo: DraftMemo, request: Request, claims: dict[str, Claim], metrics: list[Metric],
                 context: list[ContextItem], documents: dict[str, Document] | None = None) -> DraftMemo:
    """The memo with each computed id in the prose replaced by its value, or dropped where
    its sentence already states a figure that traces to it: "the P/E excluding the listed
    items is n2" reads "... is 26.1x", and "17.7x (n2)" reads "17.7x". The ids stay on the
    paragraph's list, so its evidence still shows them.

    The drafter writes before code computes calculations and normalised earnings, so it can
    cite n2 but cannot know its value; reviewers of the normalised set asked for the values
    in four memos, and reviewers of the second pass asked for the codes (c1, n1) to come
    out of the prose. Only calculations (c..) and normalised figures (o.., n..) are
    handled: the drafter sees every other metric's value, and their ids read as citations.
    The figure must be in the id's sentence, since a figure elsewhere can match the value
    by chance (CL's "up 0.2 points" of toothpaste share and its Hill's profit share of
    20.6%)."""
    m_by_id, c_by_id = {m.id: m for m in metrics}, {c.id: c for c in context}
    doc_ints = gates.doc_integers(documents)
    paragraphs = []
    for p in memo.paragraphs:
        # A computed id the prose names is cited, even if the paragraph's list left it out:
        # MCK's repair dropped n1 to n4 from the list and kept "net income ... is n1".
        in_cites = [x for b in _CITE.finditer(p.text) for x in _COMPUTED.findall(b.group(1))]
        named = [x for x in [*_ID.findall(p.text), *in_cites] if x in m_by_id and x not in p.metric_ids
                 and m_by_id[x].snapshot_id.startswith("calc:")]
        if named:
            p = p.model_copy(update={"metric_ids": [*p.metric_ids, *dict.fromkeys(named)]})
        traced = gates.trace_numbers(p, request, claims, m_by_id, c_by_id, doc_ints)
        text, edits = p.text, []
        computed = {x for x in p.metric_ids if (cm := m_by_id.get(x)) is not None and cm.value is not None
                    and cm.snapshot_id.startswith("calc:")}

        def says(mid: str, s: int, e: int, text: str = text, traced: list[gates.Traced] = traced) -> bool:
            """The id's sentence states a figure that traces to it."""
            lo, hi = text.rfind(". ", 0, s) + 1, text.find(". ", e)
            hi = len(text) if hi < 0 else hi
            return any(mid in t.sources and mid not in t.value_only and lo <= t.start < hi for t in traced)

        def put(mid: str, s: int, e: int, text: str = text) -> tuple[int, int, str]:
            return _put_value(m_by_id[mid], m_by_id, text, s, e)

        edits += _cite_edits(text, computed, says, put)
        cites = [b.span() for b in _CITE.finditer(text)]
        for at in _ID.finditer(text):
            mid, (s, e) = at.group(1), at.span()
            if mid not in computed or any(a <= s < z for a, z in cites):
                continue
            m = m_by_id[mid]
            stated = says(mid, s, e)
            wrapped = text[s - 1:s] == "(" and text[e:e + 1] == ")"
            if text.startswith(" = ", e):                       # "n2 = 17.7x": the figure stays
                edits.append((s, e + 3, ""))
            elif wrapped and _LINK.search(text, 0, s - 1):      # "grew (c2) from", "is (n1),"
                edits.append(_put_value(m, m_by_id, text, s - 1, e + 1))
            elif stated and text[s - 1:s] == "(" and text[e:e + 1] == ")":
                edits.append((s - 1 - (text[s - 2:s - 1] == " "), e + 1, ""))     # "17.7x (n2)"
            elif stated and text[s - 2:s] == ", " and text[e:e + 1] == ")":
                edits.append((s - 2, e, ""))                     # "(0.16, c5)"
            elif stated and text[s - 1:s] == "(" and text.startswith(", ", e):
                edits.append((s, e + 2, ""))                     # "(c5, from the 10-K)"
            else:
                edits.append(_put_value(m, m_by_id, text, s, e))
        for s, e, new in sorted(edits, reverse=True):
            text = text[:s] + new + text[e:]
        paragraphs.append(p if text == p.text else p.model_copy(update={"text": text}))
    return memo.model_copy(update={"paragraphs": paragraphs})


def build_packet(state: WorkflowState, claims: dict[str, Claim], dropped: dict[str, str]) -> ReviewPacket:
    memo = state.need_memo()
    m_by_id = {m.id: m for m in [*state.metrics, *state.calculations]}
    c_by_id = {c.id: c for c in state.context}
    flags = list(state.flags)
    doc_ints = gates.doc_integers(state.documents)
    paragraphs = []
    for i, p in enumerate(memo.paragraphs, 1):
        ref = f"p{i}"
        traced = gates.trace_numbers(p, state.request, claims, m_by_id, c_by_id, doc_ints)
        paragraphs.append(ParagraphView(
            ref=ref, section=p.section, text=p.text,
            claims=[_view(claims[x], state, traced) for x in p.claim_ids if x in claims],
            metrics=[m_by_id[x] for x in p.metric_ids if x in m_by_id],
            context=[c_by_id[x] for x in p.context_ids if x in c_by_id],
            flags=[f for f in flags if f.ref == ref]))
    gaps = [g for notes in (state.research_notes, state.bear_notes) if notes is not None for g in notes.gaps]
    blocking = any(f.blocking for f in flags)
    return ReviewPacket(
        request=state.request, title=memo.title, paragraphs=paragraphs, omitted_claims=memo.omitted(),
        dropped_claims=dropped, gaps=gaps, flags=flags, review_required=blocking,
        allowed_actions=[a for a in ALL_ACTIONS if not (blocking and a == "approve_for_internal_use")],
        versions=state.versions)


def to_markdown(packet: ReviewPacket) -> str:
    r = packet.request
    out = [f"# {packet.title}", "", f"{r.ticker}, as of {r.as_of}, horizon {r.horizon}. *Draft for internal review.*", ""]
    # A claim's unquoted figures are shown under the claim, where a paragraph uses them.
    shown = [f for f in packet.flags if f.code != "unquoted_figure"]
    if shown:
        out += ["## Flags", ""]
        out += [f"- {'**BLOCKING** ' if f.blocking else ''}`{f.code}` ({f.ref or '-'}): {f.message}" for f in shown]
        out.append("")
    section = None
    for p in packet.paragraphs:
        if p.section != section:
            section = p.section
            out += [f"## {section}", ""]
        out += [p.text, ""]
        for c in p.claims:
            for q in c.quotes:
                found = " (found by code)" if q.found_by_code else ""
                out.append(f"> [{c.id}] {q.form} filed {q.filed}{', ' + q.section if q.section else ''}{found}: \"{q.quote}\"")
            if c.unquoted:
                out.append(f"> [{c.id}] states {', '.join(c.unquoted)}, which this paragraph uses and none of the "
                           "claim's quotes hold")
        for m in p.metrics:
            out.append(f"> [{m.id}] {m.name} = {m.value} {m.unit} ({m.source}, data {m.as_of}, {m.snapshot_id})")
        for x in p.context:
            rec = x.track_record or "no measured track record"
            out.append(f"> [{x.id}] {x.name} = {x.value} ({x.source}, {x.as_of}; {rec})")
        out.append("")
    if packet.omitted_claims:
        out += ["## Claims left out", ""] + [f"- {k}: {v}" for k, v in packet.omitted_claims.items()] + [""]
    if packet.dropped_claims:
        out += ["## Claims that failed verification", ""] + [f"- {k}: {v}" for k, v in packet.dropped_claims.items()] + [""]
    if packet.gaps:
        out += ["## Not answered by the filings", ""] + [f"- {g}" for g in packet.gaps] + [""]
    out += ["## Actions", "", ", ".join(packet.allowed_actions), ""]
    return "\n".join(out)
