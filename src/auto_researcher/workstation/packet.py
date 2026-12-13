"""The review packet: what the human sees, and the actions open to them.

Each paragraph comes with the claims, quotes, metrics and context behind it, and the
flags that concern it. A blocking flag removes "approve".
"""

from __future__ import annotations

import re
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


_ID = re.compile(r"(?<![\w\[\"])([cno]\d+)(?![\w\]\[\"])")
_DIFFERENCE = re.compile(r"\s*([cm]\d+)\s*-\s*([cm]\d+)\s*")


def show_computed(m: Metric, m_by_id: dict[str, Metric]) -> str:
    """A calculation's value as a memo writes it. The difference of two percentages
    or fractions (margins are kept as fractions, unit ratio) is a change in points:
    "+1.3 points", not "0.01", which is how six margin changes printed in the second
    normalised set and were marked wrong."""
    assert m.value is not None
    d = _DIFFERENCE.fullmatch(m.source.removeprefix("calculation: "))
    if d and m.unit in ("pct", "ratio") and all(
            (x := m_by_id.get(i)) is not None and x.unit in ("pct", "ratio") and x.value is not None
            and abs(x.value) <= 1.5 for i in d.groups()):
        n = m.value * 100
        return f"{n:+.{2 if abs(n) < 1 else 1}f} points"
    return show_value(m.value, m.unit)


def print_values(memo: DraftMemo, request: Request, claims: dict[str, Claim], metrics: list[Metric],
                 context: list[ContextItem], documents: dict[str, Document] | None = None) -> DraftMemo:
    """The memo with each computed value printed beside its id, where the prose names the id
    and its sentence states no figure that traces to it ("P/E excluding the listed items
    (n2 = 26.1x)").

    The drafter writes before code computes calculations and normalised earnings, so it can
    cite n2 but cannot know its value; reviewers of the normalised set asked for the values
    in four memos. Only calculations (c..) and normalised figures (o.., n..) are printed:
    the drafter sees every other metric's value. The figure must be in the id's sentence,
    since a figure elsewhere can match the value by chance (CL's "up 0.2 points" of
    toothpaste share and its Hill's profit share of 20.6%)."""
    m_by_id, c_by_id = {m.id: m for m in metrics}, {c.id: c for c in context}
    doc_ints = gates.doc_integers(documents)
    paragraphs = []
    for p in memo.paragraphs:
        # A computed id the prose names is cited, even if the paragraph's list left it out:
        # MCK's repair dropped n1 to n4 from the list and kept "net income ... is n1".
        named = [x for x in _ID.findall(p.text) if x in m_by_id and x not in p.metric_ids
                 and m_by_id[x].snapshot_id.startswith("calc:")]
        if named:
            p = p.model_copy(update={"metric_ids": [*p.metric_ids, *dict.fromkeys(named)]})
        traced = gates.trace_numbers(p, request, claims, m_by_id, c_by_id, doc_ints)
        text, inserts = p.text, []
        for mid in p.metric_ids:
            m = m_by_id.get(mid)
            if m is None or m.value is None or not m.snapshot_id.startswith("calc:"):
                continue
            at = re.search(rf"(?<![\w\[\"]){re.escape(mid)}(?![\w\]\[\"=]| =)", text)
            if at is None:
                continue
            lo, hi = text.rfind(". ", 0, at.start()) + 1, text.find(". ", at.end())
            hi = len(text) if hi < 0 else hi
            if any(mid in t.sources and mid not in t.value_only and lo <= t.start < hi for t in traced):
                continue
            inserts.append((at.end(), f" = {show_computed(m, m_by_id)}"))
        for pos, s in sorted(inserts, reverse=True):
            text = text[:pos] + s + text[pos:]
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
