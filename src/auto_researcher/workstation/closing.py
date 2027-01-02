"""The closing check: one last reading, of what the finished memo leaves open.

Three lists are written before the memo is finished, or from part of its evidence, and so
can be false by the time it is read (the user's review of MSFT and COST, 2027-01-02):

* gaps: each filing analyst lists what its own passages do not answer. COST's said the
  membership fees and the quarter's member counts were missing; the other analyst had
  quoted both and the memo gave them;
* the verifiers' remaining findings: the second verifier reads a paragraph against its own
  citations, so a true statement that cites the wrong source reads as unsupported ("Devices
  and Consumer revenue fell 3%" cited one quote, and the next paragraph's held the figure);
* for a revision, the reviewer's points: whether the new memo settles each one.

One call reads the three against all the memo's evidence. It proposes and code decides: a
finding is cleared only on a quote that is word for word in the evidence named, which is
then added to the paragraph's sources; a statement the evidence contradicts is never
cleared; a gap goes only when known ids answer it. What is cleared is listed in the memo.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ..llm.moat import _compact
from .gates import before
from .schemas import Claim, ContextItem, Document, DraftMemo, Flag, Metric
from .verify import _context_view, _metric_view

CLOSING_TASK = (
    "You close the file on a finished investment memo. evidence holds everything the memo could use: quotes from the "
    "filings (a quote's 'before' is the filing's text just before it, and is evidence too), metrics, context values and "
    "calculations, each with an id. memo holds the finished paragraphs.\n\n"
    "1. gaps: statements, written before the memo, that the filings do not answer something. Test each against the "
    "evidence and the memo. 'answered': the evidence answers all of it (give the ids that do). 'partly': it answers a "
    "part (give the ids, and in remaining the statement rewritten so that it names only what is still missing). "
    "'repeat': an earlier gap in the list says the same (give that gap's id). 'open': nothing in the evidence answers "
    "it. A gap about prices, multiples or financial figures is answered by the metrics.\n"
    "2. findings: statements an earlier reader could not find support for. That reader saw only part of the evidence. "
    "Search all of it. supported is true only if the evidence states what the statement says, with the same figure, "
    "period, subject and source: then give the id of each quote that shows it with the words that do, verbatim, or the "
    "metric's id, and in sentence the memo's sentence, verbatim. If the evidence only fits the statement, or you have "
    "any doubt, supported is false.\n"
    "3. points: what the memo's reviewer asked for, if anything; responses are the writer's own account, which you check "
    "rather than trust. Split reviewer_notes into its separate points, and for each say whether the memo as it now "
    "stands settles it: 'done'; 'partly' or 'not_done', with what is missing; 'disputed', if the memo keeps its "
    "statement and the evidence shows the reviewer is mistaken, with that evidence. warnings are the ones the memo still "
    "prints at its top, beside any finding you do not clear; gaps are printed at its end as you settle them here. Write for the reviewer: name the "
    "memo's section, not paragraph refs or ids."
)


class GapCheck(BaseModel):
    id: str
    status: Literal["open", "answered", "partly", "repeat"]
    ids: list[str] = Field(default_factory=list, description="the evidence that answers it, or the gap it repeats")
    remaining: str = Field(default="", description="for 'partly': what is still missing")


class Support(BaseModel):
    id: str = Field(description="a quote's claim id (f6), or a metric, calculation or context id")
    quote: str = Field(default="", description="for a claim id: the words that show it, verbatim")


class FindingCheck(BaseModel):
    id: str
    supported: bool
    support: list[Support] = Field(default_factory=list)
    sentence: str = Field(default="", description="the memo's sentence, verbatim")


class PointCheck(BaseModel):
    point: str = Field(description="the reviewer's point, in one sentence")
    status: Literal["done", "partly", "not_done", "disputed"]
    note: str = Field(description="what the memo now says about it, or what is missing")


class ClosingCheck(BaseModel):
    gaps: list[GapCheck] = Field(default_factory=list)
    findings: list[FindingCheck] = Field(default_factory=list)
    points: list[PointCheck] = Field(default_factory=list)


class Closed(BaseModel):
    """What the closing check settled, as code accepted it."""
    gaps: list[str] = Field(default_factory=list, description="what the filings still leave open")
    cleared: list[str] = Field(default_factory=list, description="findings cleared, each with the evidence")
    points: list[PointCheck] = Field(default_factory=list)


def closing_inputs(memo: DraftMemo, claims: dict[str, Claim], metrics: list[Metric], context: list[ContextItem],
                   documents: dict[str, Document], gaps: list[str], findings: list[Flag],
                   notes: str = "", responses: list[dict[str, Any]] | None = None,
                   warnings: list[str] | None = None) -> dict[str, Any]:
    quotes = []
    for c in claims.values():
        for e in c.evidence:
            doc = documents.get(e.doc_id)
            quotes.append({"id": c.id, "before": before(e), "quote": e.quote, "form": doc.form if doc else None,
                           "filed": doc.filed.isoformat() if doc else None, "section": doc.section if doc else None})
    return {"evidence": {"quotes": quotes, "metrics": [_metric_view(m) for m in metrics],
                         "context": [_context_view(c) for c in context]},
            "memo": [{"ref": f"p{i}", "section": p.section, "text": p.text} for i, p in enumerate(memo.paragraphs, 1)],
            "gaps": [{"id": f"g{i}", "gap": g} for i, g in enumerate(gaps, 1)],
            "findings": [{"id": f"q{i}", "paragraph": f.ref, "finding": f.message} for i, f in enumerate(findings, 1)],
            "reviewer_notes": notes, "responses": responses or [], "warnings": warnings or []}


def can_clear(flag: Flag) -> bool:
    """A finding that a statement goes beyond its evidence; never one that the evidence contradicts it."""
    return flag.code == "unsupported_statement" and flag.message.startswith("verifier (beyond)")


def _shown(s: Support, claims: dict[str, Claim], known: set[str]) -> bool:
    """Whether the support named exists: a known metric, or words the claim's evidence holds."""
    if s.id not in claims:
        return s.id in known
    words = _compact(s.quote)
    return len(words) >= 8 and any(words in _compact(t) for e in claims[s.id].evidence
                                   for t in (e.quote, before(e) or ""))


def settle_gaps(gaps: list[str], checks: list[GapCheck], known: set[str]) -> list[str]:
    """The gaps still open. One goes only if known evidence answers it or an earlier gap repeats it."""
    by_id = {c.id: c for c in checks}
    out = []
    for i, gap in enumerate(gaps, 1):
        c = by_id.get(f"g{i}")
        if c is None or c.status == "open":
            out.append(gap)
        elif c.status == "repeat":
            earlier = {f"g{k}" for k in range(1, i)}
            if not set(c.ids) & earlier:
                out.append(gap)
        elif not c.ids or not set(c.ids) <= known:
            out.append(gap)
        elif c.status == "partly":
            out.append(c.remaining.strip() or gap)
    return out


def add_sources(memo: DraftMemo, ref: str, support: list[Support], sentence: str,
                claims: dict[str, Claim]) -> DraftMemo:
    """The memo with the support added to the paragraph's sources, and named at the end of
    the sentence when the paragraph did not cite it."""
    i = int(ref[1:]) - 1
    p = memo.paragraphs[i]
    new = [s.id for s in support if s.id not in {*p.claim_ids, *p.metric_ids, *p.context_ids}]
    new = list(dict.fromkeys(new))
    if not new:
        return memo
    text, s = p.text, sentence.strip().rstrip(".:;")
    if s and text.count(s) == 1:
        at = text.index(s) + len(s)
        text = f"{text[:at]} [{', '.join(new)}]{text[at:]}"
    update = {"text": text, "claim_ids": [*p.claim_ids, *(x for x in new if x in claims)],
              "metric_ids": [*p.metric_ids, *(x for x in new if x not in claims and not x.startswith("x"))],
              "context_ids": [*p.context_ids, *(x for x in new if x not in claims and x.startswith("x"))]}
    paragraphs = [q.model_copy(update=update) if k == i else q for k, q in enumerate(memo.paragraphs)]
    return memo.model_copy(update={"paragraphs": paragraphs})


def settle(check: ClosingCheck, memo: DraftMemo, claims: dict[str, Claim], known: set[str], gaps: list[str],
           findings: list[Flag]) -> tuple[DraftMemo, Closed, list[Flag]]:
    """(the memo with the sources added, what was settled, the findings cleared)."""
    by_id = {f.id: f for f in check.findings}
    cleared, notes = [], []
    for i, flag in enumerate(findings, 1):
        c = by_id.get(f"q{i}")
        if c is None or not c.supported or not c.support or not can_clear(flag) or not flag.ref \
                or not all(_shown(s, claims, known) for s in c.support):
            continue
        memo = add_sources(memo, flag.ref, c.support, c.sentence, claims)
        cleared.append(flag)
        shows = "; ".join(f"[{s.id}]" + (f' "{s.quote}"' if s.quote else "") for s in c.support)
        notes.append(f"{c.sentence.strip() or flag.message} Shown by {shows}")
    return memo, Closed(gaps=settle_gaps(gaps, check.gaps, known), cleared=notes, points=check.points), cleared


def open_points(points: list[PointCheck]) -> list[Flag]:
    return [Flag(code="revision_point_open", ref="revision", stage="closing",
                 message=f"{p.point} ({p.status.replace('_', ' ')}): {p.note}")
            for p in points if p.status in ("partly", "not_done")]
