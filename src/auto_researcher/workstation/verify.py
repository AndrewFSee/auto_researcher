"""The verifier: reads each analysis paragraph against the evidence it cites, and only that.

The number gate checks figures; nothing in code can check wording, or whether a figure
that is in the evidence is what the memo calls it. The verifier is a second model call,
on another model than the drafter's, with independent inputs: the paragraphs, and one pool
of all the evidence they cite: the verified quotes with the filing's text before each
(never the drafter's wording of a claim), the metric and context values with their
definitions and dates, and each calculation's formula and result. The pool is shared
because a statement is often disproved by what another paragraph cites ("the excerpts
give no tax rate"). It tests every statement, and the verdict follows from those tests.

Measured on memos five jurors had marked (2026-12-28, docs/workstation/DESIGN.md): it flags
41 of 65 paragraphs marked not right and 15 of 169 marked right; the version before it
(Sonnet 5.5, each paragraph against its own citations) 13 and 3. In a blind comparison of
memos repaired from each (2026-12-29), 9 of 74 paragraphs were not right against 20, but
two of the 9 were errors only the older one had caught. So both read the memo, and a
paragraph either faults is faulted. The findings are
advisory ``unsupported_statement`` flags, and go to one repair (``orchestrator._verify``).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from .gates import lead_in
from .llm import LLM
from .schemas import Claim, ContextItem, Document, DraftMemo, Flag, Metric

VERIFY_TASK = (
    "You are the last check on an investment memo before a reader relies on it. Assume it holds some errors: "
    "its drafter misreads evidence it has. The input gives the memo's paragraphs, each with the ids it cites, and one "
    "pool of evidence: every quote, metric, context value and calculation the memo uses. A quote's 'before' is the "
    "filing's text just before it and is evidence too: it holds the row labels, column headings, periods and "
    "neighbouring rows the quote needs.\n\n"
    "Take each paragraph in turn and split it into its factual and inferential statements. For each one, go back to the "
    "evidence itself, not the memo's wording, and test:\n"
    "1. Identity: is this figure what the statement calls it? Check the row label, column, period, unit, sign, whether it is "
    "before or after tax, gross or net, a level or a change, and what a percentage is a percentage of.\n"
    "2. Arithmetic: recompute every sum, difference, ratio, growth rate and total from the evidence.\n"
    "3. Direction: work out which way each effect moves the figure, taking a ratio's numerator and denominator "
    "separately. In a table that reconciles two figures, work out what a line's sign means.\n"
    "4. Contradiction: search the whole pool, not only the ids the paragraph cites, for evidence that says otherwise. "
    "This includes statements that something is not given, is missing or is the only one, assumptions made where the pool "
    "has the actual figure, and trends that another date in the pool breaks.\n"
    "5. Support: does the evidence state the cause, attribution, ranking or trend, or only fit it? Is a hedge in the "
    "source ('may', 'typically', 'primarily') kept?\n\n"
    "Record each statement you tested, what the evidence shows, and a status: 'holds'; 'beyond' (a careful reader would "
    "be misled about what the evidence shows); 'contradicted' (the evidence shows it is false, or the arithmetic fails). "
    "A statement the paragraph marks as its own inference is 'beyond' only if it does not follow. Rounding, wording, "
    "style, an omission that does not change the meaning, and advice on what else to add are not faults: those "
    "statements hold. The verdict is 'wrong' if any statement is contradicted, else 'over' if any is beyond, else "
    "'right'. Most paragraphs in a good memo are right: a false alarm costs a correct paragraph a needless rewrite.")


# The verifier before Opus 5.6's, kept as a second reader: each paragraph against its own
# citations only. It finds less, but not only what the first finds.
CITED_TASK = (
    "You check an investment memo, one paragraph at a time, against the evidence each paragraph cites. "
    "For every paragraph, judge whether its statements are supported by that evidence alone: the quotes, "
    "the metric and context values (read by their definitions and dates) and the calculations. A quote's "
    "'before' is the filing's text just before it: use it for the quote's subject, table headings and "
    "period. Report a "
    "problem for: a statement of fact no cited quote or value supports (a named event, term, cause or "
    "attribution); a conclusion stronger than the evidence (a trend from one quarter, a headline about the "
    "horizon from a model with no skill at it, a change claimed without values for both dates); figures "
    "from different dates or periods compared as if they were one, when the paragraph does not say so; a "
    "distortion or comparison read in the wrong direction; arithmetic or logic that does not follow. A "
    "paragraph's opening sentence is its headline: check it on its own against the paragraph's cited "
    "figures and quotes. It is 'over' if those figures do not bear it out or cut against it, or if it "
    "states as fact a cause the evidence shows only in part; a caveat later in the paragraph does not cure "
    "an unqualified headline. A ranking ('the main risk', 'the largest item', 'the most direct exposure') is "
    "'over' unless the paragraph's evidence sizes what it is ranked against; another judgment the figures are "
    "consistent with is not a problem. A "
    "statement the paragraph marks as its own inference is a problem only if the inference does not "
    "follow. Wording and style are not problems. Verdict per paragraph: 'right' (no problem), 'over' (some "
    "statement goes beyond the evidence), 'wrong' (a statement contradicts the evidence). Quote the "
    "sentence at fault. Be strict but fair: judge only what the paragraph says."
)


class StatementCheck(BaseModel):
    statement: str = Field(description="the statement tested, verbatim or shortened")
    evidence: str = Field(description="what the evidence shows, with ids and any recomputation, in one or two sentences")
    status: Literal["holds", "beyond", "contradicted"]


class ParagraphCheck(BaseModel):
    ref: str
    checks: list[StatementCheck]
    verdict: Literal["right", "over", "wrong"]

    @model_validator(mode="after")
    def _verdict_follows_the_checks(self) -> ParagraphCheck:
        found = {c.status for c in self.checks}
        self.verdict = "wrong" if "contradicted" in found else "over" if "beyond" in found else "right"
        return self


class Verification(BaseModel):
    paragraphs: list[ParagraphCheck]


# The second verifier's reply. (Comments, not docstrings: a docstring would go into the schema sent.)
class Issue(BaseModel):
    kind: Literal["unsupported", "overreach", "period_mix", "direction", "logic"]
    sentence: str = Field(description="the sentence at fault, verbatim from the paragraph")
    why: str = Field(description="what the evidence does or does not show")


class CitedCheck(BaseModel):
    ref: str = Field(description="the paragraph's ref, p1, p2, ...")
    verdict: Literal["right", "over", "wrong"]
    issues: list[Issue] = Field(default_factory=list)


class CitedVerification(BaseModel):
    paragraphs: list[CitedCheck]


def merged(first: Verification, second: CitedVerification) -> Verification:
    """Both verifiers' findings, by paragraph: one is faulted if either faults it."""
    more = {p.ref: [StatementCheck(statement=i.sentence, evidence=i.why,
                                   status="contradicted" if p.verdict == "wrong" else "beyond") for i in p.issues]
            for p in second.paragraphs if p.verdict != "right"}
    out = [ParagraphCheck(ref=p.ref, checks=[*p.checks, *more.pop(p.ref, [])], verdict=p.verdict)
           for p in first.paragraphs]
    return Verification(paragraphs=out + [ParagraphCheck(ref=r, checks=c, verdict="over") for r, c in more.items()])


def _metric_view(m: Metric) -> dict[str, Any]:
    view = {"id": m.id, "name": m.name, "value": m.value, "unit": m.unit, "data_date": m.as_of.isoformat(),
            "period": m.period, "definition": m.definition}
    if m.snapshot_id.startswith("calc:"):
        view["formula"] = m.source.removeprefix("calculation: ")
    return view


def _context_view(c: ContextItem) -> dict[str, Any]:
    return {"id": c.id, "name": c.name, "value": c.value, "unit": c.unit, "data_date": c.as_of.isoformat(),
            "definition": c.definition, "is_forecast": c.is_forecast, "track_record": c.track_record}


def verify_inputs(memo: DraftMemo, claims: dict[str, Claim], metrics: list[Metric], context: list[ContextItem],
                  documents: dict[str, Document]) -> list[dict[str, Any]]:
    """Each analysis paragraph with its cited evidence. Limitations paragraphs cite nothing
    and state no figures, so they are not checked."""
    m_by_id, c_by_id = {m.id: m for m in metrics}, {c.id: c for c in context}
    out = []
    for i, p in enumerate(memo.paragraphs, 1):
        if p.kind == "limitations":
            continue
        quotes = []
        for cid in p.claim_ids:
            for e in claims[cid].evidence if cid in claims else []:
                doc = documents.get(e.doc_id)
                quotes.append({"claim": cid, "before": lead_in(e.quote, doc.text) if doc else None, "quote": e.quote, "form": doc.form if doc else None,
                               "filed": doc.filed.isoformat() if doc else None,
                               "section": doc.section if doc else None})
        cited = [m_by_id[x] for x in p.metric_ids if x in m_by_id]
        # A calculation's inputs (and theirs, for one built on another) are part of what it rests on.
        k = 0
        while k < len(cited):
            if cited[k].snapshot_id.startswith("calc:"):
                cited += [m_by_id[u] for u in cited[k].snapshot_id[5:].split(";")
                          if u in m_by_id and m_by_id[u] not in cited]
            k += 1
        out.append({"ref": f"p{i}", "section": p.section, "text": p.text, "quotes": quotes,
                    "metrics": [_metric_view(m) for m in cited],
                    "context": [_context_view(c_by_id[x]) for x in p.context_ids if x in c_by_id]})
    return out


def pooled(paragraphs: list[dict[str, Any]], only: set[str] | None = None) -> dict[str, Any]:
    """``verify_inputs`` with each piece of evidence once, in one pool, and the paragraphs
    (those in ``only``, if given: the pool still holds what the others cite) naming the ids
    they cite."""
    quotes, metrics, context, out = {}, {}, {}, []
    for p in paragraphs:
        for q in p["quotes"]:
            # Keyed by filing too: a 10-Q repeats the 10-K's risk factors word for word, and with
            # one copy kept the verifier twice said the 10-K did not hold the sentence (MSFT).
            quotes[(q["claim"], q["form"], q["filed"], q["quote"])] = q
        metrics.update({m["id"]: m for m in p["metrics"]})
        context.update({c["id"]: c for c in p["context"]})
        if only is None or p["ref"] in only:
            out.append({"ref": p["ref"], "section": p["section"], "text": p["text"],
                        "cites": [*sorted({q["claim"] for q in p["quotes"]}), *(m["id"] for m in p["metrics"]),
                                  *(c["id"] for c in p["context"])]})
    return {"evidence": {"quotes": list(quotes.values()), "metrics": list(metrics.values()),
                         "context": list(context.values())}, "paragraphs": out}


class Verifier:
    role = "verifier"

    def __init__(self, llm: LLM) -> None:
        self.llm = llm
        self.faulted: dict[str, list[str]] = {}   # refs each verifier faulted, by role

    def run(self, memo: DraftMemo, claims: dict[str, Claim], metrics: list[Metric], context: list[ContextItem],
            documents: dict[str, Document], as_of: str, only: set[str] | None = None) -> Verification:
        """Both verifiers' findings on the analysis paragraphs (or those in ``only``)."""
        cited = verify_inputs(memo, claims, metrics, context, documents)
        chosen = [p for p in cited if only is None or p["ref"] in only]
        if not chosen:
            return Verification(paragraphs=[])
        first = self.llm.complete_json(role="verifier", task=VERIFY_TASK, schema=Verification,
                                       inputs={"as_of": as_of, **pooled(cited, only)})
        second = self.llm.complete_json(role="second_verifier", task=CITED_TASK, schema=CitedVerification,
                                        inputs={"as_of": as_of, "paragraphs": chosen})
        self.faulted = {"verifier": [p.ref for p in first.paragraphs if p.verdict != "right"],
                        "second_verifier": [p.ref for p in second.paragraphs if p.verdict != "right"]}
        return merged(first, second)


def to_flags(check: Verification, stage: str = "verify") -> list[Flag]:
    return [Flag(code="unsupported_statement", ref=p.ref, stage=stage,
                 message=f"verifier ({c.status}): {c.statement[:300]!r}: {c.evidence}")
            for p in check.paragraphs for c in p.checks if c.status != "holds"]
