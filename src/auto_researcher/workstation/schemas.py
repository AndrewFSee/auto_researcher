"""Typed objects passed between the workstation's roles (docs/workstation/DESIGN.md).

Specialists return these, not prose; the memo is written last and every paragraph
names the claims, metrics and context items it rests on.
"""

from __future__ import annotations

import hashlib
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1"


class Request(BaseModel):
    ticker: str
    as_of: date
    question: str
    horizon: str = "12m"


class Section(BaseModel):
    id: str
    title: str
    questions: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    sections: list[Section]
    metrics: list[str] = Field(default_factory=list, description="names of metrics the data analyst computes")
    context: list[str] = Field(default_factory=list, description="names of context tools to read")


class Document(BaseModel):
    """A retrieved passage of a filing. ``filed`` is when it became public."""
    doc_id: str
    ticker: str
    form: str
    filed: date
    section: str | None = None
    text: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


class Evidence(BaseModel):
    doc_id: str
    quote: str = Field(description="verbatim text from the document")


class Claim(BaseModel):
    id: str
    text: str
    evidence: list[Evidence] = Field(default_factory=list)
    section: str | None = Field(default=None, description="plan section id")
    stance: Literal["supports", "against", "neutral"] = "neutral"
    role: Literal["filing", "bear"] = "filing"


class ResearchNotes(BaseModel):
    claims: list[Claim] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list, description="questions the documents could not answer")


Unit = Literal["ratio", "pct", "usd", "x", "days", "count"]


class Metric(BaseModel):
    """A number a tool computed. ``value`` is in natural units: a 5.1% growth rate is
    0.051 with unit "pct"; 2.4x leverage is 2.4 with unit "x"; dollars are dollars."""
    id: str
    name: str
    value: float | None
    unit: Unit
    as_of: date = Field(description="date of the data the value is computed from (period end, last close)")
    available_date: date | None = Field(default=None, description="when the inputs became public (filing date)")
    period: str | None = None
    source: str
    snapshot_id: str
    max_age_days: int | None = Field(default=None, description="older than this is stale; None: the gate's default")
    definition: str | None = Field(default=None, description="what the number is and how to read it (from the tool)")


class ContextItem(BaseModel):
    """Market backdrop or a companion project's per-stock output."""
    id: str
    name: str
    value: float | str | None
    unit: Unit | None = None
    as_of: date
    source: str
    is_forecast: bool = False
    track_record: str | None = Field(default=None, description="measured out-of-sample skill, if any")
    max_age_days: int | None = Field(default=None, description="older than this is stale; None: the gate's default")
    definition: str | None = Field(default=None, description="what the value is and how to read it (from the tool)")


class Paragraph(BaseModel):
    section: str
    kind: Literal["analysis", "limitations"] = Field(
        default="analysis", description="'limitations': only says what is missing; cites nothing, states no figures")
    text: str
    claim_ids: list[str] = Field(default_factory=list)
    metric_ids: list[str] = Field(default_factory=list)
    context_ids: list[str] = Field(default_factory=list)


class Calculation(BaseModel):
    id: str = Field(description="c1, c2, ...")
    description: str = Field(description="what it is, e.g. 'buybacks plus dividends over free cash flow'")
    # Calculations may also use other calculations' ids (calc.run_calculations); the text
    # is left unchanged so cached drafts stay valid (the drafter already chains unprompted).
    expression: str = Field(description="formula over metric ids (m3), context ids (x1) and quoted filing numbers "
                                        "(f6[\"21,155\"]), with + - * / ( ), abs, min, max and constants")
    unit: Unit


class OneOff(BaseModel):
    """An item in TTM net income that will not recur, as the drafter reads it from a quote.
    Code checks it and computes earnings without it (``normalise.normalise``)."""
    id: str = Field(description="o1, o2, ...")
    description: str = Field(description="what it is, e.g. 'goodwill impairment, Filorga'")
    amount: str = Field(description="calculator formula for the amount in dollars, positive, from a quote: "
                                    "f8[\"919\"] * 1e6")
    effect: Literal["charge", "gain"] = Field(description="charge: it lowered reported net income; gain: it raised it")
    basis: Literal["pre_tax", "after_tax"] = Field(description="whether the quoted amount is before or after tax")
    period_end: date = Field(description="last day of the period the quoted amount covers")
    months: int = Field(description="length of that period in months: 3, 6, 9 or 12")
    covers: list[str] = Field(default_factory=list, description="ids of the one_off_items (i1, i2) it takes out or is "
                                                                "worked out from; empty if none are given")


class LeftOut(BaseModel):
    item: str = Field(description="the id of a one_off_item: i1, i2, ...")
    reason: str = Field(description="why it stays in the earnings, in one sentence the reader can check")


class Normalisation(BaseModel):
    one_offs: list[OneOff] = Field(default_factory=list)
    year_ago: list[OneOff] = Field(default_factory=list, description="one-offs inside the window of "
                                   "net_margin_1y_ago, the twelve months to its data date, numbered on from one_offs")
    left_out: list[LeftOut] = Field(default_factory=list, description="the one_off_items no entry covers")
    tax_rate: str | None = Field(default=None, description="calculator formula for the rate applied to pre-tax "
                                                           "items, from a quote for the same window "
                                                           "(f5[\"23.1%\"]); empty: 21%, the US statutory rate, "
                                                           "which the memo must call an assumption")


class Case(BaseModel):
    """One path for the next 12 months, as the drafter reads it from the evidence. Code
    computes its net income and the change in market value it implies (``valuation``)."""
    id: str = Field(description="k1, k2 or k3")
    name: str = Field(description="what the case is, e.g. 'margins stay at the TTM level'")
    revenue_growth: str = Field(description="calculator formula for revenue growth over the next 12 months, as a "
                                            "fraction: a metric (the revenue_growth id), a quoted figure, or a "
                                            "constant the memo calls an assumption")
    net_margin: str = Field(description="calculator formula for the net margin then, as a fraction: the net_margin "
                                        "id, net_margin_1y_ago, a quoted figure, or a stated assumption")
    pe: str = Field(description="calculator formula for the P/E at the end of the 12 months: the pe_ttm id, "
                                "pe_ttm_1y_ago, or a stated assumption")


class Valuation(BaseModel):
    reference_pe: str = Field(description="calculator formula for the P/E today's price is set against, from the "
                                          "evidence (pe_ttm_1y_ago's id); not a bare constant")
    cases: list[Case] = Field(default_factory=list, description="two or three cases, k1 to k3")


class Omission(BaseModel):
    claim_id: str
    reason: str


class DraftMemo(BaseModel):
    title: str
    paragraphs: list[Paragraph]
    omitted_claims: list[Omission] = Field(default_factory=list, description="claims left out, each with a reason")
    calculations: list[Calculation] = Field(default_factory=list, description="derived numbers, computed by code")
    normalisation: Normalisation | None = Field(default=None, description="one-off items in TTM net income; code "
                                                                          "computes earnings and P/E without them")
    valuation: Valuation | None = Field(default=None, description="what the price implies and the 12-month cases; "
                                                                  "code computes them")

    def omitted(self) -> dict[str, str]:
        return {o.claim_id: o.reason for o in self.omitted_claims}


class ParagraphFix(BaseModel):
    ref: str = Field(description="the paragraph replaced: p1, p2, ... as numbered in the memo given")
    paragraph: Paragraph


class PointResponse(BaseModel):
    point: str = Field(description="the reviewer's point, in a few words")
    outcome: Literal["changed", "not_changed"]
    response: str = Field(description="what was changed and in which section, or why the evidence does not allow it")


class MemoRepair(BaseModel):
    """Changes to a draft that failed its checks: only the paragraphs named in the
    problems are replaced or dropped; the rest of the memo stays as it was."""
    fixes: list[ParagraphFix] = Field(default_factory=list, description="each named paragraph, rewritten whole")
    drop: list[str] = Field(default_factory=list, description="refs of named paragraphs to remove")
    added: list[Paragraph] = Field(default_factory=list,
                                   description="new analysis paragraphs, e.g. one using a bear-case claim not yet used")
    omitted_claims: list[Omission] = Field(default_factory=list, description="claims to list as omitted, with reasons")
    calculations: list[Calculation] = Field(default_factory=list, description="new calculations, or replacements by id")
    drop_calculations: list[str] = Field(default_factory=list, description="ids of calculations to remove")
    normalisation: Normalisation | None = Field(default=None, description="the whole normalisation, corrected, "
                                                                          "when a problem names it or a one-off")
    valuation: Valuation | None = Field(default=None, description="the whole valuation, corrected, when a problem "
                                                                  "names it")


class MemoRevision(MemoRepair):
    """A memo revised to its reviewer's notes: the changed paragraphs, and an answer to each point."""
    responses: list[PointResponse] = Field(default_factory=list, description="one per point the reviewer made")


FlagCode = Literal["quote_not_found", "uncited_claim", "number_mismatch", "after_as_of", "stale_input",
                   "missing_input", "bear_case_dropped", "skill_not_stated", "possible_injection", "llm_lookahead",
                   "calculation_error", "unsupported_statement", "unquoted_figure", "one_off_rejected",
                   "one_sided_one_offs", "pipeline_wording", "valuation_rejected", "implausible_input",
                   "later_payout", "revision_point_open", "one_off_unaddressed"]

BLOCKING: dict[str, bool] = {
    "quote_not_found": False, "uncited_claim": True, "number_mismatch": True, "after_as_of": True,
    "stale_input": False, "missing_input": False, "bear_case_dropped": True, "skill_not_stated": True,
    "possible_injection": True, "llm_lookahead": False, "calculation_error": True,
    "unsupported_statement": False,   # advisory until the verifier is measured against a reviewer
    "unquoted_figure": False,         # the memo gate already blocks any use of the figure
    "one_off_rejected": True,         # earnings without it would be wrong: the repair fixes or drops it
    "one_off_unaddressed": True,      # the evidence gives a one-off the memo neither takes out nor explains
    "one_sided_one_offs": False,      # all charges or all gains: the list may still be complete
    "pipeline_wording": True,         # the prose names the workstation's parts: the repair rewrites it
    "implausible_input": False,       # net income above revenue: the drafter is told, and the memo says so
    "valuation_rejected": True,       # a case or the price-implies figures cannot be computed or are not stated
    "later_payout": True,             # EV/EBITDA leaves out cash paid after the balance sheet date
    "revision_point_open": False,     # a point of the reviewer's the revised memo does not settle
}


class Flag(BaseModel):
    code: FlagCode
    message: str
    ref: str | None = Field(default=None, description="the claim, paragraph, document or input it concerns")
    stage: str = ""

    @property
    def blocking(self) -> bool:
        return BLOCKING[self.code]
