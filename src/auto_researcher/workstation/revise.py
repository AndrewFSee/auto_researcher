"""Revision: a reviewer's notes become a new run that names its parent.

The first two reviews (MSFT and COST, 2027-01-02) asked for changes to what the memo says,
not for another memo, and a fresh run would also have changed what they did not fault: its
what-if cases differ from run to run on the same data. So a revision starts from the
parent's evidence (its documents, claims, metrics and context, as stored) and its memo.
The filings are searched again only for what the notes ask, the writer gets the notes with
the memo and may change any of it, and the result goes through every check a new memo does.
The parent run is never touched.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .packet import print_values
from .schemas import Claim, ContextItem, Document, DraftMemo, Metric, Plan, Request, ResearchNotes

REVISE_TASK = (
    "The reviewer of this memo asked for a revision. reviewer_notes says what is wrong. Take each point to the evidence "
    "and correct the memo: the statement at fault, whatever else in the memo rests on it, and the calculations, "
    "one-offs or 12-month cases behind it. Where a point names one instance of a fault, look for the same fault "
    "elsewhere in the memo. Work a correction into the paragraph it belongs to, and never mention the "
    "reviewer, the notes or an earlier version. If the evidence shows the reviewer is mistaken on a point, leave the "
    "memo as it is there and say why in responses. problems lists rules the memo breaks and findings lists statements an "
    "earlier reader could not find support for: fix the rules broken; for a finding, cite the evidence that supports the "
    "statement if there is some, or correct it. Change nothing that no point, problem or finding concerns. "
    "Return each paragraph you change, by its ref (p1, p2, ... as numbered in memo), rewritten whole; new paragraphs in "
    "added; a ref in drop only to remove it. Return the whole normalisation or valuation if either changes, and say in "
    "responses, point by point, what you changed and where. Figures in the memo that code computed are printed by id: "
    "keep the ids where their values go. "
    "The memo's rules, which the revised paragraphs must follow: "
)   # the orchestrator appends the drafting task

POINTS_TASK = (
    "This memo was revised to its reviewer's notes, and a check of the result found the points in problems not settled, "
    "each with what is missing. Settle what the evidence allows, in whatever paragraphs, calculations, one-offs or "
    "12-month cases it concerns, and change nothing else. Never mention the reviewer, the check or an earlier version. "
    "Return each paragraph you change, by its ref (p1, p2, ... as numbered in memo), rewritten whole; new paragraphs in "
    "added; a ref in drop only to remove it; and the whole normalisation or valuation if either changes. Keep the ids "
    "that stand where a computed value goes. "
    "The memo's rules, which the changed paragraphs must follow: "
)   # the orchestrator appends the drafting task

FOLLOW_UP_TASK = (
    " This time a reviewer has read a memo on the company and sent the points in reviewer_notes. The documents were "
    "searched for them. Return only claims that bear on those points and that known_claims does not already hold, and as "
    "gaps only what the points ask that neither the documents nor known_claims answer. Return none if there are none."
)   # follows agents.FILING_TASK


@dataclass
class Parent:
    """A reviewed run, as stored."""
    run_id: str
    notes: str                      # the reviewer's
    request: Request
    versions: dict[str, str]
    plan: Plan
    documents: list[Document]
    retrieval: dict[str, list[str]]
    research_notes: ResearchNotes
    bear_notes: ResearchNotes
    metrics: list[Metric]
    context: list[ContextItem]
    calculations: list[Metric]
    drafts: list[DraftMemo]
    unprinted: DraftMemo | None
    findings: list[str]             # the verifiers' findings its memo was left with

    def memo(self, claims: dict[str, Claim]) -> DraftMemo:
        """The memo as the writer left it, before code printed the values of its ids: a
        figure still written as its id changes with the calculation behind it."""
        if self.unprinted is not None:
            return self.unprinted
        last = self.drafts[-1]
        if len(self.drafts) > 1:    # runs saved before ``unprinted`` was kept
            shown = print_values(self.drafts[-2], self.request, claims, [*self.metrics, *self.calculations], self.context,
                                 {d.doc_id: d for d in self.documents})
            if [p.text for p in shown.paragraphs] == [p.text for p in last.paragraphs]:
                return self.drafts[-2]
        return last


def load_parent(folder: Path) -> Parent:
    """The run to revise; raises ValueError unless its reviewer asked for a revision, with notes."""
    path = folder / "decision.json"
    decision: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if decision.get("action") != "request_revision" or not decision.get("notes", "").strip():
        raise ValueError(f"{folder.name}: record request_revision with notes first "
                         f"(its decision is {decision.get('action', 'not recorded')})")
    s = json.loads((folder / "state.json").read_text(encoding="utf-8"))
    if not s.get("drafts"):
        raise ValueError(f"{folder.name} has no memo to revise")
    return Parent(
        run_id=folder.name, notes=decision["notes"].strip(), request=Request.model_validate(s["request"]),
        versions=s["versions"], plan=Plan.model_validate(s["plan"]),
        documents=[Document.model_validate(d) for d in s["documents"].values()], retrieval=s["retrieval"],
        research_notes=ResearchNotes.model_validate(s["research_notes"]),
        bear_notes=ResearchNotes.model_validate(s["bear_notes"]),
        metrics=[Metric.model_validate(m) for m in s["metrics"]],
        context=[ContextItem.model_validate(c) for c in s["context"]],
        calculations=[Metric.model_validate(m) for m in s.get("calculations", [])],
        drafts=[DraftMemo.model_validate(d) for d in s["drafts"]],
        unprinted=DraftMemo.model_validate(s["unprinted"]) if s.get("unprinted") else None,
        findings=[f"({f['ref']}): {f['message']}" for f in s["flags"] if f["code"] == "unsupported_statement"])
