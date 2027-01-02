"""The workflow: plan, gather, gate the claims, draft, gate the memo, package.

The orchestrator routes, drafts and asks for one redraft when the memo fails its
checks. It cannot clear a flag: the redraft is checked again from scratch, and the
first draft's flags stay in the audit log.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any

from . import gates
from .calc import run_calculations
from .agents import BEAR_TASK, FILING_TASK, BearCaseAnalyst, ContextAnalyst, DataAnalyst, FilingAnalyst, FollowUp, fill_missing
from .llm import LLM
from .normalise import normalise
from .oneoffs import ONE_OFF_RULE, ONE_OFF_TASK, ItemList, accept, check_accounted, for_writer, windows
from .valuation import METRICS as VALUATION_METRICS
from .valuation import check_stated, ready, value
from .closing import CLOSING_TASK, ClosingCheck, closing_inputs, open_points, settle
from .packet import ReviewPacket, build_packet, print_values, show_context
from .revise import FOLLOW_UP_TASK, POINTS_TASK, REVISE_TASK, Parent
from .repair import REPAIR_TASK, VERIFY_REPAIR_TASK, apply_repair, repairable, verifier_scope
from .verify import CITED_TASK, VERIFY_TASK, Verification, Verifier, to_flags
from .schemas import SCHEMA_VERSION, Claim, Document, DraftMemo, Flag, MemoRepair, MemoRevision, Plan, Request
from .state import WorkflowState
from .tools.base import ContextTool, FilingTool, MetricTool

PLAN_TASK = (
    "Turn the request into a plan: memo sections (short ids s1, s2, ...), the questions each must answer "
    "from the company's 10-K and 10-Qs, the metrics to compute and the context items to read. Choose "
    "metrics and context only from the catalogues given, by their exact names; pick what the request "
    "needs, not everything."
)
DRAFT_TASK = (
    "Write the memo from the claims, metrics and context given, and nothing else. Every paragraph lists "
    "the ids it rests on. Every number in the prose must be a cited metric or context value, a number in a "
    "cited claim's quotes, or a calculation: never compute a number yourself. For any derived figure (a sum, "
    "difference, ratio, share, yield or growth rate) add a calculation with a formula over metric ids, "
    "context ids and quoted numbers (claim f6's quoted 21,155 is f6[\"21,155\"]; a table in millions needs "
    "* 1e6), and cite its id (c1, c2, ...) in metric_ids. Use every "
    "bear-case claim or list it in omitted_claims with a reason. When a paragraph uses a forecast, say "
    "what its track record is. Say plainly what is missing, in paragraphs of kind 'limitations', which cite "
    "nothing and state no figures; every other paragraph is 'analysis'. "
    "A quote's 'before' is the filing's text just before it, and the reader sees both. Take the quote's "
    "subject, table headings, segment and period from it, and use its figures as you use the quote's (cite "
    "the claim; f12[\"24%\"] works for a figure in either). Before you write that the filings or excerpts do not "
    "give something (a tax rate, a period, an amount for part of a year, a price effect, customer "
    "concentration), look for it in every claim's quotes and their 'before', and in the metrics. If it is there, "
    "use it; if you have not found it, name exactly what is missing, and never write 'the only' figure. "
    "Write for an investor who never sees this workstation: cite a source by its id in brackets, but never "
    "name its parts in the prose ('claim b6', 'calculation c1', 'the claim says', 'the bear claim', 'code "
    "computes', 'context items'); say what the source is instead (the 10-Q says, our calculation). "
    "Read each metric and context item by its definition: a low spread percentile, for example, means credit "
    "spreads are narrow, a small premium over Treasuries; it is not the cost of borrowing and does not show "
    "whether a given company can borrow. "
    "A forecast or score whose track record shows no skill at the memo's horizon may be reported with that "
    "caveat, but no conclusion about the horizon may rest on it, in a paragraph's "
    "opening sentence or anywhere else. State as fact only what a quote, metric or context item shows: mark "
    "your own inferences as inferences, and do not name events, terms or causes that no quote mentions. "
    "Do not rank: call a risk, exposure, cause or item the main, largest, most direct, most visible or least "
    "quantified one only when the evidence gives a size for each thing it is ranked against, and give those "
    "sizes. A filing that lists risks does not rank them, and choosing which to discuss does not either, even "
    "when the request asks for the main ones. Open the paragraph with the fact instead: what the exposure is "
    "and how large. A "
    "claim that something changed (a re-rating, multiple expansion, slowing margins, 'already priced in') "
    "needs values for both dates, such as the _1y_ago metrics; a price return alone does not show it. Draw a "
    "change, ratio, share or conclusion only from figures for the same window (the same quarter, half-year, "
    "nine months, fiscal year or TTM, ending on the same date or a whole year apart), and give every input of "
    "a calculation the same window. Naming the periods is not enough: a nine-month tax rate beside TTM "
    "margins, or a Q2 gain over six-month revenue, shows nothing about how the two relate. When the evidence "
    "has the figures only for different windows (year-end debt and June cash), report each with its period "
    "and say they are not comparable, rather than drawing an inference from them. A 10-Q table usually gives "
    "the quarter and the year to date side by side: take the column for the window you mean. Each quote "
    "shows the form and filing date of its "
    "document: use the latest period the evidence covers. Work out which way a distortion moves a ratio from "
    "its formula: a one-off gain raises earnings, so it lowers P/E. When the quotes give one-off items inside "
    "the TTM window of net_income_ttm (impairments, gains or losses on selling businesses or investments, "
    "restructuring, litigation or settlement charges, one-off tax items or refunds), list each in "
    "normalisation.one_offs: its quoted amount as a formula (f8[\"919\"] * 1e6), whether it was a charge or a "
    "gain, whether the amount is pre-tax or after tax, and the period it covers. List charges and gains alike: "
    "every such item the quotes give inside the window, not only those that move P/E one way. When a quote "
    "reconciles GAAP to adjusted earnings for a period inside the window, take the items from that "
    "reconciliation, leaving out amortisation and other costs that recur every period. Code takes them out of "
    "TTM net income and returns each item after tax (o1, o2, ...), net income without them (n1), P/E without "
    "them (n2), the change in net income from excluding them (n3), the tax rate it applied to pre-tax items (n4) "
    "and the net margin without them on TTM revenue (n5, not computed when net income is more than revenue). "
    "State n1 and n2 beside the reported figures, rather than saying the items may flatter earnings: you "
    "cannot know their values, so write the id where the value goes ('P/E excluding the listed items (n2) "
    "against 36.2x reported') and code prints the value beside it, as it does for any calculation whose "
    "value you leave out. Call them earnings and P/E 'excluding the listed items', never underlying or "
    "normalised, and say the adjustment is partial: it covers only items the quoted excerpts give, and the "
    "filings may hold others. Name any line of a quoted reconciliation you left out ('Other', a small "
    "settlement), and call the timing our reading when you placed an item in the window by subtraction or "
    "inference. Say which quoted one-offs you left in and why, giving each one's period: an item you say "
    "you left in must also lie inside the TTM window, and one whose period ends before the window (a charge "
    "in a quarter more than a year before the TTM end) is neither listed nor left in, so say it falls outside. "
    "For an acquisition or other dated charge, check its quarter against the window before placing it. When a "
    "table row gives several values, read them in the order of the table's column headings. If every listed "
    "item is a charge, or "
    "every one a gain, say the adjustment moves earnings one way only. Give a one-off that is not on the "
    "list only with the period its quote gives. Code rejects an item whose period is not inside the TTM "
    "window: a fiscal-year amount fits only when that fiscal year is the TTM, so for a later TTM take the "
    "quarter or year-to-date amount. When the quotes give an item both for a fiscal year that starts before "
    "the window and for the first part of that year, the rest of the year is the difference: if that "
    "remainder lies inside the window, list it (f8[\"170\"] * 1e6 - f11[\"90\"] * 1e6, six months to the "
    "fiscal year's end), rather than saying the year's amount cannot be placed. Give tax_rate as a quoted effective rate for the same window if there is "
    "one; otherwise code applies 21%, and the memo must call that rate an assumption, citing n4. The year-ago net "
    "margin carries its own one-offs: where the memo uses net_margin_1y_ago and the quotes give one-off items inside "
    "its window (the twelve months to that metric's data date), list them in normalisation.year_ago in the same way, "
    "numbered on from one_offs. Code returns the year-ago net margin without them (n6), pre-tax items taxed at 21%. "
    "State n6 beside the reported margin (and n7, the year-ago P/E on those earnings, beside the reported year-ago P/E), and if the quotes give such items for only part of that window, say which "
    "part is missing and which way that leaves n6. Leave normalisation "
    "empty when there is no net_income_ttm or no such item. "
    "When one amount you give already counts another (a contractual-obligations total whose lease line includes "
    "leases not yet commenced, a total beside one of its parts), say so where the second one stands, so that the "
    "reader does not add them up. EV/EBITDA sets the price at the last close against net debt at the balance sheet "
    "date: when a quote gives a special dividend paid between the two, add a calculation with the payment in net "
    "debt (ev_to_ebitda * (1 + payment in dollars / (market_cap + net_debt)), by their ids) and state it beside the "
    "reported multiple. input_flags lists problems found before "
    "drafting: the limitations paragraphs must cover each one. If feedback is given, fix exactly those "
    "problems."
)
VALUATION_TASK = (
    " End the memo with a section titled 'What the price implies', which sets out what today's price requires "
    "and two or three paths for the next 12 months, and does not say which is likely, rank them, or call the "
    "stock cheap, expensive, attractive or unattractive. In valuation, give reference_pe: a formula for a P/E "
    "to set today's price against, from the evidence (the pe_ttm_1y_ago id), never a bare constant. Code "
    "returns the net income today's market cap implies at that P/E (v1), the change from TTM net income that "
    "requires (v2), the net margin on TTM revenue it requires (v3) and the reference P/E (v4). Then give two "
    "or three cases, k1, k2 and k3, each a different path the evidence supports (margins stay where they are, "
    "margins recover to the year-ago level, a named risk in the filings happens): a name, and formulas for "
    "revenue growth over the next 12 months, the net margin then, and the P/E at the end, as fractions (3% is "
    "0.03). Take each from the evidence where you can: the revenue_growth, net_margin, net_margin_1y_ago, "
    "pe_ttm or pe_ttm_1y_ago ids, or a quoted figure such as guidance. A constant is allowed only as an "
    "assumption, and the memo must call it one and give its size ('cut by an assumed 10%'). At least one case must end at a P/E below today's pe_ttm, "
    "since a multiple can fall further: if the evidence gives no lower multiple, scale pe_ttm by an "
    "assumption (pe_ttm's id * 0.8, say). At least one case must test the margin too, with a net margin at least 3% "
    "(of itself) below today's, taking the lower of net_margin and n5 as today's; a case that names higher costs or "
    "weaker pricing takes a margin that fits its name. When the quotes size a change management expects in costs or "
    "income over the next 12 months (interest, tariffs, a refund that ends, a cost programme), build it into that case's "
    "margin: for an expected extra cost of $100 to $120 million before tax, n5 - (f7[\"100\"] + f7[\"120\"]) / 2 * 1e6 * "
    "(1 - 0.21) / revenue_ttm's id, say, and state the change and its effect on the margin. Otherwise scale the margin "
    "by an assumption (n5 * 0.9, say). When n6 exists, a case that returns to the year-ago margin takes n6, not "
    "net_margin_1y_ago. Pair like with like: a margin without the listed one-offs (n5, n6 or either scaled) goes with a P/E "
    "on earnings without them, n2 for today's and n7 for the year-ago one, scaled or not, never with the reported P/E. A multiple belongs to the earnings it was set on: if the year-ago "
    "P/E was set on earnings that carried one-offs the evidence names, say so beside v4, and do not pair it "
    "with today's margins in a case without saying so. Code returns each case's assumptions (k1g growth, k1m margin, "
    "k1x P/E), its net income, TTM revenue grown at its rate times its margin (k1e), and the change in market "
    "value it implies at its P/E (k1r), before dividends and buybacks; likewise k2 and k3. Write these ids "
    "where their values go and cite them in metric_ids; code prints the values. Metrics and context readings "
    "you can see are written as figures. For each case, name early signs within the 12 months that would be "
    "consistent with it: a figure in the next 10-Q, a stated risk, a margin line. List "
    "a sign under a case only if it bears on what that case assumes (its revenue, its margin or its P/E), and "
    "say which: an export hold is no sign of a falling metal price, so a risk the case does not assume belongs "
    "with the risks. Call them signs, not proof: "
    "one quarter cannot confirm a 12-month path, a net margin or an ending P/E. A case that holds today's TTM "
    "margin while that margin includes a listed one-off charge or gain assumes the one-off recurs: say so, "
    "or take the margin excluding the listed items (n5, which a case formula can use) instead, with the P/E "
    "on those earnings (n2, or n2 scaled), not the reported one. This applies only to holding today's margin: "
    "a case that takes the year-ago or another margin assumes that margin, not the items behind it. Write a case's P/E as the level "
    "it ends at ('the P/E falls to k3x'), never as the size of a change ('falls by an assumed amount (k3x)'). "
    "If TTM "
    "revenue, net income or market cap is missing, or input_flags says net income is more than revenue, leave valuation empty and say so in a limitations paragraph."
)
# Problems found before drafting that the memo must disclose (the pilot's limitations
# paragraphs left out a missing-filing-text flag the drafter was never shown).
INPUT_FLAGS = ("missing_input", "stale_input", "implausible_input", "llm_lookahead")


def prompt_version(draft_task: str = DRAFT_TASK) -> str:
    return hashlib.sha256("\n".join([PLAN_TASK, draft_task, REPAIR_TASK, VERIFY_REPAIR_TASK, FILING_TASK, BEAR_TASK, VERIFY_TASK, CITED_TASK, CLOSING_TASK,
                                     REVISE_TASK, FOLLOW_UP_TASK, POINTS_TASK, ONE_OFF_TASK]).encode()).hexdigest()[:8]


def _input_flags(flags: tuple[Flag, ...], metric_names: dict[str, str]) -> list[str]:
    """The pre-draft flags the memo must disclose, one line each, except that metrics with
    no value (one flag per metric) are listed together."""
    def no_value(f: Flag) -> bool:
        return f.code == "missing_input" and f.ref in metric_names and f.message.endswith("has no value")

    empty = [metric_names[f.ref] for f in flags if no_value(f) and f.ref]
    out = [f"{f.code} ({f.ref}): {f.message}" for f in flags if f.code in INPUT_FLAGS and not no_value(f)]
    if empty:
        out.append(f"missing_input (metrics): no value for {', '.join(empty)}")
    return out


def _claim_inputs(claims: dict[str, Claim], documents: dict[str, Document]) -> list[dict]:
    """Claims as the drafter sees them: each quote with the filing's text just before it and
    its document's form and filing date. Six of the 11 "wrong" marks of the Version L review
    were memos saying the filings lack a figure or period that this text gives: the page
    showed it and the drafter had not been given it."""
    out = []
    for c in claims.values():
        d = c.model_dump(mode="json")
        for e, ev in zip(d["evidence"], c.evidence):
            if lead := gates.before(ev):
                e["before"] = lead
            doc = documents.get(e["doc_id"])
            if doc is not None:
                e["form"], e["filed"] = doc.form, doc.filed.isoformat()
        out.append(d)
    return out


class Workstation:
    def __init__(self, llm: LLM, filings: FilingTool, metrics: MetricTool, context: ContextTool,
                 max_redrafts: int = 2, paragraphs: int | None = None, repair: bool = True,
                 verify: bool = False, verify_repair: bool = False, valuation: bool = False, closing: bool = False,
                 one_offs: bool = False) -> None:
        # A failed draft is repaired (only the paragraphs its checks name) or, with
        # repair=False, redrafted whole; max_redrafts bounds either. Two, because a repair can
        # fix one fault with another (DOC and USB, 2026-12-29), and a blocked memo is never verified.
        self.llm, self.max_redrafts, self.repair = llm, max_redrafts, repair
        # verify: after the gates pass, the verifier's findings become advisory flags for the
        # reviewer. verify_repair: its faults also go to one repair first. Off here, on in
        # scripts/workstation.py since 2026-12-17: in a blind A/B the repaired paragraphs
        # were marked not right 9 of 20 times against 18, none worse (docs/workstation/DESIGN.md).
        self.verify, self.verify_repair = verify, verify_repair
        # valuation: the memo ends with what the price implies and two or three 12-month cases,
        # computed by code (valuation.py). Off here, on in scripts/workstation.py.
        self.valuation = valuation
        # closing: one last call checks the gaps, the verifier's remaining findings and a
        # revision's points against all the evidence (closing.py). Off here, on in the script.
        self.closing = closing
        # one_offs: a reader lists the one-off items the quotes give before the draft, and the memo
        # must take out or explain each one (oneoffs.py). Off here, on in the script.
        self.one_offs = one_offs
        # A length target for the memo (the draft is most of a memo's cost); None: no target.
        self.rules = DRAFT_TASK + (ONE_OFF_RULE if one_offs else "")
        self.draft_task = self.rules + (VALUATION_TASK if valuation else "") + (
            f" Keep the memo to about {paragraphs} paragraphs in all, including the limitations paragraphs: cover "
            "what matters most and drop the rest." if paragraphs else "")
        self.filings, self.metrics_tool, self.context_tool = filings, metrics, context
        self.versions = {"schema": SCHEMA_VERSION, "prompts": prompt_version(self.draft_task), "model": llm.model,
                         "filings": filings.version, "metrics": metrics.version, "context": context.version}

    def run(self, request: Request) -> tuple[ReviewPacket, WorkflowState]:
        state = WorkflowState(request, self.versions)
        state.log("orchestrator", "request_received", request=request.model_dump(mode="json"))
        state.add_flags("gate", gates.check_lookahead(request.as_of, self.llm.training_cutoff))

        # Offer only the context items that exist for this stock and date (vol covers 41
        # names, augury 28; snapshots exist only near today).
        offered = self.context_tool.available()
        present = {c.name for c in self.context_tool.context(request.ticker, list(offered), request.as_of)}
        plan = self.llm.complete_json(role="orchestrator_plan", task=PLAN_TASK, schema=Plan,
                                      inputs={"request": request.model_dump(mode="json"),
                                              "metric_catalogue": self.metrics_tool.available(),
                                              "context_catalogue": {k: v for k, v in offered.items() if k in present}})
        state.write("orchestrator", "plan", plan)

        FilingAnalyst(self.llm, self.filings).run(state)
        BearCaseAnalyst(self.llm, self.filings).run(state)
        DataAnalyst(self.metrics_tool, VALUATION_METRICS if self.valuation else ()).run(state)
        ContextAnalyst(self.context_tool).run(state)
        return self._write(state)

    def revise(self, parent: Parent) -> tuple[ReviewPacket, WorkflowState]:
        """A new run on a reviewed one's evidence and memo, changed to its reviewer's notes."""
        req = parent.request
        state = WorkflowState(req, {**self.versions, **{k: parent.versions[k] for k in ("metrics", "context")
                                                        if k in parent.versions}})
        state.revision = {"parent": parent.run_id, "notes": parent.notes}
        state.log("orchestrator", "revision_requested", request=req.model_dump(mode="json"), **state.revision)
        state.add_flags("gate", gates.check_lookahead(req.as_of, self.llm.training_cutoff))
        state.write("orchestrator", "plan", parent.plan)
        state.add_documents("filing", parent.documents)
        state.write("filing", "retrieval", parent.retrieval)
        state.write("filing", "research_notes", parent.research_notes)
        state.write("bear", "bear_notes", parent.bear_notes)
        state.write("data", "metrics", fill_missing(
            parent.metrics, self.metrics_tool, VALUATION_METRICS if self.valuation else (), req))
        state.write("context", "context", parent.context)
        FollowUp(self.llm, self.filings, parent.notes, FILING_TASK + FOLLOW_UP_TASK).run(state)
        return self._write(state, parent)

    def _write(self, state: WorkflowState, parent: Parent | None = None) -> tuple[ReviewPacket, WorkflowState]:
        """Gate the evidence, draft the memo (or revise the parent's), check it and package it."""
        request, plan = state.request, state.need_plan()
        state.add_flags("gate", gates.check_documents(list(state.documents.values()), stage="documents"))
        notes, bear = state.need_notes("research_notes"), state.need_notes("bear_notes")
        kept_f, dropped_f, fl_f = gates.gate_claims(notes, state.documents, request.as_of, "claims")
        kept_b, dropped_b, fl_b = gates.gate_claims(bear, state.documents, request.as_of, "claims")
        state.add_flags("gate", fl_f + fl_b)
        # Figures a claim states but does not quote get the filing's sentence as a quote.
        kept_f, added_f, fq_f = gates.quote_claim_figures(kept_f, state.documents, "claims")
        kept_b, added_b, fq_b = gates.quote_claim_figures(kept_b, state.documents, "claims")
        state.write("gate", "claim_quotes", {**added_f, **added_b})
        state.add_flags("gate", fq_f + fq_b)
        state.add_flags("gate", gates.check_inputs(state.metrics, state.context, request.as_of))
        state.add_flags("gate", gates.check_plausible(state.metrics))
        state.add_flags("gate", gates.check_coverage(plan, state.retrieval, state.metrics, state.context))
        state.add_flags("gate", gates.check_text_vs_numbers(list(state.documents.values()), state.metrics))
        state.add_flags("gate", [Flag(code="missing_input", ref="filings", stage="inputs", message=m)
                                 for m in self.filings.gaps(request.ticker, request.as_of)])
        claims = {c.id: c for c in gates.with_lead_ins(kept_f + kept_b, state.documents)}
        dropped = {**dropped_f, **dropped_b}

        evidence = {"request": request.model_dump(mode="json"), "plan": plan.model_dump(mode="json"),
                    "claims": _claim_inputs(claims, state.documents),
                    "metrics": [m.model_dump(mode="json") for m in state.metrics],
                    # "as_written": drafters copied raw readings ("a percentile of 0.02", "2.0e-12")
                    "context": [{**c.model_dump(mode="json"), "as_written": show_context(c)} for c in state.context],
                    "gaps": [*notes.gaps, *bear.gaps],
                    "input_flags": _input_flags(state.flags, {m.id: m.name for m in state.metrics})}

        if self.one_offs and windows(state.metrics):
            evidence["one_off_items"] = self._one_off_items(state, claims)

        again = ""     # what every later repair of a revision is told
        if parent is not None:
            evidence["reviewer_notes"] = parent.notes
            again = (" This memo was revised to the points in reviewer_notes: keep what they asked for, unless the "
                     "evidence contradicts it.")

        def check(memo: DraftMemo, stage: str) -> list[Flag]:
            calcs, errors = run_calculations(memo.calculations, state.metrics, state.context, claims, request.as_of)
            flags = [Flag(code="calculation_error", ref=cid, stage=stage,
                          message=f"calculation {cid} failed: {err}") for cid, err in errors.items()]
            normal, n_flags = normalise(memo.normalisation, [*state.metrics, *calcs], state.context, claims,
                                        state.documents, request.as_of, stage)
            valued, v_flags = value(memo.valuation, [*state.metrics, *calcs, *normal], state.context, claims, stage)
            calcs = [*calcs, *normal, *valued]
            state.write("calculator", "calculations", calcs)
            flags += n_flags + v_flags
            if not v_flags:
                flags += check_stated(memo, valued, self.valuation, ready(state.metrics), stage)
            flags += check_accounted(memo, state.one_off_items, stage)
            flags += gates.check_later_payouts(memo, claims, [*state.metrics, *calcs], stage)
            return flags + gates.check_memo(memo, request, claims, dropped, [*state.metrics, *calcs], state.context,
                                            stage=stage, documents=state.documents)

        def memo_inputs(memo: DraftMemo) -> dict[str, Any]:
            return {"memo": [{"ref": f"p{i}", **p.model_dump(mode="json")} for i, p in enumerate(memo.paragraphs, 1)],
                    "calculations": [c.model_dump(mode="json") for c in memo.calculations],
                    **({"normalisation": memo.normalisation.model_dump(mode="json")} if memo.normalisation else {}),
                    **({"valuation": memo.valuation.model_dump(mode="json")} if memo.valuation else {}),
                    "omitted_claims": [o.model_dump(mode="json") for o in memo.omitted_claims]}

        def repair(memo: DraftMemo, problems: list[str], allowed: set[str] | None, draft: int,
                   task: str = REPAIR_TASK + self.rules) -> DraftMemo:
            fix = self.llm.complete_json(
                role="orchestrator_repair", task=task + again, schema=MemoRepair,
                inputs={**evidence, **memo_inputs(memo), "problems": problems})
            fixed, refused = apply_repair(memo, fix, allowed)
            state.log("orchestrator", "draft_repaired", draft=draft, fixed=[f.ref for f in fix.fixes],
                      dropped=fix.drop, added=len(fix.added), refused=refused)
            return fixed

        if parent is None:
            memo = self.llm.complete_json(role="orchestrator_draft", task=self.draft_task, schema=DraftMemo,
                                          inputs={**evidence, "feedback": []})
        else:
            # Rules added since the parent ran apply to its memo too.
            memo = parent.memo(claims)
            broken = [f"{f.code} ({f.ref}): {f.message}" for f in check(memo, "parent") if f.blocking]
            revision = self.llm.complete_json(
                role="orchestrator_revision", task=REVISE_TASK + self.draft_task, schema=MemoRevision,
                inputs={**evidence, **memo_inputs(memo), "problems": broken, "findings": parent.findings})
            memo, refused = apply_repair(memo, revision, None)
            state.write("orchestrator", "responses", revision.responses)
            state.log("orchestrator", "memo_revised", changed=[f.ref for f in revision.fixes], dropped=revision.drop,
                      added=len(revision.added), refused=refused, problems=broken)
        state.write("orchestrator", "draft_memo", memo)
        memo_flags = check(memo, "memo_draft_1")
        for attempt in range(2, self.max_redrafts + 2):
            if not any(f.blocking for f in memo_flags):
                break
            state.log("gate", "draft_failed", draft=attempt - 1,
                      flags=[f.model_dump(mode="json") for f in memo_flags])
            feedback = [f"{f.code} ({f.ref}): {f.message}" for f in memo_flags if f.blocking]
            if self.repair:
                memo = repair(memo, feedback, repairable(memo_flags), attempt)
            else:
                memo = self.llm.complete_json(role="orchestrator_draft", task=self.draft_task, schema=DraftMemo,
                                              inputs={**evidence, "feedback": feedback})
            state.write("orchestrator", "draft_memo", memo)
            memo_flags = check(memo, f"memo_draft_{attempt}")

        def finish(memo: DraftMemo, memo_flags: list[Flag]) -> list[Flag]:
            """Verify a memo that passed the gates, print its values and close it. Returns its flags."""
            if self.verify and not any(f.blocking for f in memo_flags):
                memo, memo_flags = self._verify(state, memo, memo_flags, claims, check, repair)
            state.write("orchestrator", "unprinted", memo)
            # Code prints the values the drafter cited by id. The gate checks the result, and a
            # memo it would fail more keeps the text as drafted.
            shown = print_values(memo, request, claims, [*state.metrics, *state.calculations], state.context,
                                 state.documents)
            if shown != memo:
                before = {(f.code, f.ref) for f in memo_flags if f.blocking}
                after = gates.check_memo(shown, request, claims, dropped, [*state.metrics, *state.calculations],
                                         state.context, stage="values_printed", documents=state.documents)
                if {(f.code, f.ref) for f in after if f.blocking} <= before:
                    state.write("orchestrator", "draft_memo", shown)
                    memo = shown
                else:
                    state.log("orchestrator", "values_not_printed",
                              flags=[f.model_dump(mode="json") for f in after if f.blocking])
            if self.closing and not any(f.blocking for f in memo_flags):
                memo_flags = self._close(state, memo, memo_flags, claims, [*notes.gaps, *bear.gaps])
            return memo_flags

        memo_flags = finish(memo, memo_flags)
        left = open_points(state.closed.points) if parent is not None and state.closed is not None else []
        if left and state.unprinted is not None:
            # One more pass at the reviewer's points the closing check found unsettled.
            base, n = state.unprinted, len(state.drafts) + 1
            redone = repair(base, [f.message for f in left], None, n, POINTS_TASK + self.draft_task)
            redone_flags = check(redone, "points_reworked")
            if any(f.blocking for f in redone_flags):
                redone = repair(redone, [f"{f.code} ({f.ref}): {f.message}" for f in redone_flags if f.blocking],
                                repairable(redone_flags), n)
                redone_flags = check(redone, "points_reworked")
            if any(f.blocking for f in redone_flags):
                state.log("orchestrator", "points_rework_reverted",
                          flags=[f.model_dump(mode="json") for f in redone_flags if f.blocking])
                check(base, "points_reworked")      # its calculations again
            else:
                state.write("orchestrator", "draft_memo", redone)
                memo_flags = finish(redone, redone_flags)
        state.add_flags("gate", memo_flags)
        calls = getattr(self.llm, "calls", None)
        if calls and isinstance(calls[0], dict) and "usage" in calls[0]:
            state.log("orchestrator", "llm_usage", calls=calls, cost=round(sum(c["cost"] or 0 for c in calls), 4))
        state.log("orchestrator", "packet_built", drafts=len(state.drafts))
        return build_packet(state, claims, dropped), state

    def _one_off_items(self, state: WorkflowState, claims: dict[str, Claim]) -> list[dict[str, Any]]:
        """The one-off items the quotes give, as the reader lists them and code accepts them."""
        got = self.llm.complete_json(
            role="one_off_reader", task=ONE_OFF_TASK, schema=ItemList,
            inputs={"request": state.request.model_dump(mode="json"),
                    "windows": {w: {"from": a.isoformat(), "to": b.isoformat()} for w, (a, b) in windows(state.metrics).items()},
                    "claims": [{"id": c["id"], "quotes": [{k: v for k, v in e.items() if k != "doc_id"} for e in c["evidence"]]}
                               for c in _claim_inputs(claims, state.documents)]})
        items, dropped = accept(got, claims, state.metrics)
        state.write("gate", "one_off_items", items)
        state.log("gate", "one_off_items_checked", kept=[o.shown() for o in items], dropped=dropped)
        return for_writer(items)

    def _close(self, state: WorkflowState, memo: DraftMemo, memo_flags: list[Flag], claims: dict[str, Claim],
               gaps: list[str]) -> list[Flag]:
        """The closing check on a finished memo. Returns its flags, less the findings cleared."""
        findings = [f for f in memo_flags if f.code == "unsupported_statement"]
        notes = (state.revision or {}).get("notes", "")
        if not (gaps or findings or notes):
            return memo_flags
        metrics = [*state.metrics, *state.calculations]
        got = self.llm.complete_json(
            role="closing_check", task=CLOSING_TASK, schema=ClosingCheck,
            inputs=closing_inputs(memo, claims, metrics, state.context, state.documents, gaps, findings, notes,
                                  [r.model_dump(mode="json") for r in state.responses],
                                  # What the memo prints at its top, but for the findings tested here.
                                  [f.message for f in [*state.flags, *memo_flags]
                                   if f.code not in ("unquoted_figure", "unsupported_statement")]))
        known = {*claims, *(m.id for m in metrics if m.value is not None), *(c.id for c in state.context)}
        sourced, closed, cleared = settle(got, memo, claims, known, gaps, findings)
        if sourced != memo and any(f.blocking for f in gates.check_memo(
                sourced, state.request, claims, {}, metrics, state.context, stage="closing", documents=state.documents)):
            state.log("gate", "sources_not_added")
            sourced, cleared, closed = memo, [], closed.model_copy(update={"cleared": []})
        if sourced != memo:
            state.write("orchestrator", "draft_memo", sourced)
            if state.unprinted is not None:    # a later revision starts from this one: it needs the sources too
                state.write("orchestrator", "unprinted", settle(got, state.unprinted, claims, known, gaps, findings)[0])
        state.write("verifier", "closed", closed)
        state.log("verifier", "closed", gaps_before=len(gaps), gaps_open=len(closed.gaps),
                  cleared=[f.model_dump(mode="json") for f in cleared])
        return [f for f in memo_flags if f not in cleared] + open_points(closed.points)

    def _verify(self, state: WorkflowState, memo: DraftMemo, memo_flags: list[Flag], claims: dict[str, Claim],
                check: Callable[[DraftMemo, str], list[Flag]],
                repair: Callable[..., DraftMemo]) -> tuple[DraftMemo, list[Flag]]:
        """Verify a memo that passed the gates. With verify_repair, repair the paragraphs the
        verifier faults, once; if that breaks a gate, one repair of what broke; keep the result
        only if it passes the gates; re-verify what changed. Returns the memo and its flags,
        the verifier's findings as advisory flags."""
        # Its model may know more recent events than the drafter's: say so, after the draft.
        if not state.verifications:
            state.add_flags("gate", [f.model_copy(update={"ref": "verifier"}) for f in gates.check_lookahead(
                state.request.as_of, getattr(self.llm, "verifier_cutoff", None))])

        def verify(m: DraftMemo, only: set[str] | None = None) -> Verification:
            verifier = Verifier(self.llm)
            v = verifier.run(m, claims, [*state.metrics, *state.calculations], state.context,
                             state.documents, state.request.as_of.isoformat(), only)
            state.write("verifier", "verification", v)
            state.log("verifier", "faulted", **verifier.faulted)
            return v

        first = verify(memo)
        faulted = {p.ref: p for p in first.paragraphs if p.verdict != "right"}
        if not faulted:
            return memo, memo_flags
        if not self.verify_repair:
            return memo, memo_flags + to_flags(first)
        problems = [f"{f.code} ({f.ref}): {f.message}" for f in to_flags(first)]
        fixed = repair(memo, problems, verifier_scope(memo, set(faulted)), len(state.drafts) + 1,
                       VERIFY_REPAIR_TASK + self.rules + (VALUATION_TASK if self.valuation else ""))
        fixed_flags = check(fixed, "memo_verified")
        if any(f.blocking for f in fixed_flags):
            state.log("gate", "verifier_repair_failed", flags=[f.model_dump(mode="json") for f in fixed_flags if f.blocking])
            fixed = repair(fixed, [f"{f.code} ({f.ref}): {f.message}" for f in fixed_flags if f.blocking],
                           repairable(fixed_flags), len(state.drafts) + 1)
            fixed_flags = check(fixed, "memo_verified")
        if any(f.blocking for f in fixed_flags):
            # The verifier cannot make a memo fail its gates: keep the version that passed.
            state.log("orchestrator", "verifier_repair_reverted",
                      flags=[f.model_dump(mode="json") for f in fixed_flags if f.blocking])
            check(memo, "memo_verified")   # its calculations again
            return memo, memo_flags + to_flags(first)
        state.write("orchestrator", "draft_memo", fixed)
        # Paragraphs the repair left as they were keep their findings, under their new refs.
        before = {f"p{i}": p for i, p in enumerate(memo.paragraphs, 1)}
        moved, changed = {}, set()
        for i, p in enumerate(fixed.paragraphs, 1):
            old = next((r for r, q in before.items() if q == p and r not in moved), None)
            if old is None:
                changed.add(f"p{i}")
            else:
                moved[old] = f"p{i}"
        second = verify(fixed, changed) if changed else Verification(paragraphs=[])
        kept = [c.model_copy(update={"ref": moved[r]}) for r, c in faulted.items() if r in moved]
        return fixed, fixed_flags + to_flags(Verification(paragraphs=[*kept, *second.paragraphs]))
