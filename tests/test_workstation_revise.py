"""Revision runs, the closing check, and the rules the first reviews led to (2027-01-02)."""

from __future__ import annotations

from datetime import date

import pytest

from auto_researcher.workstation import Request, Workstation, gates, to_markdown
from auto_researcher.workstation.closing import GapCheck, settle_gaps
from auto_researcher.workstation.llm import ScriptedLLM
from auto_researcher.workstation.revise import load_parent
from auto_researcher.workstation.runs import record_decision, save_run
from auto_researcher.workstation.schemas import Document, DraftMemo, Normalisation, ResearchNotes, Valuation
from auto_researcher.workstation.tools.fixtures import FixtureContext, FixtureFilings, FixtureMetrics
from auto_researcher.workstation.valuation import value
from auto_researcher.workstation.verify import pooled

from test_workstation import (AS_OF, BEAR, CAP, CASES, FILING, GOOD, MACRO, MDA, METRICS, NI, NM, NM1, PE, PE1, PLAN, REV, RISKS,
                              VAL_METRICS, _claim, _one_off, codes, draft, metric, para)


def _gate(quote, text="Repurchases Year Ended Total 36 $ 16,719 31 $ 13,000 32 $ 11,960"):
    doc = Document(doc_id="k#1", ticker="ACME", form="10-K", filed=AS_OF, text=text)
    notes = ResearchNotes.model_validate({"claims": [{"id": "f1", "text": "t", "evidence": [{"doc_id": "k#1", "quote": quote}]}]})
    kept, dropped, _ = gates.gate_claims(notes, {"k#1": doc}, AS_OF, "claims")
    return kept[0].evidence[0].quote if kept else dropped


def test_a_short_verbatim_quote_takes_the_filings_next_words_instead_of_failing():
    assert _gate("Total 36 $ 16,719") == "Total 36 $ 16,719 31"
    assert _gate("32 $ 11,960") == "$ 13,000 32 $ 11,960"       # at the end of a passage: the words before it
    assert "f1" in _gate("Total 36 $ 16,720")                       # not in the filing
    assert "f1" in _gate("$ 13")                                    # too little to tell
    assert "f1" in _gate("Total 36", text="Total 36 in one table and Total 36 in another one")   # which?


def test_the_verifier_sees_both_filings_that_hold_the_same_sentence():
    q = {"claim": "f6", "quote": "intense competition", "before": None, "section": None}
    p = {"ref": "p1", "section": "s", "text": "t", "metrics": [], "context": [],
         "quotes": [{**q, "form": "10-K", "filed": "2026-07-29"}, {**q, "form": "10-Q", "filed": "2026-10-28"}]}
    assert [x["form"] for x in pooled([p, p])["evidence"]["quotes"]] == ["10-K", "10-Q"]


# -- the year-ago margin without its one-offs, and a case that tests the margin ------------------

YEAR_AGO = Document(doc_id="acme-10k-2024", ticker="ACME", form="10-K", filed=date(2026, 2, 20), section="Notes",
                    text="The prior-year quarter included a loss on investments of $40 million, after tax, in that period.")


def _year_ago(items, metrics=(NI, PE, REV, NM, NM1, METRICS[0])):
    from auto_researcher.workstation.normalise import normalise
    metrics = [m.model_copy(update={"as_of": date(2024, 12, 31)}) if m.name == "net_margin_1y_ago" else m for m in metrics]
    claims = {"f1": _claim("Loss.", "a loss on investments of $40 million, after tax", doc=YEAR_AGO, cid="f1")}
    got, flags = normalise(Normalisation.model_validate({"year_ago": items}), metrics, [], claims,
                           {YEAR_AGO.doc_id: YEAR_AGO}, AS_OF)
    return {m.id: m for m in got}, flags


def test_the_year_ago_margin_is_computed_without_the_one_offs_of_its_own_window():
    item = _one_off("o1", 'f1["40"] * 1e6', basis="after_tax", period_end=date(2024, 12, 31), months=3)
    got, flags = _year_ago([item])
    assert flags == [] and set(got) == {"o1", "n6"}
    assert got["n6"].value == pytest.approx(0.13 + 40e6 / (4.2e9 / 1.051)) and got["n6"].unit == "pct"
    assert got["n6"].source == "normalisation: m22 + (o1) / (m20 / (1 + m1))"
    # An item of this year's window is not one of last year's.
    got, flags = _year_ago([{**item, "period_end": "2025-12-31"}])
    assert got == {} and [f.ref for f in flags] == ["o1"] and "year-ago net margin" in flags[0].message
    got, flags = _year_ago([item], metrics=(NI, PE, NM, NM1))
    assert got == {} and "leave year_ago empty" in flags[0].message


def _value(cases, extra=()):
    return value(Valuation.model_validate({"reference_pe": "m23", "cases": cases}), [*VAL_METRICS, *extra], [], {})[1]


def test_one_case_must_test_the_margin():
    held = [CASES[0], {**CASES[1], "net_margin": "m21 * 0.98"}]
    assert [f.ref for f in _value(held)] == ["valuation"] and "no case tests the margin" in _value(held)[0].message
    assert _value([CASES[0], {**CASES[1], "net_margin": "m21 * 0.97"}]) == []
    # Against the lower of the reported margin and the one without one-offs.
    clean = metric("n5", "net margin TTM excluding the listed one-offs", 0.135, "pct").model_copy(update={"snapshot_id": "calc:m10"})
    assert "against 13.50% today" in _value([CASES[0], {**CASES[1], "net_margin": "m21 * 0.93"}], [clean])[0].message


def test_a_case_at_the_year_ago_margin_takes_the_one_without_one_offs_when_there_is_one():
    clean = metric("n6", "net margin a year ago excluding the listed one-offs (o1)", 0.14, "pct").model_copy(
        update={"snapshot_id": "calc:m22"})
    flags = _value(CASES, [clean])
    assert [f.ref for f in flags] == ["k2"] and "use n6" in flags[0].message
    assert _value([CASES[0], {**CASES[1], "net_margin": "n6"}], [clean]) == []


# -- a payment between the balance sheet and the price --------------------------------------------

def test_ev_to_ebitda_must_take_in_a_special_dividend_paid_after_the_balance_sheet_date():
    ev = metric("m30", "ev_to_ebitda", 30.0, "x", as_of=AS_OF)
    debt = metric("m31", "net_debt", -1e9, "usd")                          # at 2026-09-30
    text = "On October 1, 2026 the Board declared a special cash dividend of $500 million, which was paid on October 20, 2026"
    doc = MDA.model_copy(update={"text": text})
    claims = {"f1": _claim("Special.", text, doc=doc, cid="f1")}

    def check(paid, extra=(), cites=("m30",)):
        c = {"f1": claims["f1"].model_copy(update={"evidence": [claims["f1"].evidence[0].model_copy(
            update={"quote": text.replace("October 20, 2026", paid)})]})}
        memo = DraftMemo.model_validate(draft([para("s", "EV/EBITDA is 30.0x.", ["f1"], cites)]))
        return gates.check_later_payouts(memo, c, [ev, debt, CAP, *extra], "t")

    flags = check("October 20, 2026")
    assert [(f.code, f.ref, f.blocking) for f in flags] == [("later_payout", "p1", True)] and "m30 * (1 +" in flags[0].message
    assert check("September 20, 2026") == []            # before the balance sheet: net debt has it
    assert check("December 20, 2026") == []             # not yet paid at the last close
    assert check("October 20, 2026", cites=("m24",)) == []          # no EV/EBITDA in the memo
    fixed = metric("c1", "EV/EBITDA after the special dividend", 31.0, "x").model_copy(
        update={"snapshot_id": "calc:m30;f1[500];m24;m31"})
    assert check("October 20, 2026", [fixed], ("m30", "c1")) == []
    other = fixed.model_copy(update={"snapshot_id": "calc:f1[500]"})
    assert check("October 20, 2026", [other], ("m30", "c1"))        # the payment alone does not correct the multiple


# -- the closing check -------------------------------------------------------------------------------

def test_a_gap_goes_only_when_known_evidence_answers_it():
    gaps = ["a", "b", "c", "d", "e", "f"]
    checks = [GapCheck(id="g1", status="answered", ids=["f1"]), GapCheck(id="g2", status="answered", ids=["f99"]),
              GapCheck(id="g3", status="partly", ids=["f1"], remaining="c, less what f1 gives"),
              GapCheck(id="g4", status="repeat", ids=["g2"]), GapCheck(id="g5", status="repeat", ids=["g6"]),
              GapCheck(id="g6", status="answered")]
    assert settle_gaps(gaps, checks, {"f1"}) == ["b", "c, less what f1 gives", "e", "f"]


FAULT = "The largest customer is about 18% of net sales."
OVER = {"paragraphs": [{"ref": "p1", "verdict": "over", "checks": [
    {"statement": FAULT, "evidence": "no cited quote says so", "status": "beyond"}]}]}
MISCITED = [para("Downside risks", FAULT + " It matters.", ["f1"]), *GOOD[:2], GOOD[3]]
RIGHT: dict = {"paragraphs": []}


def _closing(check, verifier=OVER, paragraphs=MISCITED, omitted=("b1",), **more):
    llm = ScriptedLLM({"orchestrator_plan": PLAN, "filing_analyst": {**FILING, "gaps": ["no covenant level"]},
                       "bear_analyst": BEAR, "orchestrator_draft": [draft(paragraphs, {k: "minor" for k in omitted})],
                       "verifier": [verifier], "second_verifier": [RIGHT], "closing_check": [check], **more})
    ws = Workstation(llm, FixtureFilings([MDA, RISKS]), FixtureMetrics(METRICS), FixtureContext([MACRO]), verify=True,
                     closing=True)
    packet, state = ws.run(Request(ticker="ACME", as_of=AS_OF, question="q"))
    return packet, state, llm


def _support(quote="approximately 18% of net sales in 2025", id="b1"):
    return {"findings": [{"id": "q1", "supported": True, "support": [{"id": id, "quote": quote}], "sentence": FAULT}]}


def test_a_finding_that_other_evidence_answers_is_cleared_and_its_source_cited():
    got = {**_support(), "gaps": [{"id": "g1", "status": "answered", "ids": ["b2"]}]}
    packet, state, _ = _closing(got, paragraphs=[{**MISCITED[0], "claim_ids": ["b1"]}, *MISCITED[1:]], omitted=())
    assert codes(packet) == [] and packet.gaps == []                     # b1 was cited: nothing to add
    assert packet.paragraphs[0].text == FAULT + " It matters."
    assert "Findings cleared on a second look" in to_markdown(packet) and "approximately 18%" in packet.cleared[0]


def test_a_cleared_finding_adds_the_source_to_the_sentence():
    from auto_researcher.workstation.closing import Support, add_sources
    memo = DraftMemo.model_validate(draft(MISCITED))
    claims = {"b1": _claim("Customer.", "approximately 18% of net sales in 2025", doc=RISKS, cid="b1")}
    p = add_sources(memo, "p1", [Support(id="b1", quote="x"), Support(id="m2")], FAULT, claims).paragraphs[0]
    assert p.text == "The largest customer is about 18% of net sales [b1, m2]. It matters."
    assert p.claim_ids == ["f1", "b1"] and p.metric_ids == ["m2"]


@pytest.mark.parametrize("check", [_support("about a fifth of all sales"), _support(id="f77"), {}])
def test_a_finding_stays_without_a_quote_the_evidence_holds(check):
    packet, state, _ = _closing(check, paragraphs=[GOOD[2], *GOOD[:2], GOOD[3]], omitted=())
    assert codes(packet) == ["unsupported_statement"] and packet.cleared == [] and packet.gaps == ["no covenant level"]


def test_a_statement_the_evidence_contradicts_is_never_cleared():
    wrong = {"paragraphs": [{"ref": "p1", "verdict": "wrong", "checks": [
        {"statement": FAULT, "evidence": "it is 81%", "status": "contradicted"}]}]}
    packet, _, _ = _closing(_support(), verifier=wrong, paragraphs=[GOOD[2], *GOOD[:2], GOOD[3]], omitted=())
    assert codes(packet) == ["unsupported_statement"]


# -- revisions ------------------------------------------------------------------------------------------

def _reviewed(tmp_path, action="request_revision", notes="Say how the covenant works.\n\nGive the customer's name."):
    packet, state, _ = _closing({}, verifier=RIGHT, paragraphs=GOOD, omitted=())
    folder = save_run(state, packet, root=tmp_path)
    record_decision(folder, action, notes)
    return folder


def _revise(folder, revision, closing, repairs=None, filing=None, metrics=METRICS):
    llm = ScriptedLLM({"filing_analyst": filing or {"claims": []}, "orchestrator_revision": revision, "verifier": [RIGHT],
                       "second_verifier": [RIGHT], "closing_check": closing, **({"orchestrator_repair": repairs} if repairs else {})})
    ws = Workstation(llm, FixtureFilings([MDA, RISKS]), FixtureMetrics(metrics), FixtureContext([]), verify=True, closing=True)
    packet, state = ws.revise(load_parent(folder))
    return packet, state, llm


NAMED = para("Downside risks", "The largest customer, Walmart, is about 18% of net sales.", ["b1"])


def test_a_revision_reworks_the_parents_memo_to_the_notes_and_names_the_parent(tmp_path):
    folder = _reviewed(tmp_path)
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    new = {"claims": [{"id": "a", "text": "A breach lets lenders accelerate repayment.", "evidence": [
        {"doc_id": RISKS.doc_id, "quote": "a breach would allow lenders to accelerate repayment"}]}]}
    covenant = para("Leverage", "Net debt is 2.4x EBITDA, against a covenant ceiling of 3.5x; a breach lets lenders "
                                "accelerate repayment.", ["f2", "b2", "f3"], ["m3"])
    packet, state, llm = _revise(folder, {"fixes": [{"ref": "p2", "paragraph": covenant}, {"ref": "p3", "paragraph": NAMED}],
                                          "responses": [{"point": "covenant", "outcome": "changed", "response": "Leverage"}]},
                                 {"points": [{"point": "Say how the covenant works.", "status": "done", "note": "Leverage says so."},
                                             {"point": "Name the customer.", "status": "partly", "note": "No trend."}]}, filing=new, repairs=[{}])
    assert [p.text for p in packet.paragraphs] == [GOOD[0]["text"], covenant["text"], NAMED["text"], GOOD[3]["text"]]
    assert packet.parent == folder.name and state.to_dict()["revision"]["parent"] == folder.name
    # Nothing is planned or gathered again but what the notes ask; the context is the parent's.
    assert {c["role"] for c in llm.calls} == {"filing_analyst", "orchestrator_revision", "verifier", "second_verifier", "closing_check",
                                              "orchestrator_repair"}
    sent = next(c["inputs"] for c in llm.calls if c["role"] == "orchestrator_revision")
    assert sent["reviewer_notes"].startswith("Say how") and [c["id"] for c in sent["claims"]] == ["f1", "f2", "f3", "b1", "b2"]
    assert [c.id for c in state.context] == ["x1"]
    # A point left open is a flag; the memo lists each point's outcome.
    assert codes(packet) == ["revision_point_open"] and "approve_for_internal_use" in packet.allowed_actions
    md = to_markdown(packet)
    assert f"Revises {folder.name}" in md and "- Partly: Name the customer. No trend." in md
    # The parent is untouched, and the revision is a run of its own that can be revised in turn.
    child = save_run(state, packet, root=tmp_path)
    assert child != folder and {p.name: p.read_bytes() for p in folder.iterdir()} == before
    record_decision(child, "request_revision", "More.")
    assert load_parent(child).unprinted is not None


def test_a_revision_that_breaks_a_gate_is_repaired_with_the_notes_in_view(tmp_path):
    bad = {**NAMED, "text": NAMED["text"].replace("18%", "28%")}
    packet, state, llm = _revise(_reviewed(tmp_path), {"fixes": [{"ref": "p3", "paragraph": bad}]}, {},
                                 repairs=[{"fixes": [{"ref": "p3", "paragraph": NAMED}]}])
    assert packet.paragraphs[2].text == NAMED["text"] and codes(packet) == []
    repair = next(c for c in llm.calls if c["role"] == "orchestrator_repair")
    assert "reviewer_notes" in repair["task"] and repair["inputs"]["reviewer_notes"].startswith("Say how")


def test_a_point_left_open_gets_one_more_pass_that_must_pass_the_gates(tmp_path):
    left = {"points": [{"point": "Name the customer.", "status": "not_done", "note": "Still unnamed."}]}
    done = {"points": [{"point": "Name the customer.", "status": "done", "note": "Walmart."}]}
    fix = {"fixes": [{"ref": "p3", "paragraph": NAMED}]}
    packet, state, llm = _revise(_reviewed(tmp_path / "a"), {}, [left, done], repairs=[fix])
    assert codes(packet) == [] and packet.paragraphs[2].text == NAMED["text"] and packet.points[0].status == "done"
    sent = next(c for c in llm.calls if c["role"] == "orchestrator_repair")
    assert sent["task"].startswith("This memo was revised") and "Still unnamed" in sent["inputs"]["problems"][0]
    # A pass that breaks a gate is undone, and the point stays flagged.
    bad = {"fixes": [{"ref": "p3", "paragraph": {**NAMED, "text": NAMED["text"].replace("18%", "28%")}}]}
    packet, state, llm = _revise(_reviewed(tmp_path / "b"), {}, [left], repairs=[bad, bad])
    assert codes(packet) == ["revision_point_open"] and packet.paragraphs[2].text == GOOD[2]["text"]
    assert any(e["event"] == "points_rework_reverted" for e in state.audit)


def test_only_a_run_sent_back_with_notes_can_be_revised(tmp_path):
    with pytest.raises(ValueError, match="approve_for_internal_use"):
        load_parent(_reviewed(tmp_path / "a", "approve_for_internal_use", "fine"))
    with pytest.raises(ValueError, match="with notes"):
        load_parent(_reviewed(tmp_path / "b", notes=" "))


def test_a_revision_keeps_the_parents_metrics_and_adds_only_those_now_required():
    from auto_researcher.workstation.agents import fill_missing
    req = Request(ticker="ACME", as_of=AS_OF, question="q")
    newer = REV.model_copy(update={"value": 9e9})
    got = fill_missing([REV, PE1], FixtureMetrics([newer, CAP]), ("revenue_ttm", "market_cap"), req)
    assert [(m.id, m.name, m.value) for m in got] == [("m20", "revenue_ttm", 4.2e9), ("m23", "pe_ttm_1y_ago", 16.0),
                                                      ("m24", "market_cap", 12.2e9)]


def test_a_revision_starts_from_the_memo_before_its_values_were_printed(tmp_path):
    from auto_researcher.workstation.revise import Parent
    written = draft([para("Earnings quality", "Cash flow less net income was c1.", ["f1"], ["c1"]), *GOOD[1:]])
    written["calculations"] = [{"id": "c1", "description": "gap", "expression": '(f1["512"] - f1["610"]) * 1e6', "unit": "usd"}]
    llm = ScriptedLLM({"orchestrator_plan": PLAN, "filing_analyst": FILING, "bear_analyst": BEAR, "orchestrator_draft": [written]})
    ws = Workstation(llm, FixtureFilings([MDA, RISKS]), FixtureMetrics(METRICS), FixtureContext([MACRO]))
    packet, state = ws.run(Request(ticker="ACME", as_of=AS_OF, question="q"))
    assert "-$98.0M" in packet.paragraphs[0].text
    folder = save_run(state, packet, root=tmp_path)
    record_decision(folder, "request_revision", "x")
    parent = load_parent(folder)
    claims = {c.id: c for c in gates.with_lead_ins(
        [_claim("Gap.", FILING["claims"][0]["evidence"][0]["quote"], cid="f1")], {MDA.doc_id: MDA})}
    assert " c1." in parent.memo(claims).paragraphs[0].text
    parent.unprinted = None                        # a run saved before it was kept
    assert isinstance(parent, Parent) and " c1." in parent.memo(claims).paragraphs[0].text


# -- what the first live revisions showed ----------------------------------------------------------------

def test_a_case_may_state_the_size_of_its_assumptions():
    assert gates.assumed_sizes('n5 * 0.9 - f11["0.5"] * 1e6 * (1 - 0.21) / m1') == pytest.approx([0.9, 0.1, 0.21, 0.79])
    assert gates.assumed_sizes("n5") == [] and gates.assumed_sizes("not a formula (") == []
    cases = [CASES[0], {**CASES[1], "net_margin": "m21 * 0.9", "pe": "m11 * 0.8"}]
    out = {m.id: m for m in value(Valuation.model_validate({"reference_pe": "m23", "cases": cases}), VAL_METRICS, [], {})[0]}

    def unsourced(text, ids):
        p = DraftMemo.model_validate(draft([para("s", text, [], ids)])).paragraphs[0]
        return [t.text for t in gates.trace_numbers(p, Request(ticker="ACME", as_of=AS_OF, question="q"), {}, out, {}) if not t.sources]
    assert unsourced("The margin is cut by an assumed 10% and the P/E by 20%.", ["k2m", "k2x"]) == []
    assert unsourced("The margin is cut by an assumed 15%.", ["k2m", "k2x"]) == ["15%"]
    assert unsourced("The margin is cut by an assumed 10%.", ["k2r"]) == ["10%"]        # only beside the input it sizes


def test_a_share_of_revenue_taken_off_a_margin_prints_in_points():
    from auto_researcher.workstation.packet import _put_value
    m = metric("c1", "after-tax fall in interest income over revenue", 0.00113, "pct").model_copy(
        update={"snapshot_id": "calc:m1", "source": "calculation: m2 / m1"})

    def shown(text):
        s = text.index("c1")
        a, b, new = _put_value(m, {"c1": m}, text, s, s + 2)
        return text[:a] + new + text[b:]
    assert shown("That takes c1 off the net margin.") == "That takes 0.11 percentage points off the net margin."
    assert shown("It is c1 of revenue.") == "It is 0.11% of revenue."
