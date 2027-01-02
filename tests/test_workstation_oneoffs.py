"""One-off items: found in the filings, listed by a reader, and accounted for by the memo (2027-01-02)."""

from __future__ import annotations

import json
from datetime import date

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from auto_researcher.workstation import Request, Workstation, to_markdown
from auto_researcher.workstation.llm import ScriptedLLM
from auto_researcher.workstation.oneoffs import ItemList, accept, check_accounted, for_writer, windows
from auto_researcher.workstation.repair import apply_repair, repairable
from auto_researcher.workstation.schemas import Document, DraftMemo, MemoRepair, Normalisation, Valuation
from auto_researcher.workstation.tools.filings import YEAR_AGO_SECTION, LakeFilings
from auto_researcher.workstation.tools.fixtures import FixtureContext, FixtureFilings, FixtureMetrics
from auto_researcher.workstation.valuation import value

from test_workstation import (AS_OF, BEAR, CASES, FILING, GOOD, MACRO, MDA, METRICS, NI, NM1, PE, PE1, PLAN, REV, RISKS,
                              VAL_METRICS, _claim, _one_off, codes, draft, metric, para)

YEAR_END = date(2025, 12, 31)                       # of NI, $610M
LAST = NM1.model_copy(update={"as_of": date(2024, 12, 31)})
QUOTE = "we received $184 of refunds in 2025, $100 of them by June, after a loss of $40 in 2024 and $3 of severance"
DOC = Document(doc_id="acme-refunds", ticker="ACME", form="10-K", filed=AS_OF, section="Item 7 MD&A", text=f"In all, {QUOTE}.")
CLAIMS = {"f1": _claim("Refunds.", QUOTE, doc=DOC, cid="f1")}


def item(figure, name="tariff refunds", effect="gain", end=YEAR_END, months=12, claim="f1", **more):
    return {"id": "x", "name": name, "claim_id": claim, "figure": figure, "scale": 1e6, "effect": effect, "basis": "pre_tax",
            "period_end": end.isoformat(), "months": months, **more}


def _accept(*items, metrics=(NI, LAST, REV, METRICS[0])):
    return accept(ItemList.model_validate({"items": items}), CLAIMS, list(metrics))


# -- what code accepts from the reader ------------------------------------------------------------

def test_an_item_is_kept_with_the_window_its_period_touches():
    kept, dropped = _accept(item("184"), item("40", "loss", "charge", date(2024, 12, 31)),
                            item("100", "straddles", end=date(2025, 3, 31), months=6))
    assert dropped == [] and [(o.id, o.amount, o.inside, o.touches, o.optional) for o in kept] == [
        ("i1", 184e6, ["ttm"], [], False), ("i2", 40e6, ["year_ago"], [], False),
        ("i3", 100e6, [], ["ttm", "year_ago"], False)]
    assert for_writer(kept)[2]["window"] == "partly in ttm; partly in year_ago"


def test_an_item_outside_the_evidence_or_the_windows_is_dropped():
    kept, dropped = _accept(item("185"), item("184", claim="f9"), item("184", end=date(2023, 12, 31)),
                            item("184", months=7), item("184"), item("184"))
    assert [o.figure for o in kept] == ["184"] and len(dropped) == 5
    assert "not in claim f1" in dropped[0] and "touch neither window" in dropped[2] and "listed already" in dropped[4]
    # Without the inputs code needs to adjust the year-ago margin, nothing of that year is asked for.
    assert list(windows([NI, LAST])) == ["ttm"] and windows([REV]) == {}
    assert _accept(item("40", end=date(2024, 12, 31)), metrics=(NI, LAST))[0] == []


def test_a_small_item_and_a_quarter_inside_a_longer_period_are_optional():
    half = date(2025, 6, 30)
    kept, _ = _accept(item("3", "severance", "charge"), item("184"), item("100", end=half, months=6),
                      item("100", "another item", end=half, months=6))
    assert [o.optional for o in kept] == [True, False, True, False]
    assert [x.get("optional", False) for x in for_writer(kept)] == [True, False, True, False]


# -- what the memo owes each one -----------------------------------------------------------------------

def _owed(items, **norm):
    memo = DraftMemo.model_validate({**draft(GOOD), **({"normalisation": norm} if norm else {})})
    return check_accounted(memo, items, "t")


def test_every_item_is_taken_out_or_explained():
    items, _ = _accept(item("184"), item("40", "loss", "charge", date(2024, 12, 31)), item("3", "severance", "charge"))
    flags = _owed(items)
    assert [(f.code, f.ref, f.blocking, f.message[:3]) for f in flags] == [
        ("one_off_unaddressed", "normalisation", True, "i1,"), ("one_off_unaddressed", "normalisation", True, "i2,")]
    assert "gain of $184M pre-tax, 12 months to 2025-12-31" in flags[0].message and repairable(flags) == {"normalisation"}
    takes = {**_one_off("o1", 'f1["184"] * 1e6', "gain"), "covers": ["i1"]}
    then = {**_one_off("o2", 'f1["40"] * 1e6', period_end=date(2024, 12, 31)), "covers": ["i2"]}
    assert _owed(items, one_offs=[takes], year_ago=[then]) == []
    assert _owed(items, one_offs=[takes], left_out=[{"item": "i2", "reason": "It recurs every year."}]) == []
    assert len(_owed(items, one_offs=[takes], left_out=[{"item": "i2", "reason": " "}])) == 1


def test_an_item_of_this_year_is_not_settled_by_the_year_ago_margin():
    items, _ = _accept(item("100", end=date(2025, 3, 31), months=6))
    entry = {**_one_off("o1", 'f1["100"] * 1e6', "gain"), "covers": ["i1"]}
    assert len(_owed(items, year_ago=[entry])) == 1 and _owed(items, one_offs=[entry]) == []


def test_a_repair_of_the_one_offs_may_rewrite_the_paragraphs_that_state_them():
    memo = DraftMemo.model_validate(draft([GOOD[0], para("Earnings", "Excluding them, n1.", [], ["n1"])]))
    fix = MemoRepair.model_validate({"fixes": [
        {"ref": r, "paragraph": para("Earnings", "New.", [], ["n1"])} for r in ("p1", "p2")]})
    fixed, refused = apply_repair(memo, fix, {"normalisation"})
    assert [p.text for p in fixed.paragraphs] == [GOOD[0]["text"], "New."] and len(refused) == 1


# -- the workflow -----------------------------------------------------------------------------------------

def _run(items, drafts, repairs=()):
    filing = {"claims": [*FILING["claims"], {"id": "c", "section": "s1", "text": "Refunds were received.",
                                             "evidence": [{"doc_id": DOC.doc_id, "quote": QUOTE}]}]}
    llm = ScriptedLLM({"orchestrator_plan": {**PLAN, "metrics": [*PLAN["metrics"], "net_income_ttm", "pe_ttm"]},
                       "filing_analyst": filing, "bear_analyst": BEAR, "one_off_reader": {"items": items},
                       "orchestrator_draft": drafts, **({"orchestrator_repair": list(repairs)} if repairs else {})})
    ws = Workstation(llm, FixtureFilings([MDA, RISKS], one_off=(DOC,)), FixtureMetrics([*METRICS, NI, PE]),
                     FixtureContext([MACRO]), one_offs=True)
    packet, state = ws.run(Request(ticker="ACME", as_of=AS_OF, question="q"))
    return packet, state, llm


REFUND = item("184", claim="f3")


def test_a_one_off_the_draft_forgot_is_sent_back():
    p = para("Earnings", "Excluding the refunds, net income is n1 and the P/E n2, at an assumed tax rate of n4.", ["f3"],
             ["n1", "n2", "n4"])
    fix = {"normalisation": {"one_offs": [{**_one_off("o1", 'f3["184"] * 1e6', "gain"), "covers": ["i1"]}]}, "added": [p]}
    packet, state, llm = _run([REFUND], [draft(GOOD)], [fix])
    assert codes(packet) == ["one_sided_one_offs"] and packet.left_in == []
    asked = next(c for c in llm.calls if c["role"] == "orchestrator_repair")["inputs"]
    assert asked["problems"][0].startswith("one_off_unaddressed (normalisation): i1, tariff refunds")
    assert DOC.doc_id in state.documents                                   # the passages were given to the analyst
    read = next(c for c in llm.calls if c["role"] == "one_off_reader")["inputs"]
    assert read["windows"] == {"ttm": {"from": "2024-12-31", "to": "2025-12-31"}}
    assert [o.id for o in state.one_off_items] == ["i1"] and state.to_dict()["one_off_items"][0]["amount"] == 184e6


def test_an_item_left_in_is_printed_with_its_reason():
    memo = {**draft(GOOD), "normalisation": {"left_out": [{"item": "i1", "reason": "Refunds come every year."}]}}
    packet, _, _ = _run([REFUND], [memo])
    assert codes(packet) == [] and packet.left_in == [
        "tariff refunds: gain of $184M pre-tax, 12 months to 2025-12-31. Refunds come every year."]
    assert "## One-off items not taken out of earnings" in to_markdown(packet)


def test_an_items_id_may_not_stand_in_the_prose():
    memo = {**draft([{**GOOD[0], "text": GOOD[0]["text"] + " This leaves out i1."}, *GOOD[1:]]),
            "normalisation": {"left_out": [{"item": "i1", "reason": "r"}]}}
    packet, _, _ = _run([REFUND], [memo], [{}, {}])
    assert "pipeline_wording" in codes(packet)


# -- like margins with like multiples --------------------------------------------------------------------

CLEAN = {k: metric(k, k, v, u).model_copy(update={"snapshot_id": "calc:m10"})
         for k, v, u in (("n2", 22.0, "x"), ("n5", 0.14, "pct"), ("n6", 0.135, "pct"), ("n7", 15.4, "x"))}


@pytest.mark.parametrize("margin, pe, has, use", [
    ("n6", "m11 * 0.8", ("n2", "n6"), "n2"), ("n6 * 0.97", "n2 * 0.8", ("n2", "n6"), None),
    ("n5 * 0.9", "m23", ("n2", "n5", "n6", "n7"), "n7"), ("n5 * 0.9", "n7", ("n2", "n5", "n6", "n7"), None),
    ("n6", "m11 * 0.8", ("n6",), None),           # no one-offs in today's earnings: the reported P/E is clean
    ("m21 * 0.9", "m11 * 0.8", ("n2", "n5"), None)])
def test_a_margin_without_one_offs_goes_with_a_multiple_without_them(margin, pe, has, use):
    val = Valuation.model_validate({"reference_pe": "m23", "cases": [CASES[0], {**CASES[1], "net_margin": margin, "pe": pe}]})
    flags = value(val, [*VAL_METRICS, *(CLEAN[k] for k in has)], [], {})[1]
    assert [f.ref for f in flags if f.ref != "valuation"] == (["k2"] if use else [])
    if use:
        assert f"is {use}: use {use}" in flags[0].message


def test_the_year_ago_multiple_without_one_offs():
    from auto_researcher.workstation.normalise import normalise
    norm = Normalisation.model_validate({"year_ago": [
        _one_off("o1", 'f1["40"] * 1e6', basis="after_tax", period_end=date(2024, 12, 31))]})
    got = {m.id: m for m in normalise(norm, [NI, PE, REV, LAST, PE1, METRICS[0]], [], CLAIMS, {DOC.doc_id: DOC}, AS_OF)[0]}
    assert got["n7"].value == pytest.approx(16.0 * 0.13 / got["n6"].value) and got["n7"].value < 16.0   # a loss had raised it
    assert got["n7"].source == "normalisation: m23 * m22 / n6"


# -- where the filings are searched --------------------------------------------------------------------------

def test_one_off_passages_come_from_the_latest_filings_and_last_years_quarter(tmp_path):
    def add(accession, form, filed, period, special):
        filler = "Net sales rose in the quarter on volume and price. " * 120
        body = f"{'Item 7' if form == '10-K' else 'Item 2'} Discussion\n{filler}\n{special}\n{filler}"
        meta = {"accession": accession, "form": form, "filing_date": filed, "period": period, "cik": 1, "company": "ACME CORP",
                "sections": {"7" if form == "10-K" else "I-2": [0, len(body)]}}
        part = tmp_path / f"ym={filed[:7]}"
        part.mkdir(exist_ok=True)
        pq.write_table(pa.Table.from_pylist([{"item_id": accession, "tickers": ["ACME"], "meta": json.dumps(meta),
                                              "body_text": body, "title": "t"}]), part / f"{accession}.parquet")

    add("q1-old", "10-Q", "2025-05-02", "20250331", "A loss on investments of $523 million lowered net income.")
    add("q2-old", "10-Q", "2025-08-01", "20250630", "An impairment of $9 million was recorded.")
    add("k", "10-K", "2026-02-20", "20251231", "We received refunds of $184 million.")
    add("q1", "10-Q", "2026-05-01", "20260329", "A litigation charge of $77 million was recorded.")
    tool = LakeFilings(tmp_path)
    got = tool.one_offs("ACME", date(2026, 5, 15))
    assert list(dict.fromkeys(d.doc_id.split("#")[0] for d in got)) == ["10-K:k", "10-Q:q1", "10-Q:q1-old"]
    assert "$523 million" in got[-1].text and got[-1].section == YEAR_AGO_SECTION and got[-1].filed == date(2025, 5, 2)
    assert {d.doc_id.split("#")[0] for d in tool.documents("ACME", date(2026, 5, 15))} == {"10-K:k", "10-Q:q1"}
    # When the 10-K is the latest filing its prior-year columns cover the window.
    assert {d.doc_id.split("#")[0] for d in tool.one_offs("ACME", date(2026, 3, 1))} == {"10-K:k"}


def test_an_amount_the_sentence_needs_prints_without_brackets():
    from auto_researcher.workstation.packet import print_values
    gain = metric("c1", "gain", 207e6, "usd").model_copy(update={"snapshot_id": "calc:m1"})

    def shown(text):
        memo = DraftMemo.model_validate(draft([para("s", text, [], ["c1"])]))
        return print_values(memo, Request(ticker="ACME", as_of=AS_OF, question="q"), {}, [gain], []).paragraphs[0].text

    assert shown("The quarter carried (c1).") == "The quarter carried $207M."            # "($207M)" read as a loss
    assert shown("It leaves net debt (c1), by our count.") == "It leaves net debt $207M, by our count."
    assert shown("The gain to June (c1) recurs.") == "The gain to June ($207M) recurs."  # a gloss stays one
