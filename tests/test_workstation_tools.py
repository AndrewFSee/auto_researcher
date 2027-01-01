"""Tests for the workstation's real tools on small synthetic copies of their data sources
(sentiq's lake, TickerLake, market-compass) and for the Claude client with a fake API."""

from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from auto_researcher.workstation.claude import PREAMBLE, ClaudeLLM, LLMError, render_inputs, strict_schema
from auto_researcher.workstation.schemas import DraftMemo, Plan, ResearchNotes
from auto_researcher.workstation.tools.filings import LakeFilings, note_parts, passages, rest, spans, unlocated, with_lead
from auto_researcher.workstation.tools.notes import locate_notes
from auto_researcher.workstation.tools.sections import locate
from auto_researcher.workstation.tools.hub import HubContext
from auto_researcher.workstation.tools.market import TickerLakeMetrics


# -- Claude client ------------------------------------------------------------------------

def _no_refs_and_closed(node):
    if isinstance(node, dict):
        assert "$ref" not in node and "default" not in node
        if node.get("type") == "object":
            assert node["additionalProperties"] is False and set(node["required"]) == set(node["properties"])
        for v in node.values():
            _no_refs_and_closed(v)
    elif isinstance(node, list):
        for v in node:
            _no_refs_and_closed(v)


@pytest.mark.parametrize("model", [Plan, ResearchNotes, DraftMemo])
def test_strict_schema_inlines_references_and_closes_objects(model):
    s = strict_schema(model)
    _no_refs_and_closed(s)
    assert "$defs" not in s
    assert set(s["properties"]) == set(model.model_fields)  # field names (even "title") survive
    if model is Plan:
        assert set(s["properties"]["sections"]["items"]["properties"]) == {"id", "title", "questions"}


def test_documents_are_tagged_as_data():
    text = render_inputs({"request": {"ticker": "ACME"}, "documents": [
        {"doc_id": "d1", "form": "10-K", "filed": "2026-02-20", "section": "Item 1A", "text": "Risk text."}]})
    assert '<document doc_id="d1" form="10-K" filed="2026-02-20" section="Item 1A">\nRisk text.\n</document>' in text
    assert text.index("Inputs (JSON)") < text.index("<document")


class _FakeStream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.msg


class _FakeClient:
    def __init__(self, replies):
        self.replies, self.params = list(replies), []
        self.messages = SimpleNamespace(stream=self._stream)

    def _stream(self, **params):
        self.params.append(params)
        text, stop = self.replies.pop(0)
        usage = SimpleNamespace(input_tokens=1000, cache_creation_input_tokens=0, cache_read_input_tokens=0,
                                output_tokens=500)
        return _FakeStream(SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop,
                                           usage=usage, model=params["model"]))


def test_claude_client_routes_roles_validates_and_costs():
    plan = {"sections": [{"id": "s1", "title": "Leverage", "questions": ["Debt?"]}], "metrics": ["net_debt"],
            "context": []}
    client = _FakeClient([(json.dumps(plan), "end_turn"), ("{}", "max_tokens")])
    llm = ClaudeLLM(client)
    got = llm.complete_json(role="orchestrator_plan", task="Plan it.", inputs={"x": 1}, schema=Plan)
    assert got.sections[0].title == "Leverage"
    p = client.params[0]
    assert p["model"] == "claude-opus-5-5" and p["thinking"] == {"type": "adaptive"}
    assert p["system"][0]["text"].startswith(PREAMBLE) and p["system"][0]["text"].endswith("Plan it.")
    assert p["output_config"]["format"]["schema"] == strict_schema(Plan)
    assert llm.calls[0]["cost"] == pytest.approx((1000 * 4 + 500 * 20) / 1e6)
    with pytest.raises(LLMError):
        llm.complete_json(role="filing_analyst", task="t", inputs={}, schema=ResearchNotes)
    assert client.params[1]["model"] == "claude-sonnet-5-5"
    assert p["max_tokens"] == 32000 and llm.params("orchestrator_draft", "t", {}, Plan)["max_tokens"] == 64000
    cheap = ClaudeLLM(client, models={"orchestrator_draft": "claude-sonnet-5-5"}, efforts={"orchestrator_draft": "medium"})
    assert cheap.params("orchestrator_plan", "t", {}, Plan) == llm.params("orchestrator_plan", "t", {}, Plan)
    d = cheap.params("orchestrator_draft", "t", {}, Plan)
    assert d["model"] == "claude-sonnet-5-5" and d["output_config"]["effort"] == "medium"
    assert llm.training_cutoff == date(2026, 7, 1)
    assert llm.verifier_cutoff == date(2026, 11, 1)   # Opus 5.6, kept apart


# -- filings ------------------------------------------------------------------------------

def test_passages_cut_at_lines_and_keep_all_text():
    text = "\n".join(f"Line {i} " + "word " * 40 for i in range(60))
    ps = passages(text, size=1000)
    assert all(len(p) <= 1000 for p in ps) and len(ps) > 10
    assert " ".join(ps) == " ".join(text.split())


def test_a_passage_opens_with_the_end_of_the_one_before():
    # The cut fell after "Fiscal 2025", and four MCK memos dated the charge to fiscal 2026.
    parts = ["Long text about something else. " * 20 + "See Financial Note 3. Fiscal 2025 \u2022", "SDG&A includes charges of $667 million."]
    first, second = with_lead(parts)
    assert first == parts[0]
    assert second.endswith("Fiscal 2025 \u2022 SDG&A includes charges of $667 million.")
    assert second.startswith("Long text") and 300 <= len(second) - 1 - len(parts[1]) <= 340   # whole sentences
    assert with_lead(["Short heading", "Text."]) == ["Short heading", "Short heading Text."]
    assert with_lead([]) == []
    # Philip Morris: the repeat opened at "in India", so a quote that did had lost its period.
    long = "During the six months ended June 30, 2025 and 2026, we recorded fair value adjustments " + "for our investments " * 18
    assert with_lead(["Rates rose. " * 90 + long, "in India of $410 million."])[1].startswith("During the six months")


MDA_TITLE = "Management\u2019s Discussion and Analysis of Financial Condition and Results of Operations"


def _located(form, text):
    return {k: text[a:b] for k, (a, b) in locate(form, text).items()}


def test_a_section_runs_through_its_page_headers_and_links_to_the_next_item():
    toc = f"Item 1A.\nRisk Factors\n9\nItem 7.\n{MDA_TITLE}\n20\nItem 7A.\nQuantitative and Qualitative Disclosures\n30\n"
    risk = "PART I\nITEM 1A. RISK FACTORS\nPrices may fall. " + "We face rivals. " * 9 + "\n12\nPART I\nITEM 1A. RISK FACTORS\nMore.\n"
    mda = (f"Item 7. {MDA_TITLE}\nSales rose. See the risks set forth under \u201c\nItem 1A. Risk Factors\n.\u201d and\n"
           "Item 8. Financial Statements and Supplementary Data\nof this report. Margins rose on price.\n"
           "ITEM 7 |\nBusiness Segment Operations\nBoth segments grew.\n")
    text = toc + risk + "Item 1B. Unresolved Staff Comments\nNone.\n" + mda + "Item 7A. Quantitative and Qualitat\nive Disclosures\n" + "Rates may rise. " * 9
    got = _located("10-K", text)
    assert "PART I\n" + got["1A"] == risk and got["7"] == mda and got["7A"].startswith("Item 7A. Quantitative and Qualitat")


def test_titles_are_found_split_by_the_text_and_in_either_order():
    k = ("Items 1 and 2. Business and Properties\nWe drill.\nItem 1A. Ri\nsk Factors\nOil may fall.\n"
         "Item 7. Management\n\u2019\ns Discussion and Analysis of Results of Operations and Financial Condition\nOutput rose.\n"
         "Item 8. Financial Statements\n")
    got = _located("10-K", k)
    assert "We drill" in got["1"] and "Oil may fall" in got["1A"] and got["7"].endswith("Output rose.\n")
    q = f"Item 2. {MDA_TITLE}\nSales rose.\nItem 3. Quantitative\nPART II\nItem 2. Unregistered Sales of Equity\n" + "Bought. " * 50
    assert _located("10-Q", q)["I-2"].endswith("Sales rose.\n")


def test_the_longer_span_is_used_and_an_unlocated_mdna_leaves_the_rest_to_search():
    mda = f"Item 7. {MDA_TITLE}\n" + "Sales increased primarily due to price. " * 300 + "\n"
    text = "Cover.\n" + mda + "Item 8. Financial Statements\nNotes."
    assert spans("10-K", text, {"7": [len(text) - 30, len(text)]})["7"] == (7, 7 + len(mda))
    assert spans("10-K", text, {"7": [9, 7 + len(mda)]})["7"] == (9, 7 + len(mda))     # sentiq's, where it is as long
    assert unlocated("10-K", {"1A": (0, 20_000), "7": (0, 12_000)}) == []
    assert unlocated("10-K", {"1A": (0, 20_000), "7": (0, 300)}) == ["7"]
    assert rest("aaaBBBccc", {"7": (3, 6)}) == "aaa\nccc"


def _lake(tmp_path):
    rows = []

    def add(ym, accession, form, filed, body, sections, ticker="ACME"):
        meta = {"accession": accession, "form": form, "filing_date": filed, "cik": 1, "company": "ACME CORP",
                "sections": sections}
        rows.append({"ym": ym, "item_id": accession, "tickers": [ticker], "meta": json.dumps(meta), "body_text": body,
                     "title": f"ACME {form}"})

    risk_old = "Item 1A Risk Factors\n" + "Our old risk is weather. " * 100
    add("2025-02", "old-10k", "10-K", "2025-02-20", risk_old, {"1A": [0, len(risk_old)]})
    mda = "Item 7 MD&A\n" + "Liquidity and capital resources are ample. " * 80
    risk = "Item 1A\n" + "Our largest customer accounted for 18% of net sales. " * 60
    add("2026-02", "new-10k", "10-K", "2026-02-20", risk + mda, {"1A": [0, len(risk)], "7": [len(risk), len(risk + mda)]})
    q = "Item 2 Discussion\n" + "Net sales rose in the quarter on volume. " * 60
    add("2026-05", "q1", "10-Q", "2026-05-01", q, {"I-2": [0, len(q)]})
    add("2026-05", "q-late", "10-Q", "2026-05-30", q, {"I-2": [0, len(q)]})
    add("2026-05", "other", "10-K", "2026-05-02", risk, {"1A": [0, len(risk)]}, ticker="OTHER")
    for ym in sorted({r["ym"] for r in rows}):
        part = tmp_path / f"ym={ym}"
        part.mkdir()
        pq.write_table(pa.Table.from_pylist([{k: v for k, v in r.items() if k != "ym"} for r in rows if r["ym"] == ym]),
                       part / "part-0.parquet")
    return tmp_path


def test_lake_filings_reads_the_latest_10k_and_later_10qs_only(tmp_path):
    tool = LakeFilings(_lake(tmp_path))
    docs = tool.documents("ACME", date(2026, 5, 15))
    assert {d.doc_id.split("#")[0] for d in docs} == {"10-K:new-10k", "10-Q:q1"}
    assert {d.section for d in docs} == {"Item 1A Risk Factors", "Item 7 MD&A", "Part I Item 2 MD&A"}
    hits = tool.search("ACME", "largest customer percent of net sales", date(2026, 5, 15), k=2)
    assert hits and all("largest customer" in d.text for d in hits)
    assert tool.documents("ACME", date(2024, 12, 31)) == []


def test_a_filing_without_its_mdna_is_named(tmp_path):
    tool = LakeFilings(tmp_path)
    risk = "Prices may fall. " * 900
    pointer = "Item 7. MD&A\nSee our Annual Report, Exhibit 13.\n"
    row = {"form": "10-K", "accession": "a", "filing_date": "2026-02-20", "sections": {"1A": [0, len(risk)]}}
    tool.filings = lambda ticker, as_of: [{**row, "text": risk + pointer}]
    assert "10-K filed 2026-02-20 does not contain its MD&A" in tool.gaps("ACME", date(2026, 5, 1))[0]
    assert [d.section for d in tool.documents("ACME", date(2026, 5, 1))][-1] is None   # the rest is searched
    explained = "Sales increased 4% primarily due to price. " * 9
    tool.filings = lambda ticker, as_of: [{**row, "text": risk + explained}]
    assert not any("MD&A" in g for g in tool.gaps("ACME", date(2026, 5, 1)))   # it is there, under no heading we know


NOTE_TITLES = ["Accounting Policies", "Earnings Per Share", "Investments", "Debt", "Income Taxes", "Revenue", "Leases",
               "Contingencies", "Segment Information"]


def _noted(head, filler="The amounts are in millions and the periods are as shown. " * 12):
    """A 10-Q with notes headed by ``head(number, title)``, and an MD&A with a numbered list."""
    toc = "".join(f"{head(n, t)}\n{n + 5}\n" for n, t in enumerate(NOTE_TITLES, 1))
    body = "".join(f"{head(n, t)}\n{filler}See Note 4 for more.\n(2) Includes tax credits.\n" for n, t in enumerate(NOTE_TITLES, 1))
    mda = f"Item 2. {MDA_TITLE}\n" + "".join(f"{n}. Revenue and debt rose.\n{filler}\n" for n in range(1, 12))
    return toc + "Balance sheet\n" + body, mda


@pytest.mark.parametrize("head", [
    lambda n, t: f"NOTE {n} \u2014 {t.upper()}", lambda n, t: f"Note {n} \u2013\n{t}", lambda n, t: f"{n}.\n{t.upper()}",
    lambda n, t: f"{'ABCDEFGHI'[n - 1]}.\n{t.upper()}", lambda n, t: f"({'ABCDEFGHI'[n - 1]}) {t}", lambda n, t: f"{n} {t}"])
def test_notes_are_found_by_their_numbering_however_they_are_headed(head):
    notes, mda = _noted(head)
    text = notes + mda
    found = locate_notes("10-Q", text, [(len(notes), len(text))])
    assert [t.split(" ", 2)[2].lower() for t, _, _ in found] == [t.lower() for t in NOTE_TITLES]
    assert found[0][1] > text.index("Balance sheet") and found[-1][2] == len(notes)     # not the contents, nor the MD&A
    assert all(a[2] == b[1] for a, b in zip(found, found[1:]))


def test_a_list_in_the_mdna_is_not_the_notes_and_missing_notes_are_told_from_unnumbered_ones():
    _, mda = _noted(lambda n, t: f"{n}. {t}")
    assert locate_notes("10-K", mda) != [] and note_parts("10-K", "Cover.\n", {}) == []
    plain = "Income taxes\nUnrecognized tax benefits were $5 million.\n"      # McDonald's numbers none
    assert note_parts("10-K", plain, {}) == [("notes", None, plain)]


def test_notes_come_from_the_10k_and_the_latest_10q_and_their_absence_is_named(tmp_path):
    tool = LakeFilings(tmp_path)
    notes, mda = _noted(lambda n, t: f"Note {n}. {t}")
    lease = notes.replace("Note 7. Leases\nThe", "Note 7. Leases\nLeases not yet commenced were $ 364.6 billion. The")
    sec = {"I-2": [len(lease), len(lease + mda)]}
    rows = [{"form": "10-K", "accession": "k", "filing_date": "2026-02-20", "sections": {}, "text": "See Exhibit 13.\n"},
            {"form": "10-Q", "accession": "q1", "filing_date": "2026-05-01", "sections": sec, "text": lease + mda},
            {"form": "10-Q", "accession": "q2", "filing_date": "2026-08-01", "sections": sec, "text": lease + mda}]
    tool.filings = lambda ticker, as_of: rows
    got = tool.notes("ACME", "leases not yet commenced", date(2026, 9, 1), k=1)
    assert [(d.doc_id, d.section) for d in got] == [("10-Q:q2#n7.1", "Note 7 Leases")] and "$ 364.6 billion" in got[0].text
    assert any("10-K filed 2026-02-20 does not contain the notes" in g for g in tool.gaps("ACME", date(2026, 9, 1)))
    assert not any("10-Q" in g and "the notes" in g for g in tool.gaps("ACME", date(2026, 9, 1)))


# -- TickerLake metrics ---------------------------------------------------------------------

def _facts():
    rows = []

    def fact(concept, value, end, filed, start=None, taxonomy="us-gaap", unit="USD", form="10-K"):
        rows.append({"cik": "1", "symbol": "ACME", "taxonomy": taxonomy, "concept": concept, "unit": unit,
                     "value": value, "start_date": start, "end_date": end, "fiscal_year": 0.0, "fiscal_period": "FY",
                     "form_type": form, "filed_date": filed, "accession_number": f"a-{filed}", "frame": None,
                     "source": "sec_edgar"})

    for year, filed, scale in ((2024, "2025-02-20", 1.0), (2025, "2026-02-20", 1.1)):
        s, e = f"{year}-01-01", f"{year}-12-31"
        fact("Revenues", 1000e6 * scale, e, filed, s)
        fact("NetIncomeLoss", 100e6 * scale, e, filed, s)
        fact("NetCashProvidedByUsedInOperatingActivities", 80e6 * scale, e, filed, s)
        fact("OperatingIncomeLoss", 150e6 * scale, e, filed, s)
        fact("DepreciationDepletionAndAmortization", 50e6 * scale, e, filed, s)
        fact("Assets", 2000e6 * scale, e, filed)
        fact("LongTermDebtNoncurrent", 400e6 * scale, e, filed)
        fact("DebtCurrent", 100e6 * scale, e, filed)
        fact("CashAndCashEquivalentsAtCarryingValue", 100e6 * scale, e, filed)
        fact("EntityCommonStockSharesOutstanding", 10e6, e, filed, taxonomy="dei", unit="shares")
    return pd.DataFrame(rows)


def _tickerlake(tmp_path):
    (tmp_path / "filings_facts").mkdir()
    _facts().to_parquet(tmp_path / "filings_facts" / "sym_ACME.parquet")
    days = pd.bdate_range("2025-01-01", "2026-03-31")
    rng = np.random.default_rng(1)
    m = rng.normal(0.0004, 0.01, len(days))
    spy = 100 * np.cumprod(1 + m)
    acme = 50 * np.cumprod(1 + 2 * m)
    frame = pd.concat([pd.DataFrame({"symbol": s, "date": days.strftime("%Y-%m-%d"), "close": p, "adj_close": p})
                       for s, p in (("SPY", spy), ("ACME", acme))])
    frame["y"], frame["m"] = pd.to_datetime(frame["date"]).dt.year, pd.to_datetime(frame["date"]).dt.month
    for (y, mo), g in frame.groupby(["y", "m"]):
        d = tmp_path / "ohlcv" / f"year={y}" / f"month={mo:02d}"
        d.mkdir(parents=True)
        g.drop(columns=["y", "m"]).to_parquet(d / "part.parquet", index=False)
    return tmp_path


def test_metrics_use_only_filed_data_and_compute_from_code(tmp_path):
    tool = TickerLakeMetrics(_tickerlake(tmp_path))
    before = tool.compute("ACME", date(2026, 1, 15))   # FY2025 10-K not yet filed; FY2024 is 380 days old
    after = tool.compute("ACME", date(2026, 3, 31))
    assert before["revenue_ttm"][0] == 1000e6 and before["revenue_ttm"][2] == date(2025, 2, 20)
    assert after["revenue_ttm"][0] == pytest.approx(1100e6) and after["revenue_ttm"][1] == date(2025, 12, 31)
    assert after["revenue_growth"][0] == pytest.approx(0.10)
    assert after["net_debt_to_ebitda"][0] == pytest.approx((550e6 - 110e6) / 220e6)
    assert after["cfo_to_net_income"][0] == pytest.approx(0.8)
    assert after["beta_252d"][0] == pytest.approx(2.0, abs=0.02)
    assert after["market_cap"][0] == pytest.approx(after["price"][0] * 10e6)
    # Short-term borrowings count on top of current long-term debt when DebtCurrent is not tagged.
    facts = _facts()
    facts = facts[facts["concept"] != "DebtCurrent"]
    extra = facts[facts["concept"] == "LongTermDebtNoncurrent"].assign(concept="LongTermDebtCurrent", value=30e6)
    stb = extra.assign(concept="ShortTermBorrowings", value=70e6)
    pd.concat([facts, extra, stb]).to_parquet(tmp_path / "filings_facts" / "sym_ACME.parquet")
    assert TickerLakeMetrics(tmp_path).compute("ACME", date(2026, 3, 31))["total_debt"][0] == pytest.approx(440e6 + 100e6)
    got = tool.metrics("ACME", ["revenue_growth", "gross_margin", "not_a_metric"], date(2026, 3, 31))
    assert [(m.name, m.value is None) for m in got] == [("revenue_growth", False), ("gross_margin", True),
                                                        ("gross_margin_1y_ago", True)]
    assert got[0].available_date == date(2026, 2, 20) and got[0].max_age_days == 200
    assert got[0].definition.startswith("TTM revenue vs the TTM a year earlier")


def test_ratios_take_all_their_inputs_from_one_period(tmp_path, monkeypatch):
    # Stock comp and D&A are tagged only for FY2024: SBC/revenue and EBITDA use FY2024
    # throughout instead of putting FY2024 figures with FY2025 ones.
    from auto_researcher.workstation.tools import market
    monkeypatch.setattr(market, "MAX_PERIOD_AGE", 500)
    facts = _facts()
    facts = facts[~((facts["concept"] == "DepreciationDepletionAndAmortization") & (facts["end_date"] == "2025-12-31"))]
    sbc = facts[(facts["concept"] == "Revenues") & (facts["end_date"] == "2024-12-31")].assign(
        concept="ShareBasedCompensation", value=20e6)
    _tickerlake(tmp_path)
    pd.concat([facts, sbc]).to_parquet(tmp_path / "filings_facts" / "sym_ACME.parquet")
    got = TickerLakeMetrics(tmp_path).compute("ACME", date(2026, 3, 31))
    assert got["sbc_to_revenue"][0] == pytest.approx(20e6 / 1000e6) and got["sbc_to_revenue"][1] == date(2024, 12, 31)
    assert got["ebitda_ttm"][0] == pytest.approx(150e6 + 50e6) and got["ebitda_ttm"][1] == date(2024, 12, 31)
    assert got["operating_margin"][1] == date(2025, 12, 31)   # its own inputs are both FY2025


def test_a_margins_year_ago_value_is_the_same_window_a_year_earlier(tmp_path, monkeypatch):
    # FY2025 operating income is missing, so the current operating margin is FY2024's. Its
    # year-ago value is FY2023's, not whatever was public a year before the as-of date
    # (FY2024 again, the same window).
    from auto_researcher.workstation.tools import market
    monkeypatch.setattr(market, "MAX_PERIOD_AGE", 500)
    facts = _facts()
    facts = facts[~((facts["concept"] == "OperatingIncomeLoss") & (facts["end_date"] == "2025-12-31"))]
    fy23 = facts[facts["end_date"] == "2024-12-31"].assign(start_date="2023-01-01", end_date="2023-12-31",
                                                           filed_date="2024-02-20", accession_number="a-2024-02-20")
    fy23.loc[fy23["concept"] == "Revenues", "value"] = 900e6
    fy23.loc[fy23["concept"] == "OperatingIncomeLoss", "value"] = 120e6
    _tickerlake(tmp_path)
    pd.concat([facts, fy23]).to_parquet(tmp_path / "filings_facts" / "sym_ACME.parquet")
    got = {m.name: m for m in TickerLakeMetrics(tmp_path).metrics("ACME", ["operating_margin"], date(2026, 3, 31))}
    assert got["operating_margin"].as_of == date(2024, 12, 31)
    assert got["operating_margin_1y_ago"].as_of == date(2023, 12, 31)
    assert got["operating_margin_1y_ago"].value == pytest.approx(120e6 / 900e6)
    assert "same window one year before" in got["operating_margin_1y_ago"].definition


def test_margins_and_multiples_come_with_their_values_a_year_earlier(tmp_path):
    from auto_researcher.workstation.gates import check_inputs
    tool = TickerLakeMetrics(_tickerlake(tmp_path))
    as_of = date(2026, 3, 31)
    got = {m.name: m for m in tool.metrics("ACME", ["operating_margin", "pe_ttm", "revenue_ttm"], as_of)}
    assert set(got) == {"operating_margin", "pe_ttm", "revenue_ttm", "operating_margin_1y_ago", "pe_ttm_1y_ago",
                        "net_income_ttm"}
    # P/E brings its denominator, for the normaliser (it is not offered to the plan).
    now = tool.compute("ACME", as_of)
    assert got["pe_ttm"].value == pytest.approx(now["market_cap"][0] / got["net_income_ttm"].value)
    assert "net_income_ttm" not in tool.available()
    then = tool.compute("ACME", date(2025, 3, 31))
    assert got["pe_ttm_1y_ago"].value == pytest.approx(then["pe_ttm"][0])
    assert got["operating_margin_1y_ago"].value == pytest.approx(0.15) and got["operating_margin"].value == pytest.approx(0.15)
    assert got["operating_margin_1y_ago"].available_date == date(2025, 2, 20)
    assert "a year before the as-of date" in got["pe_ttm_1y_ago"].definition
    assert "lowers P/E" in got["pe_ttm"].definition
    assert got["pe_ttm"].period.startswith("price 2026-03-31, fundamentals to 2025-12-31")
    assert sorted(m.id for m in got.values()) == ["m1", "m2", "m3", "m4", "m5", "m6"]
    assert check_inputs(list(got.values()), [], as_of) == []   # a year old by design, not stale


# -- market-compass context ------------------------------------------------------------------

def _hub(tmp_path):
    (tmp_path / "macro").mkdir()
    pd.DataFrame({"p_recession": [0.1, 0.2, 0.3]},
                 index=pd.to_datetime(["2026-01-31", "2026-02-28", "2026-03-31"])).to_parquet(
        tmp_path / "macro" / "walk_forward.parquet")
    (tmp_path / "macro" / "summary.json").write_text(json.dumps({
        "run_at": "2026-04-20T18:00:00", "nowcast": {"recession_probability": 0.35,
                                                     "signal_as_of": {"ensemble": "2026-03-31"}}}))
    (tmp_path / "style").mkdir()
    pd.DataFrame({"date": pd.to_datetime(["2026-02-27", "2026-03-31"]), "symbol": "ACME", "value": [0.5, 0.7],
                  "growth": [-0.1, -0.2]}).to_parquet(tmp_path / "style" / "stock_history.parquet")
    (tmp_path / "style" / "summary.json").write_text(json.dumps({"backtest": {
        "start": "2012-12-31", "end": "2026-03-31",
        "stock": {"value": {"1m": {"mean": 0.004, "t": 0.24, "n": 166}}, "growth": {"1m": {"mean": 0.004, "t": 0.39,
                                                                                           "n": 166}}}}}))
    return tmp_path


def test_hub_context_uses_history_with_lags_and_refuses_old_snapshots(tmp_path):
    hub = HubContext(_hub(tmp_path))
    today = {c.name: c for c in hub.context("ACME", ["recession_probability", "value_score"], date(2026, 4, 21))}
    assert today["recession_probability"].value == 0.35 and today["recession_probability"].as_of == date(2026, 3, 31)
    assert "AUC 0.936" in today["recession_probability"].track_record
    assert today["value_score"].value == 0.7 and "t 0.24" in today["value_score"].track_record
    assert "not a forecast for the memo's horizon" in today["recession_probability"].definition
    assert today["value_score"].definition.startswith("TickerLake style: value score")
    # An earlier date gets the walk-forward history, lagged for publication, not today's nowcast.
    past = {c.name: c for c in hub.context("ACME", ["recession_probability", "value_score"], date(2026, 3, 20))}
    assert past["recession_probability"].value == 0.1 and past["recession_probability"].as_of == date(2026, 1, 31)
    assert past["value_score"].value == 0.5
    assert hub.context("ACME", ["p_up_21d", "eps_revisions_30d"], date(2026, 4, 21)) == []  # no snapshots here


def test_share_counts_are_put_on_the_split_basis_of_the_prices(tmp_path):
    root = _tickerlake(tmp_path)
    # A 2-for-1 split on 2025-06-02: the stored closes are already adjusted for it; the FY2024
    # 10-K (filed before it) reports 10M shares, the FY2025 10-K (filed after) 20M.
    for part in (root / "ohlcv").rglob("*.parquet"):
        g = pd.read_parquet(part)
        g["stock_splits"] = np.where(g["date"] == "2025-06-02", 2.0, 0.0)
        g.to_parquet(part, index=False)
    facts = _facts()
    cover = facts["concept"] == "EntityCommonStockSharesOutstanding"
    facts.loc[cover & (facts["filed_date"] == "2026-02-20"), "value"] = 20e6
    diluted = facts[cover].assign(concept="WeightedAverageNumberOfDilutedSharesOutstanding", taxonomy="us-gaap",
                                  start_date=lambda d: d["end_date"].str[:4] + "-01-01")
    pd.concat([facts, diluted]).to_parquet(root / "filings_facts" / "sym_ACME.parquet")
    tool = TickerLakeMetrics(root)
    now, then = tool.compute("ACME", date(2026, 3, 31)), tool.compute("ACME", date(2025, 3, 31))
    assert now["market_cap"][0] == pytest.approx(now["price"][0] * 20e6)
    assert then["market_cap"][0] == pytest.approx(then["price"][0] * 20e6)   # 10M before the split = 20M now
    assert now["share_count_change_1y"][0] == pytest.approx(0.0)              # not +100%


def test_revenue_is_the_whole_companys_however_the_filing_tags_it(tmp_path):
    from auto_researcher.workstation.tools.market import REVENUE_NOTES
    _tickerlake(tmp_path)
    base = _facts()
    rev = base["concept"] == "Revenues"
    contract, bank = "RevenueFromContractWithCustomerExcludingAssessedTax", ("InterestIncomeExpenseNet", "NoninterestIncome")

    def flow(concept, value, start="2025-01-01", end="2025-12-31", filed="2026-02-20"):
        return base[rev & (base["end_date"] == "2025-12-31")].assign(
            concept=concept, value=value * 1e6, start_date=start, end_date=end, filed_date=filed)

    def revenue(*facts, as_of=date(2026, 3, 31), **tags):
        """TTM revenue (in millions) and the note on it, with these revenue tags only."""
        pd.concat([base[~rev], *(flow(c, v) for c, v in tags.items()), *facts]).to_parquet(
            tmp_path / "filings_facts" / "sym_ACME.parquet")
        m = {x.name: x for x in TickerLakeMetrics(tmp_path).metrics("ACME", ["revenue_ttm", "net_margin"], as_of)}
        notes = [next((k for k, n in REVENUE_NOTES.items() if n in m[x].definition), None) for x in ("revenue_ttm", "net_margin")]
        assert notes[0] == notes[1]
        return None if m["revenue_ttm"].value is None else round(m["revenue_ttm"].value / 1e6), notes[0]

    nii, other = bank
    # MTB tags only its fees as contract revenue; FITB tags no revenue; AXP tags revenue net of interest.
    assert revenue(**{contract: 170, nii: 708, other: 288}) == (996, "bank")
    assert revenue(**{nii: 720, other: 354, "OperatingLeaseLeaseIncome": 8}) == (1074, "bank")
    assert revenue(**{contract: 431, "RevenuesNetOfInterestExpense": 760, nii: 184, other: 576}) == (760, None)
    # A tagged total stands (RJF: gross of interest), unless it is a small part of the bank's (ZION).
    assert revenue(Revenues=1699, **{nii: 223, other: 1302}) == (1699, None)
    assert revenue(Revenues=69, **{nii: 269, other: 104}) == (373, "bank")
    # CPT: rent, not fees. Lease income alone, or smaller than the contract revenue, is no total.
    assert revenue(**{contract: 1, "OperatingLeaseLeaseIncome": 157}) == (157, "rent")
    assert revenue(**{contract: 900, "OperatingLeaseLeaseIncome": 20}) == (900, None)
    assert revenue(OperatingLeaseLeaseIncome=20) == (None, None)
    # Utilities: NEE's total stands beside a larger contract figure, LNT's tag is a small part.
    assert revenue(**{contract: 2300, "RegulatedAndUnregulatedOperatingRevenue": 2096}) == (2096, None)
    assert revenue(**{contract: 398, "RegulatedAndUnregulatedOperatingRevenue": 8}) == (398, None)
    assert revenue(RegulatedAndUnregulatedOperatingRevenue=1581) == (1581, None)

    # NTAP: a newly used, smaller "Revenues" beside the contract tag made a TTM of two concepts.
    q = ("2026-01-01", "2026-03-31", "2026-05-01")
    year_ago = flow(contract, 156, "2025-01-01", "2025-03-31", "2025-05-01")
    old = flow(contract, 657, "2024-01-01", "2024-12-31", "2025-02-20")
    mixed = [old, year_ago, flow(contract, 692), flow("Revenues", 624), flow(contract, 203, *q), flow("Revenues", 182, *q),
             flow("Revenues", 140, "2025-01-01", "2025-03-31", "2026-05-01")]
    assert revenue(*mixed, as_of=date(2026, 5, 15)) == (692 + 203 - 156, None)


def test_ebitda_counts_amortisation_however_the_filing_tags_it(tmp_path):
    from auto_researcher.workstation.tools.market import DEPRECIATION_ONLY, depreciation_and_amortization
    _tickerlake(tmp_path)
    base = _facts()
    da = base["concept"] == "DepreciationDepletionAndAmortization"   # FY2025: 55

    def ebitda(**tags):
        """FY2025 EBITDA over operating income of 165, with these tags (in millions)."""
        extra = [base[da & (base["end_date"] == "2025-12-31")].assign(concept=c, value=v * 1e6) for c, v in tags.items()]
        pd.concat([base[~da], *extra]).to_parquet(tmp_path / "filings_facts" / "sym_ACME.parquet")
        m = {x.name: x for x in TickerLakeMetrics(tmp_path).metrics("ACME", ["ebitda_ttm", "ev_to_ebitda"], date(2026, 3, 31))}
        assert (DEPRECIATION_ONLY in m["ebitda_ttm"].definition) == (DEPRECIATION_ONLY in m["ev_to_ebitda"].definition)
        return round(m["ebitda_ttm"].value / 1e6 - 165), DEPRECIATION_ONLY in m["ebitda_ttm"].definition

    # INTU: no total, and the cash-flow add-back covers more than intangibles.
    assert ebitda(Depreciation=187, AdjustmentForAmortization=659, AmortizationOfIntangibleAssets=485) == (846, False)
    # MCK: the first total covers less than the second.
    assert ebitda(DepreciationDepletionAndAmortization=287, DepreciationAndAmortization=729, Depreciation=256,
                  AdjustmentForAmortization=473) == (729, False)
    # SYK: the total holds more than the two parts; NDSN: the "total" is the amortisation alone.
    assert ebitda(DepreciationDepletionAndAmortization=1570, Depreciation=461, AdjustmentForAmortization=732) == (1570, False)
    assert ebitda(DepreciationDepletionAndAmortization=77, Depreciation=68, AdjustmentForAmortization=77) == (145, False)
    # Depreciation alone is used, and the metric says so.
    assert ebitda(Depreciation=317) == (317, True)

    # A later period read from fewer tags falls back to the fuller one; a fall in the same tag stands.
    def flow(concept, value, year):
        return base[da & (base["end_date"] == "2025-12-31")].assign(
            concept=concept, value=value, start_date=f"{year}-01-01", end_date=f"{year}-12-31", filed_date=f"{year + 1}-02-20")
    full = [flow("Depreciation", 100.0, 2024), flow("AdjustmentForAmortization", 300.0, 2024)]
    thin, _ = depreciation_and_amortization(pd.concat([*full, flow("Depreciation", 100.0, 2025)]), "ACME")
    assert thin["value"].tolist() == [400.0]
    sold, _ = depreciation_and_amortization(pd.concat([flow("Depreciation", 100.0, 2024), flow("Depreciation", 50.0, 2025)]), "ACME")
    assert sold["value"].tolist() == [100.0, 50.0]
