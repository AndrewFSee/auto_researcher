"""What the price implies, and the 12-month cases: the drafter proposes, code computes.

In every memo of the fifth normalised pass, the jury's first request was a bottom line:
what the current multiple requires, with sized cases for the next 12 months. The memos
stopped at the evidence. A draft now gives (``schemas.Valuation``):

* a reference P/E, a formula over the evidence (the year-ago P/E): code returns the net
  income today's market cap implies at that multiple (v1), the change from TTM net
  income it requires (v2), the net margin on TTM revenue it requires (v3), and the
  reference P/E itself (v4);
* two or three cases (k1 to k3), each with formulas for revenue growth over the next 12
  months, the net margin then and the P/E at the end. Code returns the assumptions
  (``kNg``, ``kNm``, ``kNx``), the case's net income, TTM revenue grown at the case's
  rate times its margin (``kNe``), and the change in market value it implies at the
  case's P/E (``kNr``), before dividends and buybacks.

An assumption that is only a constant is allowed, but its metric says so, and the memo
must call it an assumption. No case is ranked and no lean is drawn: the memo lays out
what each path requires and what would show it happening.

A formula that fails, a value out of range, or a memo that leaves the figures out of its
prose is a blocking flag, so the repair corrects the valuation or the paragraphs.

So is a set of cases none of which takes the P/E below today's. Drafters took every case
multiple from the evidence, today's P/E or the year-ago one, so where the year-ago P/E
was higher no case tested a de-rating: the jury marked the cases of INTU (worst case
-3.5% at 45% volatility), SYK (+74% back to 48.4x) and LOW over, 3 of the 4 cases
paragraphs it marked not right in the valuation set.

So is a case that takes the margin excluding the listed one-offs (n1 or n5) at the
reported P/E. Market cap over earnings without the one-offs is n2, not pe_ttm: MCK held
n5 at the reported 25.4x, against 24.9x on those earnings, and its path quietly assumed
a re-rating (marked over in the Version G review).

The same goes for the year-ago margin without its one-offs (n6): MSFT's downside case took
20% off the reported P/E and COST's off the one without one-offs, so their falls did not
compare (22% against 17% on COST's basis; the user's review, 2027-01-02). And a year-ago P/E
beside any of these margins is n7, when the memo has it.

So is a set of cases none of which tests the margin: in 54 of the 183 saved memos with
cases, no case took a net margin even 3% below today's (COST's tariff-and-litigation case
held 2.96% against 2.97%; the user's review, 2027-01-02). And so is a case that returns to
the year-ago margin as reported when the memo has that margin without its one-offs (n6).
"""

from __future__ import annotations

import ast
import math

from .calc import CalcError, evaluate
from .gates import income_above_revenue
from .schemas import Claim, ContextItem, DraftMemo, Flag, Metric, Valuation

NEEDS = ("revenue_ttm", "net_income_ttm", "market_cap")
# The metrics a valuation rests on: the data analyst fetches them when valuation is on.
# net_debt: a payment after the balance sheet date goes into it (gates.check_later_payouts).
METRICS = ("revenue_ttm", "revenue_growth", "net_margin", "pe_ttm", "market_cap", "net_debt")
MARGIN_TEST = 0.03   # the lowest margin among the cases is at least this share below today's
GROWTH = (-0.5, 1.0)
MARGIN = (-0.5, 0.8)
PE = (0.0, 200.0)
CASE_IDS = ("k1", "k2", "k3")


def _metric(mid: str, name: str, value: float, unit: str, base: Metric, used: list[str], definition: str,
            formula: str) -> Metric:
    return Metric(id=mid, name=name, value=value, unit=unit, as_of=base.as_of,  # type: ignore[arg-type]
                  available_date=base.available_date, period=base.period, source=f"valuation: {formula}",
                  snapshot_id="calc:" + ";".join(dict.fromkeys(used)), max_age_days=100_000, definition=definition)


def _adjusted(expr: str) -> bool:
    """Whether a formula moves the evidence by a constant of its own ("m23 * 0.8", "m2 -
    0.02"), rather than only scaling it by a power of ten ("f8[\"919\"] * 1e6", "/ 100").
    A number inside a quote reference is the quote's, not a constant."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return False
    quoted = {id(n.slice) for n in ast.walk(tree) if isinstance(n, ast.Subscript)}
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and id(n) not in quoted:
            v = abs(float(n.value))
            if v == 0 or not math.isclose(math.log10(v), round(math.log10(v))):
                return True
    return False


def ready(metrics: list[Metric]) -> bool:
    """Whether the inputs for a valuation have values, and revenue that can carry a margin."""
    by_name = {m.name: m for m in metrics}
    return income_above_revenue(metrics) is None and all((m := by_name.get(n)) is not None and m.value is not None and m.value > 0 for n in NEEDS)


def value(val: Valuation | None, metrics: list[Metric], context: list[ContextItem], claims: dict[str, Claim],
          stage: str = "") -> tuple[list[Metric], list[Flag]]:
    """(the valuation's metrics, flags for what cannot be computed)."""
    if val is None:
        return [], []
    flags: list[Flag] = []

    def reject(ref: str, message: str) -> None:
        flags.append(Flag(code="valuation_rejected", ref=ref, stage=stage, message=message))

    if not ready(metrics):
        reject("valuation", "a valuation needs positive TTM revenue, TTM net income and market cap, with net "
                            "income below revenue, and these inputs do not give that: leave valuation empty and say so in a limitations paragraph")
        return [], flags
    m_by_id, c_by_id = {m.id: m for m in metrics}, {c.id: c for c in context}
    by_name = {m.name: m for m in metrics}
    rev, ni, cap = (by_name[n] for n in NEEDS)
    assert rev.value is not None and ni.value is not None and cap.value is not None

    def calc(expr: str, what: str, ref: str, bounds: tuple[float, float]) -> tuple[float, list[str]] | None:
        try:
            v, used = evaluate(expr, m_by_id, c_by_id, claims)
        except CalcError as e:
            reject(ref, f"{what} {expr!r}: {e}")
            return None
        if not bounds[0] < v <= bounds[1]:
            reject(ref, f"{what} {expr!r} is {v:.3g}, outside {bounds[0]:g} to {bounds[1]:g}"
                        + (" (a fraction: 3% is 0.03)" if bounds[1] <= 1 else "")
                        + ("; earnings this small give no usable multiple: pair the reported net margin with the "
                           "reported P/E, or leave the case out" if bounds == PE and v > bounds[1] else ""))
            return None
        return v, used

    def source(expr: str, used: list[str]) -> str:
        if not used:
            return f"an assumption ({expr}), a constant not taken from the evidence: the memo must call it one"
        if _adjusted(expr):
            return (f"partly an assumption ({expr}): the evidence adjusted by a constant the memo must call an "
                    "assumption")
        return f"from the evidence ({expr})"

    out: list[Metric] = []
    got = calc(val.reference_pe, "reference P/E", "valuation", PE)
    if got is not None:
        ref_pe, used = got
        if not used:
            reject("valuation", f"reference P/E {val.reference_pe!r} is a bare constant: take it from the "
                                "evidence, such as the year-ago P/E")
        else:
            need = cap.value / ref_pe
            out += [
                _metric("v1", f"net income today's market cap implies at a P/E of {ref_pe:.1f}x", need, "usd", cap,
                        [cap.id, *used], "Market cap / the reference P/E: the net income at which today's price "
                                         "would trade at that multiple.", f"{cap.id} / ({val.reference_pe})"),
                _metric("v2", "change from TTM net income the price implies at the reference P/E",
                        need / ni.value - 1, "pct", cap, [cap.id, ni.id, *used],
                        "v1 / TTM net income - 1: how far net income would have to move for today's price to "
                        "sit at the reference P/E.", f"v1 / {ni.id} - 1"),
                _metric("v3", "net margin on TTM revenue the price implies at the reference P/E",
                        need / rev.value, "pct", cap, [cap.id, rev.id, *used],
                        "v1 / TTM revenue: the net margin at which today's revenue would earn v1.",
                        f"v1 / {rev.id}"),
                _metric("v4", "reference P/E", ref_pe, "x", cap, used,
                        f"The P/E today's price is set against, {source(val.reference_pe, used)}.",
                        val.reference_pe),
            ]

    if not 2 <= len(val.cases) <= 3:
        reject("valuation", f"give two or three cases, not {len(val.cases)}")
    pe_now = by_name.get("pe_ttm")
    then, clean = by_name.get("net_margin_1y_ago"), m_by_id.get("n6")
    pe_then = by_name.get("pe_ttm_1y_ago")
    # (the reported P/E, the one on earnings without one-offs, which earnings)
    pairs = [(pe_now, "n2", ""), (pe_then, "n7", "year-ago ")]
    multiples: list[float] = []
    margins: list[float] = []
    for i, case in enumerate(val.cases[:3]):
        k = CASE_IDS[i]
        label = f"{k} ({case.name})"
        if case.id != k:
            reject(k, f"case {case.id!r} should be {k}: number the cases k1, k2, k3 in order")
            continue
        g = calc(case.revenue_growth, f"{label}: revenue growth", k, GROWTH)
        m = calc(case.net_margin, f"{label}: net margin", k, MARGIN)
        x = calc(case.pe, f"{label}: P/E", k, PE)
        if g is None or m is None or x is None:
            continue
        (gv, gu), (mv, mu), (xv, xu) = g, m, x
        multiples.append(xv)
        margins.append(mv)
        if clean is not None and then is not None and then.id in mu and "n6" not in mu:
            reject(k, f"{label}: the margin is the year-ago one as reported ({then.id}), which carried the one-offs "
                      "listed in year_ago: use n6, that margin without them")
            continue
        unlike = next(((n, when) for m_, n, when in pairs if m_ is not None and m_.id in xu and n not in xu
                       and n in m_by_id), None) if {"n1", "n5", "n6"} & {u for u in mu if u in m_by_id} else None
        if unlike is not None:
            n, when = unlike
            reject(k, f"{label}: the margin excludes the listed one-offs ({case.net_margin}) but the P/E is the "
                      f"reported {when}one ({case.pe}), so holding it assumes a re-rating. The {when}P/E on earnings without "
                      f"the one-offs is {n}: use {n}, or scale it ({n} * 0.8), with that margin")
            continue
        earnings = rev.value * (1 + gv) * mv
        if earnings <= 0:
            reject(k, f"{label}: net income of {earnings / 1e6:,.0f}M is not positive, so a P/E gives it no value")
            continue
        out += [
            _metric(f"{k}g", f"{case.name}: revenue growth over the next 12 months", gv, "pct", cap, gu,
                    f"Case {k}'s revenue growth, {source(case.revenue_growth, gu)}.", case.revenue_growth),
            _metric(f"{k}m", f"{case.name}: net margin", mv, "pct", cap, mu,
                    f"Case {k}'s net margin, {source(case.net_margin, mu)}.", case.net_margin),
            _metric(f"{k}x", f"{case.name}: P/E at the end of the 12 months", xv, "x", cap, xu,
                    f"Case {k}'s P/E, {source(case.pe, xu)}.", case.pe),
            _metric(f"{k}e", f"{case.name}: net income in 12 months", earnings, "usd", cap, [rev.id, f"{k}g", f"{k}m"],
                    f"TTM revenue x (1 + {k}g) x {k}m.", f"{rev.id} * (1 + {k}g) * {k}m"),
            _metric(f"{k}r", f"{case.name}: change in market value", earnings * xv / cap.value - 1, "pct", cap,
                    [f"{k}e", f"{k}x", cap.id],
                    f"{k}e x {k}x / market cap - 1: the change in market value the case implies over 12 months, "
                    "before dividends and buybacks.", f"{k}e * {k}x / {cap.id} - 1"),
        ]
    if (len(multiples) == len(val.cases) and pe_now is not None and pe_now.value is not None and pe_now.value > 0
            and all(x >= pe_now.value * 0.995 for x in multiples)):
        reject("valuation", f"no case takes the P/E below today's {pe_now.value:.1f}x ({pe_now.id}): make one "
                            "case a lower multiple, such as the named-risk case, from the evidence where it gives "
                            f"one, or else as an assumption the memo calls one ({pe_now.id} * 0.8, say)")
    today = [m.value for m in (by_name.get("net_margin"), m_by_id.get("n5")) if m is not None and m.value]
    if margins and len(margins) == len(val.cases) and today and min(today) > 0 \
            and min(margins) > min(today) * (1 - MARGIN_TEST):
        reject("valuation", f"no case tests the margin: the lowest is {min(margins):.2%}, against {min(today):.2%} today. "
                            "Give the case that names higher costs or weaker pricing a net margin at least "
                            f"{MARGIN_TEST:.0%} (of itself) lower, built from a change the quotes size where they do (an "
                            "expected fall in interest income, a cost management gives), or else an assumption the memo "
                            "calls one (n5 * 0.9, say)")
    return out, flags


def check_stated(memo: DraftMemo, computed: list[Metric], required: bool, inputs_ready: bool,
                 stage: str = "") -> list[Flag]:
    """Blocking flags when the valuation is required but missing, or computed but not in
    the prose: the paragraphs must cite what the price implies (v2 or v3) and each case's
    change in market value (kNr)."""
    def flag(message: str) -> list[Flag]:
        return [Flag(code="valuation_rejected", ref="valuation", stage=stage, message=message)]

    if memo.valuation is None:
        return flag("the memo has no valuation: add one (a reference P/E and two or three cases), and a closing "
                    "section that states what the price implies and each case") if required and inputs_ready else []
    have = {m.id for m in computed}
    cited = {x for p in memo.paragraphs for x in p.metric_ids}
    missing = [x for x in sorted(have) if x.endswith("r") and x[:-1] in CASE_IDS and x not in cited]
    if "v2" in have and not {"v2", "v3"} & cited:
        missing.insert(0, "v2 or v3")
    if missing:
        return flag(f"no paragraph cites {', '.join(missing)}: state what the price implies and each case's "
                    "change in market value, writing the id where the value goes")
    return []
