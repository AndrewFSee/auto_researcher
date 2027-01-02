"""Earnings without one-offs: the drafter names the items, code checks them and does the sums.

In the blind reviews of fresh sets 5 and 6, 13 of 20 memos were asked for the same thing:
take the impairment, divestiture gain or restructuring charge out of TTM net income and
show the P/E without it. The memos named the items and said they "may flatter" the
multiple, without the sum. A draft now lists each item (``schemas.OneOff``) with its
quoted amount, which way it moved net income, whether the amount is before or after
tax, and the period it covers. Code:

* evaluates the amount with the calculator, so it must be a number in a cited quote;
* keeps the item only if its period lies inside the TTM window of net income, and the
  filing it is quoted from can report that period (a 10-Q covers at most nine months);
* taxes a pre-tax amount at the quoted rate the draft gives, or at 21%, the US statutory
  rate, which the memo must call an assumption;
* flags a list of one kind, all charges or all gains (advisory: the list may be complete,
  but the memo should say the adjustment moves earnings one way only);
* does the same for the year-ago net margin (``year_ago``), whose window ends a year earlier:
  n6 is that margin without the one-offs quoted for it, pre-tax items taxed at 21%. MSFT's
  downside case returned to a year-ago margin that OpenAI losses had lowered, and blamed
  the whole fall on AI costs (the user's review, 2027-01-02). n7 is the year-ago P/E on those
  earnings, to pair with a margin that leaves one-offs out;
* returns the after-tax items (o1, o2, ...), net income without them (n1), the P/E
  without them (n2), the change in net income from taking them out (n3, n1 less reported
  net income: negative when they raised it) and, when an item was pre-tax, the tax rate
  applied (n4), and the net margin without them on TTM revenue (n5), as metrics the
  paragraphs cite like calculations. n3 was once the items' own effect (positive when they
  raised earnings), and drafters wrote "the net effect on net income is n3", which read
  backwards in five of seven valuation-set memos. n5 exists because the valuation task
  once described that margin as "n1 over TTM revenue", and a drafter copied the phrase,
  which printed as "the margin excluding them would be $4.62B over TTM revenue".

A rejected item is a blocking flag: earnings without it would be wrong, so the repair
must correct the item or drop it.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta

from .calc import CalcError, evaluate
from .gates import income_above_revenue
from .schemas import Claim, ContextItem, Document, Flag, Metric, Normalisation, OneOff

STATUTORY_RATE = 0.21
SLACK_DAYS = 20     # 52/53-week years: period ends this close count as the same date
QUARTER_MONTHS = (3, 6, 9, 12)


def _metric(mid: str, name: str, value: float, unit: str, ni: Metric, used: list[str], definition: str,
            formula: str) -> Metric:
    return Metric(id=mid, name=name, value=value, unit=unit, as_of=ni.as_of,  # type: ignore[arg-type]
                  available_date=ni.available_date, period=ni.period, source=f"normalisation: {formula}",
                  snapshot_id="calc:" + ";".join(dict.fromkeys(used)), max_age_days=100_000, definition=definition)


def _year_ago(norm: Normalisation, by_name: dict[str, Metric], read: Callable[..., tuple[Metric, float] | None],
              reject: Callable[[str, str], None]) -> list[Metric]:
    """The year-ago one-offs, after tax, and the year-ago net margin without them (n6)."""
    if not norm.year_ago:
        return []
    then, rev, growth = (by_name.get(n) for n in ("net_margin_1y_ago", "revenue_ttm", "revenue_growth"))
    if (then is None or rev is None or growth is None or then.value is None or not rev.value
            or growth.value is None or growth.value <= -1):
        reject("normalisation", "the year-ago net margin cannot be adjusted without net_margin_1y_ago, revenue_ttm "
                                "and revenue_growth: leave year_ago empty")
        return []
    got = [(o.id, *r) for o in norm.year_ago if (r := read(
        o, then, "window of the year-ago net margin", STATUTORY_RATE, "21%, the US statutory rate (an assumption)",
        "0.21", [])) is not None]
    if not got:
        return []
    ids = [i for i, _, _ in got]
    revenue = rev.value / (1 + growth.value)
    moved = "".join(f" {'+' if v < 0 else '-'} {i}" for i, _, v in got).strip().removeprefix("+ ")
    clean = then.value - sum(v for _, _, v in got) / revenue
    out = [*(m for _, m, _ in got), _metric(
        "n6", f"net margin a year ago excluding the listed one-offs ({', '.join(ids)})",
        clean, "pct", then, [then.id, rev.id, growth.id, *ids],
        f"The net margin of the TTM a year ago without {', '.join(ids)}, over that window's revenue. It leaves in any "
        "one-off of that window the quotes do not give.", f"{then.id} + ({moved}) / ({rev.id} / (1 + {growth.id}))")]
    pe = by_name.get("pe_ttm_1y_ago")
    if pe is not None and pe.value is not None and pe.value > 0 and then.value > 0 and clean > 0:
        out.append(_metric(
            "n7", f"P/E a year ago excluding the listed one-offs ({', '.join(ids)})", pe.value * then.value / clean, "x", pe,
            [pe.id, then.id, "n6"], "The year-ago market cap over that window's earnings without the one-offs: the year-ago "
            "P/E scaled by the reported year-ago margin over n6.", f"{pe.id} * {then.id} / n6"))
    return out


def normalise(norm: Normalisation | None, metrics: list[Metric], context: list[ContextItem],
              claims: dict[str, Claim], documents: dict[str, Document], as_of: date,
              stage: str = "") -> tuple[list[Metric], list[Flag]]:
    """(the normalised metrics, flags for items that cannot be used)."""
    if norm is None or not (norm.one_offs or norm.year_ago):
        return [], []
    flags: list[Flag] = []

    def reject(ref: str, message: str) -> None:
        flags.append(Flag(code="one_off_rejected", ref=ref, stage=stage, message=message))

    m_by_id, c_by_id = {m.id: m for m in metrics}, {c.id: c for c in context}
    by_name = {m.name: m for m in metrics}
    ni, pe, rev = by_name.get("net_income_ttm"), by_name.get("pe_ttm"), by_name.get("revenue_ttm")
    if ni is None or ni.value is None:
        reject("normalisation", "there is no TTM net income to take the one-offs out of: leave normalisation empty")
        return [], flags

    rate, rate_note, rate_formula = STATUTORY_RATE, "21%, the US statutory rate (an assumption)", "0.21"
    rate_used: list[str] = []
    if norm.tax_rate:
        try:
            rate, rate_used = evaluate(norm.tax_rate, m_by_id, c_by_id, claims)
        except CalcError as e:
            reject("normalisation", f"tax rate {norm.tax_rate!r}: {e}")
            return [], flags
        if not 0 <= rate < 0.5:
            reject("normalisation", f"tax rate {norm.tax_rate!r} is {rate:.3f}, not a rate between 0 and 50%")
            return [], flags
        rate_note, rate_formula = f"{rate:.1%}, quoted ({norm.tax_rate})", norm.tax_rate

    def read(o: OneOff, base: Metric, window: str, rate: float, rate_note: str, rate_formula: str,
             rate_used: list[str]) -> tuple[Metric, float] | None:
        """(the item after tax, its effect on net income), or None and a flag."""
        end = base.as_of
        start = end - timedelta(days=365)
        label = f"{o.id} ({o.description})"
        if o.months not in QUARTER_MONTHS:
            reject(o.id, f"{label}: a period of {o.months} months; use 3, 6, 9 or 12")
            return None
        try:
            amount, used = evaluate(o.amount, m_by_id, c_by_id, claims)
        except CalcError as e:
            reject(o.id, f"{label}: amount {o.amount!r}: {e}")
            return None
        if amount <= 0:
            reject(o.id, f"{label}: the amount must be positive; 'effect' says which way it moved net income")
            return None
        begins = o.period_end - timedelta(days=round(o.months * 365 / 12))
        if o.period_end > end + timedelta(days=SLACK_DAYS) or begins < start - timedelta(days=SLACK_DAYS):
            reject(o.id, f"{label}: its period ({begins} to {o.period_end}) is not inside the {window} "
                         f"({start} to {end}), so it cannot be taken out of it. Report it with "
                         "its own period instead, or quote the amount for a period inside the window.")
            return None
        docs = [documents[e.doc_id] for u in used if "[" in u and u.split("[", 1)[0] in claims
                for e in claims[u.split("[", 1)[0]].evidence if e.doc_id in documents]
        if docs and not any(d.filed >= o.period_end and (o.months <= 9 or not d.form.upper().startswith("10-Q"))
                            for d in docs):
            reject(o.id, f"{label}: no filing it is quoted from can report a {o.months}-month period ending "
                         f"{o.period_end} (a 10-Q covers at most nine months, and a filing comes after its period)")
            return None
        taxed = o.basis == "pre_tax"
        after = amount * (1 - rate) if taxed else amount
        how = f"taxed at {rate_note}" if taxed else "as quoted, after tax"
        return _metric(o.id, f"{o.description}: {o.effect}, after tax", after, "usd", base,
                       used + (rate_used if taxed else []),
                       f"A one-off {o.effect} in the {window}, {how}, for the period ending {o.period_end}.",
                       f"({o.amount}) * (1 - {rate_formula})" if taxed else o.amount), after if o.effect == "gain" else -after

    out: list[Metric] = []
    effects: list[tuple[str, float]] = []
    for o in norm.one_offs:
        if (got := read(o, ni, "TTM window of net income", rate, rate_note, rate_formula, rate_used)) is not None:
            out.append(got[0])
            effects.append((o.id, got[1]))
    out += _year_ago(norm, by_name, read, reject)
    if not effects:
        return out, flags

    net = sum(v for _, v in effects)
    ids = [i for i, _ in effects]
    names = label = ", ".join(ids)
    # A list of one kind (all charges or all gains) moves P/E one way: in the normalised set,
    # SYK removed a gain and kept the half-year's charges, and its P/E moved the wrong way.
    kinds = {"gain" if v > 0 else "charge" for _, v in effects}
    if len(kinds) == 1:
        kind = kinds.pop()
        other = "gains" if kind == "charge" else "charges"
        label = f"{names}; {kind}s only"
        flags.append(Flag(code="one_sided_one_offs", ref="normalisation", stage=stage,
                          message=f"every one-off listed ({', '.join(ids)}) is a {kind}, so n1 and n2 take out "
                                  f"{kind}s only; any {other} in the same window stay in the earnings. The memo "
                                  "should say so, and name what it left in."))
    clean = ni.value - net
    out.append(_metric("n1", f"net income TTM excluding the listed one-offs ({label})", clean, "usd", ni, [ni.id, *ids],
                       f"TTM net income without {names}: their after-tax amounts are added back (charges) or "
                       f"taken off (gains). Pre-tax items taxed at {rate_note}.",
                       ni.id + "".join(f" {'+' if v < 0 else '-'} {i}" for i, v in effects)))
    if pe is not None and pe.value is not None and clean > 0:
        out.append(_metric("n2", f"P/E TTM excluding the listed one-offs ({label})", pe.value * ni.value / clean, "x", ni,
                           [pe.id, ni.id, "n1"],
                           "Market cap / TTM net income without the one-offs (n1): the same market cap as pe_ttm.",
                           f"{pe.id} * {ni.id} / n1"))
    out.append(_metric("n3", f"change in TTM net income from excluding the listed one-offs ({label})", -net, "usd",
                       ni, ids,
                       "n1 less reported net income. Negative: the one-offs raised reported net income, so "
                       "excluding them lowers it and reported P/E is lower than without them. Positive: they "
                       "lowered it, so reported P/E is higher.",
                       "".join(f" {'+' if v < 0 else '-'} {i}" for i, v in effects).lstrip(" +")))
    # Always given: drafts cite n4 to say the rate made no difference (COP and DUK, 2026-12-28),
    # and a memo that cited an id code had not computed was blocked.
    taxed_any = any(o.basis == "pre_tax" for o in norm.one_offs if o.id in ids)
    out.append(_metric("n4", "tax rate applied to the pre-tax one-offs" if taxed_any else
                       "tax rate for pre-tax one-offs (none is listed, so it was not applied)", rate, "pct", ni, rate_used,
                       f"{rate_note[0].upper()}{rate_note[1:]}."
                       + ("" if taxed_any else " Every item listed is quoted after tax, so no figure uses it."), rate_formula))
    if not income_above_revenue(metrics) and rev is not None and rev.value:
        out.append(_metric("n5", f"net margin TTM excluding the listed one-offs ({label})", clean / rev.value, "pct",
                           ni, [ni.id, rev.id, *ids],
                           "TTM net income without the one-offs (n1) over TTM revenue: the net margin a case "
                           "takes when it does not assume the one-offs recur.", f"n1 / {rev.id}"))
    return out, flags
