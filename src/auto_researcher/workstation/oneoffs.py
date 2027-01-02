"""One-off items in the evidence: a reader lists them, code dates them, the memo accounts for each.

COST's revised memo took $305M of tariff refunds out of TTM earnings and left in $184M from
the quarter before, which its own research notes quoted; its list of one-offs was the
writer's alone, and nothing compared it with the evidence (the user's review, 2027-01-02).

Before the draft, one call lists every one-off item the quotes give an amount for. Code
keeps an item whose figure is in the quote named, whose period touches the twelve months of
net_income_ttm or those of the year-ago margin. One too small to matter, or a quarter
that a longer period of the same item already holds, is shown to the writer, who may need it
to date another, and asks for nothing (BMY's quotes give 68 amounts). The
writer then accounts for each one: a one-off that takes it out names it in ``covers``, or
``left_out`` gives the reason it stays in, which the memo prints for its reviewer. An item
neither covered nor explained is a blocking flag.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field

from .calc import CalcError, evaluate
from .schemas import Claim, DraftMemo, Flag, Metric

SLACK_DAYS = 20        # as normalise.SLACK_DAYS
SMALLEST = 0.01        # of TTM net income: less moves a P/E of 40x by under 0.4x

ONE_OFF_TASK = (
    "List the one-off items in this company's earnings that the claims' quotes give an amount for. A one-off is a gain or "
    "charge that is not part of the ordinary running of the business and would not be expected every year: an impairment, a "
    "restructuring or severance charge, a gain or loss on selling or revaluing a business or an investment, a litigation or "
    "settlement charge, a refund or recovery of past costs, an acquisition or separation cost, a discrete or one-time tax "
    "item, a special charge or credit. Interest, depreciation, amortisation, stock compensation, currency effects, and "
    "changes in price, volume or mix are not.\n"
    "windows gives the twelve months of earnings the memo works with. List every item whose period overlaps one of them, "
    "whether it is a gain or a charge, and whether or not it seems large. Read each quote with its 'before', the filing's "
    "text just before it, which holds the table headings and the scale.\n"
    "One entry per item and period, with the same name for each period of the same item: if the quotes give a fiscal year's amount and a quarter's for the same item, list both, "
    "each with its own period, and each column of a row whose period overlaps a window. If they give the same amount twice "
    "(rounded and exact, before and after tax, a total and its parts), list it once: the total, exact, after tax where "
    "that is given. claim_id and figure say where the amount stands: the figure exactly as the quote or its 'before' writes "
    "it, digits only ('184', '4,963', '3.1'), with scale the number of dollars one unit stands for (1000000 in a table in "
    "millions). Give the period the amount covers by its last day and its length in months: 3, 6, 9 or 12. A 52-week year or a "
    "12-week quarter counts as 12 or 3. Leave out an item with no amount in dollars, one the company only expects, and one "
    "whose period the quotes do not tell."
)

ONE_OFF_RULE = (
    " one_off_items lists the one-off items a second reader found in the quotes, each with its amount, its period and the "
    "window it touches. Account for every one of them in normalisation, except one marked optional, which is small or "
    "part of a longer period listed too, and is there to date another by (a year's loss less the first quarter's). An entry of one_offs or year_ago that takes an item "
    "out names it in covers, with every item it was worked out from: a fiscal year's amount less its first quarter's covers "
    "both. Otherwise give the item in left_out with the reason it stays in the earnings, in words its reader can check: the "
    "quotes show that it recurs every year, its amount is already in another entry, all of it fell before the "
    "window, or its period cannot be placed. Left_out is not for an item that can be dated: when a fiscal year starts before the window and the quotes show "
    "that the item began later (a refund programme that opened in the spring), or show none of it in the part before the "
    "window, the whole amount lies inside it, so list it with the months to the year's end that lie inside, and call the "
    "timing our reading. An item in both windows' years goes in each list for the part inside that window. Say in the "
    "prose which items stay in, as the rules above ask, and never write the items' ids (i1, i2) there."
)


class Item(BaseModel):
    """A one-off item as the reader found it in a quote."""
    id: str = Field(description="i1, i2, ...")
    name: str = Field(description="what it is, in a few words without the period, the same for every period of the item")
    claim_id: str
    figure: str = Field(description="the amount as the quote writes it, digits only: '4,963'")
    scale: float = Field(description="dollars per unit of the figure: 1000000 for a table in millions")
    effect: Literal["charge", "gain"] = Field(description="charge: it lowered net income; gain: it raised it")
    basis: Literal["pre_tax", "after_tax"]
    period_end: date
    months: int = Field(description="3, 6, 9 or 12")


class ItemList(BaseModel):
    items: list[Item] = Field(default_factory=list)


class Found(Item):
    """An item code accepted, with its value and the windows its period touches."""
    amount: float
    inside: list[str] = Field(description="windows that hold its whole period: ttm, year_ago")
    touches: list[str] = Field(description="windows that hold part of its period")
    optional: bool = Field(default=False, description="too small to have to be accounted for, or part of another")

    def shown(self) -> str:
        return (f"{self.name}: {self.effect} of ${self.amount / 1e6:,.0f}M {self.basis.replace('_', '-')}, "
                f"{self.months} months to {self.period_end}")


def windows(metrics: list[Metric]) -> dict[str, tuple[date, date]]:
    """The twelve months of TTM net income, and those of the year-ago margin when code can adjust it
    (``normalise._year_ago``'s inputs)."""
    by_name = {m.name: m for m in metrics if m.value is not None}
    out = {}
    if (ni := by_name.get("net_income_ttm")) is not None:
        out["ttm"] = (ni.as_of - timedelta(days=365), ni.as_of)
        if (then := by_name.get("net_margin_1y_ago")) and "revenue_ttm" in by_name and "revenue_growth" in by_name:
            out["year_ago"] = (then.as_of - timedelta(days=365), then.as_of)
    return out


def accept(got: ItemList, claims: dict[str, Claim], metrics: list[Metric]) -> tuple[list[Found], list[str]]:
    """(the items code can place, numbered anew, and why each other one was dropped)."""
    spans, ni = windows(metrics), next((m.value for m in metrics if m.name == "net_income_ttm"), None)
    slack, seen = timedelta(days=SLACK_DAYS), set()
    kept: list[Found] = []
    dropped: list[str] = []
    for o in got.items:
        label = f"{o.name} ({o.claim_id} {o.figure})"
        try:
            amount = abs(evaluate(f'{o.claim_id}["{o.figure}"]', {}, {}, claims)[0]) * o.scale
        except CalcError as e:
            dropped.append(f"{label}: {e}")
            continue
        begins = o.period_end - timedelta(days=round(o.months * 365 / 12))
        inside = [w for w, (a, b) in spans.items() if begins >= a - slack and o.period_end <= b + slack]
        touches = [w for w, (a, b) in spans.items() if w not in inside and min(b, o.period_end) - max(a, begins) > slack]
        key = (o.name.lower(), round(amount), o.period_end, o.months)
        if o.months not in (3, 6, 9, 12) or not (inside or touches):
            dropped.append(f"{label}: {o.months} months to {o.period_end} touch neither window")
        elif key in seen:
            dropped.append(f"{label}: listed already")
        else:
            seen.add(key)
            kept.append(Found(**{**o.model_dump(), "id": f"i{len(kept) + 1}"}, amount=amount, inside=inside, touches=touches,
                              optional=ni is not None and amount < SMALLEST * abs(ni)))
    return [o.model_copy(update={"optional": True}) if _within_another(o, kept) else o for o in kept], dropped


def _within_another(o: Found, items: list[Found]) -> bool:
    """Whether a longer period of the same item, in the same windows, holds this one: the
    quarter beside the half-year."""
    def begins(x: Found) -> date:
        return x.period_end - timedelta(days=round(x.months * 365 / 12))

    slack = timedelta(days=SLACK_DAYS)
    return any(x.name.lower() == o.name.lower() and x.months > o.months and not x.optional
               and (x.inside, x.touches) == (o.inside, o.touches)
               and begins(x) <= begins(o) + slack and o.period_end <= x.period_end + slack for x in items)


def for_writer(items: list[Found]) -> list[dict[str, Any]]:
    """The items as the writer sees them."""
    out = []
    for o in items:
        d = o.model_dump(mode="json", exclude={"inside", "touches", "scale", "amount", "optional"})
        out.append({**d, "amount_usd": o.amount, "window": "; ".join(
            [f"inside {w}" for w in o.inside] + [f"partly in {w}" for w in o.touches]),
                    **({"optional": True} if o.optional else {})})
    return out


def check_accounted(memo: DraftMemo, items: list[Found], stage: str) -> list[Flag]:
    """A blocking flag for each item the memo neither takes out nor explains. One whose
    period touches the TTM window must be taken out there: naming it under the year-ago margin
    does not correct today's P/E."""
    norm = memo.normalisation
    lists = {"ttm": norm.one_offs if norm else [], "year_ago": norm.year_ago if norm else []}
    covered = {w: {i for o in got for i in o.covers} for w, got in lists.items()}
    explained = {x.item for x in norm.left_out if x.reason.strip()} if norm else set()
    flags = []
    for o in items:
        window = "ttm" if "ttm" in (*o.inside, *o.touches) else "year_ago"
        if o.optional or o.id in explained or o.id in covered[window]:
            continue
        where = " and ".join(o.inside + [f"part of {w}" for w in o.touches])
        entry = "year_ago" if window == "year_ago" else "one_offs"
        flags.append(Flag(code="one_off_unaddressed", ref="normalisation", stage=stage,
                          message=f"{o.id}, {o.shown()} (in {o.claim_id}'s quotes, period in {where}) is neither taken out nor "
                                  f"explained: name {o.id} in the covers of the {entry} entry that takes it out, adding one if "
                                  f"there is none, or give it in left_out with the reason it stays in"))
    return flags


def left_in(memo: DraftMemo, items: list[Found]) -> list[str]:
    """The items the memo leaves in earnings, with its reasons, for the reviewer."""
    by_id = {o.id: o for o in items}
    taken = {i for o in [*memo.normalisation.one_offs, *memo.normalisation.year_ago] for i in o.covers} if memo.normalisation else set()
    return [f"{by_id[x.item].shown()}. {x.reason.strip()}" for x in (memo.normalisation.left_out if memo.normalisation else [])
            if x.item in by_id and x.item not in taken]
