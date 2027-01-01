"""The round 3 rerun swaps items into the published table without touching the rest."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from fundamental_factor_rerun import moved, swap  # noqa: E402


def table(item: str, values: dict[str, float]) -> pd.DataFrame:
    day = pd.Timestamp("2020-12-31")
    return pd.DataFrame([{"symbol": s, "item": item, "period_end": day, "available_date": day + pd.Timedelta(days=40),
                          "value": v} for s, v in values.items()])


def test_swap_replaces_only_the_named_item():
    published = pd.concat([table("revenue", {"A": 1.0, "B": 2.0}), table("capex", {"A": 5.0})])
    out = swap(published, revenue=table("revenue", {"B": 20.0, "C": 30.0}))
    assert list(out.columns) == list(published.columns)
    assert (out.dtypes == published.dtypes).all()
    assert out.set_index(["symbol", "item"])["value"].to_dict() == {
        ("A", "capex"): 5.0, ("B", "revenue"): 20.0, ("C", "revenue"): 30.0}


def test_moved_counts_changes_and_ranks_within_each_date():
    index = pd.MultiIndex.from_product([pd.to_datetime(["2020-01-31", "2020-02-29"]), range(30)])
    a = pd.DataFrame({"x": [float(i) for i in range(60)]}, index=index)
    b = a.copy()
    b.iloc[:30, 0] = b.iloc[:30, 0].to_numpy()[::-1]   # the first date's order reversed
    out = moved(a, b, ["x"]).loc["x"]
    assert out["values"] == 60 and out["changed"] == 0.5
    assert abs(out["rank_corr"]) < 1e-12   # -1 on one date, +1 on the other
