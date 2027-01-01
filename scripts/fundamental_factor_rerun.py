"""
Rerun round 3 on corrected revenue and depreciation, to see which results move.

This is the evidence behind the note dated 2026-12-31 in
``docs/results/fundamental_factors.md``. The study itself
(``fundamental_factor_research.py``) is imported and run unchanged; only the
fundamentals table it reads is swapped. Steps, in order:

* ``tables``: the published table plus three corrected ones (revenue from
  ``whole_revenue``, depreciation from ``depreciation_and_amortization``, both).
* ``study``: the whole study on each of the four tables.
* ``compare``: every verdict side by side, and how far each factor and growth
  feature moved.
* ``stability``: the growth forecast's edge over B2 with a random 10% of stocks
  left out, 12 times, on the published and the corrected table.

Everything is written to ``data/research_cache/fundamental_factor_rerun``, never
to ``docs/``. It needs the caches the study was run from (``data/`` is not in
git) and TickerLake beside this repository; the S&P 500 list is the Wikipedia
revision in force on the study's date. About 10 minutes, most of it the study
itself.

Example::

    python scripts/fundamental_factor_rerun.py            # all steps
    python scripts/fundamental_factor_rerun.py stability  # one, after tables
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fundamental_factor_research as study  # noqa: E402

from auto_researcher.backtest.metrics import compute_ic_stats  # noqa: E402
from auto_researcher.console import use_utf8_output  # noqa: E402
from auto_researcher.data.sec_fundamentals import FORMS, build_pit_table  # noqa: E402
from auto_researcher.features.fundamental_factors import (  # noqa: E402
    FACTOR_SIGNS,
    GROWTH_FEATURES,
    factor_panel,
    growth_features,
    growth_labels,
)
from auto_researcher.models.growth_forecast import (  # noqa: E402
    GROWTH_CLIP,
    HGB_PARAMS,
    baseline_forecasts,
)
from auto_researcher.workstation.tools import market  # noqa: E402

CACHE = ROOT / "data" / "research_cache"
OUT = CACHE / "fundamental_factor_rerun"
FACTS = CACHE / "sec_facts"
LAKE = market.TICKERLAKE / "filings_facts"

# The price files of the published run. The loaders would name other files, and
# download today's prices, because the stock list has changed by one (CTVA).
PRICES = CACHE / "ohlcv_1d13a3a7fa_2009-01-01.parquet"
CLOSE_SPLITS = CACHE / "close_splits_1a5f7396e4_2009-01-01.parquet"

MEMBERS_AS_OF = "2026-10-01T12:00:00Z"
LAST_FILED = pd.Timestamp("2026-09-29")   # last filing in sec_facts; TickerLake goes on
TABLES = {"orig": "as published", "rev": "revenue corrected", "dep": "depreciation corrected",
          "both": "both corrected"}
SUBSETS = 12
KEEP = 0.9
# Concepts the corrections read that the study's own facts cache does not hold.
EXTRA = [*market.REVENUE_BANK, market.REVENUE_UTILITY, market.REVENUE_RENT, *market.DNA_AMORTISATION]
DATES = ["start_date", "end_date", "filed_date"]


# ---------------- data ----------------

def fetch_members() -> pd.DataFrame:
    """``feature_research.sp500_constituents`` from the page as it stood on the study's date."""
    import requests
    from bs4 import BeautifulSoup

    title = "List of S&P 500 companies"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; python-requests)"}
    found = requests.get("https://en.wikipedia.org/w/api.php", headers=headers, timeout=30, params={
        "action": "query", "prop": "revisions", "titles": title, "rvlimit": 1, "rvstart": MEMBERS_AS_OF,
        "rvdir": "older", "rvprop": "ids|timestamp", "format": "json"})
    found.raise_for_status()
    revision = next(iter(found.json()["query"]["pages"].values()))["revisions"][0]
    page = requests.get("https://en.wikipedia.org/w/index.php", headers=headers, timeout=30,
                        params={"title": title, "oldid": revision["revid"]})
    page.raise_for_status()
    table = BeautifulSoup(page.text, "html.parser").find("table", {"id": "constituents"})
    rows = [[c.get_text(strip=True) for c in tr.find_all(["td", "th"])] for tr in table.find_all("tr")[1:]]
    df = pd.DataFrame([r[:6] for r in rows],
                      columns=["symbol", "name", "sector", "sub_industry", "hq", "date_added"])
    df["ticker"] = df["symbol"].str.replace(".", "-", regex=False)
    df["date_added"] = pd.to_datetime(df["date_added"], errors="coerce")
    print(f"S&P 500 list: {len(df)} stocks, Wikipedia revision {revision['revid']} of {revision['timestamp']}")
    return df[["ticker", "sector", "sub_industry", "date_added"]]


def study_prices() -> pd.DataFrame:
    return pd.read_parquet(PRICES)["Close"].dropna(axis=1, how="all").sort_index()


def close_and_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_parquet(CLOSE_SPLITS)
    close = raw["Close"].dropna(axis=1, how="all").sort_index()
    return close, raw["Stock Splits"].reindex(columns=close.columns).fillna(0.0).sort_index()


def universe(table: pd.DataFrame, members: pd.DataFrame, priced: pd.Index) -> list[str]:
    """The study's stocks, by the rules in its ``main``."""
    have = set(table["symbol"].unique())
    mismatch = set(json.loads(study.MISMATCH_PATH.read_text()))
    return sorted(t for t in members.index if t in have and members.at[t, "sector"] != "Financials"
                  and t not in study.CAPTIVE_FINANCE and t not in mismatch and t in priced)


# ---------------- tables ----------------

def corrected(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    """One company's study table, corrected revenue and corrected depreciation."""
    symbol, facts = path.stem, pd.read_parquet(path)
    if facts.empty:
        return None
    table = build_pit_table(facts)
    facts = facts[facts["item"].isin(["revenue", "depreciation"])].drop_duplicates(
        ["concept", "start", "end", "value", "filed", "accn"])
    # The corrections read TickerLake's columns. FORMS are all that either source
    # holds here, so one form label stands for them.
    raw = pd.DataFrame({"taxonomy": "us-gaap", "concept": facts["concept"], "unit": "USD", "form_type": "10-K",
                        "value": facts["value"], "start_date": facts["start"], "end_date": facts["end"],
                        "filed_date": facts["filed"], "accession_number": facts["accn"]})
    lake = LAKE / f"sym_{symbol.replace('-', '.')}.parquet"
    if lake.exists():
        more = pd.read_parquet(lake)
        more = more[(more["taxonomy"] == "us-gaap") & more["concept"].isin(EXTRA) & (more["unit"] == "USD")
                    & more["form_type"].isin(FORMS)].assign(form_type="10-K")
        more = more[pd.to_datetime(more["filed_date"]) <= LAST_FILED]
        raw = pd.concat([as_ns(raw), as_ns(more[raw.columns])], ignore_index=True)
    raw = as_ns(raw)
    revenue, _ = market.whole_revenue(raw, symbol, table)
    depreciation, _ = market.depreciation_and_amortization(raw, symbol)
    return table, revenue, depreciation


def as_ns(raw: pd.DataFrame) -> pd.DataFrame:
    return raw.assign(**{c: pd.to_datetime(raw[c]).astype("datetime64[ns]") for c in DATES})


def swap(table: pd.DataFrame, **items: pd.DataFrame) -> pd.DataFrame:
    """``table`` with each named item's rows replaced, in the same columns, types and order."""
    parts = [table[~table["item"].isin(list(items))], *(x[list(table.columns)] for x in items.values())]
    out = pd.concat(parts).astype({"value": float})
    for c in ("period_end", "available_date"):
        out[c] = pd.to_datetime(out[c]).astype(table[c].dtype)
    return out.sort_values(["symbol", "item", "period_end"]).reset_index(drop=True)


def make_tables(workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fetch_members().to_parquet(OUT / "members.parquet")
    published = pd.read_parquet(study.PIT_PATH)
    with ProcessPoolExecutor(workers) as pool:
        done = [x for x in pool.map(corrected, sorted(FACTS.glob("*.parquet")), chunksize=5) if x]
    rebuilt, revenue, depreciation = (pd.concat([x[i] for x in done if len(x[i])]) for i in range(3))
    both = published.merge(rebuilt, on=["symbol", "item", "period_end"], how="outer", suffixes=("", "_new"))
    same = (both["value"] - both["value_new"]).abs() <= 1
    # Where a company reports two annual periods ending together, build_pit_table takes
    # whichever row sorts first, so building one company at a time can pick the other.
    print(f"Published table: {len(published):,} values; {int((~same).sum())} differ when rebuilt company by "
          "company (ties settled by row order)")
    published.to_parquet(OUT / "orig.parquet")
    swap(published, revenue=revenue).to_parquet(OUT / "rev.parquet")
    swap(published, depreciation=depreciation).to_parquet(OUT / "dep.parquet")
    swap(published, revenue=revenue, depreciation=depreciation).to_parquet(OUT / "both.parquet")


# ---------------- study ----------------

def run_study(name: str) -> str:
    """The study's own ``main`` on one table, with its loaders reading the published run's files."""
    close = study_prices()
    study.PIT_PATH = OUT / f"{name}.parquet"
    study.sp500_constituents = lambda: pd.read_parquet(OUT / "members.parquet")
    study.load_ohlcv = lambda names, cache, start=None: (close[[c for c in close.columns if c in set(names)]], None)
    study.load_close_and_splits = lambda tickers, **kw: close_and_splits()
    with open(OUT / f"{name}.log", "w", encoding="utf-8") as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        study.main(["--out", str(OUT / f"result_{name}")])
    return name


def run_studies() -> None:
    with ProcessPoolExecutor(len(TABLES)) as pool:
        for name in pool.map(run_study, TABLES):
            print(f"Study on {TABLES[name]}: {OUT / f'result_{name}.md'}")


# ---------------- compare ----------------

def moved(a: pd.DataFrame, b: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Per column: the share of values that changed, and the mean per-date rank correlation."""
    rows = {}
    for c in cols:
        x = pd.DataFrame({"a": a[c], "b": b[c]}).dropna()
        by_date = x.groupby(level=0)
        rank = by_date.apply(lambda g: g["a"].corr(g["b"], method="spearman") if len(g) > 20 else np.nan)
        rows[c] = {"values": len(x), "changed": ((x["a"] - x["b"]).abs() > 1e-9 + 1e-6 * x["a"].abs()).mean(),
                   "rank_corr": rank.mean()}
    return pd.DataFrame(rows).T


def compare() -> None:
    published = json.loads((ROOT / "docs" / "results" / "fundamental_factors.json").read_text(encoding="utf-8"))
    runs = {"published": published, **{n: json.loads((OUT / f"result_{n}.json").read_text(encoding="utf-8"))
                                       for n in TABLES}}
    print("\nDev and holdout IC t-stats (* supported), 21-day horizon")
    for part in ("verdicts_a", "verdicts_b"):
        print(pd.DataFrame({n: {c: f"{v['dev_t']:+.2f} {v['holdout_t']:+.2f}{'*' if v['supported'] else ' '}"
                                for c, v in r[part].items()} for n, r in runs.items()}).to_string())
    print("\nGrowth forecast vs B2, and whether the valuation gap adds value")
    for n, r in runs.items():
        g = r["forecast_paired"]["growth"]
        print(f"  {n:10} {g['mean_diff']:+.3f} (t {g['t_nw']:+.2f}) useful: {r['forecast_useful']}; "
              f"gap adds value: {r['ml_gap_adds_value']}")

    members = pd.read_parquet(OUT / "members.parquet").set_index("ticker")
    cal = study_prices()
    tables = {n: pd.read_parquet(OUT / f"{n}.parquet") for n in ("orig", "both")}
    names = universe(tables["orig"], members, cal.columns)
    dates = cal.index[cal.index.searchsorted(pd.Timestamp(study.PANEL_START))::study.STEP][::3]
    close, splits = close_and_splits()
    panels = [factor_panel(t, close, splits, dates, names) for t in tables.values()]
    feats = [growth_features(t, dates, names, members["sector"]) for t in tables.values()]
    numeric = [c for c in GROWTH_FEATURES if c != "sector"]
    print("\nPublished against corrected values, every third signal date")
    print(pd.concat({"factor": moved(*panels, list(FACTOR_SIGNS)), "growth feature": moved(*feats, numeric)})
          .to_string(formatters={"values": "{:,.0f}".format, "changed": "{:.1%}".format,
                                 "rank_corr": "{:.4f}".format}))


# ---------------- stability ----------------

def growth_edge(job: tuple[str, int]) -> dict:
    """The study's growth test (ML against B2) on one table, leaving out 10% of stocks if ``seed``.

    As ``walk_forward_forecasts`` and ``forecast_accuracy``, without the margin model and
    the rows whose outcome is not known, which this test does not use."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    name, seed = job
    warnings.filterwarnings("ignore")
    table = pd.read_parquet(OUT / f"{name}.parquet")
    members = pd.read_parquet(OUT / "members.parquet").set_index("ticker")
    close = study_prices()
    cal = close.index
    names = universe(table, members, close.columns)
    if seed:
        names = sorted(np.random.default_rng(seed).choice(names, int(KEEP * len(names)), replace=False))
    dates = pd.DatetimeIndex(pd.Series(cal, index=cal).groupby(cal.to_period("Q")).max().to_numpy())
    dates = dates[dates >= pd.Timestamp(study.TRAIN_START)]
    x = study.membership(growth_features(table, dates, names, members["sector"]), members["date_added"])
    x = x.join(growth_labels(table, dates, names, cal[-1]))
    d = x.index.get_level_values("date")
    refits = [*pd.date_range(study.GAP_START, cal[-1], freq="YS"), pd.Timestamp.max]
    out = []
    for refit, following in zip(refits, refits[1:]):
        score = x[(d >= refit) & (d < following) & x["y_growth"].notna()]
        train = x[(x["label_date"] < refit) & x["y_growth"].notna() & x["y_margin"].notna()]
        if len(train) < 1000 or score.empty:
            continue
        model = HistGradientBoostingRegressor(**HGB_PARAMS).fit(train[GROWTH_FEATURES], train["y_growth"])
        out.append(pd.Series(np.clip(model.predict(score[GROWTH_FEATURES]), *GROWTH_CLIP), index=score.index))
    pred = x.join(pd.concat(out).rename("growth_ml"), how="inner").join(baseline_forecasts(x))
    by_date = pred.dropna(subset=["y_growth", "growth_ml", "growth_b1", "growth_b2"]).groupby(level="date")
    ml, b2 = (by_date.apply(lambda g, c=c: g[c].corr(g["y_growth"], method="spearman"))
              for c in ("growth_ml", "growth_b2"))
    stats = compute_ic_stats((ml - b2).to_numpy(), horizon_days=12)   # 3-year labels overlap 12 quarters
    return {"table": name, "seed": seed, "diff": float(stats["mean"]), "t": float(stats["t_stat_nw"]),
            "won": int((ml > b2).sum()), "quarters": len(ml)}


def stability(workers: int) -> None:
    jobs = [(n, seed) for seed in range(SUBSETS + 1) for n in ("orig", "both")]
    with ProcessPoolExecutor(workers) as pool:
        r = pd.DataFrame(list(pool.map(growth_edge, jobs)))
    r.to_csv(OUT / "stability.csv", index=False)
    print(f"\nGrowth forecast vs B2, all stocks and {SUBSETS} random {KEEP:.0%} subsets")
    for name, g in r.groupby("table", sort=False):
        full, some = g[g["seed"] == 0].iloc[0], g[g["seed"] > 0]["t"]
        print(f"  {TABLES[name]:15} {full['diff']:+.3f} (t {full['t']:+.2f}), ahead in {full['won']} of "
              f"{full['quarters']} quarters; subsets t {some.min():.2f} to {some.max():.2f}, "
              f"below {study.T_THRESHOLD:.0f} in {(some < study.T_THRESHOLD).sum()} of {len(some)}")


def main(argv: list[str] | None = None) -> None:
    use_utf8_output()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="?", default="all", choices=["all", "tables", "study", "compare", "stability"])
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args(argv)
    missing = [str(p) for p in (PRICES, CLOSE_SPLITS, FACTS, LAKE, study.PIT_PATH, study.MISMATCH_PATH)
               if not p.exists()]
    if missing:
        raise SystemExit("This rerun needs the data of the published run; missing:\n  " + "\n  ".join(missing))
    os.environ.setdefault("OMP_NUM_THREADS", "2")   # the workers fit models side by side
    steps = {"tables": lambda: make_tables(args.workers), "study": run_studies, "compare": compare,
             "stability": lambda: stability(args.workers)}
    for name, step in steps.items():
        if args.step in ("all", name):
            step()


if __name__ == "__main__":
    main()
