"""Filing passages from sentiq's EDGAR lake (read-only), searched with BM25.

For an as-of date the tool reads the company's latest 10-K filed by then and the 10-Qs
filed after it. Each located section (10-K items 1, 1A, 7, 7A; 10-Q MD&A and
risk-factor updates; the longer of sentiq's ``locate_sections`` offsets in
``meta.sections`` and ``sections.locate``) is cut into passages of about
``PASSAGE_CHARS`` on line breaks. When the MD&A or the risk factors are not located (many
banks cross-reference their MD&A) the rest of the filing is searched too, and ``gaps``
names a filing that has no MD&A in it at all.

The notes to the financial statements are searched apart (``notes``), by topic and filing
by filing, so that they add to what a question finds instead of competing with the MD&A
for its few places. Until 2027-01 they were not read: Microsoft's memo said leases signed
but not yet begun were "not in the excerpts" while note 12 gave $364.6 billion.

The lake starts in 2018: earlier as-of dates find nothing and are flagged missing.
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from ...llm.retrieval import BM25, tokenize
from ..schemas import Document
from .notes import locate_notes
from .sections import SHORT, Span, locate

LAKE = Path(__file__).resolve().parents[5] / "sentiq" / "data" / "lake" / "items" / "src=edgar_periodic"   # sibling project
PASSAGE_CHARS = 2500
LEAD_CHARS = 300      # of the passage before, repeated at the start of the next
LEAD_BACK = 600       # and up to this many more, back to the start of a sentence
LOOKBACK_DAYS = 500   # enough to reach the last 10-K from any date
SECTION_TITLES = {
    "10-K": {"1": "Item 1 Business", "1A": "Item 1A Risk Factors", "7": "Item 7 MD&A", "7A": "Item 7A Market Risk"},
    "10-Q": {"I-2": "Part I Item 2 MD&A", "II-1A": "Part II Item 1A Risk Factors"},
}


MIN_SECTION = 2000    # a shorter one is "no material changes" or a pointer to another page
_SENTENCE = re.compile(r"(?<=[.;:!?])\s+")
# How an MD&A explains a change. Of the S&P 500's latest 10-Ks with no MD&A heading, the six
# that keep it in an exhibit (IBM, WFC, USB, BNY, PGR, CLX) hold at most 4 such sentences
# and the others at least 9; the median MD&A holds 25.
_EXPLAINS = re.compile(r"\b(?:increased?|decreased?|declined|higher|lower|growth)\b[^.]{0,200}\b(?:primarily|due to|driven by|"
                       r"reflect\w*|partially offset|attributable|as a result of|compared (?:to|with))\b", re.I)
FEW_EXPLAINED = 5
# Words every set of notes uses. The S&P 500's latest 10-Ks that keep their notes in an
# exhibit (IBM, WFC, USB, BNY, PGR, CLX) hold none of them outside the located sections.
_NOTE_WORDS = re.compile(r"unrecognized tax benefits|\bLevel [23]\b|right-of-use|anti-?dilutive|Accounting Standards Update|\bASU\b", re.I)
_TEXT_SECTIONS = ("1A", "7", "I-2", "II-1A")   # never hold the notes; "1" and "7A" are at times located too long


def passages(text: str, size: int = PASSAGE_CHARS) -> list[str]:
    """Consecutive pieces of about ``size`` characters, cut at line breaks (a line longer
    than ``size`` is cut at a space)."""
    out, cur = [], ""
    for line in text.splitlines(keepends=True):
        while len(line) > size:
            cut = line.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            if cur:
                out.append(cur)
                cur = ""
            out.append(line[:cut])
            line = line[cut:]
        if len(cur) + len(line) > size and cur:
            out.append(cur)
            cur = ""
        cur += line
    if cur.strip():
        out.append(cur)
    return [" ".join(p.split()) for p in out if p.strip()]


def with_lead(parts: list[str], chars: int = LEAD_CHARS) -> list[str]:
    """Each passage after the first opens with the end of the one before it. A cut often
    falls after a heading or inside a sentence: McKesson's 10-K lists its $667 million
    charge under "Fiscal 2025", the heading ended one passage and the charge opened the
    next, and four memos dated it to fiscal 2026. The repeat starts with a sentence where one
    starts near: Philip Morris's opened at "in India and Sri Lanka of $410 million gain", a
    quote began there too, and the memo said the filing gives no period for the gain."""
    out = parts[:1]
    for before, p in zip(parts, parts[1:]):
        tail = before[-chars:]
        if len(before) > chars:
            at = len(before) - chars
            back = [m.end() for m in _SENTENCE.finditer(before, max(0, at - LEAD_BACK), at + 1)]
            near = _SENTENCE.search(tail[:chars // 2])
            tail = before[back[-1]:] if back else tail[near.end():] if near else tail[tail.find(" ") + 1:]
        out.append(f"{tail} {p}")
    return out


def spans(form: str, text: str, archived: dict[str, list[int]]) -> dict[str, Span]:
    """Each section's span: sentiq's, or this package's where that is clearly longer."""
    out: dict[str, Span] = {k: (a, b) for k, (a, b) in archived.items()}
    for k, (a, b) in locate(form, text).items():
        had = out[k][1] - out[k][0] if k in out else 0
        if b - a >= MIN_SECTION and b - a > 1.25 * had + 500:
            out[k] = (a, b)
    return out


def unlocated(form: str, found: dict[str, Span]) -> list[str]:
    """The sections a memo needs that were not found, or only a few pages of them."""
    return [k for k, least in SHORT.get(form, {}).items() if k not in found or found[k][1] - found[k][0] < least]


def rest(text: str, found: dict[str, Span]) -> str:
    """The text outside the located sections."""
    out, at = [], 0
    for a, b in sorted(found.values()):
        if a > at:
            out.append(text[at:a])
        at = max(at, b)
    return "\n".join([*out, text[at:]])


def note_parts(form: str, text: str, found: dict[str, Span]) -> list[tuple[str, str | None, str]]:
    """(key, title, text) of each note to the financial statements. Where no numbered notes
    are found (McDonald's has no numbers) it is the text outside the MD&A and risk factors,
    and nothing where the filing has no notes in it."""
    notes = locate_notes(form, text, list(found.values()))
    if notes:
        return [(f"n{i}", title, text[a:b]) for i, (title, a, b) in enumerate(notes, 1)]
    other = rest(text, {k: v for k, v in found.items() if k in _TEXT_SECTIONS})
    return [("notes", None, other)] if _NOTE_WORDS.search(other) else []


class LakeFilings:
    version = "sentiq-lake-4"

    def __init__(self, lake: Path = LAKE) -> None:
        self.lake = lake
        self._cache: dict[tuple[str, date], tuple[list[Document], BM25]] = {}
        self._notes: dict[tuple[str, date], list[tuple[list[Document], BM25]]] = {}

    def filings(self, ticker: str, as_of: date) -> list[dict]:
        """Rows (meta + body) for the latest 10-K filed by ``as_of`` and the 10-Qs after it."""
        d = ds.dataset(self.lake, format="parquet", partitioning="hive")
        start = (as_of - timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m")
        flt = (ds.field("ym") >= start) & (ds.field("ym") <= as_of.strftime("%Y-%m"))
        heads = d.to_table(filter=flt, columns=["item_id", "tickers", "meta"])
        keep = [i for i, t in enumerate(heads["tickers"].to_pylist()) if t and ticker in t]
        rows = []
        for i in keep:
            m = json.loads(heads["meta"][i].as_py())
            if m.get("form") in ("10-K", "10-Q") and m["filing_date"] <= as_of.isoformat():
                rows.append({"item_id": heads["item_id"][i].as_py(), **m})
        tenks = [r for r in rows if r["form"] == "10-K"]
        if not tenks:
            return []
        last = max(tenks, key=lambda r: r["filing_date"])
        chosen = [last] + [r for r in rows if r["form"] == "10-Q" and r["filing_date"] > last["filing_date"]]
        ids = pa.array([r["item_id"] for r in chosen])
        bodies = d.to_table(filter=flt & pc.is_in(ds.field("item_id"), value_set=ids), columns=["item_id", "body_text"])
        text = dict(zip(bodies["item_id"].to_pylist(), bodies["body_text"].to_pylist()))
        return [{**r, "text": text.get(r["item_id"], "")} for r in chosen]

    def documents(self, ticker: str, as_of: date) -> list[Document]:
        docs = []
        for f in self.filings(ticker, as_of):
            filed = date.fromisoformat(f["filing_date"])
            found = spans(f["form"], f["text"], f.get("sections") or {})
            titles = SECTION_TITLES.get(f["form"], {})
            parts: list[tuple[str, str | None, str]] = [
                (k, titles.get(k, k), f["text"][a:b]) for k, (a, b) in sorted(found.items())]
            if not parts:
                parts = [("full", None, f["text"])]
            elif unlocated(f["form"], found):
                parts.append(("rest", None, rest(f["text"], found)))
            for key, title, body in parts:
                for n, p in enumerate(with_lead(passages(body)), 1):
                    docs.append(Document(doc_id=f"{f['form']}:{f['accession']}#{key}.{n}", ticker=ticker,
                                         form=f["form"], filed=filed, section=title, text=p))
        return docs

    def gaps(self, ticker: str, as_of: date) -> list[str]:
        """The filings read whose text has no MD&A or no notes, one line each."""
        out = []
        for f in self.filings(ticker, as_of):
            key = "7" if f["form"] == "10-K" else "I-2"
            if key in unlocated(f["form"], spans(f["form"], f["text"], f.get("sections") or {})) \
                    and len(_EXPLAINS.findall(f["text"])) < FEW_EXPLAINED:
                out.append(f"the {f['form']} filed {f['filing_date']} does not contain its MD&A (it may be in an exhibit): "
                           "management's explanation of the results is not in the evidence")
        for f in self._noted(ticker, as_of):
            if not note_parts(f["form"], f["text"], spans(f["form"], f["text"], f.get("sections") or {})):
                out.append(f"the {f['form']} filed {f['filing_date']} does not contain the notes to its financial statements "
                           "(they may be in an exhibit): what they give on debt, leases, commitments, taxes and "
                           "litigation is not in the evidence")
        return out

    def _noted(self, ticker: str, as_of: date) -> list[dict]:
        """The filings whose notes are read: the 10-K, and of the 10-Qs the latest, whose
        notes replace the earlier ones'."""
        rows = sorted(self.filings(ticker, as_of), key=lambda f: f["filing_date"])
        return [f for f in rows if f["form"] == "10-K"] + [f for f in rows if f["form"] == "10-Q"][-1:]

    def notes(self, ticker: str, query: str, as_of: date, k: int = 2) -> list[Document]:
        """The ``k`` passages of each filing's notes that best match, the latest filing first."""
        key = (ticker, as_of)
        if key not in self._notes:
            self._notes[key] = []
            for f in reversed(self._noted(ticker, as_of)):
                found = spans(f["form"], f["text"], f.get("sections") or {})
                docs = [Document(doc_id=f"{f['form']}:{f['accession']}#{part}.{n}", ticker=ticker, form=f["form"],
                                 filed=date.fromisoformat(f["filing_date"]), section=title, text=p)
                        for part, title, body in note_parts(f["form"], f["text"], found)
                        for n, p in enumerate(with_lead(passages(body)), 1)]
                if docs:
                    self._notes[key].append((docs, _index(docs)))
        return [d for docs, index in self._notes[key] for d in _top(docs, index, query, k)]

    def search(self, ticker: str, query: str, as_of: date, k: int = 5) -> list[Document]:
        key = (ticker, as_of)
        if key not in self._cache:
            docs = self.documents(ticker, as_of)
            self._cache[key] = (docs, _index(docs))
        docs, index = self._cache[key]
        return _top(docs, index, query, k) if docs else []


def _index(docs: list[Document]) -> BM25:
    return BM25([tokenize(f"{d.section or ''} {d.text}") for d in docs])


def _top(docs: list[Document], index: BM25, query: str, k: int) -> list[Document]:
    scores = index.scores(tokenize(query))
    order = sorted(range(len(docs)), key=lambda i: -scores[i])
    return [docs[i] for i in order[:k] if scores[i] > 0]
