"""Deterministic checks. The model proposes; these decide.

Nothing here calls a model. A failed check adds a flag or drops a claim; it never
edits a claim's wording or the memo. The one addition is a quote copied from a filing for a
figure a claim states (``quote_claim_figures``).
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from datetime import date

from ..llm.moat import MIN_QUOTE_CHARS, _compact, quote_key, verify_quote
from .schemas import Claim, ContextItem, Document, DraftMemo, Evidence, Flag, FlagCode, Metric, Paragraph, Plan, Request, ResearchNotes, Unit

METRIC_FRESH_DAYS = 120   # fundamentals: a quarter plus the filing lag
CONTEXT_FRESH_DAYS = 7    # market data and companion outputs
# A figure a claim states is quoted from a filing passage only when the passage shares
# words with the claim's sentence around it: the fewer the figure's significant digits,
# the likelier a chance match, so the more words (four digits or more: 1; three: 2;
# fewer: 3, and from prose only).
def _shared_words_needed(digits: int) -> int:
    return 1 if digits >= 4 else 2 if digits == 3 else 3

_INJECTION = re.compile(
    r"ignore (?:all |any )?(?:the )?(?:previous|prior|above|earlier) (?:instructions|prompts?)"
    r"|disregard (?:all |any |the |your )?(?:previous |prior |above )?instructions"
    r"|you are now\b|new instructions\s*:|system prompt|as an ai(?: language)? model"
    r"|<\s*/?\s*(?:system|instructions?)\s*>",
    re.I,
)


# -- documents and claims --------------------------------------------------------------

LEAD_IN, LEAD_IN_MAX = 300, 800
_PERIOD = re.compile(r"\b(?:19|20)\d\d\b")


def lead_in(quote: str, text: str) -> str | None:
    """The filing's words just before a quote, for a reader who sees only the quote. All 19
    "unsure" marks of the Version K review were quotes whose subject, table heading or
    period was missing ("increased 2.4%", a row "International 163 142"), and the filing
    named it in the words before. About ``LEAD_IN`` characters, more where neither they
    nor the quote hold a year: back to the last one, up to ``LEAD_IN_MAX``. None when the
    quote opens the passage or its place cannot be found."""
    flat = " ".join(text.split())
    at = flat.lower().find(" ".join(quote.split()).lower())
    if at < 0:   # the quote check ignores dash and quote style, table bars and spacing
        words = re.findall(r"\w+", quote)[:8]
        found = re.search(r"\W*".join(map(re.escape, words)), flat, re.I) if len(words) >= 3 else None
        at = found.start() if found else -1
    if at <= 0:
        return None
    start = max(0, at - LEAD_IN)
    if not _PERIOD.search(flat, start, at) and not _PERIOD.search(quote):
        far = max(0, at - LEAD_IN_MAX)
        years = [m.start() for m in _PERIOD.finditer(flat, far, start)]
        if years:
            start = max(far, years[-1] - 60)
    if start:
        near = re.search(r"(?<=[.;:!?\u2022])\s+", flat[start:min(at, start + 150)])
        cut = near.end() if near and not _PERIOD.search(flat[start:start + near.end()]) else flat.find(" ", start) + 1 - start
        start += cut
    lead = flat[start:at].strip()
    return (("\u2026 " if start else "") + lead) or None


class LedEvidence(Evidence):
    """A quote with the filing's text just before it (``lead_in``). The page prints both, so
    the drafter reads both and a figure in either has a source."""
    before: str | None = None


def with_lead_ins(claims: list[Claim], documents: dict[str, Document]) -> list[Claim]:
    out = []
    for c in claims:
        led: list[Evidence] = [LedEvidence(doc_id=e.doc_id, quote=e.quote,
                                           before=lead_in(e.quote, documents[e.doc_id].text)
                                           if e.doc_id in documents else None) for e in c.evidence]
        out.append(c.model_copy(update={"evidence": led}))
    return out


def before(e: Evidence) -> str | None:
    return e.before if isinstance(e, LedEvidence) else None


def _source_texts(cid: str, claim: Claim, suffix: str = "") -> list[tuple[str, str]]:
    """(label, text) for each quote of a claim, and for the text shown before it."""
    out = []
    for e in claim.evidence:
        out.append((f"{cid} quote{suffix}", e.quote))
        if lead := before(e):
            out.append((f"{cid} text before the quote{suffix}", lead))
    return out


def check_documents(docs: list[Document], stage: str) -> list[Flag]:
    flags = []
    for d in docs:
        m = _INJECTION.search(d.text)
        if m:
            flags.append(Flag(code="possible_injection", ref=d.doc_id, stage=stage,
                              message=f"instruction-like text in {d.doc_id}: {m.group(0)!r}"))
    return flags


def _rehome(e: Evidence, documents: dict[str, Document], as_of: date) -> Evidence:
    """The evidence with the passage that holds its quote, when it cites another one. Six
    of the seven quotes that failed in the first set with overlapping passages were
    verbatim but cited to the wrong passage. The passage is taken from the cited filing,
    or from another only when no second filing holds the quote; otherwise the citation
    stays, and fails."""
    cited = documents.get(e.doc_id)
    if cited is not None and verify_quote(e.quote, cited.text):
        return e
    held = [d.doc_id for d in documents.values() if d.filed <= as_of and verify_quote(e.quote, d.text)]
    filing = e.doc_id.split("#", 1)[0]
    same = [d for d in held if d.split("#", 1)[0] == filing]
    if same or len({d.split("#", 1)[0] for d in held}) == 1:
        return e.model_copy(update={"doc_id": (same or held)[0]})
    return e


def _lengthen(e: Evidence, documents: dict[str, Document]) -> Evidence:
    """A quote under the quote check's minimum length, with the filing's next words (or the
    words before it) up to that length. All 93 quotes this short in the first 398 saved runs
    were verbatim in the passage they cite ("Total 36 $ 16,719"), yet each failed as "not
    found" and took its claim with it. Only a quote the passage holds exactly once is
    lengthened; any other still fails."""
    doc, q = documents.get(e.doc_id), _compact(e.quote)
    if doc is None or len(quote_key(e.quote)) >= MIN_QUOTE_CHARS or len(q) < 6 or _compact(doc.text).count(q) != 1:
        return e
    words, n = doc.text.split(), len(e.quote.split())
    spans = [(i, j) for i in range(len(words)) for j in range(i + 1, min(i + n + 4, len(words)) + 1)
             if q in _compact(" ".join(words[i:j]))]
    if not spans:
        return e
    i, j = min(spans, key=lambda s: s[1] - s[0])
    while len(quote_key(" ".join(words[i:j]))) < MIN_QUOTE_CHARS and (i > 0 or j < len(words)):
        i, j = (i, j + 1) if j < len(words) else (i - 1, j)
    return e.model_copy(update={"quote": " ".join(words[i:j])})


def gate_claims(notes: ResearchNotes, documents: dict[str, Document], as_of: date,
                stage: str) -> tuple[list[Claim], dict[str, str], list[Flag]]:
    """(claims whose every quote is in its cited document, dropped claim id -> reason,
    flags). A claim with any unverified quote is dropped whole: one made-up quote makes
    the rest of the claim suspect."""
    kept, dropped, flags = [], {}, []
    for c in notes.claims:
        c = c.model_copy(update={"evidence": [_rehome(_lengthen(e, documents), documents, as_of) for e in c.evidence]})
        problem: tuple[FlagCode, str] | None = ("quote_not_found", "no evidence") if not c.evidence else None
        for e in c.evidence:
            doc = documents.get(e.doc_id)
            if doc is None:
                problem = ("quote_not_found", f"cites {e.doc_id}, which was not retrieved")
            elif doc.filed > as_of:
                problem = ("after_as_of", f"cites {e.doc_id}, filed {doc.filed}, after the as-of date")
            elif not verify_quote(e.quote, doc.text):
                problem = ("quote_not_found", f"quote not found in {e.doc_id}: {e.quote[:80]!r}")
            if problem:
                break
        if problem:
            code, reason = problem
            dropped[c.id] = reason
            flags.append(Flag(code=code, ref=c.id, stage=stage, message=reason))
        else:
            kept.append(c)
    return kept, dropped, flags


def _digits(num: Number) -> int:
    """Significant digits as written: "4.55" and "1,380" have three and four, "3%" one."""
    return len(re.sub(r"\D", "", re.match(r"[-$]*([\d,.]*)", num.text).group(1)).lstrip("0"))  # type: ignore[union-attr]


def _specific(num: Number) -> bool:
    """Three significant digits or more: unlikely to match by chance, unlike "3%"."""
    return _digits(num) >= 3


def _same_figure(num: Number, s: Number) -> bool:
    """Is filing number ``s`` the figure ``num``? Stricter than the memo gate: the filing
    must state it at least as precisely ("1%" is not "1.0%"), and a number as written
    ("4.55") counts only when the filing's number has no unit of its own, as in a table
    that states its unit once."""
    # A figure is rounded from the filing's, or stands for a unitless filing number, only
    # when it is specific enough not to match by chance: three significant digits
    # ("4.55", "1,380"; not "0.6" from "59.6%", nor "$1.5B" from "$1,482 million").
    specific = _specific(num)
    if (abs(abs(num.value) - abs(s.value)) <= (num.tol if specific else s.tol) + 1e-12
            and s.tol <= num.tol * (1 + 1e-9) and (s.suffix or not num.suffix)):
        return True
    if s.suffix or not specific:
        return False
    if abs(num.raw - s.raw) <= num.raw_tol + 1e-12 and s.raw_tol <= num.raw_tol * (1 + 1e-9):
        return True
    return any(abs(abs(num.value) - abs(s.value) * k) <= num.tol + 1e-12 and s.tol * k <= num.tol * (1 + 1e-9)
               for k in (1e3, 1e6, 1e9))


# Words that say nothing about which figure is meant.
_GENERIC = set("""about approximately billion million thousand percent compared versus year years quarter
quarters month months ended ending period periods fiscal total from with which that were this these those
rose fell increased decreased increase decrease also than after before under over into their there have
been while other first second third fourth half full prior current same each more less only some such
were will would could they them its it's per""".split())
# Abbreviations a claim uses for the words a filing spells out.
_SPELLED = {"cfo": "operating cash", "capex": "capital expenditures", "fcf": "free cash flow",
            "eps": "earnings per share", "r&d": "research development", "sg&a": "selling general administrative",
            "d&a": "depreciation amortization", "opex": "operating expenses", "ttm": "twelve months",
            "yoy": "year", "etr": "effective tax rate", "bps": "basis points", "cp": "commercial paper"}


def _words(text: str) -> set[str]:
    out = set()
    for w in re.findall(r"[a-z][a-z&\-']+", text.lower()):
        for x in _SPELLED.get(w, w).split():
            x = x.strip("-'")
            if len(x) >= 4 and x not in _GENERIC:
                out.add((x[:-1] if x.endswith("s") and len(x) > 4 else x)[:6])   # a crude stem: "flows" is "flow"
    return out


def _sentence(text: str, start: int, end: int, limit: int = 240) -> str:
    """The sentence or table line of ``text`` around [start, end)."""
    a = start
    while a > 0 and text[a - 1] != "\n" and not (text[a - 1].isspace() and a > 1 and text[a - 2] in ".!?;"):
        a -= 1
    b = end
    while b < len(text) and text[b] != "\n" and not (text[b] in ".!?;" and (b + 1 == len(text) or text[b + 1].isspace())):
        b += 1
    if b < len(text) and text[b] in ".!?;":
        b += 1
    if b - a > limit:   # a run-on table or list: keep a short window around the figure, so
        # that few other figures ride along (any number in a quote counts as quoted)
        a = max(a, start - limit // 2)
        b = min(b, end + limit // 2)
        while a < start and not text[a].isspace():
            a += 1
        while b > end and not text[b - 1].isspace():
            b -= 1
    return text[a:b].strip()


def quote_claim_figures(claims: list[Claim], documents: dict[str, Document],
                        stage: str) -> tuple[list[Claim], dict[str, list[Evidence]], list[Flag]]:
    """Make each figure a claim states quotable. Only quotes count as evidence, so a figure
    in a claim's wording that none of its quotes holds cannot be used in the memo, even
    when the filing has it (TXN's 2025 capex). For each such figure, the sentence that
    holds it is added as a quote, found in the claim's cited documents and then in other
    passages of the same filings. The quote is copied from the filing, so it is verified
    like any other; the claim's wording is unchanged. A figure found nowhere gets an
    advisory flag, as does one found only among unrelated words.

    Returns the claims (with any added quotes), claim id -> quotes added, and flags.
    Bare integers (counts, model numbers) are not checked."""
    out: list[Claim] = []
    added: dict[str, list[Evidence]] = {}
    flags: list[Flag] = []
    for c in claims:
        cited = list(dict.fromkeys(e.doc_id for e in c.evidence))
        filings = {d.split("#", 1)[0] for d in cited}
        others = [d for d in documents if d not in cited and d.split("#", 1)[0] in filings]
        new: list[Evidence] = []
        missing = []
        for num, na, nb in _unquoted_spans(c):
            if new and _matches(num, [], [n for e in new for n in source_numbers(e.quote)]):
                continue   # a sentence added for an earlier figure holds this one too
            # The figure must sit among words of the claim's sentence that holds it:
            # "$14.4B" of EBIT-adjusted is not a $14.4 billion credit facility. A short
            # figure ("3%", "$2.3bn") turns up everywhere, so it needs more shared words
            # and is taken only from prose: in a table its row is easily the wrong one.
            # The best-matched passage wins; the claim's cited documents win ties.
            near = _words(_sentence(c.text, na, nb))
            hit, best = None, _shared_words_needed(_digits(num)) - 1
            for doc_id in cited + others:
                doc = documents.get(doc_id)
                if doc is None:
                    continue
                for s, a, b in number_spans(doc.text):
                    if _same_figure(num, s):
                        if not _specific(num) and len(numbers_in(_sentence(doc.text, a, b))) >= 4:
                            continue   # a table row
                        score = len(near & _words(doc.text[max(0, a - 120):b + 30]))
                        if score > best:
                            hit, best = (doc_id, _sentence(doc.text, a, b)), score
            if hit and verify_quote(hit[1], documents[hit[0]].text):
                ev = Evidence(doc_id=hit[0], quote=hit[1])
                if ev not in c.evidence and ev not in new:
                    new.append(ev)
            else:
                missing.append(num.text)
        if new:
            c = c.model_copy(update={"evidence": [*c.evidence, *new]})
            added[c.id] = new
        if missing:
            flags.append(Flag(code="unquoted_figure", ref=c.id, stage=stage,
                              message=f"claim {c.id} states {', '.join(missing)}, which none of its quotes hold and "
                                      "no sentence of its filings states among the claim's words: the memo cannot "
                                      "use them on this claim"))
        out.append(c)
    return out, added, flags


def _unquoted_spans(c: Claim) -> list[tuple[Number, int, int]]:
    """The figures in a claim's wording that none of its quotes hold, matched as the
    number gate matches them: a quote's "$83" in a table in millions holds "$83M", its
    "(2.2)" holds "-2.2%" and its "thirty percent" holds "30%". Bare integers (counts,
    model numbers) are not checked."""
    quoted = [n for e in c.evidence for n in source_numbers(e.quote)]
    return [(n, a, b) for n, a, b in number_spans(c.text) if not n.plain and not _matches(n, [], quoted)]


def unquoted_stated(traced: list[Traced], claim: Claim) -> list[str]:
    """The claim's unquoted figures that explain a figure of the paragraph that nothing it
    cites holds (``traced``: the paragraph's ``trace_numbers``): what the "figure not
    quoted" warning shows the reader. A figure the paragraph does not use, or traces to
    another quote or a calculation, is the drafter's concern only."""
    untraced = [numbers_in(t.text)[0] for t in traced if not t.sources and numbers_in(t.text)]
    return [n.text for n, _, _ in _unquoted_spans(claim) if any(_matches(u, [], [n]) for u in untraced)]


def apply_claim_quotes(claims: list[Claim], claim_quotes: dict[str, list[Evidence]]) -> list[Claim]:
    """A saved run's claims as its drafter saw them: the gated claims plus the quotes
    ``quote_claim_figures`` added (a state's ``claim_quotes``; none in runs before it)."""
    return [c.model_copy(update={"evidence": [*c.evidence, *claim_quotes[c.id]]}) if claim_quotes.get(c.id) else c
            for c in claims]


# -- inputs ------------------------------------------------------------------------------

def check_inputs(metrics: list[Metric], context: list[ContextItem], as_of: date,
                 metric_days: int = METRIC_FRESH_DAYS, context_days: int = CONTEXT_FRESH_DAYS) -> list[Flag]:
    flags = []
    for item, default in [(m, metric_days) for m in metrics] + [(c, context_days) for c in context]:
        limit = item.max_age_days if item.max_age_days is not None else default
        public = getattr(item, "available_date", None)
        if item.as_of > as_of or (public is not None and public > as_of):
            flags.append(Flag(code="after_as_of", ref=item.id, stage="inputs",
                              message=f"{item.name} uses data dated {max(item.as_of, public or item.as_of)}, "
                                      f"after {as_of}"))
        elif (as_of - item.as_of).days > limit:
            flags.append(Flag(code="stale_input", ref=item.id, stage="inputs",
                              message=f"{item.name} is from {item.as_of}, {(as_of - item.as_of).days} days old"))
        if item.value is None:
            flags.append(Flag(code="missing_input", ref=item.id, stage="inputs", message=f"{item.name} has no value"))
    return flags


def income_above_revenue(metrics: list[Metric]) -> Metric | None:
    """The metric that shows TTM net income above TTM revenue, if any. The SEC facts of some
    companies tag only part of their revenue (MTB: $1.7B beside $3.0B of net income, its
    interest income left out), and every margin and growth rate on that revenue is wrong."""
    by_name = {m.name: m for m in metrics if m.value is not None}
    ni, rev, margin = (by_name.get(n) for n in ("net_income_ttm", "revenue_ttm", "net_margin"))
    if ni and rev and ni.value is not None and rev.value is not None and ni.value > max(rev.value, 0):
        return rev
    return margin if margin and margin.value is not None and margin.value > 1 else None


def check_plausible(metrics: list[Metric]) -> list[Flag]:
    bad = income_above_revenue(metrics)
    if bad is None:
        return []
    return [Flag(code="implausible_input", ref=bad.id, stage="inputs",
                 message="TTM net income is more than TTM revenue: the revenue figure probably leaves out part of "
                         "the company's revenue, or earnings hold a large gain from outside it. Do not rely on "
                         "revenue_ttm, or on a growth rate, margin or ratio built on it: use the revenue the "
                         "filings quote, if they do")]


def check_coverage(plan: Plan, retrieval: dict[str, list[str]], metrics: list[Metric],
                   context: list[ContextItem]) -> list[Flag]:
    flags = [Flag(code="missing_input", ref=s.id, stage="inputs", message=f"no filing text found for {s.title!r}")
             for s in plan.sections if not retrieval.get(s.id)]
    got_m, got_c = {m.name for m in metrics}, {c.name for c in context}
    flags += [Flag(code="missing_input", ref=n, stage="inputs", message=f"metric {n!r} unavailable")
              for n in plan.metrics if n not in got_m]
    flags += [Flag(code="missing_input", ref=n, stage="inputs", message=f"context {n!r} unavailable")
              for n in plan.context if n not in got_c]
    return flags


def check_text_vs_numbers(documents: list[Document], metrics: list[Metric], slack_days: int = 3) -> list[Flag]:
    """Flag metrics computed from a filing newer than any filing text the analysts read (the
    filing store can lag the facts): the memo would pair this quarter's numbers with last
    quarter's words. A metric built on prices (market cap, P/E) is public at the last close,
    which is no filing: only its fundamentals, which come as metrics of their own, count."""
    latest_text = max((d.filed for d in documents), default=None)
    newer = sorted({m.available_date for m in metrics if m.available_date is not None
                    and "ohlcv/" not in m.snapshot_id
                    and (latest_text is None or (m.available_date - latest_text).days > slack_days)})
    if not newer:
        return []
    return [Flag(code="missing_input", ref="filings", stage="inputs",
                 message=f"metrics use a filing made {newer[-1]}, but the newest filing text available is "
                         f"{latest_text or 'none'}: the latest report's text is missing")]


def check_lookahead(as_of: date, training_cutoff: date | None) -> list[Flag]:
    if training_cutoff is not None and as_of < training_cutoff:
        return [Flag(code="llm_lookahead", stage="inputs",
                     message=f"as-of {as_of} is before the model's training cutoff {training_cutoff}: "
                             "it may know what happened next")]
    return []


# -- numbers -------------------------------------------------------------------------

# The whole part may be missing: banks' tables print ".49 %" and "(.02) %" (USB).
_NUM = re.compile(
    r"(?<![\w.\-/–—])(-?)(\$?)(?>(\d{1,3}(?:,\d{3})+|\d+|(?=\.\d))(?:\.(\d+))?)(?:\s*\)(?=\s*%))?"
    r"(?:\s*(bps\b|bp\b|basis[\s-]+points?\b|percentage[\s-]+points?\b|pp\b|ppts?\b|points?\b|pts?\b"
    r"|%|percent\b|x\b|×|tn\b|trillion\b|t\b|bn\b|billion\b|b\b|million\b|mn\b|m\b|thousand\b|k\b))?(?![\w\-/.–—]\w)",
    re.I,
)
# A change in a percentage, in points ("2.3 points", "2.3pp") or basis points ("144bps").
_POINTS = {"bps": 1e-4, "pts": 1e-2}


_BPS = re.compile(r"bps?|basis[\s-]+points?", re.I)
_PTS = re.compile(r"percentage[\s-]+points?|pp|ppts?|points?|pts?", re.I)


def _suffix(suffix: str) -> str:
    """The suffix in one spelling: "bp", "basis points" -> "bps"; "pp", "percentage
    points", "points", "pts" -> "pts"; others lower-cased."""
    return "bps" if _BPS.fullmatch(suffix) else "pts" if _PTS.fullmatch(suffix) else suffix.lower()
# Written dates ("June 27, 2026", "Sept 30", "Aug. 31st"): their day numbers are not data.
_DATE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?"
    r"|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2}(?:st|nd|rd|th)?\b(?:,?\s+\d{4})?")
_INT = re.compile(r"(?<![\d.,])\d{2,}(?!\d|[.,]\d)")
_SCALE = {"tn": 1e12, "trillion": 1e12, "t": 1e12, "bn": 1e9, "billion": 1e9, "b": 1e9, "million": 1e6, "mn": 1e6, "m": 1e6, "thousand": 1e3, "k": 1e3}


@dataclass(frozen=True)
class Number:
    text: str
    value: float        # in natural units: 5.1% -> 0.051, $1.2 billion -> 1.2e9
    tol: float          # half a unit of the last digit shown, in the same units
    suffix: str
    raw: float = 0.0    # as written, before the suffix's scale: "$15.5bn" -> 15.5
    raw_tol: float = 0.0
    plain: bool = False  # a bare integer: no $, decimals, thousands separator or suffix


def numbers_in(text: str) -> list[Number]:
    """Numbers a reader would take as data. Skipped: years (1900-2100), plain integers
    under 10 (counts, ordinals), written dates ("June 27, 2026"), numbers inside
    identifiers (10-K, Q3, 2026-11-20) and model codes with a capital X (777X)."""
    return [n for n, _, _ in number_spans(text)]


def number_spans(text: str) -> list[tuple[Number, int, int]]:
    """``numbers_in`` with each number's start and end in ``text``."""
    out = []
    for m in _NUM.finditer(_DATE.sub(lambda d: " " * len(d.group(0)), text)):
        sign, dollar, whole, frac, suffix = m.group(1), m.group(2), m.group(3), m.group(4) or "", m.group(5) or ""
        if suffix == "X":
            continue
        suffix = _suffix(suffix)
        n = float((whole.replace(",", "") or "0") + ("." + frac if frac else ""))
        if not suffix and not frac and "," not in whole and (n < 10 or 1900 <= n <= 2100):
            continue
        half = 0.5 * 10 ** -len(frac)
        scale = 0.01 if suffix in ("%", "percent") else _POINTS.get(suffix) or _SCALE.get(suffix, 1.0)
        s, e = m.start(), m.end()
        while e > s and text[e - 1].isspace():
            e -= 1
        out.append((Number(m.group(0).strip(), (-n if sign else n) * scale, half * scale, suffix, raw=n, raw_tol=half,
                           plain=not (dollar or frac or suffix or "," in whole)), s, e))
    return out


_WORD_NUMS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
_WORD_NUMS.update({w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)})
_SPELLED_NUM = re.compile(
    r"\b(" + "|".join(sorted(_WORD_NUMS, key=len, reverse=True)) + r")(?:[- ](one|two|three|four|five|six|seven|eight|nine))?"
    r"\s+(percent|times|billion|million|thousand)\b", re.I)


def source_numbers(text: str) -> list[Number]:
    """Numbers in a quote or other source text: ``numbers_in`` plus amounts spelled out
    with a unit ("thirty percent", "three times"), which filings write and memos do not.
    Bare number words ("two segments") stay counts."""
    return [n for n, _, _ in source_spans(text)]


_SMALL = re.compile(r"(?<![\w.,\-/])(\$\s?)?([1-9])(?![\w.,/\-]|\s*%)")
_TOKEN = re.compile(r"(?<![\w.])\d[\d,.]*")
# A number next to the small integer, with only spaces, brackets or dashes between: "(1) (9) (253)".
_NUM_BEFORE = re.compile(r"\d[)%]?[\s(—–$-]*$")
_NUM_AFTER = re.compile(r"^[\s)—–-]*[($]?\d")


def source_spans(text: str) -> list[tuple[Number, int, int]]:
    """``source_numbers`` with each number's start and end in ``text``. Small integers count
    too where they are amounts: after a dollar sign ("by $7 in 2025", a table in millions),
    or in a table row ("Pricing 4 3", "Loss contingency — 8", "(1) (9) (253)"), which a memo
    writes "$7 million", "4 points" or "8%". In prose they stay counts ("two segments",
    "Item 7")."""
    out = number_spans(text)
    for m in _SMALL.finditer(text):
        s, e = m.start(2), m.end(2)
        dollar = bool(m.group(1))
        if (dollar or len(_TOKEN.findall(_sentence(text, s, e))) >= 4
                or _NUM_BEFORE.search(text[max(0, s - 12):s]) or _NUM_AFTER.match(text[e:e + 12])):
            n = float(m.group(2))
            out.append((Number(m.group(0), n, 0.5, "", raw=n, raw_tol=0.5, plain=not dollar), m.start(), e))
    for m in _SPELLED_NUM.finditer(text):
        n = _WORD_NUMS[m.group(1).lower()] + (_WORD_NUMS[m.group(2).lower()] if m.group(2) else 0)
        unit = m.group(3).lower()
        suffix = {"percent": "percent", "times": "x"}.get(unit, unit)
        scale = 0.01 if unit == "percent" else _SCALE.get(unit, 1.0)
        out.append((Number(m.group(0), n * scale, 0.5 * scale, suffix, raw=float(n), raw_tol=0.5), m.start(), m.end()))
    return out


def _kind(num: Number) -> str:
    """What a number measures, as written: a percentage, a multiple, an amount ($ or a
    scale word), or "" when it does not say (a table cell, "1.47")."""
    if num.suffix in ("%", "percent"):
        return "%"
    if num.suffix in ("x", "×"):
        return "x"
    if num.suffix in _POINTS:
        return "pt"
    return "$" if "$" in num.text or num.suffix in _SCALE else ""


def _same_kind(a: Number, b: Number) -> bool:
    """"1.7%" is not "$1.7 billion", nor "3.0x" "$3.0 billion"; a number that does not say
    what it measures may be either. Points are percentages ("FX added 2%" is "2 points"),
    but not multiples: "15.7 points" is not a 15.7x multiple."""
    ka, kb = ({"pt": "%"}.get(k, k) for k in (_kind(a), _kind(b)))
    return not ka or not kb or ka == kb


# The units a cited value may have for a figure of each kind ("" may stand for any).
_KIND_UNITS: dict[str, tuple[str, ...]] = {"%": ("pct", "ratio"), "x": ("x", "ratio"), "$": ("usd", "count"),
                                           "pt": ("pct", "ratio")}


def _candidates(value: float, unit: Unit | None, points: bool = True) -> list[float]:
    """Ways a value can be written without a suffix: as is, as a percentage, or (for
    dollars) in thousands, millions or billions. With ``points`` False, a percentage is
    a fraction (0.24 for 24%), so it is written "24.0", not "0.24": as a bare decimal it
    matched unrelated scores (a 0.24 value score to 24.0% volatility). A calculation's
    percentage may be in points (3.7 for a 3.7-point change), so it may be written as is."""
    c = [] if unit == "pct" and not points else [value]
    if unit in ("pct", "ratio"):
        c.append(value * 100)
    if unit == "usd":
        c += [value / 1e3, value / 1e6, value / 1e9]
    return c


def _matches(num: Number, values: list[tuple[float, Unit | None]], sourced: list[Number] | None = None,
             integers: set[int] | None = None, points: bool = True) -> bool:
    """Does ``num`` come from a cited value, from a number in cited text (also as written,
    for tables that state their unit once: "15.5" read as "$15.5bn"), or, for a bare
    integer, from the integers allowed (metric windows, numbers in the retrieved filings)?"""
    if num.plain and integers and int(num.raw) in integers:
        return True
    for s in sourced or []:
        # A figure and its source must measure the same kind of thing: "1.7%" is not
        # "$1.7 billion". A source that does not say (a table cell) may be either.
        if not _same_kind(num, s):
            continue
        if abs(abs(num.value) - abs(s.value)) <= num.tol + 1e-12:
            return True
        # Filing tables state their unit once: a cell "0.4" in a table in billions may be
        # written $0.4 billion, "8.7" in a table of percentages 8.7%, and a bare "2.8" may
        # be the source's "2.8%". Two numbers that both state a scale must agree on it.
        if (not s.suffix or not num.suffix) and abs(num.raw - s.raw) <= num.raw_tol + 1e-12:
            return True
        # Scaled ("in millions": 21,155 written $21.2bn, 800 written $0.8 billion), a coarse
        # figure ("$1billion", "$5billion": half a unit is 10% or more of it) would match
        # half a table, so it may not be.
        if not s.suffix and num.tol < 0.1 * abs(num.value) and any(
                abs(abs(num.value) - abs(s.value) * k) <= num.tol + 1e-12 for k in (1e3, 1e6, 1e9)):
            return True
    kind = _kind(num)
    for v, unit in values:
        if kind and unit is not None and unit not in _KIND_UNITS[kind]:
            continue
        if not num.suffix:
            cands = _candidates(v, unit, points)
        elif kind == "pt":
            # A fraction (0.0144 for 144bps), or as written: a value kept in basis points
            # with no unit (the Baa spread, 144) or a calculation's change in points (3.7).
            if unit is None or (unit == "pct" and points):
                if abs(abs(num.raw) - abs(v)) <= num.raw_tol + 1e-12:
                    return True
            cands = [v] if unit in ("pct", "ratio") else []
        elif num.suffix in ("x", "×"):
            cands = [v] if unit in ("x", None, "ratio") else []
        else:
            cands = [v]
        # Signs are compared loosely: prose says "fell 3%" for -0.03.
        if any(abs(abs(num.value) - abs(c)) <= num.tol + 1e-12 for c in cands):
            return True
    return False


# -- where each figure in a paragraph comes from ----------------------------------------

@dataclass(frozen=True)
class Traced:
    text: str
    start: int
    end: int
    sources: tuple[str, ...]   # empty: the figure matches nothing the paragraph cites
    # Sources that match in value only: their name or quote shares no word with the
    # figure's sentence ("$1.5B of acquisitions" and dividends of $1.5B). Listed last.
    value_only: tuple[str, ...] = ()


def doc_integers(documents: dict[str, Document] | None) -> set[int]:
    """Bare integers in the retrieved filings (model numbers, store counts): a paragraph
    may name them without citing a claim; amounts with $, decimals, separators or units
    may not."""
    return {int(x) for d in (documents or {}).values() for x in _INT.findall(d.text)}


_CASE_INPUT = re.compile(r"k\d+[gmx]")


def assumed_sizes(formula: str) -> list[float]:
    """The constants a case's formula applies to the evidence, as the prose gives them: 0.9 in
    "n5 * 0.9" is a cut of 10%. A memo had to call them assumptions and could not say how large
    they are: the number matched no source, so COST's revision wrote "an assumed amount"."""
    try:
        tree = ast.parse(formula.strip(), mode="eval")
    except SyntaxError:
        return []
    quoted = {id(n.slice) for n in ast.walk(tree) if isinstance(n, ast.Subscript)}
    found = [float(n.value) for n in ast.walk(tree) if isinstance(n, ast.Constant) and id(n) not in quoted
             and isinstance(n.value, (int, float)) and 0 < n.value < 2 and n.value != 1]
    return [v for c in found for v in (c, abs(1 - c))]


def trace_numbers(p: Paragraph, request: Request, claims: dict[str, Claim], m_by_id: dict[str, Metric],
                  c_by_id: dict[str, ContextItem], doc_ints: set[int] | None = None) -> list[Traced]:
    """Each number in the paragraph, with every cited item it matches: a metric or
    calculation id, a context item, a claim's quote, a calculation's input, or a window in
    a cited item's name. The number gate flags those that match nothing; the review page
    shows the rest beside the paragraph."""
    # (label, value, unit, whether a percentage may be in points: only a calculation's)
    values: list[tuple[str, float, Unit | None, bool]] = []
    for mid in p.metric_ids:
        mv = m_by_id[mid].value if mid in m_by_id else None
        if mv is not None:
            values.append((mid, mv, m_by_id[mid].unit, m_by_id[mid].snapshot_id.startswith("calc:")))
            if _CASE_INPUT.fullmatch(mid):
                values += [(f"{mid} assumption", v, "pct", False)
                           for v in assumed_sizes(m_by_id[mid].source.removeprefix("valuation: "))]
    for xid in p.context_ids:
        xv = c_by_id[xid].value if xid in c_by_id else None
        if isinstance(xv, (int, float)):
            values.append((xid, float(xv), c_by_id[xid].unit, False))
    # Only quotes are checked against the filing; a claim's own wording is the model's.
    texts = [t for x in p.claim_ids if x in claims for t in _source_texts(x, claims[x])]
    texts += [(f"{x} track record", c_by_id[x].track_record or "") for x in p.context_ids if x in c_by_id]
    # A cited calculation's inputs were verified by the calculator: its metrics' values
    # and the quoted numbers it used count as sources too, and a calculation built on
    # other calculations brings their inputs.
    stack, seen = [x for x in p.metric_ids if x in m_by_id], set()
    while stack:
        calc = m_by_id[stack.pop()]
        if calc.id in seen or not calc.snapshot_id.startswith("calc:"):
            continue
        seen.add(calc.id)
        for used in filter(None, calc.snapshot_id[5:].split(";")):
            if used in m_by_id and m_by_id[used].value is not None:
                values.append((f"{used} (input to {calc.id})", m_by_id[used].value, m_by_id[used].unit,  # type: ignore[arg-type]
                               m_by_id[used].snapshot_id.startswith("calc:")))
                stack.append(used)
            elif "[" in used and used.split("[", 1)[0] in claims:
                cid = used.split("[", 1)[0]
                texts += _source_texts(cid, claims[cid], f" (input to {calc.id})")
    spans = [(label, s, source_spans(s)) for label, s in texts]
    sourced = [(label, [n for n, _, _ in sp]) for label, _, sp in spans]
    # What a value is about, to tell a figure's source from an equal value: its item's
    # name (and, for a calculation's input, the calculation's).
    named: dict[str, set[str]] = {}
    for label, *_ in values:
        item = label.split(" ", 1)[0]
        names = [m_by_id[item].name if item in m_by_id else c_by_id[item].name if item in c_by_id else ""]
        if "(input to " in label:
            names.append(m_by_id[label.rsplit(" ", 1)[1].rstrip(")")].name)
        named[label] = _words(" ".join(names).replace("_", " "))
    # Windows in a cited item's name or definition ("21-trading-day") are not data.
    cited_items: list[Metric | ContextItem] = [*(m_by_id[x] for x in p.metric_ids if x in m_by_id),
                                               *(c_by_id[x] for x in p.context_ids if x in c_by_id)]
    windows = {int(x) for it in cited_items for s in (it.name, it.definition or "") for x in re.findall(r"\d+", s)}
    # The as-of date and horizon are blanked to equal-length spaces, so offsets hold.
    text = p.text
    for skip in (request.as_of.isoformat(), request.horizon):
        text = text.replace(skip, " " * len(skip)) if skip else text
    out = []
    for num, s, e in number_spans(text):
        if num.value == 0:   # "$0" says "none", and matches every empty metric: not traced
            continue
        found = [label for label, v, unit, pts in values if _matches(num, [(v, unit)], points=pts)]
        found += [label for label, nums in sourced if _matches(num, [], nums)]
        if _matches(num, [], integers=windows):
            found.append("a window in a cited item's name")
        if _matches(num, [], integers=doc_ints):
            found.append("an integer in the retrieved filings")
        found = list(dict.fromkeys(found))
        weak = _value_only(num, _words(_sentence(p.text, s, e)), found, named, spans)
        out.append(Traced(num.text, s, e, tuple([x for x in found if x not in weak] + weak), tuple(weak)))
    return out


def _value_only(num: Number, near: set[str], found: list[str], named: dict[str, set[str]],
                spans: list[tuple[str, str, list[tuple[Number, int, int]]]]) -> list[str]:
    """The sources of a figure that match it in value only, while another source also
    shares words with the figure's sentence: MO's "$3.0 billion credit facility" traced to
    a quote on the facility and to one on $3.0 billion of settlement payments. A quote is
    read around the matched number. A source with no words to compare (a table row with
    no label) is not judged, nor is a figure whose sources all lack shared words (a price
    is "At $117.87", which names nothing)."""
    words: dict[str, set[str]] = {x: named[x] for x in found if x in named}
    for label, text, sp in spans:
        if label in found:
            words.setdefault(label, set()).update(
                w for n, a, b in sp if _matches(num, [], [n]) for w in _words(text[max(0, a - 80):b + 40]))
    shared = [x for x in found if words.get(x, set()) & near]
    if not shared:
        return []
    # An item shared as a calculation's input ("m32 (input to c9)") is shared as itself.
    items = {x.split(" (input to ", 1)[0] for x in shared}
    return [x for x in found if x in words and words[x] and x not in shared and x.split(" (input to ", 1)[0] not in items]


_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_MONTH = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?"
          r"|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?")
_DATES = re.compile(
    r"(?P<iso>\b(?P<y1>\d{4})-(?P<m1>\d{2})-(?P<d1>\d{2})\b)"
    rf"|(?P<dmy>\b(?P<d2>\d{{1,2}})\s+(?P<m2>{_MONTH})\s+(?P<y2>\d{{4}})\b)"
    rf"|(?P<mdy>\b(?P<m3>{_MONTH})\s+(?P<d3>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<y3>\d{{4}})\b)"
    rf"|(?P<my>\b(?P<m4>{_MONTH})\s+(?P<y4>\d{{4}})\b)")


def dates_in(text: str) -> list[tuple[str, int, int, int, int, int | None]]:
    """Dates written in ``text``: (as written, start, end, year, month, day or None for
    "June 2025")."""
    out = []
    for m in _DATES.finditer(text):
        g = m.groupdict()
        if g["iso"]:
            y, mo, d = int(g["y1"]), int(g["m1"]), int(g["d1"])
        elif g["dmy"]:
            y, mo, d = int(g["y2"]), _MONTHS[g["m2"][:3].lower()], int(g["d2"])
        elif g["mdy"]:
            y, mo, d = int(g["y3"]), _MONTHS[g["m3"][:3].lower()], int(g["d3"])
        else:
            y, mo, d = int(g["y4"]), _MONTHS[g["m4"][:3].lower()], None
        if 1 <= mo <= 12:
            out.append((m.group(0), m.start(), m.end(), y, mo, d))
    return out


def trace_dates(p: Paragraph, request: Request, claims: dict[str, Claim], m_by_id: dict[str, Metric],
                c_by_id: dict[str, ContextItem], documents: dict[str, Document] | None = None) -> list[Traced]:
    """Each date in the paragraph ("2024-12-31", "1 October 2026", "June 2025"), with the
    cited fields that hold it: a metric's data date, period or public date, a context
    item's date, track record or definition, a quote's filing date or text, or the as-of
    date. For the reviewer only:
    no gate rests on it."""
    held: list[tuple[str, str]] = [("the as-of date", request.as_of.isoformat())]
    for mid in p.metric_ids:
        if mid in m_by_id:
            m = m_by_id[mid]
            held += [(f"{mid} data date", m.as_of.isoformat()), (f"{mid} period", m.period or "")]
            if m.available_date:
                held.append((f"{mid} public date", m.available_date.isoformat()))
    for x in p.context_ids:
        if x in c_by_id:
            item = c_by_id[x]
            held += [(f"{x} date", item.as_of.isoformat()), (f"{x} track record", item.track_record or ""),
                     (f"{x} definition", item.definition or "")]
    for cid in p.claim_ids:
        for e in claims[cid].evidence if cid in claims else []:
            doc = (documents or {}).get(e.doc_id)
            if doc is not None:
                held.append((f"{cid} quote's filing date", doc.filed.isoformat()))
            held.append((f"{cid} quote", e.quote))
            if lead := before(e):
                held.append((f"{cid} text before the quote", lead))
    known = [(label, y, mo, d) for label, s in held for _, _, _, y, mo, d in dates_in(s)]
    out = []
    for text, start, end, y, mo, d in dates_in(p.text):
        found = [label for label, ky, km, kd in known if (ky, km) == (y, mo) and (d is None or kd in (None, d))]
        out.append(Traced(text, start, end, tuple(dict.fromkeys(found))))
    return out


# -- dates a ratio mixes ---------------------------------------------------------------

_SPECIAL = re.compile(r"\bspecial (?:cash )?dividend", re.I)
_PAID = re.compile(r"\b(?:paid|payable|distributed)\b", re.I)


def later_payouts(claims: dict[str, Claim], after: date, until: date) -> dict[str, date]:
    """Claims whose quotes give a special dividend paid after the balance sheet date and by
    the last close: claim id -> the day it was paid."""
    out = {}
    for cid, c in claims.items():
        for e in c.evidence:
            text = f"{before(e) or ''} {e.quote}"
            if not _SPECIAL.search(text):
                continue
            for _, start, _, y, mo, d in dates_in(text):
                if d and _PAID.search(text, max(0, start - 40), start) and after < date(y, mo, d) <= until:
                    out[cid] = date(y, mo, d)
    return out


def check_later_payouts(memo: DraftMemo, claims: dict[str, Claim], metrics: list[Metric], stage: str) -> list[Flag]:
    """EV/EBITDA takes market cap at the last close and net debt at the balance sheet date.
    A special dividend paid between the two has left the share price but not the cash, so
    the multiple is too low (COST, 2027-01-01: 30.2x, 31.1x with the $13.3B paid in
    December). Blocks until a cited calculation puts the payment in."""
    by_name, by_id = {m.name: m for m in metrics}, {m.id: m for m in metrics}
    ev, debt, cap = (by_name.get(n) for n in ("ev_to_ebitda", "net_debt", "market_cap"))
    if ev is None or debt is None or cap is None or None in (ev.value, debt.value, cap.value):
        return []
    at = next((f"p{i}" for i, p in enumerate(memo.paragraphs, 1) if ev.id in p.metric_ids), None)
    paid = later_payouts(claims, debt.as_of, cap.as_of) if at else {}
    if not paid:
        return []

    def rests_on(mid: str) -> set[str]:
        """Everything a calculation uses, through the calculations it is built on."""
        m, out = by_id.get(mid), set()
        for u in m.snapshot_id[5:].split(";") if m and m.snapshot_id.startswith("calc:") else []:
            out |= {u.split("[", 1)[0], *(rests_on(u) if u != mid else ())}
        return out

    for mid in {x for p in memo.paragraphs for x in p.metric_ids}:
        used = rests_on(mid)
        if used & set(paid) and used & {ev.id, cap.id}:
            return []
    cid, day = next(iter(paid.items()))
    return [Flag(code="later_payout", ref=at, stage=stage, message=(
        f"EV/EBITDA ({ev.id}) sets the price of {cap.as_of} against net debt at {debt.as_of}, before the special dividend "
        f"{cid} quotes, paid {day}. Add a calculation with the payment in net debt, {ev.id} * (1 + <the payment in dollars> / "
        f"({cap.id} + {debt.id})), and state it beside the reported multiple"))]


# -- the memo --------------------------------------------------------------------------

# Prose that names the workstation's parts rather than the sources: "Claim b6 ties these to the
# deal", "Code taxes both", "which the claim reads as", "the bear claim that", "metrics m1 and m2",
# "context items". Reviewers of the fourth normalised pass marked it. An id in brackets is a
# citation ("claims (b14)" are legal claims), and "the metric" or "a reviewer should" are not
# caught: they read as plain English.
PIPELINE_WORDS = re.compile(
    r"\b(?:claim|calculation|metric|context item|quote)s?\s+[a-z]{1,2}\d+\b"
    r"|\b(?:according to|per|in) the (?:bear |bull )?claim\b"
    r"|\bthe (?:bear |bull )?claim(?: summary)? (?:reads|says|states|places|attributes|puts|gives|cites)\b"
    r"|\bclaim summary\b|\bthe (?:bear|bull) claim\b"
    r"|\bcode (?:tax|comput|print|tak|appl|add|remov|check|calculat|derive)\w*"
    r"|\bcontext items?\b|\bthe (?:drafter|verifier)\b|\bworkstation\b"
    r"|(?-i:\bi\d{1,2}\b)", re.I)      # a one-off item's id (oneoffs.py)


def check_memo(memo: DraftMemo, request: Request, claims: dict[str, Claim], dropped: dict[str, str],
               metrics: list[Metric], context: list[ContextItem], stage: str = "memo",
               documents: dict[str, Document] | None = None) -> list[Flag]:
    flags: list[Flag] = []
    m_by_id, c_by_id = {m.id: m for m in metrics}, {c.id: c for c in context}
    doc_ints = doc_integers(documents)
    cited_claims: set[str] = set()
    for i, p in enumerate(memo.paragraphs):
        ref = f"p{i + 1}"
        if not (p.claim_ids or p.metric_ids or p.context_ids) and p.kind != "limitations":
            flags.append(Flag(code="uncited_claim", ref=ref, stage=stage, message=f"paragraph {i + 1} cites nothing"))
        for cid in p.claim_ids:
            cited_claims.add(cid)
            if cid in dropped:
                flags.append(Flag(code="uncited_claim", ref=ref, stage=stage,
                                  message=f"paragraph {i + 1} rests on claim {cid}, which failed: {dropped[cid]}"))
            elif cid not in claims:
                flags.append(Flag(code="uncited_claim", ref=ref, stage=stage,
                                  message=f"paragraph {i + 1} cites unknown claim {cid}"))
        for mid in p.metric_ids:
            if mid not in m_by_id:
                flags.append(Flag(code="uncited_claim", ref=ref, stage=stage,
                                  message=f"paragraph {i + 1} cites unknown metric {mid}"))
        for xid in p.context_ids:
            item = c_by_id.get(xid)
            if item is None:
                flags.append(Flag(code="uncited_claim", ref=ref, stage=stage,
                                  message=f"paragraph {i + 1} cites unknown context {xid}"))
            elif item.is_forecast and not item.track_record:
                flags.append(Flag(code="skill_not_stated", ref=ref, stage=stage,
                                  message=f"paragraph {i + 1} uses {item.name}, a forecast with no measured track record"))

        words = list(dict.fromkeys(m.group(0) for m in PIPELINE_WORDS.finditer(p.text)))
        if words:
            flags.append(Flag(code="pipeline_wording", ref=ref, stage=stage, message=(
                f"paragraph {i + 1} names the workstation's parts ({'; '.join(repr(w) for w in words)}): "
                "say what the source is (the 10-Q says, our calculation) and cite its id in brackets")))

        # Every number must come from a cited metric, calculation or context item, or from
        # the verified quotes of a cited claim.
        for t in trace_numbers(p, request, claims, m_by_id, c_by_id, doc_ints):
            if not t.sources:
                flags.append(Flag(code="number_mismatch", ref=ref, stage=stage,
                                  message=f"paragraph {i + 1}: {t.text!r} matches no cited metric or source"))

    for cid, claim in claims.items():
        if claim.role == "bear" and cid not in cited_claims:
            if not memo.omitted().get(cid, "").strip():
                flags.append(Flag(code="bear_case_dropped", ref=cid, stage=stage,
                                  message=f"bear-case claim {cid} is neither in the memo nor listed as omitted"))
    return flags
