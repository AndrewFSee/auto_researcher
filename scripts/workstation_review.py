"""
Build the review page for a workstation pilot: every memo with its evidence, and a
verdict per paragraph and per memo that the reviewer marks on the published page.

    python scripts/workstation_review.py data/workstation/pilots/2026-10-15_10.json

Writes data/workstation/review/<pilot>.html from the template
src/auto_researcher/workstation/review_template.html. With --blind-md it also writes each
memo as markdown, without the verifier's flags, to data/workstation/review/blind/<pilot>/,
for a reviewer that reads files: the run folder's memo.md carries those flags. With
--mask LABEL, the page and the copies are named LABEL and show no draft counts or costs,
so a reviewer comparing two versions of the same memos cannot tell which was repaired.
Given several pilots, the page holds all their memos for one sitting (a jury's marks drift
between sittings, so versions are compared only within one): with --mask, the memos are
shuffled, a ticker that appears more than once is labelled CL-a, CL-b in that shuffled
order, and the key from label to run is written to data/workstation/review/keys/<LABEL>.json,
outside the blind copies.
The page stores its marks in the artifact's database (collection ``reviews``, one
document per run), where Claude reads them back.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Mapping
from datetime import date
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from auto_researcher.workstation import gates  # noqa: E402
from auto_researcher.workstation.batch import BATCH_DISCOUNT  # noqa: E402
from auto_researcher.workstation.claude import call_cost  # noqa: E402
from auto_researcher.workstation.packet import ReviewPacket, to_markdown  # noqa: E402
from auto_researcher.workstation.schemas import (  # noqa: E402
    BLOCKING, Claim, ContextItem, Document, DraftMemo, Evidence, Metric, Request, ResearchNotes)
from auto_researcher.workstation.tools.filings import LakeFilings  # noqa: E402

TEMPLATE = ROOT / "src" / "auto_researcher" / "workstation" / "review_template.html"
RUNS = ROOT / "data" / "workstation" / "runs"
OUT = ROOT / "data" / "workstation" / "review"


# The verifier's findings, and the note that its model's training runs past the as-of date:
# left off the page with --blind, so the reviewer's marks test it.
VERIFIER_FLAGS = {"unsupported_statement", "llm_lookahead"}


@cache
def _passages(ticker: str, as_of: date) -> dict[str, Document]:
    return {d.doc_id: d for d in LakeFilings().documents(ticker, as_of)}


def show_lead_ins(packet: dict, state: dict, passages: Mapping[str, Document] | None = None) -> None:
    """Give a run made before packets kept the filing's text ahead of each quote the same
    text a current run shows, from the same filings. Without it a page that sets an old
    version beside a new one gives the versions away, and only the old one's quotes lack
    their headings and periods."""
    quotes = [q for p in packet["paragraphs"] for c in p["claims"] for q in c["quotes"]]
    if not quotes or any("before" in q for q in quotes):
        return
    if passages is None:
        req = Request.model_validate(state["request"])
        passages = _passages(req.ticker, req.as_of)
    for k, d in state["documents"].items():
        # Passages now open with the end of the one before; anything else is another text.
        if k in passages and passages[k].text.endswith(d["text"]):
            d["text"] = passages[k].text
    for q in quotes:
        q["before"] = gates.lead_in(q["quote"], state["documents"][q["doc_id"]]["text"])


def drafter_claims(state: dict) -> dict[str, Claim]:
    """The claims as the drafter saw them: gated, with the quotes the code added."""
    req = Request.model_validate(state["request"])
    docs = {k: Document.model_validate(v) for k, v in state["documents"].items()}
    added = {k: [Evidence.model_validate(e) for e in v] for k, v in (state.get("claim_quotes") or {}).items()}
    claims = {}
    for slot in ("research_notes", "bear_notes"):
        if state.get(slot):
            kept, _, _ = gates.gate_claims(ResearchNotes.model_validate(state[slot]), docs, req.as_of, "claims")
            claims.update({c.id: c for c in gates.with_lead_ins(gates.apply_claim_quotes(kept, added), docs)})
    return claims


def figures(state: dict, claims: dict[str, Claim]) -> list[list[dict]]:
    """For each paragraph of the final draft, where each figure and date in it comes from
    (gates.trace_numbers, the number gate's own matching, and gates.trace_dates). Where a
    date and a number overlap ("24 July 2026"), the date comes first and the page shows it."""
    req = Request.model_validate(state["request"])
    docs = {k: Document.model_validate(v) for k, v in state["documents"].items()}
    m_by_id = {m["id"]: Metric.model_validate(m) for m in [*state["metrics"], *(state.get("calculations") or [])]}
    c_by_id = {c["id"]: ContextItem.model_validate(c) for c in state["context"]}
    doc_ints = gates.doc_integers(docs)
    out = []
    for p in DraftMemo.model_validate(state["drafts"][-1]).paragraphs:
        traced = [("number", t) for t in gates.trace_numbers(p, req, claims, m_by_id, c_by_id, doc_ints)]
        traced += [("date", t) for t in gates.trace_dates(p, req, claims, m_by_id, c_by_id, docs)]
        out.append(sorted(({"kind": k, "text": t.text, "start": t.start, "end": t.end, "sources": list(t.sources),
                            "value_only": list(t.value_only)}
                           for k, t in traced), key=lambda f: (f["start"], f["kind"] == "number")))
    return out


def unquoted(figs: list[dict], claim: Claim | None) -> str | None:
    """A claim's figures that no quote holds, shown under the claim only where they explain
    a figure of the paragraph that nothing it cites holds: the rest concern the drafter."""
    untraced = [gates.Traced(f["text"], f["start"], f["end"], ()) for f in figs if f["kind"] == "number" and not f["sources"]]
    got = gates.unquoted_stated(untraced, claim) if claim and untraced else []
    return (f"this paragraph uses {', '.join(got)} from the claim's wording, which none of its quotes hold"
            if got else None)


def memo_data(row: dict, hide: frozenset[str] | set[str] = frozenset()) -> dict:
    folder = RUNS / row["run"]
    packet = json.loads((folder / "packet.json").read_text(encoding="utf-8"))
    state = json.loads((folder / "state.json").read_text(encoding="utf-8"))
    show_lead_ins(packet, state)
    kinds = [p.get("kind", "analysis") for p in state["drafts"][-1]["paragraphs"]]
    claims = drafter_claims(state)
    traced = figures(state, claims)
    # What the memo's calls cost when they were made (a rerun served from the cache logs
    # them at no cost), at batch prices.
    audit = [json.loads(line) for line in (folder / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    calls: list[dict] = next((e["calls"] for e in audit if e["event"] == "llm_usage"), [])
    cost = sum((call_cost(c["model"], c["usage"]) or 0) * BATCH_DISCOUNT for c in calls if c.get("usage"))
    paragraphs = []
    for p, kind, figs in zip(packet["paragraphs"], kinds, traced):
        paragraphs.append({
            "ref": p["ref"], "section": p["section"], "kind": kind, "text": p["text"], "figures": figs,
            "claims": [{"id": c["id"], "role": c["role"], "text": c["text"], "quotes": c["quotes"],
                        "unquoted": unquoted(figs, claims.get(c["id"]))} for c in p["claims"]],
            "metrics": [{k: m.get(k) for k in ("id", "name", "value", "unit", "source", "as_of", "available_date", "period", "definition")}
                        for m in p["metrics"]],
            "context": [{k: x.get(k) for k in ("id", "name", "value", "unit", "source", "as_of", "track_record", "definition")}
                        for x in p["context"]],
            "flags": [{"code": f["code"], "message": f["message"]} for f in p["flags"] if f["code"] not in hide],
        })
    return {"ticker": row["ticker"], "run": row["run"], "title": packet["title"], "cost": round(cost, 4),
            "drafts": row.get("drafts", len(state["drafts"])), "paragraphs": paragraphs,
            "flags": [{"code": f["code"], "ref": f.get("ref"), "message": f["message"], "blocking": BLOCKING[f["code"]]}
                      for f in packet["flags"] if f["code"] not in hide and f["code"] != "unquoted_figure"],
            "omitted": packet["omitted_claims"], "dropped": packet["dropped_claims"], "gaps": packet["gaps"]}


def blind_markdown(row: dict, hide: frozenset[str] | set[str] = VERIFIER_FLAGS) -> str:
    """A memo as memo.md shows it, without the flags in ``hide``, and with each paragraph
    led by its number on the review page."""
    raw = json.loads((RUNS / row["run"] / "packet.json").read_text(encoding="utf-8"))
    show_lead_ins(raw, json.loads((RUNS / row["run"] / "state.json").read_text(encoding="utf-8")))
    packet = ReviewPacket.model_validate(raw)
    packet = packet.model_copy(update={
        "flags": [f for f in packet.flags if f.code not in hide],
        "paragraphs": [p.model_copy(update={"text": f"**{p.ref}.** {p.text}"}) for p in packet.paragraphs]})
    return to_markdown(packet)


def shuffle_versions(rows: list[dict], label: str) -> None:
    """Shuffle in place, drawing again until each pilot's memo comes first for about as many tickers as the others',
    so a reviewer who marks the first copy differently from the second does not favour one version."""
    rng = random.Random(label)
    pilots = {r["pilot"] for r in rows}
    tickers = [r["ticker"] for r in rows]
    for _ in range(1000):
        rng.shuffle(rows)
        first: dict[str, str] = {}
        for r in rows:
            if tickers.count(r["ticker"]) > 1:
                first.setdefault(r["ticker"], r["pilot"])
        led = [list(first.values()).count(p) for p in pilots]
        if max(led) - min(led) <= 1:
            return


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("pilot", type=Path, nargs="+", help="one pilot summary, or several to mark in one sitting")
    ap.add_argument("--blind", action="store_true", help="leave the verifier's advisory flags off the page")
    ap.add_argument("--blind-md", action="store_true",
                    help="also write each memo as markdown without the verifier's flags, for a reviewer that reads files")
    ap.add_argument("--mask", metavar="LABEL",
                    help="name the outputs LABEL and leave out draft counts and costs, to compare versions blind")
    ap.add_argument("--title", default="Memo Review Desk", help="the page's title")
    ap.add_argument("--spent", type=float, help="total spent on the pilot's runs, if more than these memos cost")
    args = ap.parse_args()
    pilots = [json.loads(p.read_text(encoding="utf-8")) for p in args.pilot]
    if len({p["as_of"] for p in pilots}) != 1:
        ap.error("the pilots have different as-of dates")
    pilot = pilots[0]
    rows = [{**r, "pilot": path.stem} for path, p in zip(args.pilot, pilots) for r in p["memos"] if r.get("run")]
    if len(pilots) > 1:
        if not args.mask:
            ap.error("several pilots go on one page only with --mask")
        shuffle_versions(rows, args.mask)
        seen: dict[str, int] = {}
        for r in rows:
            seen[r["ticker"]] = seen.get(r["ticker"], 0) + 1
        count: dict[str, int] = {}
        for r in rows:
            t = r["ticker"]
            if seen[t] > 1:
                count[t] = count.get(t, 0) + 1
                r["label"] = f"{t}-{'abcdefgh'[count[t] - 1]}"
        keys = OUT / "keys"
        keys.mkdir(parents=True, exist_ok=True)
        (keys / f"{args.mask}.json").write_text(json.dumps(
            {r.get("label", r["ticker"]): {"run": r["run"], "pilot": r["pilot"]} for r in rows}, indent=1),
            encoding="utf-8")
    hide = VERIFIER_FLAGS if args.blind else set()
    memos = [{**memo_data(r, hide), "ticker": r.get("label", r["ticker"])} for r in rows]
    cost = sum(m["cost"] for m in memos)
    data: dict = {"as_of": pilot["as_of"], "cost": round(cost, 2), "spent": args.spent, "memos": memos}
    if args.mask:
        data.update(cost=None, spent=None, memos=[{**m, "drafts": None, "cost": None} for m in memos])
    name = args.mask or args.pilot[0].stem
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/", blob)
    html = html.replace("<title>Memo Review Desk</title>", f"<title>{args.title}</title>", 1)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{name}.html"
    out.write_text(html, encoding="utf-8")
    print(f"{out} ({len(html) / 1e3:.0f} kB, {len(memos)} memos, "
          f"{sum(len(m['paragraphs']) for m in memos)} paragraphs)")
    if args.blind_md:
        folder = OUT / "blind" / name
        folder.mkdir(parents=True, exist_ok=True)
        for r in rows:
            (folder / f"{r.get('label', r['ticker'])}.md").write_text(blind_markdown(r), encoding="utf-8")
        print(f"{folder} ({len(memos)} memos without the verifier's flags)")


if __name__ == "__main__":
    main()
