"""
Build the review page for a workstation pilot: every memo with its evidence, and a
verdict per paragraph and per memo that the reviewer marks on the published page.

    python scripts/workstation_review.py data/workstation/pilots/2026-10-15_10.json

Writes data/workstation/review/<pilot>.html from the template
src/auto_researcher/workstation/review_template.html. The page stores its marks in the
artifact's database (collection ``reviews``, one document per run), where Claude reads
them back.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from auto_researcher.workstation import gates  # noqa: E402
from auto_researcher.workstation.batch import BATCH_DISCOUNT  # noqa: E402
from auto_researcher.workstation.claude import call_cost  # noqa: E402
from auto_researcher.workstation.schemas import (  # noqa: E402
    BLOCKING, ContextItem, Document, DraftMemo, Evidence, Metric, Request, ResearchNotes)

TEMPLATE = ROOT / "src" / "auto_researcher" / "workstation" / "review_template.html"
RUNS = ROOT / "data" / "workstation" / "runs"
OUT = ROOT / "data" / "workstation" / "review"


# The verifier's findings: left off the page with --blind, so the reviewer's marks test it.
VERIFIER_FLAGS = {"unsupported_statement"}


def figures(state: dict) -> list[list[dict]]:
    """For each paragraph of the final draft, where each figure and date in it comes from
    (gates.trace_numbers, the number gate's own matching, and gates.trace_dates). Where a
    date and a number overlap ("24 July 2026"), the date comes first and the page shows it."""
    req = Request.model_validate(state["request"])
    docs = {k: Document.model_validate(v) for k, v in state["documents"].items()}
    added = {k: [Evidence.model_validate(e) for e in v] for k, v in (state.get("claim_quotes") or {}).items()}
    claims = {}
    for slot in ("research_notes", "bear_notes"):
        if state.get(slot):
            kept, _, _ = gates.gate_claims(ResearchNotes.model_validate(state[slot]), docs, req.as_of, "claims")
            claims.update({c.id: c for c in gates.apply_claim_quotes(kept, added)})
    m_by_id = {m["id"]: Metric.model_validate(m) for m in [*state["metrics"], *(state.get("calculations") or [])]}
    c_by_id = {c["id"]: ContextItem.model_validate(c) for c in state["context"]}
    doc_ints = gates.doc_integers(docs)
    out = []
    for p in DraftMemo.model_validate(state["drafts"][-1]).paragraphs:
        traced = [("number", t) for t in gates.trace_numbers(p, req, claims, m_by_id, c_by_id, doc_ints)]
        traced += [("date", t) for t in gates.trace_dates(p, req, claims, m_by_id, c_by_id, docs)]
        out.append(sorted(({"kind": k, "text": t.text, "start": t.start, "end": t.end, "sources": list(t.sources)}
                           for k, t in traced), key=lambda f: (f["start"], f["kind"] == "number")))
    return out


def memo_data(row: dict, hide: set[str] = frozenset()) -> dict:
    folder = RUNS / row["run"]
    packet = json.loads((folder / "packet.json").read_text(encoding="utf-8"))
    state = json.loads((folder / "state.json").read_text(encoding="utf-8"))
    kinds = [p.get("kind", "analysis") for p in state["drafts"][-1]["paragraphs"]]
    traced = figures(state)
    # A claim whose stated figures no quote holds is flagged on the claim, not the memo:
    # most memos have a dozen such claims, and only the cited ones matter to a paragraph.
    unquoted = {f["ref"]: f["message"] for f in packet["flags"] if f["code"] == "unquoted_figure"}
    # What the memo's calls cost when they were made (a rerun served from the cache logs
    # them at no cost), at batch prices.
    audit = [json.loads(line) for line in (folder / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    calls = next((e["calls"] for e in audit if e["event"] == "llm_usage"), [])
    cost = sum((call_cost(c["model"], c["usage"]) or 0) * BATCH_DISCOUNT for c in calls if c.get("usage"))
    paragraphs = []
    for p, kind, figs in zip(packet["paragraphs"], kinds, traced):
        paragraphs.append({
            "ref": p["ref"], "section": p["section"], "kind": kind, "text": p["text"], "figures": figs,
            "claims": [{"id": c["id"], "role": c["role"], "text": c["text"], "quotes": c["quotes"],
                        "unquoted": unquoted.get(c["id"])} for c in p["claims"]],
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("pilot", type=Path)
    ap.add_argument("--blind", action="store_true", help="leave the verifier's advisory flags off the page")
    ap.add_argument("--title", default="Memo Review Desk", help="the page's title")
    ap.add_argument("--spent", type=float, help="total spent on the pilot's runs, if more than these memos cost")
    args = ap.parse_args()
    pilot = json.loads(args.pilot.read_text(encoding="utf-8"))
    hide = VERIFIER_FLAGS if args.blind else set()
    memos = [memo_data(r, hide) for r in pilot["memos"] if r.get("run")]
    cost = sum(m["cost"] for m in memos)
    data = {"as_of": pilot["as_of"], "cost": round(cost, 2), "spent": args.spent, "memos": memos}
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/", blob)
    html = html.replace("<title>Memo Review Desk</title>", f"<title>{args.title}</title>", 1)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{args.pilot.stem}.html"
    out.write_text(html, encoding="utf-8")
    print(f"{out} ({len(html) / 1e3:.0f} kB, {len(memos)} memos, "
          f"{sum(len(m['paragraphs']) for m in memos)} paragraphs)")


if __name__ == "__main__":
    main()
