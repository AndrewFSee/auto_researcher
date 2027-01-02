"""Repair: fix the paragraphs a failed draft's checks name, instead of redrafting the memo.

In the 2026-10-15 pilots every redraft was triggered by one to three figures, yet a
redraft rewrote the whole memo and roughly doubled its cost. A repair returns only the
named paragraphs, rewritten, plus any calculations, omissions or added paragraphs the
problems need. Code splices them in, and the repaired memo is checked again from
scratch like any draft: the repair cannot clear a flag, only remove its cause.
"""

from __future__ import annotations

import re

from .schemas import DraftMemo, Flag, MemoRepair

# The ids code computes for a valuation: v1 to v4 and k1g ... k3r.
VALUATION_IDS = re.compile(r"v\d+|k\d+[gmxer]")
# The ids code computes from the one-offs: n1 to n7 and o1, o2, ...
ONE_OFF_IDS = re.compile(r"[no]\d+")

REPAIR_TASK = (
    "A draft memo failed the checks listed in problems. Fix exactly those problems and change nothing else. "
    "Return each paragraph a problem names (by its ref, p1, p2, ... as numbered in memo), rewritten whole, "
    "keeping what it says where the evidence supports it; or list its ref in drop if it cannot be supported. "
    "For a figure with no source, cite the metric, claim or calculation that holds it, add a calculation, or "
    "remove the figure. For a failed calculation, return a corrected one with the same id, or drop it and "
    "fix the paragraphs that cite it. For a rejected one-off, return the whole normalisation with the item "
    "corrected or removed, and fix the paragraphs that cite it or n1, n2, n3. For a one-off item not accounted for, return the "
    "whole normalisation with it taken out or explained, and rewrite the paragraphs that state the one-offs to match. For a rejected or unstated "
    "valuation, return the whole valuation corrected, and fix or add the paragraphs that state it. For a bear-case claim the memo neither uses nor omits, add a paragraph "
    "that uses it or list it in omitted_claims with a reason. For wording that names the workstation's parts, "
    "rewrite the sentence to say what the source is. Paragraphs no problem names stay as they are. "
    "The memo's rules, which the fixed paragraphs must follow: "
)   # the orchestrator appends the drafting task

VERIFY_REPAIR_TASK = (
    "A second reader tested this draft memo against its evidence. problems lists the statements it faulted, by "
    "paragraph (p1, p2, ... as numbered in memo), each with what it says the evidence shows. Take each one back to the "
    "evidence and decide whether the reader is right. If so, correct the statement so that it says what the evidence "
    "shows, with the right figure, period, sign, base or hedge, and correct whatever else in that paragraph rests on it, "
    "its opening sentence included. Prefer a correct statement to a deleted one: remove it only if nothing true and "
    "useful is left. If the evidence shows the reader is mistaken, leave the statement as it is. Change nothing else, and "
    "never mention the check or that something was corrected. Return each paragraph you change, by its ref, rewritten "
    "whole; list a ref in drop only if the whole paragraph cannot be supported. For a wrong calculation, return a "
    "corrected one with the same id. Where the fault is in a one-off (its amount, tax or period, or one left out that the "
    "evidence dates to the window), return the whole normalisation corrected; where it is in a 12-month case's assumption, "
    "the whole valuation corrected; code computes the figures again. Paragraphs no problem names stay as they are. "
    "The memo's rules, which the fixed paragraphs must follow: "
)   # the orchestrator appends the drafting task


def repairable(flags: list[Flag]) -> set[str]:
    """The paragraph refs the blocking flags name: only these may be replaced or dropped;
    "normalisation" when a one-off was rejected or not accounted for; and "valuation" when the valuation was."""
    out = {f.ref for f in flags if f.blocking and f.ref and f.ref.startswith("p") and f.ref[1:].isdigit()}
    if any(f.blocking and f.code in ("one_off_rejected", "one_off_unaddressed") for f in flags):
        out.add("normalisation")
    if any(f.blocking and f.code == "valuation_rejected" for f in flags):
        out.add("valuation")
    return out


def verifier_scope(memo: DraftMemo, faulted: set[str]) -> set[str]:
    """What a repair of the verifier's faults may change: the faulted paragraphs, and the
    one-offs or the valuation where such a paragraph states figures computed from them."""
    ids = {x for i, p in enumerate(memo.paragraphs, 1) if f"p{i}" in faulted for x in p.metric_ids}
    return (set(faulted) | ({"normalisation"} if any(ONE_OFF_IDS.fullmatch(x) for x in ids) else set())
            | ({"valuation"} if any(VALUATION_IDS.fullmatch(x) for x in ids) else set()))


def apply_repair(memo: DraftMemo, repair: MemoRepair, allowed: set[str] | None) -> tuple[DraftMemo, list[str]]:
    """(the repaired memo, notes on changes refused). Replacements and drops apply only to
    the refs in ``allowed``; added paragraphs go before the limitations paragraphs."""
    refused: list[str] = []
    allowed = allowed if allowed is not None else {  # a revision may change anything
        *(f"p{i}" for i in range(1, len(memo.paragraphs) + 1)), "normalisation", "valuation"}
    paras = {f"p{i}": p for i, p in enumerate(memo.paragraphs, 1)}
    if "valuation" in allowed:   # the paragraphs that state the valuation may change with it
        allowed = allowed | {r for r, p in paras.items() if any(VALUATION_IDS.fullmatch(x) for x in p.metric_ids)}
    if "normalisation" in allowed:   # and those that state the one-offs, with the one-offs
        allowed = allowed | {r for r, p in paras.items() if any(ONE_OFF_IDS.fullmatch(x) for x in p.metric_ids)}
    for fix in repair.fixes:
        if fix.ref in allowed and fix.ref in paras:
            paras[fix.ref] = fix.paragraph
        else:
            refused.append(f"fix of {fix.ref}: no problem named it")
    for ref in repair.drop:
        if ref in allowed and ref in paras:
            del paras[ref]
        else:
            refused.append(f"drop of {ref}: no problem named it")
    kept = list(paras.values())
    at = next((i for i, p in enumerate(kept) if p.kind == "limitations"), len(kept))
    kept[at:at] = [p.model_copy(update={"kind": "analysis"}) for p in repair.added]

    omitted = {o.claim_id: o for o in memo.omitted_claims}
    omitted.update({o.claim_id: o for o in repair.omitted_claims})
    calcs = {c.id: c for c in memo.calculations if c.id not in set(repair.drop_calculations)}
    calcs.update({c.id: c for c in repair.calculations})
    normalisation = memo.normalisation
    if repair.normalisation is not None:
        if "normalisation" in allowed:
            normalisation = repair.normalisation
        else:
            refused.append("normalisation: no problem named it")
    valuation = memo.valuation
    if repair.valuation is not None:
        if "valuation" in allowed:
            valuation = repair.valuation
        else:
            refused.append("valuation: no problem named it")
    return memo.model_copy(update={"paragraphs": kept, "omitted_claims": list(omitted.values()),
                                   "calculations": list(calcs.values()), "normalisation": normalisation,
                                   "valuation": valuation}), refused
