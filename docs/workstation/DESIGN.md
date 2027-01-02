# Research workstation: design

Status: Phase 2 (real read-only tools and the Claude client), not yet run live. Written 2026-11-21.

The workstation answers a request like *"Prepare a memo on ACME as of 2026-11-20:
earnings quality, leverage, downside risks"* with a **review packet**: a memo whose
every material sentence links to a verified quote from a filing or to a number a
tool computed, plus the flags a reviewer must clear before using it. It drafts and
assembles research; it never trades or recommends a position size.

It follows the governed-workstation pattern in *Large Language Models in Finance*
(Noguer i Alonso), sections 5.1.3-5.1.5, 5.3.5, 5.4.11-5.4.13, 5.7, 7.1.4 and 7.4.4,
and adds things the book does not have: an as-of date on every run, tools that
state their own measured skill, and memos that can be scored later.

## Principles

1. **The model proposes; code disposes.** LLM output is a proposal. Deterministic
   gates (schema, quote matching, number reconciliation, as-of, staleness) decide
   whether it enters the memo. A failed check rejects or escalates; it never
   "repairs" the claim. No path bypasses the gates.
2. **Point in time.** Every run has an `as_of` date. Agents see only what was
   public by then (filings by filing date, prices to the close of `as_of`, published
   companion data by its own date). Code enforces this, not the prompt: filing
   searches span years, so later filings are dropped before an agent sees them (and
   the drop is logged); a metric or context tool asked for `as_of` that returns later
   data is broken, so that raises a blocking flag. Each tool also declares how old
   its data may be (`max_age_days`: monthly macro data, daily prices).
3. **Structured before prose.** Specialists return typed objects (claims, evidence,
   metrics, flags). The prose memo is written last, from those objects, and each
   paragraph lists the claim ids it rests on.
4. **Numbers come from code.** A metric is computed by a tool from data, with a
   snapshot id. The LLM may choose which metrics to show; any number in the memo
   must be a cited metric or context value, a number in a cited claim's verified
   quotes, or a calculation. A derived figure (a sum, ratio, share, yield) is a
   calculation the draft declares as a formula over metric ids, context ids and
   quoted numbers (`(f10["132.4"] - f10["91.3"]) * 1e9`); code evaluates it
   (`calc.py`, a whitelist of arithmetic parsed with `ast`) and it is cited like a
   metric, with its formula shown to the reviewer. A claim's own wording is the
   model's and never counts as a source.
5. **Tools carry their track record.** A tool whose output is a forecast or a signal
   declares its measured skill (from this repo's research log or the companion
   project's own walk-forward results). The memo must state it when it leans on one;
   it cannot present a signal tested as null here as an edge.
6. **Tool output is data, never instructions.** Retrieved text goes in the user turn,
   clearly delimited. Instruction-like text inside a filing raises a flag.
7. **The orchestrator has no override authority.** It can ask a specialist to redo
   work. It cannot clear a flag, drop a disagreement or invent missing evidence.
8. **Everything is recorded.** Each run writes its state, every tool call, the
   documents and snapshots used (with hashes) and a version vector: model, prompt,
   tool, schema and corpus versions.

## Roles

| Role | What it does | LLM? | Writes |
|---|---|---|---|
| Orchestrator | Parses the request into a plan (sections, questions, data needs); routes; asks for reruns; writes the memo from typed outputs | Claude Opus 5.5 | `plan`, `draft_memo` |
| Filing analyst | Retrieves passages from the company's 10-K/10-Q/8-K filings as of the date; returns claims, each with verbatim quotes | Claude Sonnet 5.5 (local Qwen3-8B fine-tune for numerical questions) | `research_notes` |
| Bear-case analyst | Looks for disconfirming evidence on its own (risk factors, auditor and accounting changes, going-concern language, litigation, customer concentration, covenant terms) | Claude Sonnet 5.5 | `bear_notes` |
| Data analyst | Computes point-in-time fundamentals, valuation, price and risk metrics | No (code) | `metrics` |
| Context analyst | Reads the market backdrop and per-stock companion outputs (below) with their track records | No (code); LLM only to phrase | `context` |
| One-off reader | Lists every one-off item the claims' quotes give an amount for; code checks each and the memo must account for it (`oneoffs.py`) | Claude Sonnet 5.5 | `one_off_items` (through the gate) |
| Evidence gate | Deterministic checks on every claim and on the memo | No | `flags` |
| Human reviewer | Approves, requests a revision, or rejects; the decision is logged | You | `decision` |

The bear-case analyst is a separate researcher with its own retrieval, not a critic
re-reading the draft: per section 5.4.12 a critic is worth having only where it has
independent evidence. Verification is the evidence gate's job.

## Tools

Read-only. Each takes `as_of` and returns data plus a snapshot id.

**From this repo (measured):**

| Tool | Source | Measured |
|---|---|---|
| `filings.list` / `filings.search` | sentiq's EDGAR lake (2018+) and `data/customers/early_10k` (2009-2017); sections via sentiq's locator; `llm/retrieval.py` BM25 + re-ranker | right table found 69%; answers right 77.6% end to end |
| `filings.notes` | the same filings' notes to the financial statements, by topic | notes found in 98% of 1,041 filings |
| `filings.one_offs` | the MD&A passages with the most sentences naming a one-off item and an amount: the 10-K, the latest 10-Q and the same quarter's 10-Q a year earlier | hold 67 of the 77 MD&A passages saved memos took one-offs from |
| `filings.ask_number` | FinQA fine-tune (local) | 95.3% within 1% given the right page |
| `fundamentals.asof` | `data/sec_fundamentals.py` (first-reported XBRL, usable after filing) | causality-tested |
| `prices.history` | TickerLake OHLCV (survivorship-free) or yfinance; not sentiq's Tradier files, which are a rolling window | - |
| `moat.tags` | `llm/moat.py` | 85% agreement with blind review; **has lookahead** for past dates |
| `customers.links` | `data/customers/` links 2009-2026 | 85% correct on a blind check |
| `research_log.findings` | `docs/results/` | the verdict of every study, e.g. earnings drift not tradeable after 2001 |

**From the companion projects, read from market-compass's published data
(`market-compass/data/<module>/`, with `manifest.json` timestamps):**

| Tool | Project | Gives | Note |
|---|---|---|---|
| `macro.regime` | macro-regime-nowcaster | recession probability, five macro factors; walk-forward history since 1967 | point-in-time history exists |
| `credit.stress` | credit-spread-analyzer | stress-regime probability, spreads, 5-day forecast; history since 1992 | |
| `vol.surface` | stochastic-vol-surface | ATM vol by tenor, skew, term structure and their percentiles; 41 underlyings | latest snapshot only on the hub |
| `augury.distribution` | augury | 1-63 day return bands, VaR/ES, P(up) with track record; 28 tickers | |
| `style.scores` | TickerLake | value and growth scores, ratios; S&P 500 | latest snapshot |
| `buybacks.status` | TickerLake | repurchases, authorization, blackout window | latest snapshot |
| `revisions.names` | TickerLake | 30/90-day EPS-estimate revisions | history starts when collection began |
| `tail_risk.scenarios` | tail-risk-scenario-engine | VaR/CVaR and stress scenarios for a portfolio | later: "what if this name is added" |

Hub tools that hold only today's snapshot can serve runs dated today only; for an
earlier `as_of` they return nothing rather than today's values. Later candidates:
haruspex event probabilities (macro event risk for the horizon), proteus-finance
break detection on the stock's returns.

## Workflow

1. **Plan.** The orchestrator turns the request into a `Plan`: sections, questions
   for each, metrics needed, and which context tools apply.
2. **Gather** (in parallel, each specialist gets only its slice of state): filing
   analyst, bear-case analyst, data analyst, context analyst.
3. **Gate the claims.** Every quote is matched against the stored filing text;
   unmatched quotes drop the claim, and the drop is logged. Then a reader lists the one-off
   items in the surviving quotes, and code dates each against the TTM and year-ago windows.
4. **Draft.** The orchestrator writes the memo from the surviving claims, metrics and
   context. Each paragraph lists its claim and metric ids.
5. **Gate the memo.** Each paragraph's claims exist and passed; every number in the
   prose matches a cited metric; nothing is dated after `as_of`; stale inputs are
   named; bear-case claims are not dropped (each is either in the memo or listed as
   omitted with a reason); claims leaning on a tool state its track record.
6. **Packet.** Memo, claims with evidence, metrics, context, flags, audit log, version
   vector, and the allowed actions. Blocking flags disable "approve".
7. **Close.** One last call reads the finished memo's open items against all its evidence:
   the gaps the filing analysts listed, what the verifiers still fault and, in a revision,
   your points. Code decides what goes: a finding only on a quote found word for word in the
   evidence it names, a gap only when known evidence answers it (`closing.py`).
8. **Review.** You approve, request a revision, escalate or reject. The decision is stored
   with the run. After `request_revision` with notes, `scripts/workstation.py revise <run_id>`
   makes the revision: a new run on the parent's stored evidence and memo, in which the
   filings are searched again only for your points, the writer may change any paragraph, and
   every check runs again. Points the closing check finds open get one more pass. It names its parent and lists each point as done, partly done, not
   done or disputed (`revise.py`). The parent run stays as it was.

## Flags

| Code | Blocking | Raised when |
|---|---|---|
| `quote_not_found` | no (claim dropped) | a quote is not in the cited document |
| `uncited_claim` | yes | a memo paragraph cites nothing, or cites a claim that failed verification or an input that was never fetched |
| `number_mismatch` | yes | a number in the prose matches no cited metric |
| `after_as_of` | yes | evidence or data is dated after `as_of` |
| `stale_input` | no | data older than its freshness limit |
| `missing_input` | no | a planned input could not be fetched, or metrics use a filing newer than any filing text retrieved (price-based metrics, dated at the last close, do not count) |
| `implausible_input` | no | TTM net income is above TTM revenue, so the revenue figure cannot carry a margin; the memo says so and has no valuation section |
| `bear_case_dropped` | yes | a bear-case claim neither appears nor is listed as omitted |
| `skill_not_stated` | yes | a paragraph uses a forecast or signal that has no measured track record (the packet prints the record next to every paragraph that cites one) |
| `possible_injection` | yes | retrieved text contains instruction-like content |
| `llm_lookahead` | no | `as_of` is before the model's training cutoff (the model may know what happened) |
| `calculation_error` | yes | a declared calculation does not evaluate (unknown id, a quoted number not in the claim, a form not allowed) |
| `unsupported_statement` | no | the verifier finds a statement its cited evidence does not support (advisory) |
| `unquoted_figure` | no | a claim states a figure that none of its quotes holds and no passage of its filings holds among the claim's words (the memo cannot use it on this claim; the packet and review page show it under the claim only in a paragraph that uses the figure and cites nothing else that holds it) |

| `one_off_rejected`, `valuation_rejected` | yes | a one-off or a 12-month case cannot be computed, or breaks a rule on the cases: one P/E below today's, one net margin at least 3% below today's, no margin without one-offs (n5, n6) at a P/E on earnings with them, no year-ago margin as reported when n6 gives it without its one-offs |
| `one_off_unaddressed` | yes | a one-off item in the quotes, 1% of TTM net income or more, is neither taken out of earnings nor left in with a reason (the memo prints the reasons) |
| `one_sided_one_offs` | no | every one-off listed is a charge, or every one a gain |
| `pipeline_wording` | yes | the prose names the workstation's parts |
| `later_payout` | yes | the memo gives EV/EBITDA, a quote gives a special dividend paid between the balance sheet and the last close, and no cited calculation puts it in net debt |
| `revision_point_open` | no | a revised memo does not settle one of its reviewer's points |

## Storage

`data/workstation/runs/<run_id>/`: `state.json` (the full workflow state, including the
packet), `audit.jsonl` (one line per event and tool call), and `decision.json` once
reviewed. Runs are written once; a revision is a new run that names its parent.

## Evaluation

* **Fixture suite (Phase 1, pytest):** normal request; stale market data; missing
  filing; injection inside a filing; a quote the model made up; a number in the prose
  that matches no metric (and the one redraft that fixes it); a dropped bear-case
  claim; data dated after `as_of`; a forecast with no track record; the lookahead
  flag; write permissions. Each
  case states the expected flags and whether review is required. Every model, prompt,
  tool or schema change reruns it.
* **Hand check (Phase 3):** about ten companies, reviewed by you with the moat
  tagger's protocol: correctness of each claim, usefulness, what is missing.
* **Point-in-time scoring (Phase 4):** memos as of past dates, scored on what
  happened next (earnings, drawdowns, the flagged risks). For an `as_of` before the
  model's training cutoff, Claude may already know what happened next, so those memos
  are flagged `llm_lookahead`; a fair test needs anonymized text or the local model,
  as for the moat tags.

## Phases

1. **Mocked prototype** (this commit): schemas, state with write permissions, gates,
   fixture tools, a scripted LLM, the orchestrator, the review packet, run storage
   and the fixture suite. No network, no API calls.
2. **Real read-only tools:** filings (`tools/filings.py`: sentiq's lake, 2018+, latest
   10-K and the 10-Qs after it, BM25 over located sections), fundamentals and prices
   (`tools/market.py`: TickerLake company facts through `sec_fundamentals`' point-in-time
   table, TickerLake OHLCV; 31 metrics), hub context (`tools/hub.py`: 18 items from
   market-compass, histories as of the date, snapshots only near today, track records
   from published scores or the project README with its source), the Claude client
   (`claude.py`: Opus 5.5 plans and drafts, Sonnet 5.5 reads filings; streamed, strict
   JSON schemas, cost per call) and `scripts/workstation.py`. Still to come: the research
   log as a tool, filings before 2018, 8-K earnings releases.
3. **Pilot:** ten memos, your blind review, and a review page in the Streamlit app.
   Batch mode (`batch.py`, `scripts/workstation.py batch`): each company's workflow runs
   in its own thread; whenever all of them wait on Claude, their calls go out as one
   Message Batch (half price). Replies are cached by request hash and batches in flight
   are recorded, so an interrupted pilot reruns at no extra cost. First pilot, as of
   2026-10-15 (the filing store's last date), 10 companies: $4.69, five batch rounds of
   about two minutes. Its blocking flags were mostly the number check's own false alarms
   (written dates, metric windows, model codes, trillions, figures from tables stated in
   millions, "what is missing" paragraphs); those are fixed, and memo paragraphs now have
   a kind (`analysis` or `limitations`; a limitations paragraph cites nothing and states
   no figures). What the check still catches in first drafts is real: figures the model
   computed itself, and figures cited without the claim or metric that holds them.

   **Your review of the ten final memos** (the review page, 2026-11-23): of 181
   analysis paragraphs, 166 right, 15 overstated, none wrong; 3 memos useful as they
   stand, 7 needing edits, none not useful. A note on a "right" mark means a borderline
   right that could have been "overstated": 55 of them. No arithmetic error survived the
   calculator. What remains is reasoning beyond the evidence:
   * "benign backdrop" headlines resting on the macro and credit models the same
     paragraph says have no 12-month skill, and a 2nd-percentile Baa spread read as
     "tight credit" (nine of ten memos);
   * "re-rating" or "already priced in" from a 12-month return, with no past multiple;
   * figures from different dates or periods compared as if they were the same date
     (year-end debt with June cash, a half-year item in a quarter's bridge);
   * statements no quote supports (named probes, "no minimum commitment");
   * a few reversed directions (a one-off gain said to inflate P/E);
   * the volatility premium compared with 63-day realized vol, though it uses 21-day;
   * a missing-filing-text flag left out of the "what is missing" paragraphs.

   Two of these were gaps in what the drafter was given: it saw each metric and
   context item only by its short name, and never saw the flags raised before drafting.
   Fixes, none of which change the plan's or the analysts' inputs (so their cached
   replies still serve a rerun):
   * every metric and context item carries a `definition`: the catalogue line plus how
     to read it (`READINGS` in `tools/hub.py` and `tools/market.py`), such as which
     direction of the spread percentile means easy credit, the premium's 21-day window,
     and the fact that the nowcast is not a forecast;
   * when the plan asks for a margin or a valuation multiple, the data analyst also
     gets its value from a year earlier (`<name>_1y_ago`, computed only from data
     public then);
   * each quote reaches the drafter with its document's form and filing date;
   * `input_flags`: the pre-draft flags, which the "what is missing" paragraphs must
     cover (metrics with no value are listed together);
   * drafting rules: read values by their definitions; a model with no skill at the
     horizon cannot carry a conclusion about it; mark inferences as inferences; a change
     needs both values; say so when combining dates or periods; work out the direction
     of a distortion from the formula.

   The rerun with these fixes (10 memos, $4.57 spent, drafts only) turned up two more
   problems. First, TickerLake's closes are split-adjusted back in time while filed share
   counts are not. Year-ago market caps, and so NFLX's year-ago P/E, came out 10 times too
   small, and its share-count change came out at +880%; both memos were given the latter.
   Share counts are now put on the closes' split basis (`TickerLakeMetrics.on_price_basis`).
   Second, one JPM redraft spent its 32k output tokens, most of them on thinking, and was
   cut off; drafts now get 64k (`DRAFT_MAX_TOKENS`).

   **Verifier** (`verify.py`, `scripts/workstation_verify.py`). A Sonnet 5.5 call reads
   each analysis paragraph against only what it cites: the verified quotes (never a
   claim's wording), values with their definitions and dates, and calculations with
   their inputs. It returns a verdict per paragraph (right, over or wrong) and the
   sentences at fault. Measured on the ten memos you reviewed, at $0.61 for all ten,
   it flagged:
   * 13 of your 15 overstated paragraphs;
   * 24 of 55 borderline ones (right with a note);
   * 22 of 111 clean ones, mostly strict "no cited quote says this" findings.

   Its four "wrong" verdicts are paragraphs you marked right whose notes name the same
   error (a reversed P/E direction, and "tight credit" three times). It is advisory: it
   raises `unsupported_statement` flags, which do not block, and it is not yet a step of
   the workflow.

   **Draft A/B**, judged by the verifier. Plans and filing reads are shared, from cache.
   Costs are per memo at batch prices, including the cached calls.

   | | words | cost | blocked | paragraphs flagged | issues per memo |
   |---|---|---|---|---|---|
   | Original (Opus) | 2,208 | $0.38 | 0 | 33% | 7.2 |
   | Opus, review fixes | 2,408 | $0.48 | 1 | 17% | 3.4 |
   | Opus, review fixes, about 12 paragraphs | 2,044 | $0.48 | 0 | 12% | 1.6 |
   | Sonnet, medium, about 12 paragraphs | 1,035 | $0.21 | 5 | 27% | 3.7 |

   With the length target, Opus writes fewer but longer paragraphs, so it costs no less.
   The cost lever is the redraft. Memos passing on the first draft cost about $0.20; the
   five that were redrafted cost about $0.47 each. Every redraft was triggered by one to
   three figures, or in one case by a calculation that used another calculation's result,
   which the calculator did not allow.

   **Repair instead of redraft** (`repair.py`, now the default). A failed draft goes back
   with its problems. The model returns only the paragraphs they name, rewritten, and any
   calculations, omissions or added paragraphs the problems need. Code splices these in,
   refuses changes to paragraphs no problem names, and checks the repaired memo again from
   scratch. Calculations may now use other calculations (`c8 = c7 / m3`). The drafter is
   not told; it already did so unprompted.

   The run below used the same cached first drafts as the 12-paragraph run, so it differs
   only in how failures were fixed. NEE's draft now passes with no fix, because its chained
   calculation evaluates. The other four failures were repaired at about $0.075 each,
   against about $0.27 for a redraft. All ten memos pass.

   | 12 paragraphs | cost per memo | paragraphs flagged | issues per memo |
   |---|---|---|---|
   | redraft | $0.48 | 12% | 1.6 |
   | repair | $0.38 | 15% | 1.9 |

   The small difference in flags is in paragraphs a redraft rewrites but a repair keeps:
   NEE is 4 of 12 unrepaired against 2 of 12 redrafted. The first draft is now most of
   the cost, about $0.21 a memo.

   **The verifier as a workflow step** (`Workstation(verify=True)`, on by default in
   `scripts/workstation.py`; `--no-verify` skips it; the repair in steps 2 to 4 is now
   off by default, see below):
   1. Once a memo passes the gates, the verifier reads it.
   2. The paragraphs it faults go to the same repair, once.
   3. The repaired memo is checked against the gates again. If any gate now blocks, the
      memo that passed is kept, so the verifier cannot make a memo fail its gates.
   4. Only the paragraphs that changed are verified again.
   5. What remains becomes advisory `unsupported_statement` flags on the packet.

   On the 2026-10-15 pilot, from the same cached drafts: the verifier faulted 17 of 116
   analysis paragraphs, and after one repair 4 remain. No repair was reverted, and all
   ten memos pass. The step costs about $0.12 a memo (verify, repair, re-verify), so a memo
   costs about $0.50 at batch prices.

   The verifier grades the paragraphs it had repaired, so "4 remain" is not an
   independent measure. A reviewer's marks on these memos are the test.

   A caveat: the verifier reads the same definitions the fixed drafter now gets, so part
   of the drop may be the two agreeing rather than the memo being better. Sonnet's five
   blocked memos are real number-gate catches: figures that appear only in a claim's
   wording or in an uncited claim's quote, and a ratio it computed itself.

   **The reviewer's marks on the verified memos** (2026-11-25, a blind page built with
   `scripts/workstation_review.py --blind`, which hides the verifier's flags):

   | | First pilot (original) | Verified run |
   |---|---|---|
   | Analysis paragraphs | 181 | 116 |
   | Marked over (or unsure) | 15 (8%) | 4 (3%): 3 over, 1 unsure |
   | Over or borderline (a "right" with a note) | 70 (39%) | 16 (14%) |
   | Over or borderline, per memo | 7.0 | 1.6 |
   | Memos rated useful / need edits | 3 / 7 | 9 / 1 |

   - This measures every change since the first pilot together: the definitions and
     drafting rules, the split fix, 12 paragraphs, repair and the verifier step. The
     drafts before the verifier step were not marked, so its own share is unknown.
   - 4 of the 16 notes concern evidence the review page did not show: each value's
     definition (the VRP's 21-day realized window) and period (market cap's share-count
     date). The memos had these right.
   - The verifier did not agree with the reviewer on what is left. Its 4 remaining
     flags are none of the reviewer's 16. One is a false alarm: the quotes hold the
     JNJ figures it called unsupported. HD p12's tariff point is cited in other
     paragraphs. The other two are strict but defensible: CAT's buyback attribution,
     and NEE's rate-agreement framing. It missed all 3 paragraphs the reviewer marked
     over. All three are headlines stated more strongly than the paragraph's own
     figures (CAT p8, HD p5, JNJ p7).
   - The most common real issue left is mixed periods inside one paragraph: a 9-month
     tax rate against TTM margins, Q2 items against H1 totals, and a Q2 gain over
     six-month revenue in a calculation (AAPL p4/p8, XOM p4/p10, JPM p3).
   - The verifier's flags stay advisory.

   **A headline rule for the verifier** (2026-11-25). The verifier's task now says a
   paragraph's opening sentence is checked on its own against the paragraph's figures.
   Three versions were run on both marked sets (`scripts/workstation_verify.py --label`;
   about $1.24 a run at batch prices). The cells show how many of each mark the
   verifier flagged:

   | Version | First pilot: over / borderline / clean | Verified run: over / borderline / clean |
   |---|---|---|
   | Old prompt | 13/15, 24/55, 22/111 (20%) | 0/3, 0/12, 4/100 (in the workflow) |
   | Broad: also "a judgment or ranking stated as fact" | 15/15, 36/55, 42/111 (38%) | 3/3, 1/12, 18/100 |
   | Narrow (kept): "figures do not bear it out or cut against it", or "a cause shown only in part"; "a ranking or judgment the figures are consistent with is not a problem" | 14/15, 27/55, 31/111 (28%) | 1/3, 2/12, 9/100 |

   - The broad version flagged ordinary rankings such as "Talc is the largest
     unquantified risk". The narrow version still misses JNJ p7 and HD p5.
   - The rule was written after seeing the verified run's three misses, so that column
     is in-sample. Each version was run once, and run-to-run variation is unmeasured.
   - With 3 overs in the verified run, a difference of 1 or 2 paragraphs is within
     noise.
   - What holds across all three versions: on the first pilot they catch nearly every
     paragraph marked over, while also flagging a fifth to two-fifths of the clean
     ones.

   **A fresh set, out of sample** (2026-11-25; marked 2026-11-28).
   - Ten companies no fix was tuned on: PGR, NVDA, PLD, AEP, KO, ORCL, UNH, UNP, GM and
     T, as of 2026-10-15 (`pilots/2026-10-15_10_fresh.json`).
   - V, DUK and VZ were swapped out for missing valuation, dividend and FCF inputs.
   - $5.25 at batch prices. All 10 pass. Five first drafts needed a paragraph repair.
   - The reviewer marked borderline paragraphs as over this time, so the comparable
     figure is "over or borderline":

   | | First pilot | Verified run | Fresh set |
   |---|---|---|---|
   | Over, wrong or borderline | 70/181 (39%) | 16/116 (14%) | 10/117 (9%) |
   | Memos useful / need edits | 3 / 7 | 9 / 1 | 5 / 5 |

   - The 10 are 9 over and 1 wrong. They fall into: periods mixed without saying so
     (4); an inference stated as fact (3); wording the paragraph's numbers do not
     support, such as "most" for a third (4); selective emphasis (2); and one
     misclassification. Some paragraphs have more than one.
   - The verifier, out of sample: its first pass flagged 2 of the 10 (AEP p4, PLD p5),
     against 13 of 15 in the first pilot. Of its 3 remaining flags, 1 is the reviewer's.
     The reviewer marked 24 of the 26 paragraphs it had repaired as right.
   - The verifier's repair caused the one "wrong". It correctly flagged AEP p4's "a
     quarter apart" (the windows end nine months apart). The repair added "a wider gap
     than year-on-year", which is backwards, and the re-check passed it.
   - Two of the mixed periods came from code, not the drafter (fixed below).

   **Fix: ratios from one period; year-ago margins for the same window.** In
   `tools/market.py`, each input of a ratio or sum used to be taken at its own latest
   period:
   - full-year stock comp was divided by TTM revenue (6 of 20 companies);
   - AEP's EBITDA added TTM operating income to March 2026 to FY2025 D&A;
   - cash was netted against debt from another balance sheet (CAT, GM, ORCL).

   `_1y_ago` margins were computed from the data public a year before the as-of date.
   When the current TTM ends a quarter early (PLD, AEP and NEE end at March 2026), the
   two windows ended nine months apart.

   Now `matched()` takes all of a ratio's inputs from the latest period they share. A
   margin's year-ago value is for the window one year before the current one, as first
   reported. Multiples' year-ago values are unchanged: each is the multiple as it stood
   a year earlier, dated by its own price and fundamentals.

   Corrected, the AEP and PLD memos' margin comparisons reverse:
   - AEP's operating margin rose from 21.9% to 24.0% (the memo said it eased from
     24.8%);
   - PLD's fell from 54.6% to 52.4% (the memo compared 52.1% with 52.4%).

   The saved runs are unchanged. New runs pick up the fix.

   **The verifier's repair is off by default** (2026-11-28; on again in the scripts
   since 2026-12-17, after the blind A/B of the normalised passes). The verifier still reads
   each memo that passes the gates, and its findings are advisory `unsupported_statement`
   flags for the reviewer, but the memo is no longer repaired from them
   (`Workstation(verify_repair=False)`; `--verify-repair` restores steps 2 to 4 above).
   - Out of sample, the verifier caught 2 of the reviewer's 10 problem paragraphs.
   - Its one repair there turned a correct objection into a wrong paragraph (AEP p4),
     and its own re-check passed it.
   - On the fresh set the step cost $0.15 a memo: $0.05 for the first pass, $0.085 for
     the repair and $0.014 for the re-check. A memo now costs about $0.43 at batch
     prices rather than $0.53.

   **A code check for mixed periods: tried and dropped** (2026-11-28). Mixed periods
   were the most common problem left in the reviewer's notes. The idea was a gate that
   traces each number in a paragraph to its source, gives the source a window (a
   metric's TTM end; for a quote, the nearest "three/six/nine months", "first half" or
   "fiscal year" phrase, a 10-K defaulting to its fiscal year), and flags figures from
   different windows that the text does not name.

   It was replayed on the three marked sets (414 paragraphs, no API calls) against 13
   paragraphs whose notes say periods were mixed, a list fixed before the run:

   | Rule | Of the 13 | Other problem paragraphs | Clean paragraphs flagged |
   |---|---|---|---|
   | Different windows, not named in the text | 0 | 0 of 83 | 13 of 318 |
   | A calculation's description names two windows | 4 | 1 of 83 | 11 of 318 |
   | TTM metrics whose ends are not whole years apart | 2 (PLD, AEP) | 0 of 83 | 3 of 318 |
   | The paragraph's text names two windows | 7 | 29 of 83 | 125 of 318 |

   Why it fails:
   - In most of the 13, the memo named both periods. PLD p4 says "TTM to March 2026 vs
     the TTM to June 2025", AAPL p4 says "the first nine months" against TTM margins, and
     JPM p3's calculation is titled "Q2 gains as share of six-month revenue". The fault
     was the comparison or inference drawn across them.
   - Naming two windows is ordinary: 125 of the 318 clean paragraphs do it.
   - 10-Q quotes are table rows ("Effective tax rate 17.9 % 16.4 % 17.6 % 15.4 %"). The
     column headers ("Three Months Ended, Nine Months Ended") are in the retrieved
     passage but not in the quote, so a quoted number's window is mostly unknown.
   - The TTM-ends rule caught only the two cases the metrics fix above now prevents.

   **A drafting rule instead.** The draft task said "when you must combine different
   ones (year-end debt with June cash, one quarter with a half-year), say so in the
   sentence", and the drafter did. It now says to draw a change, ratio, share or
   conclusion only from figures for the same window, with every calculation input in
   that window. It also says naming the periods is not enough: figures for different
   windows are reported each with its period and called not comparable, and in a 10-Q
   table the drafter should take the column for the window it means. A second fresh set
   tests it (below).

   **Second fresh set, with the same-window rule** (marked 2026-11-29). Ten more
   companies, none seen before: GOOGL, TXN, PEP, MCD, SBUX, HON, LMT, ABBV, UPS and
   CMCSA, as of 2026-10-15. They cost $4.65 at batch prices, all pass, and the
   verifier's findings were hidden. The reviewer marked 113 paragraphs (limitations
   paragraphs are not marked):
   - 95 were right, 15 over, 2 unsure and 1 wrong: 16% not right, against 9% on the
     first fresh set.
   - No note describes an inference drawn across windows, against 4, 4 and 5 in the
     earlier sets. LMT p10 declined to compare EV/EBITDA with a year-ago value built on
     fundamentals to 2024-12-31, as the rule asks.
   - 14 paragraphs say figures are not comparable (5 of 136 on the first fresh set).
     None of these was marked over-cautious.

   Eight of the 18 marks object to figures that are in the evidence on the page:
   - Four cite the model track records ("AUC 0.936", "switched on in Aug 1998"): CMCSA
     p10, MCD p9, SBUX p11 and UPS p11. These come from the context item's
     `track_record`. The same figures were marked right in 9 paragraphs of the earlier
     sets.
   - Four cite a metric's basis date: CMCSA p9 "June share count", LMT p10, PEP p12 and
     TXN p12 "mid-July". These come from the metric's `period` ("price 2026-10-15,
     fundamentals to 2026-07-15").

   The reviewer checked the eight again and agreed (2026-11-29), so the rate is 10 of
   113 (9%), level with the first fresh set but with no period mixing. The other ten
   are inference or framing:
   - ABBV p5: a caveat not carried through.
   - GOOGL p7, p8 and p11.
   - HON p2, p6 and p8.
   - MCD p7: franchisees' rent to MCD presented as a lease obligation.
   - SBUX p1: segment figures presented as company-wide.
   - TXN p7, wrong in the cautious direction: it said the evidence lacks 2025 capex.
     The analysts' claims f10 and f20 state $4.55B, and the 10-K passage has it, but no
     quote does, so the drafter would not use it.

   The verifier left 18 flags on 17 paragraphs. Two landed on marked problems (GOOGL
   p7, HON p6), so it caught 2 of 10 again.

   **Where each figure comes from, on the review page** (2026-11-29). The eight disputed
   marks were evidence the page showed but the reviewer did not find. Each paragraph now
   lists every figure and date it states with the item that holds it ("0.936: x1 track
   record", "2024-12-31: m34 period"), and the figures are underlined in the text with
   the same answer on hover. Numbers come from `gates.trace_numbers`, the number gate's
   own matching (the gate flags any number it traces to nothing), so the page and
   the gate cannot disagree. Dates come from `gates.trace_dates` and are for the reader
   only. Over the four marked sets, every one of 4,861 numbers in a final paragraph
   traces, and 519 of 565 dates do. Words such as "mid-July" are not traced.

   **Figures a claim states but does not quote** (2026-11-29). Only quotes count as
   evidence, so a figure in an analyst's claim that none of its quotes holds cannot be
   used, even when the filing has it (TXN p7 above). `gates.quote_claim_figures` now
   runs after the claim gate:
   - For each figure a claim states that its quotes lack, it looks in the claim's cited
     passages, then in other passages of the same filings.
   - It adds the sentence (or the table row's neighbourhood) that holds the figure as a
     quote. The quote is copied from the filing, so it verifies like any other, and the
     claim's wording is unchanged.
   - The passage must state the figure at least as precisely as the claim. A figure is
     rounded from the filing's, or read from a unitless table number, only with three
     significant digits.
   - The passage must also share words with the claim's sentence that holds the
     figure, so "$14.4B" of EBIT-adjusted is not a $14.4 billion credit facility. The
     fewer the figure's significant digits, the more words: one for four digits or
     more, two for three, three for fewer.
   - A short figure ("3%", "$2.3bn") is taken only from prose. In a table its row is
     easily the wrong one.
   - Table passages are cut to 240 characters around the figure, because any number
     in a quote counts as quoted.
   - A figure found nowhere gets an advisory `unquoted_figure` flag on the claim.
   - The added quotes are kept in the state (`claim_quotes`) and marked "found in the
     filing by code" in the packet and on the page.

   Replayed on the four marked sets (1,510 claims, no API calls), with the rules as
   they now stand:
   - 881 claims state a figure with a unit.
   - 219 claims gain 272 quotes, TXN's 2025 capex among them.
   - 295 claims are flagged, mostly the analyst's own arithmetic or rounding.
   - Two samples the rules were not tuned on (40 and 30 figures) were all the right
     passage.

   The first rules (two words from a window around the figure, any passage) added 328
   quotes. On hand checks, about 1 in 15 was the wrong passage:
   - short percentages from the wrong table row (MCD 3%, PEP 3%, PGR 5%, HON 5%);
   - the same short figure for another item (TXN's distributors at "<20%" read from
     China's 20%);
   - words borrowed from the claim's previous sentence (fresh set 3, CSCO p4 below).

   A rule matching on words cannot see a period or segment mismatch. JPM's Q1 2026
   charge-offs of $2.3bn shared four words with the prior year's $2.3 billion, so code
   quotes stay labelled on the page for the reviewer.

   New runs draft with the added quotes. The saved runs are unchanged.

   **Third fresh set** (run 2026-11-30, awaiting marks). Ten more companies, as of
   2026-10-15: META, CSCO, AMGN, ABT, RTX, TGT, PG, COST, DIS and LIN. IBM, PFE, GE,
   the banks, COP and F were left out for missing metrics. They cost $4.35 at batch
   prices, all pass, and 5 needed one gate repair. This is the first set drafted with
   claim figures quoted, under the first rules above:
   - 71 claims gained 89 quotes, and every one of those claims is cited in a memo.
   - 51 figures in the final memos rest only on a quote the code found.
   - Checked by hand, 50 of the 51 are right. CSCO p4's "operating income ... up 31%"
     rests on "Diluted earnings per share increased 31%". The shared words came from
     the claim's previous sentence, which led to the sentence window above.
   - Under the current rules, 18 of the 51 would not be supported. Most of them are
     right figures from table rows, and CSCO p4 is among them. The page shows the
     quotes as the run made them.

   Marked 2026-12-03, **not blind**. Nine model reviewers (three each of Opus, Sonnet
   and Haiku) marked the page with `memo.md` open, which lists the verifier's flags. So
   this set does not compare with the others:
   - 30 of 116 paragraphs are not right (28 overstated, 2 wrong): 26%.
   - The verifier flagged 19 paragraphs, and all 19 were marked not right. In fresh
     set 2, marked blind, it flagged 17 and 2 were. The reviewers saw its flags, so
     the agreement says little.
   - The 11 not-right paragraphs the verifier missed (9%) match fresh set 2's rate.
   - The reviewers were wrong about the page twice when checked. They said META's
     "-10.0" traced to five context items (only x6) and that COST's "$297,247M" matched
     nothing (it traces to f9). Their verdicts are a second opinion, not ground truth.

   What the reviewers said about the page, and what changed:
   - *Quotes found by code:* mostly right. Four sat under the wrong claim: CSCO's EPS
     31%, META's headcount sentence under capex guidance, LIN's FY2025 segment table
     under a currency claim, and PG's segment sentences without the segment's name.
   - *Figure lists:* useful to find a source, but they flag nothing, and some traces
     matched by value alone. Tracing (and the number gate, which shares it) now
     requires a figure and its source to measure the same kind of thing: "1.7%" is no
     longer traced to "$1.7 billion", nor "3.0x" to "$3.0 billion".
     - A fetched percentage is not matched by a bare decimal, so a 0.24 value score is
       not traced to 24.0% volatility. A calculation's percentage may be in points.
     - A table cell matches as written ("0.4" for $0.4 billion). Scaled by a table's
       unit, a figure must be precise to within 10% ("$0.8 billion" from 800; not
       "$1 billion" from 1,409).
     - "$0" is not traced.
   - *Claim warnings:* mostly noise. A claim's own quotes are now read the way the
     gate reads them ("$83" in a table in millions holds $83M, "(2.2)" holds -2.2%,
     "8.7" holds 8.7%), and spelled amounts count ("thirty percent", "three times").
     The warning now appears under a claim only when it explains a paragraph's figure
     that nothing else cited holds. It is gone from the memo-level flags in `memo.md`.
   - The "latest report's text is missing" flag was false in all ten memos. Price-based
     metrics carry the last close as their public date, which the check took for a
     filing. They no longer count.
   - The memo-wide note on the page lost what was typed after the first save. An update
     from the store swapped in a new marks object, and the open textarea kept writing
     to the old one.

   Replayed on the five marked sets (50 memos, 6,171 figures):
   - Claims flagged fall from 363 to 255, and flagged figures from 598 to 349.
   - The page would show 0 claim warnings on fresh set 3, against 69 before.
   - 83 traced sources drop out. A sample of 45 were all coincidences.
   - Two figures lose every source and would now fail the number gate: PLD's "$2M"
     (it matched "$2.1 billion") and META's "16%" (it matched "$15.85 billion" by its
     digits; the run itself had the tax-rate sentence as a code quote).

   **Fourth fresh set** (run 2026-12-03, awaiting blind marks). This is the first set
   under the rules above. It covers ten companies as of 2026-10-15: AMZN, DHR, MDLZ,
   CRM, AMD, MDT, TMO, MMM, SPGI and MO (`pilots/2026-10-15_10_fresh4.json`).
   - The first batch included MRK, CVX, NKE and DE. Each ran with 7-12 metrics
     empty, against 0-4 in earlier sets: mostly EBITDA, EV/EBITDA and coverage. The
     screen had counted metric names, not values. DHR, MDLZ, MDT and SPGI replaced
     them (0-2 empty each). All 14 runs pass the gate, and $6.33 was spent in all
     ($4.64 for the ten).
   - The false filing flag is gone: no memo says the latest report's text is
     missing. Ten metrics have no value across the ten memos.
   - The page is built with `--blind`, to be marked without `memo.md` open, so it
     compares with fresh set 2.

   Marked 2026-12-04, **blind**. Nine models (three each of Opus, Sonnet and Haiku)
   marked from the page only, and the majority verdict counts:
   - 14 of 117 paragraphs are not right (9 over, 5 wrong): 12%. Fresh set 2 had 9%
     once its sourced objections were dropped. None of this set's 14 objects to a
     figure that is in the evidence.
   - All five "wrong" marks hold up on checking:
     - DHR p11 says the model switched on "late in 2020"; the source says late
       March 2020.
     - MDLZ p1 ranks AMEA above North America against its own figures.
     - MMM p3 calls $631M "pre-tax"; it is at operating-income level, and pre-tax
       is $441M.
     - TMO p6 lists Q1 2026 items as coming "before" H1 2026.
     - MMM p11 treats the TTM as spanning 2024 events. The reviewers split 4-4 on
       this one.
   - The verifier's hidden flags cover 32 paragraphs, and 8 of them are not right.
     It catches 8 of the 14, against 2 of 10 in fresh set 2, but 24 of its flags
     land on paragraphs marked right.
   - *Quotes found by code:* none sits under the wrong claim (four did in set 3).
     Some are cut mid-row or carry no row label.
   - *Claim warnings:* none appeared in any memo.
   - *Figure lists:* helpful, but some sources match by value alone. Examples:
     - CRM's $1.5B of acquisitions traces to dividends.
     - TMO's TTM free cash flow of $7.3B traces to FY2024's 7,324.
     - MO's $3.0B credit facility traces to $3.0B of settlement payments.
     - MDT's "15.7 points" traces to a 15.74x multiple, because "points" has no
       kind of its own.
   - "144bps", with the unit attached, is not read as a figure, so it is neither
     traced nor checked by the gate.

   Fixes (2026-12-04):
   - *Points are a kind of their own.* "2.3 points", "2.3pp", "1.5 percentage points",
     "230 basis points" and "144bps" are read with their unit, so the number gate
     checks them too. A points figure may come from a percentage or a points source
     ("FX added 1.5%" is "1.5 points"), or as written from a value kept in basis
     points (the Baa spread, 144) or a calculation's change in points. It may not
     come from a multiple: MDT's "15.7 points" now traces only to m28.
   - *Same value only.* All of a figure's sources are items its paragraph cites, so
     "not cited" could not label them. Instead, a source is labelled "same value
     only" and listed last when its words share nothing with the figure's sentence
     while another source's words do. MO's "$3.0 billion" facility is the example:
     b7's settlement payments are labelled, and f18's facility is not.
     - For a quote, the words read are those around the matched number.
     - A source with no words (a table row with no label) is not judged.
     - A figure whose sources all lack shared words is not judged either ("At
       $117.87" names no metric).
     - The label only informs the reader; the gate ignores it.

   Replayed on the six marked sets (60 memos, 7,496 figures):
   - 177 figures get a "same value only" source. In a random 20, 18 labels were
     right; the 2 wrong were table rows labelled in other words (CSCO f17, MMM b7).
   - Of the 18 trace complaints in fresh set 4, it labels 8 (one of them through
     the points kind). It cannot see a different period or segment where the words
     agree (SPGI b8, TMO's FY2024 free cash flow, CRM's TTM metrics).
     - It labels MMM p1's 2.3% the wrong way round: the table row is the source, and
       m2 is not.
     - A first version that judged every source by its whole quote or name was
       wrong on most of a sample of 30, mostly on unlabelled table rows and on
       prices, and was dropped.
   - Points: 253 figures are now read with their unit. None loses every source.
     Four lose a coincidental source: COST's 10% and $10M were matched to "10 basis
     points", and TMO's $0.3B to "0.3 pt".
   - Three figures that were never read before now have no source and would stop the
     gate in a new run: KO p3 and PEP p2 "2 points" (FX), and TXN's "100bp".

   **Fifth fresh set** (run 2026-12-05, marked 2026-12-06 but not blind). It covers ten companies
   as of 2026-10-15: AVGO, ADBE, KMB, REGN, ELV, BKNG, NSC, ITW, ECL and ORLY
   (`pilots/2026-10-15_10_fresh5.json`). They were screened on metric values, so each
   has at most 2 empty metrics.
   - The set cost $4.32, all ten pass, and four needed one repair.
   - Two of the repairs were false blocks from the points rule. ADBE p4's "8 points" and
     "6 points" are in the quote "Loss contingency — 8 Impairment of goodwill — 6".
     ECL p3's "4 points" and "5%" are in "Pricing 4 3 Organic sales change 5 4". The
     parser skips integers under 10, so these cells were never read. The memo's figure
     used to be skipped the same way, and nothing was compared. The repairs cut correct
     sentences.
   - Fix: a small integer counts as a source when it sits in a table row (a line with
     four or more numbers). In prose it stays a count ("Item 7").
     - Replayed on the 60 marked memos, the fix only adds sources.
     - Two figures that matched nothing now trace: PEP's "2 points" of FX, and PLD's
       "$2M", a real cell of the promote-revenue row. The set 3 note above called that
       match a coincidence; it was not.
     - Sixteen figures that already traced gained a source, most of them points from
       bridge tables.
     - With the fix, ADBE p4 and ECL p3 would have passed. The other blocks in this set
       are real.
   - Marks (nine models, majority vote): 21 of 114 not right (20 over, 1 wrong: ITW p9
     says the P/E rise "mainly" reflects lower net income, which fell about 5% while
     market value rose about 7%). The marks are not blind, so they are not comparable
     with set 4's 12%. The page was the blind version, but many notes begin "Beyond the
     flagged …" and quote the verifier's flags, and 15 of its 16 flagged paragraphs got
     all nine votes. ADBE p4 and ECL p3, shortened by the false repairs, were marked right.
   - Nine of the ten memos said credit is "cheap and easy to get", and reviewers in sets 4
     and 5 called "easy" an overreach: a narrow spread shows price, not whether a given
     company can borrow. The words were ours, in the spread-percentile definition and the
     drafting prompt (added after the pilot so memos would not read a low percentile as
     tight credit). Both now say borrowing is cheap relative to history and that the
     spread does not show whether a given company can borrow.

   **Sixth fresh set** (run 2026-12-06, marked blind 2026-12-08). Ten companies as of
   2026-10-15: INTU, SYK, CL, CSX, LRCX, PH, MCK, LOW, CTAS and MSFT
   (`pilots/2026-10-15_10_fresh6.json`), each with at most 2 empty metrics.
   - The set cost $4.02, all ten pass, and five needed one repair, over ten blocked figures.
   - Eight blocks were real: the figure is in the filings, but no quote the paragraph
     cites holds it (INTU 73% and 14%, PH 8.3%, 0.65 and $7.75 billion twice, MCK 45%,
     LOW 0.2%), or the paragraph left out the item (MCK's growth score). The repairs
     added the citation and kept the sentence.
   - Two were false blocks, both older than the recent tracing changes: CL's "$7 million"
     is quoted as "by $7 in 2025" (an amount with no scale word), and PH's "$9M" is the
     cell "(9)" in "Gain on sale of businesses (1) (9) (253)", a row of three numbers.
     Small integers are read only in rows of four or more. The repairs replaced the
     figures with "a modest amount" and "a small amount": vaguer, not wrong.
   - No memo calls credit "easy" any more; all ten use the new wording.
   - Marks (nine models, page only, majority vote): 10 of 117 not right (8.5%): 8 over,
     2 wrong. The marks read as blind: 9 of the 21 paragraphs the verifier flagged got
     no reviewer vote.
     - Both wrongs are confirmed, both in LRCX. p11 says the credit-stress model
       "switched on late in 2020"; it switched on on 23 March 2020, and our definition's
       "late in March 2020" invites the slip. p7 infers that returns exceeded free cash
       flow plus the note repayment; they did not ($5.12B against $5.64B), and the
       comparison was never put to the calculator.
     - The overs are the familiar kinds: unlike measures compared (MCK p6, SYK p2, CL p2),
       a cause or lead the quotes do not give (INTU p2, CL p3, PH p7), a risk factor
       stated as fact (INTU p11), a one-off's direction (MCK p9).
     - The verifier flagged 21 paragraphs and caught 4 of the 10.
   - Fixes:
     - A small integer after a dollar sign ("by $7 in 2025") is an amount, and so is one
       next to another number in a row ("(1) (9) (253)"). A row's footnote marker "(1)"
       now reads as a cell too, as it already did in rows of four numbers. Replayed on
       the 80 marked memos (9,968 figures), no figure loses a source. Two gain one, both
       real cells: PGR's "(5)" (a 5% fall) and MCD's "$ (8)" ($8M of gains). CL's and PH's
       repairs had already replaced the blocked figures.
     - The credit-stress definition gives the date: "For COVID it switched on on 23 March
       2020, after the sell-off had begun."
   - Blind sets so far, as marked: 10/117, 18/113 (8 of its marks later found to be
     sourced), 14/117 and 10/117, or 52 of 464 (11%), 9 of them wrong. Set 6 found no
     new kind of error, so it ends the fresh sets: the pooled 464 paragraphs are the
     baseline, and a fresh set is run only for a change meant to move the rate.

   **Normalised earnings** (built 2026-12-08; run and marked, see below). In sets 5 and 6, 13 of 20
   reviews asked for the same addition: take the impairment, divestiture gain or
   restructuring charge out of earnings and show the P/E without it. The memos named the
   items and said they "may flatter" the multiple, without the sum. Only 3 of the 20
   memos were voted useful overall.
   - The metric tool returns `net_income_ttm` (the P/E's denominator) whenever the plan
     asks for P/E or market cap. It is not offered to the plan.
   - The draft lists each one-off in `normalisation.one_offs`: a calculator formula for
     its quoted amount, charge or gain, pre-tax or after tax, and the period the amount
     covers (end date and 3, 6, 9 or 12 months). It may give a quoted effective tax rate.
   - Code (`normalise.py`) rejects an item whose amount is not in a cited quote, whose
     period is not inside the TTM window of net income, or whose quoted filing cannot
     report that period (a 10-Q covers at most nine months). A rejection blocks, and the
     repair may replace the whole normalisation. A fiscal-year amount fits only when that
     year is the TTM; otherwise the drafter must quote the quarter or year-to-date amount.
   - Code taxes pre-tax items at the quoted rate or at 21% (an assumption the memo must
     state) and returns each item after tax (o1, o2, ...), net income without them (n1),
     P/E without them (n2), their net effect on net income (n3) and the tax rate used
     (n4). Paragraphs cite these like calculations, and the number gate traces them.
   - The test is usefulness, not the error rate: rerun set 6's ten companies as of the
     same date and mark them blind, then compare the overall votes (2 useful of 10 in
     set 6) and the not-right rate (10 of 117).
   - Run 2026-12-08 (`pilots/2026-10-15_10_norm6.json`, $2.82 with cached plans and
     notes). Seven memos list one-offs (INTU, SYK, CL, PH, MCK, LOW, CTAS); CSX, LRCX
     and MSFT list none. All eleven accepted items match their quotes and windows. CL's
     P/E without its Q4 2025 after-tax impairment of $794M is 26.1x against 36.2x
     reported, as set 6's reviewer worked out by hand. MCK and LOW call the 21% rate an
     assumption; INTU and MCK note that their "one-off" restructuring recurs.
   - PH failed: its $9M divestiture gain is the cell "(9)", and the calculator, unlike the
     gate since 8c71679, did not read small cells. The calculator now reads quotes as the
     gate does, and accepts "(9)" as 9. PH was rerun alone ($0.06) and passes.
   - Marked blind 2026-12-11 by 9 model reviewers. No note mentions the verifier, and
     7 verifier-flagged paragraphs drew no vote. The result is no gain in usefulness:
     useful 0 of 10 (set 6: 2), not right 27 of 115 (set 6: 10 of 117), 5 wrong (set
     6: 2).
   - The not-right rates are not comparable. This time the chair marked paragraphs
     over on minority flags, some from a single reviewer, and checked facts outside the
     memo (company releases, McKesson's filings). In set 6 most minority flags stayed
     right. Reviewer votes are the fairer measure: 128 against about 88 in set 6. About
     48 of the 128 fall on paragraphs about one-offs (about 8 in set 6); the other 80
     are level with set 6.
   - The arithmetic held in every memo (CL 26.1x, INTU 19.0x, LOW 16.7x, CTAS, PH). The
     faults are in choosing the items:
     - One-sided: SYK removes its $133M tariff gain and keeps the half-year's charges, so
       31.3x moves the wrong way (from SYK's own reconciliation, about 21x on adjusted
       EPS). PH removes gains only.
     - Incomplete: MCK leaves out a $410M after-tax gain from selling Norway (outside the
       evidence; about 27.3x, not 24.9x). CL leaves H1 restructuring in (about 24.5x).
     - Prose about items not on the list goes unchecked: MCK calls fiscal 2025 items
       fiscal 2026 (three wrongs: p2, p3, p10).
   - New finding: the memos do not print n1 and n2, because the drafter writes before
     code computes them ("net income excluding the refund (n1) is below..."). The same
     holds for some calculations ("share: c1"). Reviewers asked for the values in four
     memos.
   - The verifier flagged 18 paragraphs and caught 9 of the 27.
   - Fixes:
     - Code prints computed values. Where a paragraph names a calculation or normalised
       figure (c.., o.., n..) and no figure in that sentence traces to it, code writes
       the value beside the id ("(n2 = 26.1x)", `packet.print_values`). This runs last,
       after the verifier. The gate checks the result, and a memo it would fail more
       keeps the drafted text. The figure must be in the id's own sentence: in CL, "up
       0.2 points" of toothpaste share matched the 20.6% profit share by value. Replayed
       on the normalised set, it prints 33 values, including all 29 the chair listed as
       missing, with no new blocks. Sets 4 to 6 needed 4, 0 and 1, so citing by id
       arrived with the one-offs prompt ("state n1 and n2 ..., citing those ids"). The
       prompt now says to write the id where a value it cannot know goes.
     - Prompt: list charges and gains alike. Where a quote reconciles GAAP to adjusted
       earnings inside the window, take that reconciliation's items, except costs that
       recur every period. Call n1 and n2 "excluding the listed items", never underlying
       or normalised. Say which quoted one-offs stay in, and say when the list moves
       earnings one way only. Give a one-off that is not on the list only with its
       quoted period.
     - A list of one kind (all charges or all gains) gets the advisory flag
       `one_sided_one_offs`, and the names of n1 to n3 say "charges only" or "gains
       only". It does not block, because a list of one kind may be complete (CL's single
       impairment was what set 6's reviewers asked for).
   - Second pass, run 2026-12-11 on the seven memos that listed one-offs
     (`pilots/2026-10-15_7_norm7.json`, $2.20). All pass their gates.
     - Every memo now says what it took out, what it left in and why, and whether the
       list runs one way.
     - Only SYK's list changed: it adds the impairments in both half-years beside the
       tariff gain, giving 30.7x, not 31.3x. The other lists are the same items. Four are
       of one kind and carry the flag (CL, PH, LOW, CTAS). MCK's Norway gain is still
       missing, because no quote gives it.
     - MCK's repair dropped n1 to n4 from its paragraph's list while the prose still
       named them, so nothing was printed. Code now cites and prints a computed id the
       prose names. MCK was rerun from the cache at no cost and prints them.
     - Blind page to mark: https://claude.ai/artifact/Dquq6Fz1wxXGD2E6TcgyvD. The
       comparison is the same seven memos in the normalised set: 0 useful, 22 of 80
       paragraphs not right, 104 reviewer votes.
   - Second pass marked 2026-12-12 (`review/marks/2026-10-15_7_norm7`): 0 useful, 32 of
     83 paragraphs not right (8 wrong, 23 over, 1 unsure). The marks came as a jury
     draft with no vote counts, so votes cannot be compared.
     - Six of the 8 wrongs were our printing, not the drafts. Margins are kept as
       fractions (unit ratio), so a change of 1.3 points printed "0.01" (CL, CTAS, INTU,
       LOW, MCK, SYK). Dollar amounts under $1M printed without cents (SYK's EPS gaps,
       $5.23 and $1.06, as "$5" and "$1"). Fixed: the difference of two percentages or
       fractions prints as points ("+1.3 points"), and amounts under $1,000 keep their
       cents. Replayed on the seven memos, every margin change prints in points, with
       no new blocking flags.
     - Without the printing errors, about 26 of 83 are not right, against 22 of 80: no
       gain. The one-off paragraphs barely moved: 2 of 10 not right (SYK over, MCK
       unsure: a Rite Aid credit may sit inside the TTM), against 2 of 9. The extra
       overs are elsewhere: unranked or unsupported risk rankings and links not in the
       quotes. CL alone went from 2 to 7.
     - The drafting errors were SYK's credit-stress date ("late in 2020"; it switched on
       23 March 2020) and SYK's claim that impairments were among the three largest
       adjustments.
     - Reviewers asked for the ids (c1, n1) to come out of the prose. Done: code puts a
       computed value in place of its id ("P/E excluding the listed items is 40.8x"),
       or drops the id where its sentence already states the value. The id stays on
       the paragraph's list, so its evidence still shows it. Source ids such as (m7)
       and (f2) stay as citations. Replayed on the seven memos, no computed id is left
       and there are no new blocking flags.
   - Third pass, run 2026-12-13 from the reply cache ($0; `pilots/2026-10-15_7_norm8.json`):
     the same seven drafts as the second pass, shown with margin changes in points,
     cents on small amounts and no computed ids. All pass their gates. Blind page to
     mark: https://claude.ai/artifact/J6bEPmpdcJY9qu4Lmk3x4R. Compare with the second
     pass: 32 of 83 not right, 8 wrong, 6 of them from printing.
     - Marked 2026-12-13 by a jury of 3 (`review/marks/2026-10-15_7_norm8`): 0 useful, 27 of
       83 not right (5 wrong, 22 over). Five of the six paragraphs marked wrong for
       printing are now right; LOW p4 is over on its content. The 5 wrongs are all
       drafting: SYK's credit-stress date, its reconciliation ranking and its tax
       logic, CL's reading of Hill's private label, and MCK's "largest liability".
     - The drafts are word for word the same, so the marks measure the markers too:
       leaving out the six printing paragraphs, 17 of 77 paragraphs changed between
       right and not right (22%). Differences of a few paragraphs between sets are
       within marking noise.
     - Seven of the 22 overs are one sentence, in every memo: "corporate borrowing is
       cheap relative to history" from a low Baa spread. The jurors say the spread is
       only the premium over Treasuries. The wording is ours: the spread-percentile
       definition (`tools/hub.py`) and the drafting rules (`orchestrator.py`).
       The second pass marked it over once. Reworded: a low percentile means credit
       spreads are narrow, a small premium over Treasuries, not the cost of borrowing.
       The drafting prompt changes, so the next run is not served from the cache.
   - Fourth pass, run 2026-12-13 with the reworded spread (`pilots/2026-10-15_7_norm9.json`,
     $2.20): new drafts, all pass their gates, none says borrowing is cheap. Blind page
     to mark: https://claude.ai/artifact/VvtrSYUuqnXyTrbXfUEY9g. Compare with the third
     pass: 27 of 83 not right (5 wrong), keeping in mind that 22% of paragraphs
     changed between right and not right on identical drafts.
     - Marked 2026-12-13 by a jury of 3 (`review/marks/2026-10-15_7_norm9`): 0 useful, 19 of
       81 not right (3 wrong, 16 over), against 27 of 83. Not fully blind: jurors cite
       all six of the verifier's `unsupported_statement` flags, which are only in each
       run's memo.md (2 of the 6 marked over). The chair also checked MCK against the
       FY2025 10-K, outside the evidence.
     - No paragraph says borrowing is cheap, and no over is about the spread. Two
       overs generalise the credit-stress track record ("late in past episodes"); it
       is measured on COVID only.
     - Wrongs: MCK dates the $667M Canadian charge and the $206M Rite Aid credit to
       FY2026; both are FY2025 (p4, p6; the quote gives no year, as in the first
       normalised set). PH says a filing of 2026-08-21 is more than three months
       before 2026-10-15 (it is 55 days).
     - Our printing: "1.04x times" where the drafter wrote "c4 times" (CTAS, INTU,
       LOW, MCK), and "fell -0.82 points" where it wrote "fell c4" (PH). Pipeline
       words in the prose ("Claim b6", "Code taxes both", "the claim reads as").
       Printing fixed: after a word that gives the direction (fell, rose, by) the value
       is its size, and "times" after a multiple goes. Replayed on the third and
       fourth passes: 11 sentences change, no new blocking flags.
       Pipeline wording: a drafting rule says to cite a source by its id in brackets and
       never name the workstation's parts in the prose, and a blocking gate
       (`pipeline_wording`, `gates.PIPELINE_WORDS`) sends a paragraph that does to repair.
       It catches "Claim b6", "Calculation c1", "code taxes", "the claim reads/says",
       "the bear claim", "per the claim", "claim summary" and "context items". An id in
       brackets is a citation ("claims (b14)" are legal claims), and "the metric" or "a
       reviewer should" read as plain English, so they pass. On the 190 saved runs it
       flags 20 paragraphs in 19 runs, all genuine.
   - Fifth pass, run 2026-12-13 with the pipeline-wording rule (`pilots/2026-10-15_7_norm10.json`,
     $2.14): no pipeline words, no unbracketed computed ids, no blocking flags. Blind
     page: https://claude.ai/artifact/YGVp5mGCztcSPuExFr79dm. The jury of earlier passes
     had read each run's memo.md, which lists the verifier's flags, so
     `scripts/workstation_review.py --blind-md` now writes the memos as markdown without
     those flags, and this jury read those copies.
     - Marked 2026-12-14 by a new jury (Claude Opus, Sonnet and Haiku plus GPT 6.3 Astra
       Light, 2-2 ties broken by GPT 6.2 Sol; Gemini was run and left out after its
       votes were seen) (`review/marks/2026-10-15_7_norm10`): 0 useful, 33 of 85 not right
       (2 wrong). Not comparable on rate with the fourth pass, since the jury changed.
       Paragraphs the verifier did not flag: 15 of 65 not right (23%), level with the
       earlier passes (19-25%).
     - The verifier, marked blind: 18 of its 20 flagged paragraphs not right, and 18 of
       the 33 not right flagged. A high share of flagged paragraphs marked not right is
       therefore not by itself a sign that a jury saw the flags.
     - Wrongs: CL's organic growth does not add up (1.1% volume and 2.2% price is 3.3%,
       not 2.9%), and CL leaves the $919M impairment in EBITDA (net debt/EBITDA about
       1.4x, not 1.71x). MCK again dates the Canadian charge and Rite Aid credit to
       FY2026 (p5; the chair counts it a factual error, recorded over).
     - Our printing: told to cite sources by id in brackets, the drafter bracketed
       computed ids too ("a change of [c2]", "4.4% [c3]"), which `print_values` skipped:
       49 bare tags in six memos (none in the second to fourth passes). Fixed: a
       bracketed computed id after a word where the value belongs (of, is, by, to,
       still, change...) is replaced by its value, with the citation's source ids kept
       after it; anywhere else (after a figure, a citation or a phrase) it is a note
       and is dropped from its citation. Rerun from the cache as
       `pilots/2026-10-15_7_norm11.json` ($0): drafts before printing identical, 29
       paragraphs change, no computed id left in the prose, no new blocking flags.
   - Verifier repair, A/B (2026-12-14 to 17). `pilots/2026-10-15_7_norm12.json` reruns the
     fifth pass's drafts, as printed in norm11, with `--verify-repair` ($0.74): the repair changed exactly the
     20 flagged paragraphs, none reverted, and the verifier still flags 8 of them. Both
     versions went to a fixed jury of five (Claude Opus, Sonnet and Haiku, GPT 6.3 Astra,
     GPT 6.2 Sol) as unlabelled pages, Version A and B (`workstation_review.py --mask`
     leaves out draft counts and costs), read from flag-free copies.
     - The 20 repaired paragraphs: 9 not right repaired, 18 unrepaired. No paragraph got
       worse. CL's $919M impairment (p6) is still wrong after repair.
     - The 65 identical paragraphs were not marked alike: 20 not right on the repaired
       page, 30 on the other (14 differ, 12 of them harsher on the unrepaired page,
       which was marked two days later). So the repair's effect is smaller than 18 to 9:
       somewhere around 3 to 9 of 20 by the usual adjustments.
     - The verifier's second look tells: of repaired paragraphs it still flags, 5 of 8
       are not right; of those it cleared, 4 of 12.
     - Repair is back on by default in `scripts/workstation.py` (`--no-verify-repair`
       turns it off): about $0.10 a memo, and no paragraph got worse. The library's own
       default (`Workstation(verify_repair=False)`) is unchanged. To size the gain, the
       jury should mark both versions in one sitting, memo by memo in shuffled order.
   - What the price implies, and the cases (2026-12-17, `valuation.py`). In all seven
     memos of the fifth pass the jury's first request was a bottom line: what the price
     requires, with sized 12-month cases. No lean: the memo does not rank the cases or
     call the stock cheap or expensive. The draft gives `valuation`: a reference P/E as a
     formula over the evidence (the year-ago P/E; a bare constant is rejected), and two or
     three cases, each with formulas for revenue growth, net margin and the P/E at the
     end. Code returns the net income today's market cap implies at the reference P/E
     (v1), the change from TTM net income that requires (v2), the net margin on TTM
     revenue it requires (v3), the reference P/E (v4), and for each case its assumptions
     (kNg, kNm, kNx), net income (kNe, TTM revenue x (1 + growth) x margin) and the change
     in market value at its P/E (kNr, before dividends and buybacks). A constant
     assumption is allowed but labelled as one in its metric. A formula that fails, a
     value out of range (growth -50% to +100%, margin -50% to 80%, P/E up to 200x), a
     loss-making case, a missing valuation when the inputs exist, or prose that does not
     cite v2 or v3 and every kNr is a blocking `valuation_rejected`; the repair may
     correct the valuation and the paragraphs that state it. The data analyst fetches
     revenue, growth, net margin, P/E and market cap whatever the plan picked. On in
     `scripts/workstation.py` (`--no-valuation`), off in the library. Separately, "by"
     now marks a size only after a direction word ("fell by"), so "changes by k2r" keeps
     its sign. All seven tickers of the normalised set have the inputs as of 2026-10-15.
     - Marks (2026-12-18, Version D: norm14, masked, flag-free copies, five-model jury;
       the Version C page was not marked, since it held the same norm12 memos marked as
       Version A the day before). 23/85 paragraphs not right (4 wrong), against 29/85 for
       norm12: different drafts and a different day, so read it as no worse. Outside the
       new section 19/71. What the price implies 0/7 not right; the cases 4/7 over, all
       for the multiple. Drafters took every case P/E from the evidence, today's or the
       year-ago one, so where the year-ago P/E was higher (INTU, SYK, MCK, LOW) no case
       tested a de-rating: INTU's worst case was -3.5% at 45% volatility, SYK's +74% case
       returned to a 48.4x set on charge-depressed earnings.
     - Fixes. A set of cases none of which ends below today's P/E is now a blocking
       `valuation_rejected`, and the task says to scale `pe_ttm` by a labelled assumption
       when the evidence gives no lower multiple, and to say beside v4 when the year-ago
       P/E was set on earnings that carried one-offs. Three defects were ours: "Credit
       Karma is now [c5] of Consumer revenue" lost its figure, since "now" was not a slot
       word (adverbs before an amount now are; a word on each side of the bracket is not
       enough, as "10-Q [c5] sits beside" shows); n3 is now the change in net income from
       excluding the one-offs (n1 less reported), since "the net effect on net income is
       n3" read backwards with the old sign in five memos; and the beta reading no longer
       invites "a negative beta reflects low correlation" (MCK wrong, CL and INTU over).
       One drafter of the fresh run (PH, norm15, $3.25) wrote every figure as its metric
       id ("Total debt was m12"), 33 of them, so a bare metric id in the prose is now
       printed as its value; in a citation it stays.
     - Marks (2026-12-19, Version E: norm16, masked, flag-free copies, five-model jury).
       22/82 not right (3 wrong), against 23/85 for Version D. The price-implies
       paragraphs 0/6 not right. Every memo had a case below today's P/E with no repair
       needed, and no note asked for a de-rating; the cases were still 5/7 over, now for
       other reasons: "would show this path" (the task's own words) overstates what one
       quarter can establish (CTAS, MCK, PH); a held TTM margin that carries a one-off
       assumes it recurs (CL's impairment); events the paths leave out (CTAS's fee, PH's
       closed acquisition); SYK's +74% re-rating, though now labelled as resting on
       different earnings bases. Two printing defects were ours: PH wrote context ids too
       ("the recession nowcast reads x1"), marked wrong, so a bare context id now prints
       (ratios as percentages, a percentile as an ordinal, "the 2nd percentile"); and a
       value printed in the drafter's round brackets where the sentence needs it, "up
       (18.0%)", "make up (41.2%) of", "today's (36.2x)", read as a negative or an aside in
       five paragraphs, and "21.6x (21.6x)" as a repeat. The brackets now go after a word
       that needs the value ("up", "and", "now", "the", "today's", "year-ago", "TTM") or a
       figure and a comma, and a bracketed id that repeats the figure before it is
       dropped; after a noun they stay as a gloss ("at the TTM rate (13.9%)").
     - Task changes for the cases (norm20, $2.94): each case names early signs "consistent
       with it", not proof, since one quarter cannot confirm a 12-month path; a case that
       holds a margin carrying a one-off says it assumes the one-off recurs, or takes the
       margin excluding the listed items (n1 over TTM revenue, which the valuation can
       read); and only computed ids go where values belong, metrics and context readings
       being written as figures. In the fresh run no memo said "would show", none wrote a
       bare id, and CL's first case held the margin and P/E excluding its impairment.
       The run also showed "today's" does not mark a needed value: "falls to 0.8 times
       today's (k3x)" glosses the case's own P/E, and unbracketed it said today's P/E was
       29.0x (CL), 26.6x (PH) and 13.2x (LOW). The words that drop brackets are now only
       "up", "down", "and" and "now", and a figure and comma (articles too matched "D&A
       (c6)"); every remaining match in the reply cache was checked by eye.
     - Version F marks (norm21, blind, five-model jury): 21 of 87 paragraphs not right
       (4 wrong), against 22 of 82 for E. The price-implies and cases paragraphs went
       from 5 of 13 not right to 2 of 14, both in MCK, and both traced to our task
       text: the drafter copied "n1 over TTM revenue" into the prose, which printed as
       "the margin ... would be $4.62B over TTM revenue", and "the P/E falls below
       today's by an assumed amount (k3x)" read 20.3x as the size of the fall. The
       earnings-quality paragraphs are now the weakest (11 of 22, against 7 of 22), and
       three of the four wrongs are the normalisation paragraph: a charge said to be
       "left in" though it fell before the TTM window (CL), a three-column table row
       read in the wrong order (PH), and an acquisition charge placed partly inside the
       window (SYK). Listed one-offs are gated on their period; items the prose says
       were left in are not.
     - Fixes for F (norm22, $3.01): normalisation returns the net margin excluding the
       listed items (n5, n1 over TTM revenue), and the task names n5 rather than the
       phrase; a case's P/E is written as the level it ends at, not the size of a
       change; an item the memo says it left in must have its period inside the TTM
       window, and one before it is called outside the window; a table row with several
       values is read in the order of its column headings. In the fresh run no memo had
       the "over TTM revenue" or "assumed amount" wording, CL called the ERISA charge
       outside the window, and SYK placed the Inari charge before it and took the H2
       2025 impairments out beside the tariff gain. One printing fault followed: "k1m
       (n5)" printed "21.7% (21.7%)", since the repeat check looked only at a written
       figure before the bracket, not a computed id; it now drops a bracketed id whose
       value equals the computed id before it (norm23, from the cache at $0).
     - Version G marks (norm23): 35 of 85 not right (6 wrong), but the jury's notes now
       give vote counts and resolve ties to the severer verdict; eight of the 35 were
       ties in which "right" had as many votes. The paragraphs no task change touched went
       from 8 of 45 to 22 of 39, so G is not comparable with F. Within G, the
       earnings-quality paragraphs went from 11 of 22 to 6 of 23 and no normalisation
       paragraph was wrong. Two case faults are ours: MCK held the margin excluding the
       listed items (n5) at the reported P/E, though the P/E on those earnings is n2; and
       INTU read the recurrence rule onto a case that takes the year-ago margin. Several
       "unsure" marks came from table quotes that lack their column headings.
     - Fixes for G (norm24, $3.41): the valuation rejects a case that takes the margin
       excluding the listed items (n1 or n5) at the reported P/E unless the P/E is n2;
       and the recurrence rule applies only to a case that holds today's TTM margin. In
       the fresh run no case was rejected, every first case paired n5 with n2, and no
       case said a year-ago margin assumes its items recur.
     - Version H marks (norm24): 50 of 84 not right (5 wrong). The jury has grown
       stricter each round on paragraphs no change touched: outside earnings quality,
       valuation and the price section, 8 of 45 (F), 22 of 39 (G), 29 of 43 (H); the
       valuation paragraph 0 of 6, 3 of 6, 6 of 6. Rates across F, G and H are not
       comparable. The price section held (3 of 14) and no case was marked for pairing
       n5 with the reported P/E. Three faults were ours: the review copies left out the
       feed metrics' definitions, so "diluted", "total return", the beta benchmark and
       annualisation read as unsupported (definitions now print beside each metric and
       context reading); the Baa percentile reading said narrow spreads "leave more room
       to widen than to narrow", which four memos repeated and the jury marked over (the
       sentence is gone); and the recession reading called its value "now" though it
       lags the memo by weeks (it now asks for its date).
     - Drift check (Version I): the Version F memos, unchanged, under a new mask. The
       jury marked 33 of 87 not right against 21 of 87 three rounds earlier; the two
       sittings agreed on right or not right for 65 of 87 paragraphs, and 17 of the 22
       changes went from right to over. Outside the changed sections the rate went from
       8 of 45 to 17 of 45, and the valuation paragraph from 0 of 6 to 5 of 6. Part of
       H's 50 of 84 is therefore the jury, not the memos, and versions are to be
       compared only when marked in the same sitting. Two of the new overs on unchanged
       text were already ours and fixed: the "room to widen" sentence (five paragraphs)
       and style scores whose S&P 500 universe was in the definition the review copies
       left out (six).
     - Version J: the F and H memos on one page, shuffled and labelled CL-a, CL-b, marked
       in one sitting (the review script now takes several pilots under --mask and
       writes the label key outside the blind copies). F 25 of 87 not right (3 wrong), H
       34 of 87 (1 wrong). The sections the F-to-H changes aimed at scored the same:
       earnings quality 10 of 22 against 10 of 21, the price section 2 of 14 each. H's
       extra marks are in sections no change touched (12 of 44 against 20 of 45), and
       H was worse for six of seven tickers, a gap within reach of draft-to-draft
       variance (each run redrafts every paragraph). The improvements read from
       cross-sitting comparisons (earnings quality 11 of 22 in F to 6 of 23 in G) were
       sitting noise. Common to both versions: rankings the evidence does not make
       ("most direct", "largest", "main", "least quantified", about 13 paragraphs) and
       table quotes without the headings that name their segment or period (about 10
       marked unsure).
     - Ranking rule (norm25, $3.27): the drafter may call a risk, exposure or item the
       main, largest or most direct one only when the evidence sizes what it is ranked
       against. The verifier's task had said a ranking "is not a problem"; it now marks
       an unsized one over. The memo question still asks for "the main downside risks",
       unchanged so that the plan and evidence stay as they were. In the fresh run the
       openers of H ("Customer concentration is the main structural exposure", "Lending
       and credit are the most direct exposures", "The largest swing factor") are gone,
       and three memos (SYK, CL, PH) say the filings do not rank or size their risks
       against one another; one superlative is left ("the largest change to the
       balance sheet", PH), and five of seven risk headings still say "main" or "key".
       One printing fault followed: an id named in a sentence and cited again after "was"
       printed twice ("25.5% higher than it was 25.5%", PH); the citation is now dropped.
       Version K puts these memos and H's on one page for one sitting.
     - Version K marks (one sitting): H 32 of 87 not right (3 wrong), norm25 28 of 84 (1
       wrong); over or wrong 24 against 17, unsure 8 against 11. The new set was better
       for four tickers, level for two and worse for SYK, so the overall gap is not
       conclusive. Paragraphs marked for an unsupported ranking went from six (five risk
       paragraphs and MCK's customer concentration) to two (PH "the largest change to the
       balance sheet", CTAS "less repeatable than pricing"). All 19 unsure marks are for
       quotes whose subject, heading or period is not shown. For the new set's 11, the
       filing text just before the quote holds most of what was missing ("Hill's ... in
       the second quarter of 2026", "Orthopaedics net sales", the maturity table's
       columns): the memo was right and the reviewer could not see why. SYK p4 is wrong
       in both: 2025 impairments of $170M less $90M in the first half leave $80M inside
       the window. MCK's $667M charge and $206M credit are fiscal 2025 items that both
       versions date to fiscal 2026: the 10-K's "Fiscal 2025" heading ends passage 7.10
       and the charge opens 7.11, so the splitter cut the date off.
     - Fixes for K. (1) Each quote is shown with the filing's words just before it, in the
       memo, the review page and the verifier's inputs (`gates.lead_in`: about 300
       characters, back to 800 when neither they nor the quote hold a year). They are
       shown, not counted as evidence for figures. Of 493 quotes in six of norm25b's runs
       22 have none, because the quote opens its passage. (2) Each filing passage opens
       with the last 300 characters of the one before (`tools/filings.with_lead`), so a
       heading or sentence cut by the splitter stays with its text; the filing reads are
       therefore new. (3) When an item is quoted for a fiscal year and for its first part,
       the drafter lists the remainder if it lies inside the TTM window.
     - Runs on a Claude plan (`batch --plan`, `subscription.py`): the same requests go
       through `claude -p` on the signed-in plan, with no API key in its environment, no
       tools, settings or memory, and the same reply cache. The JSON reply comes through a
       tool call checked against the schema, not constrained decoding, and Claude Code
       adds about 1,200 tokens of its own, so a set run this way is not identical in
       method to one run through the API. The run stops at the plan's limit, or if a reply
       reports paid extra usage, and a rerun picks up from the cache.
     - First plan run (norm26): 45 calls in about 12 minutes, 27 points of the Pro plan's
       five-hour window (32% to 59%) and 4 of its week, during its double-usage period.
       MCK's $667M charge was dated to fiscal 2025, and the remainder rule was used for
       SYK's special charges and MCK's restructuring. Reading it found five faults, fixed
       before the jury saw it (norm27): six of seven failed quotes were verbatim but cited
       to the wrong passage (the claim gate now moves a quote to the passage that holds
       it, unless two other filings do); CTAS's margins printed as "0.51 against 0.50"
       where the drafter wrote ids; "is c10 lower" printed "-37.7% lower"; raw context
       readings were copied ("a percentile of 0.02"), so the drafter now sees each as
       written; and SYK's first-half impairment was retrieved but not quoted, so the
       filing reader is asked to quote a one-off's fiscal-year and year-to-date rows
       together.
       norm27 (30 calls, 15 replies reused): no blocking flags, three failed quotes in
       the set, SYK's second-half 2025 items all listed as the fiscal year less the first
       half, in the filing's own after-tax column where it has one. One miss was left in
       for the jury: MCK's memo says the $667M charge has no stated period, though the
       lead-in shown on the page ends "Fiscal 2025" (the drafter was not given it: see
       the Version L marks).
     - Version L puts norm25b and norm27 on one page for one sitting. Only norm27 shows
       lead-ins, so the two sets can be told apart by format; "unsure" counts test the
       lead-ins, the other counts test the memos. The page's shuffle had put norm27 first
       for six of seven companies, so it now draws again until each version comes first
       about equally often.
     - Version L marks (2026-12-28, one sitting): not right 27/84 (norm25b) against 19/90
       (norm27), z about 1.7, so not conclusive. Unsure 11 to 1 (the lead-ins work), over 15
       to 7, wrong 1 to 11. The wrong counts do not compare: jurors could check norm27
       against text norm25b does not show. Six of the 11 wrongs say the evidence lacks
       something its lead-in gives (tax rates for INTU and LOW, SYK's first-half inventory
       step-up and price line, MCK's fiscal year, CTAS's customer concentration). The cause
       is ours: lead-ins go to the page and the verifier but `_claim_inputs` never passed
       them to the drafter. Two more are INTU's EBITDA: `depreciation` falls back to the
       bare `Depreciation` tag, so amortisation is left out for INTU, PH and MCK (the jury
       caught only INTU). The other three are drafting: CL's $183M after-tax figure called
       pre-tax, CL's add-back said to lift cash flow, MCK's growth drivers.
     - Fixes for L (2026-12-28). `gates.with_lead_ins` puts each quote's lead-in on the claim:
       the drafter reads it, a formula may use its figures (`f12["24%"]`), and the page names
       it as a figure's source ("f12 text before the quote"). The drafter must look through
       the quotes and lead-ins before it says something is missing.
       `market.depreciation_and_amortization` replaces the shared `depreciation` item in the
       memos: the largest total tag, unless it is no larger than one part; otherwise
       depreciation plus amortisation, each concept's TTM built on its own. 79 of 619
       companies tag no total (AVGO, ABBV, AMD, DHR and TMO among them, so EBITDA was too low in
       earlier sets), and mixing tags had overstated others (ROK, COR). Where only
       depreciation is tagged (ITW, GOOG) the metric says EBITDA may be too low.
       `sec_fundamentals` is unchanged: its `capex_to_dep` factor has the same gap.
     - norm28 (25 calls; the filing reading was reused) corrected all six false "not given"
       statements. Two printing faults and "the workstation's metric" in CL's prose were
       fixed and the set rerun as norm28b (4 calls). Version M puts norm27 and norm28b on one
       page; both show lead-ins, so the format does not tell them apart.
     - Version M marks (2026-12-28, one sitting, properly blind): not right 26/90 (norm27)
       against 19/84 (norm28b), Fisher p 0.39, so the overall rate is not shown to have
       moved. Wrong 13 to 3 (p 0.02), which is what the two fixes aimed at: no false "not given"
       or EBITDA mark on norm28b. Over 12 to 15, unsure 1 each. By section, old then new:
       business 7/15, 3/16; earnings quality 7/20, 6/21; balance 4/17, 4/15; risk 3/11,
       0/10; valuation 2/8, 1/7; price 2/13, 4/13; review 1/6, 1/2. norm27's unchanged text went
       from 19/90 in Version L to 26/90 here (8 paragraphs newly not right, 1 the other
       way), so the jury was stricter again and rates compare only within a sitting.
       The three wrongs are confirmed: CL sets the 420 bp cost bridge, which explains the
       adjusted 60.6% to 60.1%, beside the GAAP 60.5% to 60.1%; MCK says remeasurement charges
       lower the cash-flow ratio (they lower its denominator); PH expects tariff refunds in
       other income after saying they were booked in cost of sales. The verifier's two
       remaining flags were both on paragraphs the jury marked right.
       Most of the 15 overs are in two groups: one-off lists without one stated rule for what
       stays in (PH, SYK, MCK), and 12-month cases that clash with the rest of the memo (SYK,
       PH, LOW, MCK). All sets since norm7 use the same seven companies, so none of this
       shows how the memos do on companies the fixes were not written for.
     - Version N (2026-12-28) tests that: seven companies never used before, written once by
       the code of f072a8d (new7_old, 46 calls) and once by 2f46dfc (new7_new, 47 calls), on
       one page. The rule was fixed first: the largest unused S&P 500 member of each
       sector by market cap on the memo date, for the seven largest sectors (TSLA, LLY, MU, MA,
       GE, PM, VZ; V and BRK.B have no market cap in the data). f072a8d ran from a separate
       worktree with only the plan runner added. Its packets did not keep the text before
       a quote, so the review script fills it in from the same filings (`show_lead_ins`);
       otherwise the format would give the versions away. TSLA's trailing P/E (376) is outside
       the valuation step's 0 to 200, so both of its memos say why they give no cases.
     - Found while choosing them: the section spans from sentiq's archive are cut short for some
       filings. Of 491 S&P 500 companies' latest 10-K, 55 have an MD&A span under 10,000
       characters, 32 of them none. Page headers that repeat the item title make the span
       start at its last page (MA, MSFT), and a cross-reference to the MD&A ends it early
       (CTAS, WMT). CTAS's 10-K MD&A and the 10-K risk factors of LOW and MCK have been cut short
       in every set. Nothing flags it. Left alone for Version N, so both versions read the
       same evidence; MA's memos rest on 18 passages where the others have over 100.
     - Version N marks (2026-12-28, one sitting): not right 35/80 (f072a8d) against 17/87
       (2f46dfc), 44% to 20%, Fisher p 0.0008. Wrong 12 to 3 (p 0.01), over 23 to 14 (p 0.06).
       The current version did better for all seven companies; without MA it is 30/70
       against 13/74 (p 0.001). By section, old then new: business 8/19, 2/18; earnings
       quality 7/20, 5/21; balance 5/14, 0/15; risk 6/7, 4/12; valuation 0/7, 3/8; price
       6/10, 1/11; review 3/3, 2/2. So the work since f072a8d carries over to companies it
       was not written for. It is the whole set of changes that was tested, not any one.
       The three wrongs are confirmed. PM: the India and Sri Lanka gain and loss are the first
       halves of 2025 and 2026, and the filing says so just before the quote, but the quote opened
       its passage, where the carried-over text starts mid-sentence, so neither the drafter
       nor the page had it. MA: "revised once already" misses the same change of estimate in
       the first half of 2025. VZ: June 30 debt listed among figures that straddle January's
       Frontier closing.
     - Fixes for N (2026-12-28). `tools/sections.py` finds sections from the item headings: an
       item number at a line's start with that item's own title, not a reference inside a
       sentence; repeated page headers are one section. The tool takes its span where it is
       clearly longer than sentiq's. Over the S&P 500's latest filings, spans under 10,000
       characters (or none) fall from 69 to 33 for the 10-K MD&A, 40 to 20 for risk factors and
       54 to 23 for the 10-Q MD&A. Where a section is still missing the rest of the filing is
       searched as well. A 10-K that holds no MD&A at all (IBM, WFC, USB, BNY, PGR, CLX) raises a
       `missing_input` flag, which the memo must disclose. MA now has 141 passages, not 18. The
       text a passage repeats from the one before starts at a sentence, so PM's gain keeps
       its period.
     - Version O (2026-12-28) tests that commit alone: MA, CTAS, LOW, MCK and PM, whose sections
       were cut short, by 2f46dfc (sec5_old) and by 77e12dd (sec5_new, 22 calls), with the same
       prompts. The memos read more of the filings: MA 51 passages against 18, CTAS 42 against 31,
       LOW 42 against 24, MCK 41 against 40, PM 61 against 55. The earlier version's memos are the
       ones already marked in Versions M and N, word for word, so their marks there show how far
       the jury moves between sittings.
     - Version O marks (2026-12-28, one sitting): not right 14/61 without the section fix, 13/67
       with it (23% to 19%, Fisher p 0.67); wrong 3 and 4. No measurable gain. The balance
       section went from 3/10 to 0/9, too few to read anything into. The fix stays because it
       reads text that was being missed, not because of these marks.
       The jury was steady this time: on the five repeated memos it gave the same verdict for 54
       of 61 paragraphs, and the total not right was 15 then, 14 now.
       The current version, pooled over M, N and O: 49/238 not right (21%), 10 wrong (4%).
       MA, CTAS, LOW, MCK and PM count twice in that.
       The four wrongs in the new memos are confirmed, and in each the right text was on the
       page: MA taxes the H2 2025 equity loss at 21% though the tables give it after tax ($90m less
       $19m); PM reads the bridge's reversal of 2025 items, $(0.04), as a charge in 2025; MCK
       says prices paid "have risen", though the later purchases quoted are cheaper, and says
       net financing inflow, already after buybacks, helped fund them; MCK gives a change of 0.1
       points in the allowance as a share of receivables as a 0.1% change in the allowance. The
       verifier left none of them flagged. What remains is misreading, not missing evidence.
   - Stronger verifiers, tested on marked paragraphs (2026-12-28, plan, $0). Two changes: the
     model, and a new task ("recheck") that gives one pool of all the memo's evidence instead
     of only what each paragraph cites, and asks for every statement to be tested (what the
     figure is, arithmetic, direction, contradiction anywhere in the pool, support). Compared
     on norm27 and norm28b (14 memos, Version M marks); rule set beforehand: share of not-right
     caught less share of right flagged. Then the best, the runner-up on the same task and
     today's verifier on 19 other memos (Versions N and O). Scripts, prompt and replies are in
     `data/workstation/verify/checkers/`. Paragraphs flagged:

     | | dev: not right | dev: right | test: wrong | test: over | test: not right | test: right |
     |---|---|---|---|---|---|---|
     | Sonnet 5.5, today's task | 5/43 | 0/129 | 5/19 | 8/46 | 13/65 | 3/169 |
     | Sonnet 5.5, recheck | 8/43 | 0/129 | | | | |
     | Opus 5.5, today's task | 17/43 | 13/129 | | | | |
     | Opus 5.5, recheck | 13/43 | 1/129 | 11/19 | 7/46 | 18/65 | 4/169 |
     | Opus 5.6, recheck | 24/43 | 5/129 | 15/19 | 26/46 | 41/65 | 15/169 |

     - Opus 5.6 against today's on the test memos' not-right paragraphs: 30 caught only by it, 2
       only by today's (McNemar p < 0.001). On the current version's memos (new7_new,
       sec5_new) it catches 18/30, today's 2/30, and all four of Version O's wrongs.
     - Its reasons match the jury's note in nearly every catch. Of its 15 flags on right paragraphs,
       9 had an objecting juror or an unsure one; of the 6 the jury passed 5 to 0, at least two
       look like real errors it missed (VZ p1 gives Business segment subscribers as the
       company's, which the jury marked wrong in the other VZ memo; LLY p7).
     - Caveats. These memos had been through today's verifier and its repair, so its rates are
       for errors that got past it once. The task was written from the Version M errors,
       but after Versions N and O had been read, so the test is held out for the choice of
       model, less so for the wording. One reply per memo. The jury has a Claude Opus on it;
       of paragraphs that four or five jurors faulted, Opus 5.6 catches 27/37.
     - Catching an error is not fixing it: that is what Version P tests.
   - In the workflow (2026-12-28): the verifier is now Opus 5.6 with the recheck task, word for
     word as tested (the 19 test replies come back from the cache). Around it:
     - Its faults go to a repair with its own task (`VERIFY_REPAIR_TASK`): take each finding back
       to the evidence, correct the statement if the finding is right, leave it if not.
     - The repair may also correct the one-offs or the valuation when a faulted paragraph states
       figures computed from them; code computes them again.
     - A repair that breaks a gate gets one gate repair before it is reverted.
     - Opus 5.6's training data runs to October 2026, past these memos' as-of date. That is flagged
       on the packet (`llm_lookahead`, ref `verifier`) after the draft, so the drafter's
       inputs do not change, and it is left off blind pages.
     - API price per token is Opus 5.5's. From the test's token counts the first check is about
       $0.22 a memo at batch prices, against $0.10 before; it has only run on the plan so far.
   - Version P (2026-12-28): six unseen companies (TMUS TJX DUK FCX BMY QCOM), 77e12dd's workflow
     (6_chk_old) against this one (6_chk_new) from the same first drafts, $0. The new verifier
     faulted 18 paragraphs (the old 7); all were repaired, none reverted, and 5 still carry a
     finding. 22 of 81 paragraphs differ between the versions. A seventh, COP, failed a gate in
     both (it cites n4, the tax rate, which code computes only when a one-off is taxed) so it was
     never verified and is left out; DUK's first draft had the same fault. To fix next.
     - Marks (2026-12-29, one sitting): not right 20/74 with the old verifier, 9/74 with the new
       (27% to 12%, Fisher p 0.04); one wrong each; unsure 3 and 4.
     - The 52 paragraphs both versions share got the same verdicts in both (6 over, 3 unsure), so
       the difference is all in the 22 that differ: not right 14 before, 3 after. Fourteen
       better (13 now right, 1 unsure), 3 worse, sign test p 0.01. All 14 were among the 18 the
       new verifier faulted. Of the four others it had rewritten, one went from right to
       over (BMY p10, which dates a tax effect by inference) and three stayed right.
     - The other two worse (FCX p11, the one wrong; QCOM p2) are errors of the first draft that
       the old verifier caught and the new one passed. So the two find different things. On the
       earlier test memos, flagging what either found caught 43/65 against 41/65, with no
       more right paragraphs flagged (15/169).
     - Missed by both: 6 over. Two are about the period a statement covers, two about signs that
       do not fit their 12-month case, two about causes (one unsupported, one left out).
   - Two verifiers (2026-12-29). The old one is back as a second reader (`second_verifier`,
     Sonnet 5.5, its task unchanged): a paragraph either faults goes to the one repair, and both
     reread what changed. The audit's `faulted` event says which of them faulted what. About
     $0.10 more a memo at batch prices. Code now always gives n4, the tax rate, and says so when
     no one-off was taxed, so citing it no longer blocks a memo.
     Rerun of FCX, QCOM and COP from their first drafts (`pilots/2026-10-15_3_both_check.json`,
     $0): FCX p11 and QCOM p2 are now faulted and repaired, and COP passes the gates and has
     five paragraphs repaired. Not yet marked by a jury.
   - Version Q (2026-12-29): the error rate of the workflow as it stands, on companies drawn at
     random (seeded: seven sectors, then the first company in each sector's random order that no
     memo covers and whose data is complete): USB DOC BAX MNST NEM FANG HPQ. One version only.
     - MTB was drawn first for financials and passed over: its trailing revenue ($1.7B) is
       below its net income ($3.0B). A scan of the S&P 500 finds the same in HBAN and CPT and
       nowhere else (496 companies with both figures). Now flagged (`implausible_input`).
     - Two of the seven were blocked, by faults of ours. USB: bank tables print ".49 %", which
       the number reader skipped, so right figures matched nothing; now read. DOC: a case's P/E
       without one-offs was 257, over the limit of 200, and the one repair broke another rule;
       the message now says what to do and a blocked draft gets two repairs. Both were rerun
       after the fixes and pass; the other five memos predate them and did not need them.
     - Marks (2026-12-31): 16/88 not right (18%, 95% interval 12 to 28%), all over; no wrong, no
       unsure. All seven useful with edits. FANG had none, BAX and DOC four each.
     - Four of the 16 (BAX p7, p10; DOC p11; HPQ p10) say a market model's record ("switched on in
       1998, 2000 and 2007", "AUC 0.936", "24 of 27 years") is not in the evidence. It is, as
       `track_record`, on the page and in the copies the jury reads. Three rest on that alone;
       BAX p10 has a second ground. Without those three: 13/88 (15%, 9 to 24%).
     - Earnings quality is the weak section, 7/20; the rest 9/68. Recurring: adjusted earnings
       called more complete than the excerpts allow (BAX p4, DOC p5, NEM p3), and signs that do
       not belong to their 12-month case (HPQ p15, NEM p13; FCX p13, p14 in Version P).
     - Five paragraphs still carried a verifier finding: 3 not right. Of the 83 without, 13.
     - After the marks: the drafter must call the adjusted earnings partial and name what it left
       out, and list under a case only signs that bear on what the case assumes; net income above
       revenue is flagged, and such a memo has no price-implies figures or cases (MTB's 178% net
       margin would have blocked it). Two live memos (`pilots/2026-10-15_2_lastfix.json`, $0): MTB
       and NEM pass the gates and do all three. Not marked by a jury; no more jury rounds planned.
   - Revenue (2027-01-01). `market.whole_revenue` replaces the shared `revenue` item in the memos,
     as the EBITDA fix did for `depreciation`. The shared item falls back to revenue from
     contracts with customers, which for a lender, landlord or utility is a part, and it can
     build one TTM from two tags. A memo of 2026-10-15 would read 24 of 640 companies
     differently: MTB $1.70B to $9.96B, HBAN, CPT, AXP ($43.1B to $75.9B), IBKR, ZION, NTAP
     ($6.5B to $7.4B, growth -1% to 12%), HAS, NEE, and FITB, RF, TFC, SYF, SLM, DTE and XEL, which
     had none. Only MTB, HBAN and CPT of the S&P 500 had shown themselves by net income above
     revenue. Check: net interest income plus noninterest income is within 1% of the tagged net
     revenue in 99% of 294 periods that have both.
     - Two live memos (`pilots/2026-10-15_2_revenue.json`, $0): MTB and CPT pass the gates, now
       have the valuation section, and say what their revenue figure is made of.
     - SYF's figure is before its payments to retail partners, which carry no standard tag.
     - Left: a year tagged only as HAS's 2025 is ("Revenues" $5.37B with sales between segments,
       $4.70B without) still reads the larger. `sec_fundamentals` is unchanged: its
       revenue-based factors have the same gaps.
   - Notes to the financial statements (2027-01-01). Memos read the business, risk factor, MD&A
     and market-risk sections only, so what filers give in the notes never reached them: a live
     MSFT memo listed leases not yet commenced among the things "not in the excerpts" while
     note 12 gives $364.6B, and performance obligations while note 11 gives $683B.
     - `tools/notes.py` finds the notes by their numbering, whatever the heading style. On the
       latest 10-K and the latest 10-Q after it of each company in the archive (533 and 508) it
       finds them in 517 and 502. Without numbered notes the text outside the MD&A and risk
       factors is searched instead. Six 10-Ks keep the notes in an exhibit (IBM, WFC, USB, BNY,
       PGR, CLX): a `missing_input` flag says so.
     - `filings.notes` runs 11 fixed searches (8 for the filing analyst, 3 for the bear), two
       passages from the 10-K and two from the latest 10-Q each. They add to what a question
       finds: pooled with the other sections they would compete for its five places.
     - Where a filing's notes hold the matter, the passages hold it 98-100% of the time for
       leases, performance obligations and taxes, 97-98% for litigation, 86-97% for debt
       maturities, covenants, commitments, charges and later events, and about 75-85% for customer
       concentration. Whether they do is judged by keyword, not by reading.
     - Cost: about 25 to 35 more passages a memo (13,000 to 18,000 tokens) for the two Sonnet calls.
     - Two live memos (`pilots/2027-01-01_2_live3_notes.json`, $0): MSFT and COST pass the gates,
       and 35 of their 36 claims drawn from notes are cited. New in them: OpenAI at 10.8% of MSFT's
       quarterly revenue, the leases and performance obligations above, COST's class actions and
       debt due in 2027. MSFT's memo gives one receivable as of June ($27.8B) where the 10-Q has
       September's ($35.7B). Not marked by a jury.
   * *2027-01-02, the first review decisions, and revisions.* You sent both memos back
     (`request_revision`), and nothing read the notes: the revision this document describes had
     not been built. Every point checked out against the filings. What each led to, beyond the
     two memos:
     - **Cases that do not test the margin.** COST's tariff-and-litigation case took 2.96%, against
       2.97% today. In 54 of the 183 saved memos with cases, none took a margin even 3% below
       today's. One now must, and a change management sizes (COST's interest income) goes into it.
     - **A year-ago margin with one-offs in it.** MSFT's downside returned to 35.7%, which OpenAI
       losses had lowered, and blamed AI costs for all of the fall. The writer now lists the
       one-offs of that window too (`normalisation.year_ago`), code returns the margin without
       them (n6), and a case must use it.
     - **EV/EBITDA across a special dividend.** COST's 30.2x set a December price against November
       cash; with the $13.3B paid in between it is 31.1x. `later_payout` blocks until a
       calculation says so.
     - **Flags that were wrong.** (a) Quotes under 20 characters failed as "not found": all 93 in
       the 398 saved runs are word for word in the filing. They now take the filing's next words;
       80 of the 81 claims lost to them are kept. (b) The verifier's pool held one copy of a
       sentence two filings share, so it twice reported that the 10-K did not say what it says (18
       claims in the saved runs quote such a sentence). (c) The second verifier reads a paragraph
       against its own citations, so a true statement with the wrong source is faulted. The
       closing check looks for the source in all the evidence and adds it.
     - **Gaps the memo fills.** Each filing analyst lists gaps from its own passages, before the
       memo exists; COST's list missed the membership fees the other analyst had quoted. The
       closing check drops or narrows them.
     - **Amounts that overlap** (MSFT's $443.5B of lease commitments holds the $329.1B not yet
       commenced): a writing rule only; nothing in code checks it.
     Live ($0, about 6 to 9 minutes each): `2027-01-01_MSFT_e2ff3d5bd0` and
     `2027-01-01_COST_e4c714c394` settle every point by the closing check's reading and mine, and
     neither verifier faults a paragraph. Run on the two parents without a model, the new rules
     find COST's untested margins and its EV/EBITDA; MSFT's points needed the notes. MSFT's
     downside moves from -24.4% to -22.2%, COST's from -20.4% to -23.2%. Two earlier COST
     revisions showed three faults, now fixed: a case could not state the size of its assumption
     (the number check knew no source for "10%"), a share of revenue taken off a margin printed as
     "0.11%" rather than points, and a point the closing check left open got no second pass. No
     finding was left for the closing check to clear, so that part is tested only on fixtures.
     Not marked by a jury.
   * *2027-01-02, the first approvals, and the one-offs memos miss.* You approved both revisions
     (`approve_for_internal_use`) and sent three points for later memos. All three checked out;
     none came from a figure being absent from the filings at hand:
     - **A one-off quoted and not used.** COST's revision took $305M of tariff refunds out of TTM
       earnings and left in $184M from the year before its last quarter, which its own research
       note quoted. Nothing compared the writer's list with the evidence. A reader (Sonnet 5.5) now
       lists every one-off the quotes size, code dates each, and the memo must take it out or
       say why not (`oneoffs.py`, `one_off_unaddressed`). Items under 1% of TTM net income, and a quarter
       inside a longer period of the same item, are shown but not demanded: on BMY's saved
       evidence 26 of 68 are. The first COST memo never retrieved the passage, so the MD&A is
       now searched for one-offs as such (`filings.one_offs`).
     - **A figure in a filing nobody opened.** MSFT's memo said its year-ago OpenAI loss could not be
       fully split out. The 10-Q of October 2025 gives the missing $523M; only the latest 10-K and
       the 10-Qs after it were read. Last year's 10-Q for the same quarter is now read for one-offs
       only.
     - **Unlike multiples.** MSFT's downside took 20% off the reported P/E with a margin free of
       one-offs, COST's off the P/E free of them. The rule on n5 now covers n6, and n7 is the
       year-ago P/E without that window's one-offs. On the approved MSFT memo it blocks the case.
     Live ($0): `2027-01-01_MSFT_bb20abc968` and `2027-01-01_COST_5245497e85`, new memos and not
     revisions. COST takes out both refunds (earnings without one-offs $9.12B, 51.2x). MSFT's
     year-ago margin without OpenAI is 37.8% (35.7% reported; the approved memo had 36.8%), and
     its TTM earnings without it equal the company's own adjusted figure. Neither verifier faults a
     paragraph. Both downside cases now take 20% off the P/E without one-offs: -21.6% for MSFT and
     -16.9% for COST. COST's is milder than the approved memo's -23.2%, since a new memo picks its
     own cases and this one left out tariff and litigation costs: the rules check that a
     margin is tested, not how hard. MSFT's memo printed amounts in brackets that read as
     negatives ("the quarter carried ($207M)", a gain); fixed after the run, so that memo still has
     them. The reader can miss an item (it missed a cash-flow line of CL's), so its list is a floor.
     Not marked by a jury.
4. **Extensions:** point-in-time scoring; peer comparison (several tickers); an MCP
   server exposing the tools so Claude Code and the desktop app can use them;
   study memos (option B: hypothesis, pre-registration, test) on the same skeleton.

## Layout

```
src/auto_researcher/workstation/
  schemas.py        typed objects: Request, Plan, Evidence, Claim, Metric, ContextItem,
                    DraftMemo, Flag, ReviewPacket
  state.py          WorkflowState: per-role write permissions, audit log, version vector
  llm.py            LLM protocol; ScriptedLLM for tests (Claude client in Phase 2)
  tools/base.py     tool protocols, as-of enforcement, snapshot ids
  tools/fixtures.py fixture-backed tools
  tools/sections.py where a filing's sections start and end, from its item headings
  tools/notes.py    where each note to the financial statements starts and ends
  agents.py         filing, bear-case, data and context analysts
  gates.py          deterministic checks -> flags
  normalise.py      earnings and margins without the one-offs the quotes give
  oneoffs.py        the one-off items the quotes give, and whether the memo accounts for each
  valuation.py      what the price implies, and the 12-month cases
  verify.py         two verifiers that test each paragraph against the evidence
  closing.py        the closing check: gaps, open findings and a revision's points
  repair.py         fixes the paragraphs a check names
  revise.py         a reviewed run as the start of its revision
  orchestrator.py   the workflow
  packet.py         review packet and allowed actions
  runs.py           run storage
tests/test_workstation.py   the fixture suite (and test_workstation_*.py by part)
```
