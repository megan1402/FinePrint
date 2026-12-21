# Fine Print continuation plan: ship the MVP first

Revised 2026-12-16 (replaces the same-day research-first draft). **Status: the
pipeline, site and scheduled refresh have since been built; this is kept as the
original plan.** For the current state see [`roadmap.md`](roadmap.md). Figures come
from the repository unless marked *[estimate]*; hosting facts are from
provider documentation read 2026-12-16 (sources in §10).

**Goal of this revision:** the shortest path to a public, working
application. A visitor can:
- search for a company;
- see the corporate events detected in its recent SEC filings;
- read the source passage for each event;
- see the stock's reaction afterwards, where prices exist.

Everything else waits until after deployment.

Contents:
1. [Starting point](#1-starting-point)
2. [The critical path](#2-the-critical-path)
3. [Hosting architecture](#3-hosting-architecture)
4. [Task categories](#4-task-categories)
5. [Implementation sequence](#5-implementation-sequence)
6. [MVP acceptance criteria](#6-mvp-acceptance-criteria)
7. [Minimal designs](#7-minimal-designs)
8. [Operating costs](#8-operating-costs)
9. [Risks](#9-risks)
10. [Decisions needed and sources](#10-decisions-needed)
11. [Recommendation](#11-recommendation)

---

## 1. Starting point

**Objectives.** README: "extract corporate events from SEC filings, then
measure what the market did after similar events historically."
`backend/requirements.txt` lists "pgvector, LangGraph, FastAPI" as
dependencies for *later phases*, so an API, vector search and an agent
framework were anticipated. None is needed for the MVP, and all stay deferred.

**What exists and is reused as is:**

| Need | Existing code | State |
|---|---|---|
| Download filings incrementally | `ingestion/collect.py` (resumable, throttled), `store.py` index with `acceptance_datetime` and 8-K `items` | Done. 12,338 filings on disk, 115 issuers, to 2026-12-10 |
| Filing → text → sections → passages | `extraction/html.py`, `sections.as_sections`, `evaluation/passages.split_passages`, `silver_pool` context logic | Done; needs a pipeline wrapper |
| Event detection | `models/candidate.py` `Candidate.score()`, checkpoint `models/phase7/candidate/` | Frozen (§1.1) |
| Historical-date rule, date parsing | `models/phase7.py` | Done |
| Prices, forward and market-adjusted returns, anchoring on acceptance time | `ingestion/market.py`, `quant/returns.py`, `quant/reactions.py`, `event_study.attach_forward_returns` | Done; uses `Close`, which Yahoo already adjusts for splits (checked: NVDA 10-for-1, 2024-06-10) but not for dividends |
| Tests and CI gates | 914 offline tests, `make check` | Done |

**Missing for the MVP:**
- a filing-level pipeline;
- an event store;
- a minimal type assignment;
- dividend-adjusted returns (`Adj Close`);
- an export step;
- a website.

There is no frontend, API or deployment configuration in the repository.

### 1.1 The frozen detector

| | |
|---|---|
| Checkpoint | `models/phase7/candidate/`: 3 × DistilBERT-base (seeds 20261129, 1, 2), 803 MB |
| Training | 955 silver rows, then 269 corrected gold rows (1,224 rows, 150 events) |
| Input | Passage text, `max_length` 128 |
| Decision | Mean member probability ≥ 0.5, then `historical_override` v1 (all dates before the covered period → none) |
| Interface | `Candidate(dir).score(passages)` → `decision`, `score`, `rule_fired` |

**Phase 9** (`data/test/phase9/report.md`), blind test pools, discrepancy
adjudication:

| pool | system | P | R | F1 |
|---|---|---|---|---|
| representative, 14 events | local model | 1.000 | 0.786 | **0.880** |
| representative, 14 events | DeepSeek-flash | 1.000 | 0.714 | 0.833 |
| challenge, 23 events | local model | 1.000 | 0.609 | 0.757 |
| challenge, 23 events | DeepSeek-flash | 0.950 | 0.826 | 0.884 |

The gate passes on F1 but fails on recall (≥ 0.90 required). The model is
frozen and accepted with these known limitations:
- **Small test:** few events, so the intervals are wide.
- **Flattering recall:** adjudication can't surface events both systems
  missed, so recall is optimistic.
- **Rare event types:** weak on guidance, restructuring and legal events.
- **Event only:** it says event or not, not which event, and gives no date.

These go on the site's "About" page. **No further training.**

---

## 2. The critical path

The model never needs to run on a server. Filings arrive at most a few
times a week per company, so detection can be **batch-processed on the Mac**,
with the results published as files. The hosted part only *displays* results.
That removes model hosting, CPU-latency and memory concerns from deployment
entirely.

```
collect (exists) → passages → detect (frozen) → type (rules) → store (SQLite)
   → prices + returns (dividend-adjusted) → export JSON → static site → deploy
```

**Nine steps, all reuse or small new modules.** None involves training,
labelling or paid APIs.

**Inference optimisation is not on the path.** The MVP subset is about 146 k
passages *[estimate]*: 20 issuers since 2025-01 (≈ 620 filings, measured
median passages per form). On the MPS GPU that takes:
- ≈ 3.5 h with the 3-member ensemble (11.5 passages/s);
- ≈ 1.2 h with one member.

One overnight run is enough, so the speed-up cascade from the previous draft
is deferred. Weekly updates are a few dozen filings, minutes of compute.

---

## 3. Hosting architecture

```mermaid
flowchart LR
    subgraph Mac["Your Mac: batch, private"]
        EDGAR[(SEC EDGAR)] --> COL[make collect<br/>incremental]
        YF[(yfinance)] --> PX[price cache<br/>adjusted]
        COL --> PIPE[make events<br/>passages → frozen detector → type rules]
        PIPE --> DB[(events.db<br/>SQLite)]
        PX --> RET[returns per event<br/>raw + vs SPY]
        DB --> RET --> DB
        DB --> EXP[make site<br/>export JSON + static pages]
    end
    EXP -->|make deploy| HOST
    subgraph HOST["Static host: free"]
        SITE[HTML + JS + JSON<br/>search, company pages,<br/>event detail, returns]
    end
    USER((Visitor)) --> SITE
```

**Options compared:**

| Option | What is hosted | Cost | Fit |
|---|---|---|---|
| **A. Static site** (recommended): Cloudflare Pages or GitHub Pages | Pre-built HTML/JS and per-company JSON; search runs in the browser over a small company index | $0 | Read-only MVP needs nothing else. No server to sleep, no cold starts, no database to expire. 20 companies ≈ 20–60 files, ≈ 1–5 MB *[estimate]*, far inside Cloudflare's free 20,000 files/site and 25 MiB/file |
| B. Small API + hosted DB (FastAPI on Render free + Neon free Postgres) | API, database, frontend | $0 with limits | Render free services spin down when idle (~1 minute to wake); Render free Postgres expires (30–90 days by source); Neon free has 1 GB and scale-to-zero. Adds moving parts the read-only MVP doesn't need |
| C. Hugging Face Space (Gradio/Docker) with the model | Model + app | $0 in principle | Docs list free CPU Basic as 2 vCPU / 16 GB, sleeps after 48 h idle. Late-2026 forum reports claim free-tier restrictions, unverified. Interactive inference is slow anyway (below) |

**Hosted inference is impractical for interactive use**, which is why it's
kept off the critical path. Measured on the M1 CPU:
- one member: 182 ms per passage, 866 MB peak memory;
- three members: 563 ms per passage, 1.1 GB.

A fresh 10-Q (≈ 537 passages) therefore takes about 100 s with one member or
5 min with three, and a 2-vCPU free host would likely be slower. On-demand
"process this new ticker" is a future enhancement, not MVP.

**Recommended: A.** Cloudflare Pages direct upload (`wrangler pages deploy`;
Node is installed) or GitHub Pages from a separate public repository that
holds only the built site. Your code repository stays as it is (D3).

---

## 4. Task categories

### 4.1 Required before deployment

| # | Task | Reuses |
|---|---|---|
| R1 | **Detector interface**: `app.pipeline.detect.detect(passages)` wrapping `Candidate`, plus a model card with the limitations. Regression: reproduce the stored Phase 9 decisions exactly (read-only) | `candidate.py` |
| R2 | **Filing pipeline**: accession → documents → sections → passages with offsets → detections. Idempotent; skips filings already processed (a ledger table), so runs resume after interruption | `store.filing_documents`, `html.py`, `sections.as_sections`, `passages.split_passages`, `silver_pool` context |
| R3 | **Event store**: `data/events/events.db`, minimal schema (§7.1) | SQLite, as `store.py` |
| R4 | **Minimal typing**: 8-K item prior + a few rubric cue rules; otherwise `unclassified` (§7.2) | `extraction/events.py` patterns, rubric |
| R5 | **Minimal dedup**: one event per type per filing (8-K body and its EX-99.1 collapse); historical mentions hidden by default (§7.3) | Detector `rule_fired` |
| R6 | **Dividend-adjusted returns**: compute returns from `Adj Close` (splits and dividends) instead of `Close` (splits only); tests with a hand-built ex-dividend day | `market.py`, `returns.py`, `abnormal.py` |
| R7 | **Price cache + per-event returns**: 1, 3, 5, 20 trading days, raw and minus SPY, anchored on the last close at or before `acceptance_datetime`; `null` where the window hasn't ended or there are no prices | `event_study.attach_forward_returns`, `abnormal.market_adjusted_returns` |
| R8 | **Export + static site**: company search, company page (event list with type, date, filing link, returns), event detail (passage, evidence highlight, link to the SEC document), About page (method, limitations, data sources, "not investment advice") | — (new; Python generates the HTML, plus one small JS file for search) |
| R9 | **Run the MVP subset and deploy**: 20 issuers, filings since 2025-01-01; `make update` = collect → events → returns → site; deploy | `make collect` |

### 4.2 After deployment (continues while the site is live)

| Task | Why it can wait |
|---|---|
| **Backfill**: more issuers and older filings, with the same resumable `make update` | Incremental by design; each run republishes |
| Cross-filing dedup and lifecycle: announcement, approval, completion; 10-Q repeats linked to the 8-K event | MVP shows per-filing events; repeats are labelled "may refer to an earlier event" |
| Core structured attributes (amount, counterparty, person/role, guidance range), with the grounding rule (values must be verbatim from the passage) | The passage itself is shown; attributes are a convenience |
| Scheduled updates on the Mac (`launchd`, weekly) | Manual `make update` works |
| Detection cascade for faster backfills | Only if backfill time becomes a problem |
| Event study on the extracted events (`results.md` entry with clustering and null distribution) | The site shows per-event returns, which is descriptive; pooled statistics come next |
| Better typing (kNN vote with a small embedding model) | Only if `unclassified` is too common |
| Volume and volatility change; market-model CAR; sector benchmark; confound flags | Adds rigour, not core display |

### 4.3 Optional future enhancements

- Comparable-event retrieval with point-in-time cut-offs.
- Hypothesis generation and walk-forward backtesting.
- LLM fallback for typing or attributes; each use is paid and needs approval.
- On-demand processing of new tickers via a hosted API (option B or C).
- PostgreSQL/pgvector.
- Multi-agent architecture; recommended against unless a concrete task needs it.
- Taxonomy extension (dividends, buybacks, material agreements).
- More silver data for rare types.
- A licensed price source (§9).

The research-first draft of this plan (replaced the same day, never
committed) sketched these: dedup windows, retrieval leakage tests,
hypothesis pre-registration. Each will be planned properly when it starts.

---

## 5. Implementation sequence

| Step | Work | My effort *[estimate]* | Compute | Done when |
|---|---|---|---|---|
| 1 | R1 detector interface + model card | ½ day | 10 min (regression) | Phase 9 decisions reproduced exactly |
| 2 | R2 + R3 pipeline and store, resumable | 1–1½ days | minutes on fixtures | One real 8-K and one 10-Q processed offline; re-run adds no rows; interruption resumes |
| 3 | R4 + R5 typing and per-filing dedup | ½–1 day | — | Unit test per rule; dev type agreement reported on gold + silver events |
| 4 | R6 + R7 adjusted prices, cache, returns | 1 day | price download, minutes | Dividend, holiday, after-close and pre-market tests pass |
| 5 | R8 export + site | 1–1½ days | seconds | Site builds locally; search → company → event → source works; HTML tests |
| 6 | R9 MVP run + deploy | ½ day | ≈ 3.5 h overnight | Public URL live; About page states limitations |
| **Total** | | **≈ 5–6 working days** | **one overnight run** | |

After launch, backfill in batches with `make update TICKERS=… SINCE=…`.
Each batch is resumable and republishes the site.

---

## 6. MVP acceptance criteria

1. **Public site:**
   - a public URL serves search, company pages, event pages and About;
   - it works without JavaScript except for search;
   - pages load as static files.
2. **Coverage:** 20 issuers, all 8-K, 10-Q and 10-K filings since 2025-01-01,
   processed with the frozen detector unchanged. The Phase 9 regression is
   exact.
3. **Provenance:** every event shows:
   - its source passage and evidence;
   - form, filing date and acceptance time;
   - a link to the SEC document;
   - the model and run version.
4. **Returns:**
   - computed from adjusted prices;
   - anchored on acceptance time;
   - shown as `n/a` when the window is incomplete or prices are missing;
   - the market-adjusted figure is labelled "minus SPY", and there is no
     causal wording.
5. **Updating:** `make update` is resumable and idempotent: an interrupted
   run continues; a re-run changes nothing unless new filings exist.
6. **Honesty:** the About page states detection accuracy (§1.1), the type
   rules, `unclassified`, the data sources, and that it is not investment
   advice.
7. **Isolation:** reserved test issuers are excluded from the MVP subset
   (D5), and no paid API calls are made.
8. `make check` passes.

---

## 7. Minimal designs

### 7.1 Event store (MVP subset of the earlier schema)

```sql
CREATE TABLE runs (run_id TEXT PRIMARY KEY, started_at TEXT, git_commit TEXT,
  detector TEXT, typing_version TEXT, rubric_version TEXT);
CREATE TABLE processed_filings (accession_number TEXT PRIMARY KEY,
  run_id TEXT, passages INTEGER, events INTEGER, finished_at TEXT);
CREATE TABLE passages (passage_id TEXT PRIMARY KEY, accession_number TEXT,
  cik TEXT, ticker TEXT, form TEXT, document TEXT, section_key TEXT,
  char_start INTEGER, char_end INTEGER, text TEXT);
CREATE TABLE detections (passage_id TEXT, run_id TEXT, score REAL,
  decision INTEGER, rule_fired INTEGER, PRIMARY KEY (passage_id, run_id));
CREATE TABLE events (event_id TEXT PRIMARY KEY, ticker TEXT, cik TEXT,
  accession_number TEXT, form TEXT, items TEXT, disclosed_at TEXT,
  filing_date TEXT, event_type TEXT, type_method TEXT, type_confidence TEXT,
  occurred_on TEXT, passage_id TEXT, evidence TEXT, other_passages TEXT,
  status TEXT);                         -- 'shown' | 'historical' | 'possible_repeat'
CREATE TABLE returns (event_id TEXT, horizon INTEGER, raw REAL,
  minus_spy REAL, anchor_date TEXT, prices_fetched_on TEXT,
  PRIMARY KEY (event_id, horizon));
```

- **Only processed filings are ever skipped**, so stopping mid-filing loses
  at most that filing.
- `occurred_on` is filled only when the passage states a date. It is never
  inferred.

### 7.2 Typing (rules only)

1. **8-K item prior:**
   - 5.02 → management_change;
   - 2.05 → restructuring;
   - 2.01 → acquisition or divestiture (by verb: "acquired" against "sold or
     disposed of");
   - 1.01 with merger/purchase language → acquisition.

   Corpus counts: 5.02 on 2,095 8-Ks, 2.01 on 82, 2.05 on 57.
2. **Cue rules** from the rubric for the other classes, on flagged passages
   only. Guidance raise/cut needs an old-against-new comparison in the window;
   legal needs a settlement, judgment, fine or filed action.
3. **Otherwise `unclassified`**, shown as "Other event".
4. **Confidence:** `high` when the prior and the rules agree, `medium` when
   only one applies.

Dev check: agreement with gold and Flash types on development events,
reported but not gated.

### 7.3 Dedup (minimal)

- **Within a filing:** one event per (filing, type). The 8-K cover text and
  its EX-99.1 press release collapse; the highest-scoring passage is the
  evidence, and the others are listed.
- **Historical passages** (`rule_fired`) are stored as `historical` and
  hidden by default.
- **10-Q and 10-K events** whose type matches an 8-K event from the same
  issuer in the previous 120 days are labelled `possible_repeat`, with a link
  to that 8-K. Not merged. The proper lifecycle model comes after deployment.

### 7.4 Returns

- **Prices:** adjusted closes (splits and dividends) from a local cache,
  stored with the date fetched.
- **Anchor:** the last session close at or before `acceptance_datetime`, as
  the existing code does. After-hours filings therefore include the overnight
  reaction.
- **Horizons:** 1, 3, 5 and 20 sessions.
- **Market adjustment:** the stock's return minus SPY's over the same
  sessions, on a shared calendar (`quant/reactions.py`).
- **Missing data:** `n/a` when the window extends past the last price.
- **Wording:** the site says "after the filing, the stock moved X% (Y%
  relative to SPY)". No causal claims.

---

## 8. Operating costs

| Item | Cost |
|---|---|
| Static hosting (Cloudflare Pages or GitHub Pages) | $0 |
| SEC EDGAR | $0 (User-Agent with contact required) |
| Prices (yfinance) | $0; see the licensing risk in §9 |
| Model inference | $0; runs on your Mac |
| Paid APIs | $0 (none used) |
| Custom domain (optional) | ≈ $10–15 per year *[estimate]* |
| **Total** | **$0 per month**; your Mac's time: one overnight run, then minutes per weekly update |

If on-demand processing is ever wanted (§4.3), a small always-on server
would add a monthly fee. It would be estimated when chosen.

---

## 9. Risks

| Risk | Mitigation |
|---|---|
| **Price data licensing.** yfinance's README says Yahoo's data is intended for personal use and to check Yahoo's terms; public redistribution may not be allowed | MVP shows only derived returns per event (no price series or charts), credits the source, and stays non-commercial. If the site is promoted beyond a personal or portfolio project, switch to a source whose terms allow display (D6) |
| Detection errors on a public site | About page states accuracy and limits; every event shows its source passage, so readers can judge; "Other event" instead of forced types |
| Misread as investment advice | Disclaimer on every page; descriptive wording only |
| Free-tier terms change | The static site is portable: the same files deploy to Cloudflare, GitHub Pages or Netlify unchanged |
| Mac unavailable, so no updates | The site stays up (static); updates resume later; runs are resumable |
| Price adjustment drifts | R6 tests include split and dividend cases; returns show the price-fetch date |
| Scope creep | Section 4 lists what is deferred; nothing in 4.2 or 4.3 starts before launch |

---

## 10. Decisions needed

| # | Decision | Recommendation |
|---|---|---|
| D1 | Freeze the detector, accepted with the documented limitations (the recall gate formally failed) | Yes |
| D2 | Batch inference on the Mac + static public site (no hosted model, API or database for the MVP) | Yes |
| D3 | Host: Cloudflare Pages (direct upload, needs a free Cloudflare account) or GitHub Pages (needs a public repo holding only the built site) | Cloudflare Pages; GitHub Pages if you'd rather not create an account |
| D4 | MVP companies: AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AVGO, AMD, INTC, QCOM, JPM, WFC, JNJ, LLY, UNH, XOM, CVX, WMT, DIS; filings since 2025-01-01 | Yes, or name your own 20 |
| D5 | Keep the 12 reserved test issuers out of the MVP; add them after launch as inference only | Yes |
| D6 | Prices from yfinance with returns only (no price series), credited, non-commercial | Yes for the MVP; revisit before any wider promotion |
| D7 | Types: rules only, with `unclassified` shown as "Other event"; no new model download | Yes |
| D8 | Deferred items in §4.2 and §4.3, including retrieval, hypotheses and agents | Yes |

**Sources for hosting facts:**
- [Cloudflare Pages limits](https://developers.cloudflare.com/pages/platform/limits/)
- [Cloudflare Pages file-limit changelog (2026-01-23)](https://developers.cloudflare.com/changelog/post/2026-01-23-pages-file-limit-increase/)
- [Hugging Face Spaces hardware](https://huggingface.co/docs/hub/main/spaces-gpus)
- [Hugging Face pricing](https://huggingface.co/pricing)
- [Hugging Face forum report on free-tier restrictions](https://discuss.huggingface.co/t/official-community-complaint-revert-free-cpu-basic-spaces-and-remove-anti-developer-sdk-restrictions/177703)
- [Render free tier](https://render.com/docs/free)
- [Neon free tier](https://neon.com/faqs/managed-postgres-databases-free-tier)
- [Free-tier comparison (Sept 2026)](https://flaviocopes.com/hosting-free-tiers/)
- [yfinance README](https://raw.githubusercontent.com/ranaroussi/yfinance/main/README.md)

---

## 11. Recommendation

**Start with steps 1–2 (detector interface, then the resumable filing
pipeline and store), then step 4 (price fix) before any returns are shown.**

- **Steps 1–2 first:** everything visible on the site comes out of the event
  store, and building them is all reuse.
- **Adjusted prices (step 4)** come before any return is shown. (A split
  bug suspected in the first draft does not exist: Yahoo's `Close` is
  split-adjusted. Dividends are the remaining adjustment.)
- **A static site:** the hosted part is free, has no server to maintain, and
  can never be slowed by the model. That is the shortest route to a public
  URL that stays up.

At about 5–6 working days plus one overnight run, the MVP can be live before
any of the deferred research resumes. Backfilling more companies then
proceeds in the background with `make update`.

**D1–D8 were awaiting approval when this plan was written.**
