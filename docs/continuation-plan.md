# SignalForge continuation plan: from a binary detector to event intelligence

Written 2026-12-16, after Phase 9. **Status: proposal, awaiting approval.** Nothing
in this document has been implemented. Every figure is from the repository
(files cited) unless marked *[estimate]*.

Contents:
1. [Original objectives](#1-original-objectives-and-where-the-brief-differs)
2. [Implementation audit](#2-implementation-audit)
3. [Phase 9 results and limitations](#3-the-frozen-binary-detector-phase-9-results-and-limitations)
4. [Architecture](#4-architecture)
5. [Gap analysis](#5-gap-analysis)
6. [Classification and extraction approach](#6-event-type-classification-and-structured-extraction)
7. [Database schema and event lifecycle](#7-storage-schema-and-event-lifecycle)
8. [Phased roadmap](#8-phased-roadmap)
9. [MVP scope and acceptance](#9-mvp-scope-and-acceptance-criteria)
10. [Effort, compute and cost](#10-effort-compute-and-api-cost)
11. [Risks](#11-technical-risks-and-mitigations)
12. [Decisions needed](#12-decisions-that-need-your-approval)
13. [Recommendation](#13-recommendation-what-to-build-next)

---

## 1. Original objectives, and where the brief differs

**What the repository says the project is** (`README.md`, `docs/roadmap.md`,
`docs/huggingface-roadmap.md`):

> Financial event intelligence: extract corporate events from SEC filings, then
> measure what the market did after similar events historically.

| Stated in the repo | Where |
|---|---|
| 1. Ingest market data and SEC filings (10-K, 10-Q, 8-K with exhibits) | README "What it does" |
| 2. Extract structured events (filing → text → sections → events) | README; `extraction/events.py` |
| 3. Measure forward returns after events: benchmark-adjusted, clustered by date, against a null | README; `quant/` |
| 4. Evaluate extraction by precision and recall on hand labels | README; `evaluation/` |
| 5. Replace the interim DeepSeek extractor with a local fine-tuned HF pipeline (binary, then type), DeepSeek as teacher and benchmark | `huggingface-roadmap.md` §10 |
| 6. Phase 8 type classification; Phase 10 event study on the chosen extractor; "Stretch" attribute extraction | `huggingface-roadmap.md` §10 |
| 7. Embeddings / semantic retrieval, *later* | `ingestion/store.py` docstring ("PostgreSQL + pgvector arrive much later, once there are embeddings"); `collect.py` ("event study, embeddings") |

**Discrepancies with the new brief** (flagged rather than silently adopted):

| Brief item | In repo docs? | Note |
|---|---|---|
| 1–3 ingest, detect, classify | Yes | Phase 8 is the documented classifier step |
| 4 structured extraction | Partly | Only a "Stretch" item, and gated on *Phase 9 passing*, which it formally did not (recall gate). Needs your decision (§12, D1) |
| 5 store and deduplicate | **No** | The filing index exists; an event store and deduplication are new scope. The rule extractor's "one event per type per section" is the only dedup in the repo |
| 6–7 market data, reaction analysis | Yes | Event study exists; volume/volatility metrics, CAR with an estimation window and 3-day horizons are new |
| 8 comparable-event retrieval | Foreshadowed only | One docstring mentions pgvector; no design existed |
| 9 evidence-backed hypotheses | **No** | Not in any document. New scope |
| 10 out-of-sample hypothesis evaluation | **No** | The repo's evaluation is extraction evaluation; walk-forward hypothesis testing is new |
| "agentic AI" | **No** | No document mentions agents. §8 Phase F recommends against a multi-agent design |

**Stale statements** to correct when the next phase lands (not changed now):
`README.md` status and `CLAUDE.md` "Current best extractor" still describe the
Phase 1 LLM extractor; `docs/roadmap.md` lists fine-tuning under "deliberately
not planned"; `results.md` stops before Phases 5–9.

---

## 2. Implementation audit

Corpus measured 2026-12-16: `data/index/filings.db` indexes 13,154 filings
from 115 issuers (2013-05 to 2026-12); 12,338 are on disk (8-K 10,252,
10-Q 1,575, 10-K 511; 9.6 GB under `data/raw/`). 8-K item codes are populated
on 10,254 filings.

| Component | Status | Where | Notes |
|---|---|---|---|
| EDGAR retrieval, throttled bulk collector, exhibits | **Done** | `ingestion/sec.py`, `collect.py` | Resumable; 10 req/s respected |
| Filing index (SQLite) with `acceptance_datetime`, 8-K `items` | **Done** | `ingestion/store.py` | Point-in-time field already present |
| HTML → text → Part/Item sections; whole-document fallback for press releases | **Done** | `extraction/html.py`, `sections.py` | Read filings with `store.filing_documents` |
| Passage splitting with context | **Done** (in the evaluation code) | `evaluation/passages.py`, `silver_pool.candidates` | Needs moving into a pipeline module, not rewriting |
| Rule event detector + precision filters | Done, **superseded for detection** | `extraction/events.py`, `precision.py` | Precision 0.055; patterns still useful as type cues on already-detected events |
| Binary event detector (frozen candidate) | **Done** | `models/candidate.py`, `models/phase7/candidate/` | `Candidate.score(passages)` → decision, score, rule_fired |
| Historical-date rule, date parsing | **Done** | `models/phase7.py` (`historical_override`, `before_period`, `facts_for`) | Reusable for event dates |
| Typed labels | **Partial** | gold `data/consolidated/dataset.jsonl`; silver `data/silver/labels/`; Phase 9 `data/test/phase9/` | Counts in §6.1; far too few for supervised multiclass |
| Event-type classifier | **Missing** | — | Phase 8 never started |
| Structured attributes | **Missing** | — | DeepSeek annotations hold `event_date` and verbatim `evidence` only |
| Event store, dedup, lifecycle | **Missing** | — | |
| Market data | **Partial** | `ingestion/market.py` (yfinance) | Fetched live each run, **not cached**; **unadjusted closes** (see bug below) |
| Forward, abnormal returns, date clustering, null distribution | **Done** | `quant/returns.py`, `abnormal.py`, `controls.py`, `event_study.py`, `corpus_study.py` | Horizons 1/5/20 d; market-adjusted only (no beta, no estimation window) |
| Event study on real events | **Never run** | `results.md` §3 | Last run used the rule detector (precision 0.055): "the study tested noise" |
| Retrieval / embeddings | **Missing** | — | |
| Hypothesis generation and evaluation | **Missing** | — | |
| LLM client with budget, peak-hour guard and manifests | **Done** | `annotation/llm.py`, `batch.py`, `gold_eval.RunGuard`, `silver_label.run_teacher` | Reusable for any optional LLM step |
| Review tooling (resumable, blind queues) | **Done** | `models/review_dataset.py` | Reused in Phase 9 |
| Test discipline | **Done** | 914 tests, offline; `make check` | |

**Issues that genuinely affect downstream work** (none blocks starting the MVP):

1. **Split-unadjusted prices (bug, pre-existing).** `market.get_market_data`
   uses `auto_adjust=False` and `quant/returns.py` computes returns from
   `Close`. A 10-for-1 split (NVDA, June 2024) appears as a −90% return.
   The old study's medians would hide it, but means, CARs and volatility will
   not. *Fix before Phase B.* Not verified against the study's outputs yet.
2. **Bulk inference cost.** Measured 2026-12-16 on 12 random filings per form:
   median 34 passages per 8-K (mean 57), 537 per 10-Q, 1,190 per 10-K. The
   whole corpus is ≈ 2.15 M passages *[estimate]*. At the benchmarked 11.5
   passages/s (3-member ensemble, MPS) that is ≈ 52 hours; ≈ 17 hours with a
   single member; ≈ 18 days on CPU. Needs the cascade in §6.4 and an order of
   processing (8-Ks first).
3. **No typed ground truth worth training on** (§6.1). Shapes the classifier choice.
4. **Market data is not reproducible**: yfinance is fetched live and can
   revise history. Needs a local cache with a fetch date.

---

## 3. The frozen binary detector: Phase 9 results and limitations

Source: `data/test/phase9/report.md`, `report.json`; `models/phase7/candidate/manifest.json`.

**Checkpoint:** `models/phase7/candidate/` (`phase7-e74_sequential-x3`).
- Three DistilBERT-base-uncased members (seeds 20261129, 1, 2), ~66 M
  parameters each, 803 MB together.
- Each trained on 955 Flash-agreed silver rows (3 epochs, LR 2e-5), then on
  all 269 corrected gold rows (2 epochs, LR 1e-5); 1,224 rows, 150 events.

**Preprocessing:** passage text only (no metadata prefix),
`max_length` 128, tokens padded to a multiple of 32.

**Decision:** mean of the members' event probabilities ≥ 0.5, then
`historical_override` v1: if every date in the passage is before the filing's
covered period (10-Q quarter, 10-K year ending on the period of report), the
decision is `none`. It needs `form`, `filing_date` and `report_date`; without
them the rule does not fire.

**Interface:** `Candidate(directory).score(passages)` returns, per passage,
`decision`, `score`, `rule_fired` and the member scores. The CLI refuses
`data/test/` without `--phase9`.

**Results.** Reference labels come from discrepancy adjudication: where the
model and Flash agree that is the answer; the 39 disagreements were reviewed
blind by you.

| pool | system | events | precision [95% CI] | recall [95% CI] | F1 |
|---|---|---|---|---|---|
| representative (300) | **local model** | 14 | 1.000 [0.74, 1.00] | 0.786 [0.52, 0.92] | **0.880** |
| representative (300) | DeepSeek-flash | 14 | 1.000 [0.72, 1.00] | 0.714 [0.45, 0.88] | 0.833 |
| challenge (132) | local model | 23 | 1.000 [0.78, 1.00] | 0.609 [0.41, 0.78] | 0.757 |
| challenge (132) | DeepSeek-flash | 23 | 0.950 [0.76, 0.99] | 0.826 [0.63, 0.93] | **0.884** |

Cross-validated on development gold (Phase 7): F1 0.773 (P 0.744, R 0.806)
against Flash's 0.734.

**Gate:** F1 within 0.05 of Flash, passed; recall ≥ 0.90, **failed (0.786)**.
Flash fails that recall bar too.

**Known limitations** (to document with the frozen model, not to optimise now):
- **Small test.** Only 14 representative events, so the recall interval spans
  0.52–0.92.
- **Flattering recall.** Adjudication never surfaces events both systems missed,
  so absolute recall is optimistic for both.
- **Rare classes.** The model misses rare kinds Flash catches. On the challenge
  pool it missed guidance raise 3, restructuring 2, acquisition 2, guidance
  cut 1 and legal 1.
- **8-K-heavy silver.** 122 of 125 silver events are from 8-Ks. Gold events
  are mostly 10-Q/10-K MD&A acquisitions, 34 of 48.
- **Calibration.** Scores are not calibrated probabilities; ECE is 0.073 on CV.
  Use `score` for ranking and triage, not as a probability.
- **Event only.** The model says "new event or not", not which event or when.

**Status for the plan:** frozen. No further training unless something
breaks integration.

---

## 4. Architecture

```mermaid
flowchart TD
    subgraph Ingest["Ingest (exists)"]
        EDGAR[EDGAR API] --> COL[collect.py<br/>throttled, resumable]
        COL --> RAW[(data/raw<br/>filings + exhibits)]
        COL --> IDX[(filings.db<br/>index, acceptance_datetime, 8-K items)]
    end

    subgraph Extract["Event extraction (MVP)"]
        RAW --> SEG[html → text → sections → passages<br/>reuse html.py, sections.py, passages.py]
        IDX --> SEG
        SEG --> DET["Binary detector (FROZEN)<br/>candidate.py: cascade 1 → 3 members<br/>+ historical-date rule"]
        DET -->|event| TYP[Type classifier<br/>8-K item prior + rules + kNN<br/>optional LLM fallback]
        DET -->|none| DROP[stored as detection only]
        TYP --> ATT[Attribute extraction<br/>deterministic extractors<br/>optional LLM enrichment]
        ATT --> DED[Dedup and lifecycle<br/>mention → event cluster → milestone]
    end

    DED --> EVDB[(events.db<br/>runs, passages, detections, mentions,<br/>events, milestones, attributes)]

    subgraph Market["Market analysis (Phase B)"]
        YF[yfinance] --> PC[(price cache<br/>adjusted + raw, fetch date)]
        PC --> ES[event study<br/>reuse quant/*: anchor, abnormal, CAR,<br/>clusters, null]
        EVDB --> ES
        ES --> REACT[(reactions table)]
    end

    subgraph Later["Later phases"]
        EVDB --> EMB[embeddings<br/>small local model]
        EMB --> RET[point-in-time retrieval<br/>SQL filters + vector similarity]
        REACT --> RET
        RET --> HYP[hypothesis engine<br/>deterministic stats, LLM writes up]
        HYP --> OOS[walk-forward evaluation]
    end
```

**What stays separate** (the repo's existing principle: retrieval and analysis
never mix):
- **Detection is pure.** It returns predictions and writes nothing.
- **Classification and extraction** are pure functions of a passage plus its
  filing facts.
- **Persistence** is one module.
- **Market analysis** reads the event store and never writes events.

Every stage records its version in a run row, so results are reproducible.

---

## 5. Gap analysis

| Objective | Current | Gap | MVP? |
|---|---|---|---|
| 1 Ingest filings | Done (115 issuers) | Single-filing "process this accession" entry point | Yes |
| 2 Detect new events | Frozen model, eval-only interface | Filing-level pipeline, cascade for throughput, persisted detections | Yes |
| 3 Classify type | Nothing | Hybrid classifier (§6.2); typed evaluation | Yes |
| 4 Structured info | Nothing | Common schema + per-type attributes (§6.3), grounding checks | Yes (core fields); optional LLM enrichment |
| 5 Store and dedup | Filing index only | events.db, mention → event clustering, lifecycle | Yes |
| 6 Market data | Live yfinance, unadjusted | Cache, split/dividend adjustment, volume | Phase B |
| 7 Reaction analysis | 1/5/20 d raw and market-adjusted; clustering; null | 3 d horizon, CAR with market model, volume and volatility change, confound flags; first run on real events | Phase B |
| 8 Retrieval | Nothing | Embeddings, structured + semantic search, `as_of` cut-off | Phase C |
| 9 Hypotheses | Nothing | Deterministic group statistics + LLM write-up with citations | Phase D |
| 10 OOS evaluation | Extraction evaluation only | Walk-forward split, pre-registered hypotheses | Phase D |
| Evaluation of the system | Binary only | Type, attributes, dedup, retrieval, finance arithmetic, grounding, cost | Grows with each phase |

---

## 6. Event-type classification and structured extraction

### 6.1 What the labelled data can support

| class | gold events | silver (Flash) | Phase 9 test (Flash type, agreed or reviewed) |
|---|---|---|---|
| acquisition | 34 | 17 | ~6 |
| legal_or_regulatory | 8 | 8 | ~4 |
| restructuring | 4 | 23 | ~6 |
| divestiture | 1 | 17 | ~4 |
| management_change | 1 | 36 | ~16 |
| guidance_raise | 0 | 21 | ~6 |
| guidance_cut | 0 | 1 | ~2 |
| earnings_beat | 0 | 2 | ~1 |
| earnings_miss | 0 | 0 | 0 |

The roadmap's own Phase 8 rule (train a class only with ≥ 30 combined
examples, ≥ 10 of them gold) admits **one class, acquisition**. A fine-tuned
multiclass model would be fitted mostly to Flash's 2–36 examples per class and
could not be evaluated per class. **Not recommended.** (Phase 9 counts are
approximate because reviewed types are yours and agreed types are Flash's.)

### 6.2 Type classification: options

| Option | Reliability on this data | Cost | Maintainability | Verdict |
|---|---|---|---|---|
| A. Fine-tuned multiclass DistilBERT | Low: 1 class meets the bar; per-class eval impossible | Training ~1–2 h, ~250 MB per model | Another model to freeze | Not now |
| B. Rules only | High for 8-Ks (item codes are the SEC's own type tags), medium on 10-Q/10-K prose | Free, instant | Transparent; tests per rule | Core of the MVP |
| C. kNN on sentence embeddings over the ~200 typed gold + silver events | Medium; no training, adapts as labelled events grow | 33 M-parameter model, ms per passage | Small | Add as second vote |
| D. Zero-shot NLI | Measured poor here (precision 0.156, `results.md` §4) | — | — | No |
| E. Local LLM (e.g. a 3 B model, 4-bit, ~2 GB) | Plausibly good; unmeasured; JSON reliability varies | ~5–10 s per event on the M1 *[estimate]* | New runtime dependency | Optional later |
| F. DeepSeek-flash for uncertain cases | Known: it is the teacher; about $0.0004 per passage | Paid, needs approval | Existing client, budget guard | Optional fallback, off by default |

**Recommended: B + C, with F available but off by default.**

1. **8-K item prior.** The SEC item codes already say what was disclosed.
   2.01 means acquisition or disposition (direction decided by rules: "acquired"
   against "sold or disposed"). 5.02 means management_change. 2.05 means
   restructuring. 2.02 makes a guidance or earnings class *possible* (rules
   must find the comparison the rubric requires). 1.01 means an agreement,
   which becomes acquisition or divestiture only with merger or purchase
   language. Of the corpus's 8-Ks, 2,095 carry 5.02, 3,297 carry 2.02, 82
   carry 2.01 and 57 carry 2.05.
2. **Rubric-derived cue rules**, run only on passages the detector already
   flagged, which removes the rules' old failure mode (firing on non-events).
   They reuse the patterns in `extraction/events.py` and `precision.py`, plus
   the rubric's guidance definitions: direction is the midpoint of old against
   new.
3. **kNN vote** over typed, verified examples (gold + Flash-agreed silver,
   *never* Phase 9 test rows).
4. **Combine.** If item prior, rules and kNN agree, the confidence is high.
   If they disagree, or no class fits, the type is `unclassified`, with
   `needs_review = true`. **Never forced into a class.**

   `unclassified` matters because the binary detector also flags real events
   outside the nine classes (dividend changes, buybacks, material agreements).
   They are stored, not dropped, and you decide later whether to extend the
   taxonomy (§12, D6).

**Classification confidence** is an ordinal from the agreement pattern
(`high` / `medium` / `low`), not a fake probability.

### 6.3 Structured extraction

**Common schema (one row per event mention, values copied up to the event cluster):**

| field | type | source | missing value |
|---|---|---|---|
| `mention_id` | text, hash of (accession, document, passage offsets) | pipeline | never missing |
| `event_id` | text, the cluster it belongs to | dedup | never missing |
| `ticker`, `cik` | text | filing index | never missing |
| `event_type` | one of 9 classes or `unclassified` | §6.2 | `unclassified` |
| `occurred_on` | date | stated date in passage/context, parsed (reuse Phase 7 date parser) | `NULL` + `occurred_on_status = 'not_stated'`; **never inferred from filing date** (rubric, `schema.py`) |
| `disclosed_at` | timestamp (UTC) | `acceptance_datetime` | never missing |
| `filing_date`, `accession_number`, `form`, `items`, `document`, `section_key` | | index + pipeline | — |
| `passage_text`, `char_start`, `char_end` | | pipeline | — |
| `evidence` | verbatim span | extractor | — (must be a substring of `passage_text`) |
| `summary` | short text | template from fields (MVP); LLM later | template |
| `detection_score`, `detection_model` | float, text | binary model | — |
| `type_confidence`, `type_method` | `high/medium/low`, text | §6.2 | — |
| `mention_role` | `initial`, `update`, `milestone`, `repeat`, `historical` | dedup (§7.2) | — |
| `attributes` | JSON | per-type extractor | keys present with `null` and a `missing` list |
| `extraction_run_id` | | run table | — |

**Per-type attributes (MVP subset in bold; the rest only if an approved LLM step fills them):**

| type | attributes |
|---|---|
| acquisition / divestiture | **counterparty** (target or buyer), **transaction value + currency**, **stage** (`announced`, `agreement_signed`, `regulatory_approval`, `completed`, `terminated`), consideration type (cash/stock/mixed), expected close |
| management_change | **person**, **role**, **change** (`appointed`, `departed`, `interim`), effective date, successor |
| restructuring | **charge amount**, **headcount reduction** (number or %), scope (segment/site), expected completion |
| legal_or_regulatory | **counterparty / authority**, **amount** (settlement, fine, judgment), **outcome** (`settled`, `judgment`, `filed`, `dismissed`) |
| guidance_raise / guidance_cut | **metric**, **period**, **previous range**, **new range**, **direction** (midpoint rule) |
| earnings_beat / earnings_miss | **metric**, **period**, **reported value**, **guidance reference** |

**Extraction methods:**
- **MVP (deterministic):**
  - money, percentages, dates and quarter/fiscal-period phrases by regex
    (tested parsers);
  - person and role from 5.02 patterns;
  - counterparty from "acquisition of / acquire / sale of `<Proper Noun phrase>`"
    patterns;
  - stage from verb tense and keywords;
  - guidance ranges by paired-range patterns.
- **Grounding rule:** every non-null string attribute must be a verbatim
  substring of the evidence window, or a normalised parse of one (the raw span
  is kept). Anything else is rejected. This is what "do not fabricate" means
  operationally.
- **Optional LLM enrichment (later, approval needed):** the existing DeepSeek
  client, run only on flagged events, with the same grounding check applied to
  its output.

### 6.4 Detection throughput: the cascade

This doesn't change the frozen model, only when its full ensemble is run.

1. Score every passage with member 1 (34.6 passages/s on MPS).
2. Run members 2 and 3 only on passages whose member-1 score falls between
   L and U.
3. Outside that band, take member 1's verdict.

L and U are chosen **on development data only** (silver pool + gold), so that
no development decision differs from the full ensemble's. The equivalence is
re-checked on the Phase 9 pools as a regression test, never for tuning.

Expected cost *[estimate]*: full corpus ≈ 17–20 h on MPS instead of 52 h.
8-Ks alone (≈ 0.58 M passages) ≈ 5 h. If dev shows decision flips at any band
width, use the full ensemble and process 8-Ks only for the MVP.

---

## 7. Storage schema and event lifecycle

### 7.1 Store: SQLite, a second file

`data/events/events.db`, separate from `data/index/filings.db`:
- the filing index stays rebuildable from EDGAR by deletion;
- `ATTACH` joins the two when needed;
- one file, no server, consistent with `store.py`'s stated design.

PostgreSQL + pgvector stays deferred, as `store.py` planned. Embeddings fit in
a SQLite BLOB column with brute-force cosine in numpy up to ~10⁵ vectors
*[estimate]*.

```sql
-- One row per pipeline invocation: model versions make every row reproducible.
CREATE TABLE runs (
  run_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, git_commit TEXT,
  detector TEXT NOT NULL,          -- e.g. phase7-e74_sequential-x3 + cascade L,U
  classifier_version TEXT NOT NULL, extractor_version TEXT NOT NULL,
  rubric_version TEXT NOT NULL, params TEXT                -- JSON
);

-- Every scored passage (events and non-events): needed for recall audits.
CREATE TABLE passages (
  passage_id TEXT PRIMARY KEY,      -- hash(accession, document, char_start, char_end)
  accession_number TEXT NOT NULL, cik TEXT NOT NULL, ticker TEXT NOT NULL,
  form TEXT NOT NULL, document TEXT NOT NULL, section_key TEXT,
  char_start INTEGER NOT NULL, char_end INTEGER NOT NULL, text TEXT NOT NULL
);
CREATE TABLE detections (
  passage_id TEXT NOT NULL REFERENCES passages, run_id TEXT NOT NULL REFERENCES runs,
  score REAL NOT NULL, decision INTEGER NOT NULL, rule_fired INTEGER NOT NULL,
  members_used INTEGER NOT NULL,
  PRIMARY KEY (passage_id, run_id)
);

-- The underlying real-world event (one acquisition, one CEO change).
CREATE TABLE events (
  event_id TEXT PRIMARY KEY, cik TEXT NOT NULL, ticker TEXT NOT NULL,
  event_type TEXT NOT NULL, dedup_key TEXT NOT NULL,   -- e.g. acquisition|vmware
  first_disclosed_at TEXT NOT NULL,                    -- min acceptance_datetime of initial mentions
  status TEXT NOT NULL,             -- announced | pending | completed | terminated | superseded | open
  summary TEXT, attributes TEXT,    -- JSON, merged from mentions, each value with source mention_id
  needs_review INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX ix_events_lookup ON events (cik, event_type, first_disclosed_at);

-- Each passage that reports or refers to an event.
CREATE TABLE mentions (
  mention_id TEXT PRIMARY KEY, event_id TEXT NOT NULL REFERENCES events,
  passage_id TEXT NOT NULL REFERENCES passages, run_id TEXT NOT NULL REFERENCES runs,
  disclosed_at TEXT NOT NULL, occurred_on TEXT, occurred_on_status TEXT NOT NULL,
  role TEXT NOT NULL,               -- initial | update | milestone | repeat | historical
  event_type TEXT NOT NULL, type_confidence TEXT NOT NULL, type_method TEXT NOT NULL,
  evidence TEXT NOT NULL, attributes TEXT NOT NULL, missing TEXT NOT NULL  -- JSON
);

-- Market-relevant moments of an event: each is a separate study observation.
CREATE TABLE milestones (
  event_id TEXT NOT NULL REFERENCES events, stage TEXT NOT NULL,
  disclosed_at TEXT NOT NULL, mention_id TEXT NOT NULL REFERENCES mentions,
  PRIMARY KEY (event_id, stage)
);

-- Phase B; Phase C.
CREATE TABLE reactions (event_id TEXT, stage TEXT, horizon INTEGER, metric TEXT,
  value REAL, benchmark TEXT, price_snapshot TEXT, computed_at TEXT,
  PRIMARY KEY (event_id, stage, horizon, metric, benchmark));
CREATE TABLE embeddings (mention_id TEXT PRIMARY KEY, model TEXT, vector BLOB);
```

Re-running a filing is idempotent: passages are keyed by content position,
and a new run adds detections without deleting the old ones, so two model
versions can be compared on the same rows.

### 7.2 Deduplication and lifecycle

Each flagged passage becomes a **mention**, which is either attached to an
existing **event** or opens a new one.

1. **Historical** (the date rule fired, or every stated date precedes the
   period): `role = historical`. Stored for provenance, but never opens an
   event and is never a study observation.
2. **Candidate match.** Look for an existing event with the same issuer and
   type within a type-specific window, matched on its `dedup_key`.
   - Windows *[recommendation]*: acquisition/divestiture 24 months;
     management_change 6 months; restructuring 18 months;
     legal_or_regulatory 36 months; guidance per fiscal period.
   - `dedup_key`: acquisition/divestiture use the normalised counterparty;
     management_change uses person + role; legal uses case or authority;
     guidance uses metric + period; restructuring uses plan name or year.
   - Keys are matched by token-set similarity, plus embedding similarity once
     Phase C exists.
3. **Role**:
   - No match: `initial`, which opens an event.
   - Match with a new lifecycle stage (approval, completion, termination,
     revised guidance, settlement): `milestone` or `update`, which advances
     `events.status` and adds a milestones row.
   - Match with nothing new: `repeat`, for example the 10-Q restating that
     the acquisition closed last quarter.
4. **Same filing, many passages** (8-K body plus EX-99.1 press release): these
   collapse to one mention per event per filing. The earliest passage holds
   the evidence; the rest are kept as `repeat`.
5. **Unsure match** (similarity in a grey band): attach, but set
   `needs_review`. Never merge silently. Splitting a mis-merged event is a
   single SQL update, because mentions keep their own attributes.

The market study uses **`initial` and `milestone` disclosures only**. Each
milestone is its own observation, marked with its stage, so "announced" and
"completed" can be studied apart. Repeats and historical mentions never count.
That is the brief's "do not treat every mention as market-moving".

**Evaluation fixture:** stories already in the corpus and gold review give
known chains:
- AVGO–VMware;
- AMD–ZT Systems;
- QCOM–Alphawave (announced in a 10-K, then a 10-Q revenue mention, which
  is a repeat);
- CVX–Hess;
- GOOGL–Wiz.

Expected clusters for these are written by hand as test fixtures (about 30
mentions; I write them from the filings; no labelling session for you).

---

## 8. Phased roadmap

Lettered to avoid clashing with the HF roadmap's numbers. **A is the MVP**;
B–F follow in order. Each phase ends with `make check` green and a docs
snapshot updated.

### Phase A0 — Freeze the detector (½ day)
- **Objective:** a stable, documented, importable detector.
- **Dependencies:** none.
- **Tasks:**
  - Move `Candidate` into an `app.pipeline.detect` interface; keep
    `models/candidate.py` as the training and benchmark CLI.
  - Model card (`models/phase7/candidate/MODEL_CARD.md`): §3 of this
    document, with the limitations.
  - A checksum of the weights in the manifest.
  - Cascade calibration on dev (§6.4).
- **Reuse:** `candidate.py`, `phase7.historical_override`, `train.predict`.
- **Deliverables:** `detect(passages, facts) -> list[Detection]`, model card, cascade band.
- **Tests:**
  - The interface returns the same decisions as `Candidate.score` on fixtures.
  - The cascade shows zero flips on dev.
  - Regression check: the Phase 9 stored predictions are reproduced exactly
    (read-only comparison, no tuning).
- **Done when:** the regression is exact, and the cascade's band and its dev
  flip count are recorded.

### Phase A1 — Filing pipeline and event store (1–2 days)
- **Objective:** `make events ACCESSION=… | TICKER=… [SINCE=…]` runs a filing
  end to end into `events.db`.
- **Dependencies:** A0.
- **Tasks:**
  - Filing → documents → sections → passages with offsets (move
    `silver_pool.candidates`' logic into `app.pipeline.passages`).
  - The schema from §7.1 with migrations.
  - Run rows.
  - Idempotent upserts.
  - `make events-status` to show counts.
- **Reuse:** `store.filing_documents`, `html.py`, `sections.as_sections`,
  `passages.split_passages`, `silver_pool` context logic.
- **Deliverables:** `app/pipeline/{passages,detect,store}.py`, Makefile targets.
- **Tests:**
  - A fixture filing (existing HTML fixtures) produces the expected passages
    and offsets.
  - Re-running adds no duplicate rows.
  - Every mention traces to an accession and character offsets.
- **Done when:** one real 8-K and one real 10-Q process offline with no API,
  and the counts are shown.

### Phase A2 — Type classification (1–2 days)
- **Objective:** type every detected event or mark it `unclassified`.
- **Dependencies:** A1.
- **Tasks:**
  - Item-code prior.
  - Cue rules per class from the rubric.
  - kNN vote with a small local sentence-embedding model (D7).
  - Agreement-based confidence.
  - Per-class report.
- **Reuse:** `extraction/events.py` patterns, `precision.py` filters,
  `methodology.md` §1 definitions, gold + silver typed rows.
- **Tests:**
  - One unit test per rule.
  - Development evaluation on gold + Flash-agreed silver events (rules tuned
    here only).
  - **Then one frozen run** on the Phase 9 test events. Type references there
    are your verdicts (disagreements) or Flash's types (agreed rows), with that
    caveat stated.
- **Done when:**
  - Per-class precision and recall are reported with counts.
  - Classes with fewer than 5 test events are reported, not gated.
  - The `unclassified` rate is reported.

### Phase A3 — Attributes (2 days)
- **Objective:** core attributes per type (bold in §6.3), with no fabrication.
- **Dependencies:** A2.
- **Tasks:**
  - Parsers for money, percentages, dates and periods.
  - Per-type extractors.
  - The grounding validator.
  - An explicit `missing` list.
  - Summary templates.
- **Reuse:** the Phase 7 date parsing; DeepSeek's stored `evidence` and
  `event_date` on silver as weak references.
- **Tests:**
  - Unit tests on hand-written sentences per attribute.
  - The grounding check over every extracted value (100% by construction).
  - Agreement with Flash's `event_date` where it stated one.
- **Done when:**
  - Fill rate and dev accuracy per attribute are reported.
  - Zero ungrounded values.

### Phase A4 — Dedup and lifecycle (1–2 days)
- **Objective:** mentions become events and milestones (§7.2).
- **Dependencies:** A3.
- **Tasks:**
  - Dedup keys, windows, roles and status transitions.
  - The `needs_review` grey band.
  - A small `make events-review` that reuses the review tool.
- **Tests:** the hand-built story fixtures (AVGO–VMware and the others).
  - Every chain clusters correctly.
  - Historical mentions never open events.
  - Repeated runs are stable.
- **Done when:** the fixtures pass, plus a manual spot check of 20 clusters
  in the MVP corpus, which I do and report.

### Phase A5 — MVP run and report (½ day plus compute)
- Process the MVP corpus (§9) and write `docs/event-extraction.md`:
  counts, types, `unclassified` share, attribute fill rates, dedup statistics,
  run time and cost.

### Phase B — Market data and event study on real events (2–3 days)
- **Objective:** the project's original question, answered for the first time
  on real events.
- **Dependencies:** A5.
- **Tasks:**
  - Price cache (`data/market/`, parquet) with fetch dates.
  - **Split- and dividend-adjusted returns** (the bug fix).
  - Add a 3-day horizon.
  - Market-model CAR with a pre-event estimation window (−250 to −30
    sessions), alongside the existing market-adjusted returns.
  - Volume change (event window against the estimation window) and
    realised-volatility change.
  - Sector-ETF benchmark as a second benchmark.
  - Confound flags: another event or an earnings release (8-K 2.02) within
    ±2 sessions.
  - Write the reactions table.
- **Timestamps:** keep the existing anchor rule (the last close at or before
  `acceptance_datetime`; an after-hours filing is handled because its first
  return includes the overnight gap). Non-trading days fall out of the shared
  calendar.
- **Reuse:** `quant/*` entirely; extend, don't fork.
- **Tests:**
  - Hand-built price frames for the arithmetic: the split case, a holiday, an
    after-close filing, a pre-market filing.
  - The existing tests stay green.
- **Done when:**
  - A `results.md` entry for the study on extracted events, with the same
    controls as before plus CAR.
  - "No effect" is reported if that is the answer.
  - The text is descriptive, not causal.
- **Bias statement:**
  - Survivorship: the 115 issuers are current large caps, and yfinance lacks
    delisted tickers. Out of scope to fix; stated.
  - Look-ahead: guarded by anchoring on acceptance time.

### Phase C — Point-in-time retrieval (2 days)
- **Objective:** given an event, find comparable past events, with their
  evidence and observed outcomes.
- **Tasks:**
  - Embeddings of the evidence (the same small local model as A2).
  - Structured filters: type, attribute bands such as deal size relative to
    market cap, sector, and market regime (benchmark trailing return and
    volatility).
  - Hybrid ranking.
  - **A required `as_of` on every query:** only events with
    `first_disclosed_at < as_of`, and only reaction windows that *ended*
    before `as_of`.
- **Tests:**
  - A leakage test that seeds a future event and asserts it is never returned.
  - A relevance check on 20 queries, judged by me with written criteria; you
    can audit.
- **Done when:** the leakage tests pass, and relevance@5 is reported.

### Phase D — Evidence-backed hypotheses and walk-forward evaluation (2–3 days)
- **Objective:** statements like "completed acquisitions over 10% of market
  cap were followed by a median −1.2% 3-day CAR (n = 23 dates, 95% CI …)",
  each citing its events.
- **Design:** single pipeline, not multi-agent.
  - Deterministic code computes every number (group statistics, intervals,
    clustered by date, against the null).
  - An LLM, if approved, only writes the explanation from a fixed JSON of
    numbers and citations.
  - A checker verifies every number in the text against the JSON, and every
    citation against `events.db`.
  - Multiple agents would add cost and failure modes without any task that
    needs independent planning. Revisit only if a later step genuinely needs
    tool-using exploration.
- **Out-of-sample:** walk-forward.
  - Hypotheses are generated from events disclosed before a cut-off, frozen
    in a file with a hash, then scored on events after it.
  - Multiple-testing control: the number of hypotheses is reported, and the
    FDR is controlled.
- **Done when:** a frozen-hypothesis file and its out-of-sample scorecard
  exist, including the hypotheses that failed.

### Phase E — System evaluation and cost report (ongoing)
- One `make evaluate-system` report that collects every stage's metric:

  | stage | metric |
  |---|---|
  | binary | Phase 9 numbers (frozen) |
  | type | per class |
  | attributes | fill and accuracy |
  | dedup | fixture pass and spot-check precision |
  | retrieval | relevance@5 and leakage tests |
  | finance | unit-tested arithmetic |
  | grounding | rate |
  | hypotheses | OOS scorecard |
  | cost | latency and cost per filing |

### Optional enhancements (not MVP)
- LLM fallback for `unclassified` or low-confidence types (approval, ~$0.0004 per event).
- LLM attribute enrichment (non-bold fields).
- A local LLM runtime (D8).
- More silver for rare classes (approval).
- A UI.
- PostgreSQL/pgvector, only if SQLite becomes a measured bottleneck.
- Taxonomy extension for dividends, buybacks and material agreements (D6).

---

## 9. MVP scope and acceptance criteria

**MVP = Phases A0–A5.** Given a filing it has never seen, the system:
- detects events;
- types each one or marks it `unclassified`;
- extracts core attributes;
- links mentions into events and milestones;
- persists it all with provenance.

It runs locally, with no API by default.

**MVP corpus** *[recommendation, D4]*:
- **Primary:** every 8-K for the 115 issuers (≈ 0.58 M passages, ≈ 5 h on MPS).
- **Secondary:** 10-Q/10-K for 10 issuers (≈ 100 filings), to exercise the
  repeat and update logic.
- **Inference only:** the reserved test issuers may be processed as inference
  (like any new filing), but nothing is tuned on them.

**Acceptance:**

| # | Criterion |
|---|---|
| 1 | `make events ACCESSION=…` processes an unseen filing offline, end to end; re-running is idempotent |
| 2 | Detector regression: decisions identical to the Phase 9 stored predictions on the test pools (cascade included) |
| 3 | Every stored mention traces to accession, document and character offsets, plus run, model and rubric versions |
| 4 | Type: per-class precision and recall on dev and on the Phase 9 test events (frozen once), with counts. **Target**: ≥ 0.80 agreement on test events for classes with ≥ 5 examples; `unclassified` ≤ 25% of events |
| 5 | Attributes: 0 ungrounded values; fill rate per bold attribute reported; dev accuracy ≥ 0.80 on dates and amounts where stated |
| 6 | Dedup: all hand-built story fixtures cluster correctly; historical mentions never open events; spot check of 20 clusters ≥ 18 correct |
| 7 | Throughput: one 10-Q in under 2 minutes on MPS; the 8-K corpus completes in one overnight run |
| 8 | No paid API calls; `make check` green; docs snapshot written |

Targets in 4–6 are proposals. If one is missed, it is reported and you
decide; there is no silent re-tuning against test rows.

---

## 10. Effort, compute and API cost

| Phase | My implementation time *[estimate]* | Compute on the 8 GB M1 | API |
|---|---|---|---|
| A0 freeze + cascade | ½ day | 20–40 min dev scoring | $0 |
| A1 pipeline + store | 1–2 days | minutes | $0 |
| A2 types | 1–2 days | embedding model ~130 MB; seconds | $0 |
| A3 attributes | 2 days | negligible | $0 |
| A4 dedup | 1–2 days | negligible | $0 |
| A5 MVP run | ½ day | ≈ 5–8 h overnight (8-Ks + 100 periodic filings) | $0 |
| B market + study | 2–3 days | price download (free), minutes | $0 |
| C retrieval | 2 days | embeddings of ~10⁴–10⁵ mentions, < 1 h | $0 |
| D hypotheses + OOS | 2–3 days | minutes | $0 deterministic; LLM write-ups cents per report if approved |
| Optional LLM type/attribute fallback | ½ day | — | ≈ $0.0004 per event; ≈ $1–5 for the MVP corpus's uncertain events *[estimate, measured on silver run cost]* |

**Human time asked of you in the MVP: none required.** Optional:
- a 10-minute check of the ~37 Phase 9 test-event types, to make the type
  reference fully human (D5);
- auditing my 20-cluster dedup spot check.

**Memory:** detection with one member at a time keeps peak RSS around
430 MB (MPS benchmark). The embedding model adds about 200 MB. Neither runs
alongside training.

---

## 11. Technical risks and mitigations

| Risk | Effect | Mitigation |
|---|---|---|
| Too few typed labels | Classifier quality can't be measured per class for rare types | Rule-first design; per-class reporting with counts; `unclassified` instead of guessing; optional LLM fallback |
| Detector recall on rare types (0.61 on challenge) | Missing guidance/restructuring events biases the study | Documented; the 8-K item prior gives an independent check (e.g. a 2.05 8-K with no detected event gets flagged for audit); more silver only if the study needs it |
| Bulk inference time | Days of compute | Cascade (§6.4), 8-Ks first, resumable runs |
| Unadjusted prices | False ±90% returns at splits | Phase B fix with split-case tests before any study |
| yfinance changes or drops history | Irreproducible study | Price cache with fetch date and checksum; snapshot in `data/snapshots` |
| Over-merging events in dedup | Fewer, wrong observations | Conservative keys; grey band means review; mentions keep own data, so splits are cheap |
| Under-merging | Repeat mentions counted as new events | Study uses `initial`/`milestone` only; repeat-heavy forms (10-Q/10-K) processed after 8-Ks |
| Confounded event days (earnings + event) | Misattributed reactions | Confound flags; report with and without |
| Look-ahead in retrieval/backtests | Inflated results | `as_of` required by the API; leakage tests |
| Multiple testing in hypotheses | Spurious findings | Pre-registration, FDR, OOS walk-forward |
| Test-set contamination | Invalid claims | Phase 9 rows never used for tuning; frozen-run logs; `refuse_test_paths` kept |
| Scope creep (agents, UI, Postgres) | Delay | Deferred explicitly; revisit with measured need |
| 8 GB memory | OOM kills (seen 2026-12-15) | One model resident; batch sizes fixed; long runs under `caffeinate` |

---

## 12. Decisions that need your approval

| # | Decision | Recommendation |
|---|---|---|
| D1 | Phase 9 formally failed the recall ≥ 0.90 gate. Record the detector as **frozen and accepted with documented limitations**, and lift the "only after Phase 9 passes" condition on attribute extraction? | Yes. Optionally redefine the gate relative to Flash for future models |
| D2 | Adopt brief items 5, 8, 9 and 10 (store/dedup, retrieval, hypotheses, OOS) as **new scope**, in the order A → B → C → D? | Yes; B (the original question) before C/D |
| D3 | Multi-agent architecture | No: one deterministic pipeline, with an LLM only for prose |
| D4 | MVP corpus: all 8-Ks + 10-Q/10-K for 10 issuers; reserved issuers processed as inference only | Yes |
| D5 | Type reference on Phase 9 events: accept Flash-agreed types (caveat stated), or do the optional 10-minute check | Accept; the check is optional |
| D6 | Events outside the 9 classes are stored as `unclassified`; taxonomy extension decided after the MVP from real counts | Yes |
| D7 | Add one small local embedding model (e.g. `BAAI/bge-small-en-v1.5`, ~130 MB, MIT) for kNN typing and retrieval | Yes; download happens only on approval |
| D8 | Local LLM runtime (llama.cpp/MLX, 2–3 GB model) | Not now |
| D9 | Any DeepSeek use (type fallback, attribute enrichment, write-ups) stays **off** in the MVP; each later use gets a cost estimate first | Yes |
| D10 | Storage: SQLite `data/events/events.db`; PostgreSQL/pgvector deferred | Yes |
| D11 | Market data: keep yfinance (free) with a local cache; benchmark SPY plus a sector ETF; survivorship bias stated, not fixed | Yes |
| D12 | Detection cascade (single member, ensemble only in a dev-chosen band) as the bulk inference mode | Yes, if dev shows zero flips; otherwise full ensemble on 8-Ks only |

---

## 13. Recommendation: what to build next

**Build Phases A0 and A1 first:** freeze the detector behind a clean interface,
then build `make events` from filing to persisted detections and mentions.

Why this first:
1. **It unblocks everything else.** Typing, attributes, dedup and the market
   study all consume persisted, provenance-tracked detections. Nothing
   downstream can be tested end to end without them.
2. **It answers the throughput question early.** The cascade measurement
   decides whether a corpus run takes 5 hours or 52. That should be known
   before the classifier and dedup are designed around a corpus.
3. **It is all reuse and no research.** Sections, passages, the frozen model
   and SQLite all exist. There is no training, no paid API and no labelling.
4. **It produces something you can use the same week:** run it on a filing
   and see its events, with evidence and provenance.

After A0–A1, A2 (types) is the next most valuable step. With the 8-K item
prior it should type most 8-K events reliably with no training, and that is
enough to feed Phase B, the original question the project was built to ask.

**Awaiting your approval** of the plan and decisions D1–D12 before
implementing anything.
