# Fine Print

Financial **event intelligence**: a fine-tuned Hugging Face model reads SEC
filings, pulls out corporate events (executive departures, M&A, guidance and
more), and publishes a feed of what S&P 500 companies just disclosed, scheduled
to refresh twice a day.

**[Live site →](https://YOUR-PROJECT.pages.dev)** · refreshed at 12:00 and 23:00 UTC

<!-- ![Screenshot of the event feed](docs/screenshot.png) -->

## What it does

- **Collects** new 8-K filings for the S&P 500, and every filing for 20 featured
  companies, straight from SEC EDGAR, including the exhibits where the content
  of an 8-K actually lives.
- **Detects** event-bearing passages with a local DistilBERT ensemble that was
  trained from a DeepSeek teacher. On a blind test it was level with the teacher
  on typical filings and behind it on hard cases (see Results).
- **Types and dedupes** each event with rules. Events the rules can't type are
  shown as "Other event", except in plain earnings releases, where they are mostly
  executive commentary and are left off the site.
- **Publishes** a static site: a 30-day event feed, sector filters and a page
  for each company.

Share-price moves against SPY can be calculated locally (`make reactions`), but
the published site leaves them out.

## How it works

```mermaid
flowchart LR
    SEC[("SEC EDGAR")] --> COL["Collect filings<br/>ingestion/"]
    COL --> PAS["Passages<br/>extraction/"]
    PAS --> DET["Detect<br/>DistilBERT ensemble<br/>+ date rule"]
    DET --> CLS["Type + dedupe<br/>pipeline/"]
    CLS --> DB[("events.db")]
    YF[("Yahoo Finance")] -.-> REA["Price reactions<br/>quant/<br/>(local only)"]
    DB -.-> REA -.-> DB
    DB --> SITE["Static site<br/>site/"] --> CF[("Cloudflare Pages")]
    HFM[("HF Hub<br/>model weights")] --> DET
    HFD[("HF Hub<br/>events.db")] <--> DB
```

GitHub Actions (`.github/workflows/refresh.yml`) is scheduled to run the solid
path twice a day. The
runner starts empty each time, so the model weights and `events.db` are kept on
the Hugging Face Hub between runs.

The detector came out of an offline research loop:

1. Sample passages, keeping some issuers in reserve for testing.
2. Hand-label a small gold set.
3. Have DeepSeek label a larger silver set.
4. Train and cross-validate the students.
5. Freeze the best ensemble and test it blind.

[`docs/methodology.md`](docs/methodology.md) has the details.

## Results

Blind test on issuers the model never saw, scored by discrepancy adjudication
(`docs/continuation-plan.md`):

| Test pool | System | Precision | Recall | F1 |
|---|---|---|---|---|
| Representative (14 events) | **Local model** | 1.000 | 0.786 | **0.880** |
| Representative (14 events) | DeepSeek Flash | 1.000 | 0.714 | 0.833 |
| Challenge (23 events) | Local model | 1.000 | 0.609 | 0.757 |
| Challenge (23 events) | **DeepSeek Flash** | 0.950 | 0.826 | **0.884** |

**Limits:** the test sets are small, so the intervals are wide: the lead on the
representative pool is one event (11 of 14 found, against 10). Only the 39 of 432
passages where the two systems disagreed were labelled by hand, so mistakes they
share go unseen and recall is optimistic for both. Recall misses the ≥ 0.90
target on both pools. The historical event study (forward returns
by event type) has not yet been re-run on model-extracted events. See
[`docs/results.md`](docs/results.md).

## Quick start

Requires **Python 3.11+**.

```bash
make setup                     # create .venv and install dependencies
make check                     # lint, format, typecheck, test
```

Build the site locally (needs the detector in `models/phase7/candidate/` and
the ML extras below):

```bash
cp .env.example .env           # then fill in SEC_USER_AGENT
make update                    # fetch → detect → reactions → site for the 20 featured companies
make site-preview              # http://localhost:8000
```

## Main commands

| Command | What it does |
|---|---|
| `make setup` | Create `.venv` and install dependencies |
| `make check` | Lint → format check → typecheck → test (same as CI) |
| `make update` | Incremental run for the featured companies |
| `make refresh DAYS=7` | Last N days of S&P 500 8-Ks, then rebuild the site |
| `make site` / `make site-preview` | Build / serve the static site |
| `make deploy` | Upload `data/site` to Cloudflare Pages |

The other research and labelling targets are listed by `make help`.

## Configuration

| Variable | Needed for |
|---|---|
| `SEC_USER_AGENT` | Any EDGAR request; must contain a contact address |
| `DEEPSEEK_API_KEY` | LLM annotation and teacher runs (paid) |
| `ANTHROPIC_API_KEY` | `make annotate PROVIDER=anthropic` |
| `HF_TOKEN` | CI only: pull weights, sync `events.db` |

Put them in `.env`, which is git-ignored.

Optional extras are not installed by `make setup` or CI, and the test suite
runs offline without them:

```bash
pip install -r backend/requirements-ml.txt     # transformers, torch (detection)
pip install -r backend/requirements-llm.txt    # anthropic, pydantic (annotation)
pip install -r backend/requirements-train.txt  # training
```

## Project layout

```
backend/app/
├── ingestion/    EDGAR client, S&P 500 universe, filing index, bulk collector
├── extraction/   HTML → text → sections, rule-based events
├── pipeline/     passages → detect → classify → dedup → events.db
├── models/       training, cross-validation, ensemble, calibration
├── annotation/   LLM (teacher) labelling with schema validation
├── evaluation/   sampling, reserved test issuers, gold review, test gate
├── quant/        returns, reactions, event study, statistical controls
└── site/         static site generator
tests/            offline pytest suite (no network, no model downloads)
docs/             methodology, results, plans
```

The importable package is `app`, rooted at `backend/`. The `Makefile` runs
everything from there.

## Development

Every change must pass `make check`, which runs the same gates as CI.

1. **Write the test first** for anything numeric: returns, intervals, sampling.
2. **Never let a test hit the network.** Inject providers.
3. **Fix annotations instead of adding `# type: ignore`.**
4. **Docs are snapshots, not logs.** Update the existing file; git keeps the
   history.

## Documentation

| File | Contents |
|---|---|
| [`docs/methodology.md`](docs/methodology.md) | How every number is produced, and what each safeguard protects against |
| [`docs/results.md`](docs/results.md) | Every measurement, what it showed and what it does not show |
| [`docs/continuation-plan.md`](docs/continuation-plan.md) | Deploy-first plan and the Phase 9 test result |
| [`docs/huggingface-roadmap.md`](docs/huggingface-roadmap.md) | How the supervised model was built, phase by phase |
| [`docs/binary-comparison.md`](docs/binary-comparison.md) | TF-IDF vs FinBERT vs DistilBERT, cross-validated |

## License

No license yet: all rights reserved.
