# Development guide

## Build the site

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

## Share-price moves

Share-price moves against SPY can be calculated locally (`make reactions`), but the
published site leaves them out.

## Untyped events

Events the rules can't type are shown as "Other event", except in plain earnings
releases, where they are mostly executive commentary and are left off the site.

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

## Rules

Every change must pass `make check`, which runs the same gates as CI.

1. **Write the test first** for anything numeric: returns, intervals, sampling.
2. **Never let a test hit the network.** Inject providers.
3. **Fix annotations instead of adding `# type: ignore`.**
4. **Docs are snapshots, not logs.** Update the existing file; git keeps the
   history.
