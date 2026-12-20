# Fine Print

Fine Print finds corporate events in SEC filings. A fine-tuned DistilBERT ensemble
reads new 8-Ks from the S&P 500, picks out events such as executive departures,
acquisitions and guidance changes, and publishes them as a searchable site.

**[Live site →](https://fineprint-sec.pages.dev)**

## What it does

- **Collects** new filings from SEC EDGAR, including the exhibits where the content
  of an 8-K usually lives.
- **Detects** passages that describe an event, using a local model trained on labels
  from a larger "teacher" model (DeepSeek).
- **Sorts and dedupes** events by type with rules.
- **Publishes** a static site with a 30-day feed, filters and a page per company.
  GitHub Actions is scheduled to refresh it twice a day.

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

Model weights and `events.db` live on the Hugging Face Hub, because each scheduled
run starts on an empty machine. [How the model was built and tested](docs/methodology.md).

## Results

Blind test on companies the model never saw in training:

| Test pool | System | Precision | Recall | F1 |
|---|---|---|---|---|
| Representative (14 events) | **Local model** | 1.000 | 0.786 | **0.880** |
| Representative (14 events) | DeepSeek Flash | 1.000 | 0.714 | 0.833 |
| Challenge (23 events) | Local model | 1.000 | 0.609 | 0.757 |
| Challenge (23 events) | **DeepSeek Flash** | 0.950 | 0.826 | **0.884** |

On typical filings the local model is level with its teacher. On hard cases it is
behind.

**Limits:** the test sets are small, so one event can change the order. Only passages
where the two systems disagreed were labelled by hand, so recall is optimistic for
both, and it misses the 0.90 target on both pools. [Full results](docs/results.md).

## Quick start

Requires Python 3.11+.

```bash
make setup     # create .venv and install dependencies
make check     # lint, format, typecheck and test
```

Building the site also needs the model weights and the ML extras: see the
[development guide](docs/development.md).

## Documentation

- [Development guide](docs/development.md): commands, settings and project layout
- [Methodology](docs/methodology.md): how every number is produced
- [Results](docs/results.md): every measurement and what it does not show
- [Model comparison](docs/binary-comparison.md): TF-IDF vs FinBERT vs DistilBERT
- [Model roadmap](docs/huggingface-roadmap.md) and
  [test plan](docs/continuation-plan.md): how the work was done, phase by phase

## License

No license yet: all rights reserved.
