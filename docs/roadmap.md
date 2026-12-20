# Roadmap

What is done, what is next, and what is deliberately not planned. The
phase-by-phase record of the model work is in
[`huggingface-roadmap.md`](huggingface-roadmap.md).

## Done

| # | Step | Output |
|---|---|---|
| 1 | SEC retrieval, filing index, bulk collector with 8-K exhibits | `app/ingestion/` |
| 2 | HTML → text → sections, rule-based events | `app/extraction/` |
| 3 | Returns, event study and controls | `app/quant/` |
| 4 | Precision and recall measurement | `app/evaluation/` |
| 5 | LLM annotation, silver labels and their audit | `app/annotation/` |
| 6 | Fine-tuned students, ensemble and date rule | `app/models/`; cross-validated F1 0.773 |
| 7 | Blind test on reserved issuers | F1 0.880 representative, 0.757 challenge; recall target missed |
| 8 | Filing pipeline: detect, type, dedupe, store | `app/pipeline/` |
| 9 | Static site covering the S&P 500 | `app/site/` |
| 10 | Scheduled refresh and deploy workflow | `.github/workflows/refresh.yml` |

Results: [`results.md`](results.md). Method: [`methodology.md`](methodology.md).

## Next

### 1. Type more of the events
**Why:** 281 of the 630 stored events (2026-12-16) are `unclassified` and appear
as "Other event".
**Done when:** the share is clearly lower, and type accuracy is reported on
labelled events.

### 2. Re-run the event study on model-extracted events
**Why:** the only study so far ran on rule-detected events that were mostly not
events, so whether filings move prices is untested.
**Done when:** `results.md` has an entry using the same controls, including if the
answer is "no effect".

### 3. Improve recall on rare event types
**Why:** challenge-pool recall is 0.609. Guidance, restructuring and legal events
are the weak spots.
**Done when:** recall improves on fresh test passages. The current test pools have
been used and cannot give another blind result.

## Deliberately not planned

- **A hosted model or API.** Batch inference and a static site cover the need.
- **An LLM in the live pipeline.** The local model runs without API costs.
- **Price moves on the public site.** They are off by default
  (`make site REACTIONS=1` shows them locally). Yahoo's terms may not allow
  redistribution.
- **Trading signals.** Nothing here shows that events predict returns.
