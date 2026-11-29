# Roadmap

What is done, what is next, and what is deliberately not planned.

## Done

| # | Step | Output |
|---|---|---|
| 1 | Market data + forward returns | `app/ingestion/market.py`, `app/quant/returns.py` |
| 2 | SEC EDGAR retrieval | `app/ingestion/sec.py` |
| 3 | Filing index (SQLite) | `app/ingestion/store.py` |
| 4 | HTML → text, Part/Item sections | `app/extraction/html.py`, `sections.py` |
| 5 | Rule-based events | `app/extraction/events.py` |
| 6 | Precision filters | `app/extraction/precision.py` |
| 7 | Bulk collector, 8-K exhibits | `app/ingestion/collect.py` |
| 8 | Event study + 3 controls | `app/quant/event_study.py`, `controls.py` |
| 9 | Precision + recall measurement | `app/evaluation/` |
| 10 | Zero-shot model + threshold sweep | `app/models/` |
| 11 | LLM annotation pipeline | `app/annotation/` |
| 12 | Test partition labelled and scored | precision 0.789, recall 1.000 |

Results: [`results.md`](results.md). Method: [`methodology.md`](methodology.md).

## Next

### 1. Remove the restructuring false positives
**Produces:** precision above 0.9 on the test partition.
**Done when:** the four undated restructuring expense lines are rejected and the
test partition is re-scored.
**Why:** every remaining test-partition error is this one class. The rubric
already says undated → `none`; the model applies it for acquisitions and not for
restructuring.

### 2. Re-run the event study on LLM output
**Produces:** the first interpretable return result.
**Done when:** the study runs on events extracted by the LLM rather than the
rule detector, and the result is recorded in `results.md`.
**Why:** the extractor is now good enough. The study has never been run on
events that are actually events.

### 3. Widen the corpus
**Produces:** 30–50 issuers, 3 years, so each class has 100+ independent dates.
**Done when:** `make study-all` reports ≥100 distinct dates per major class.

### 4. Re-run the event study at scale
**Produces:** a result with enough dates per class to be significant.
**Done when:** the study reports ≥100 dates per major class and the null
distribution is beaten.

## Deliberately not planned

- **Fine-tuning.** 187 labels is not enough to train on, and the failure modes
  are not yet characterised well enough to know what to train on.
- **Jenkins.** GitHub Actions runs the same four gates.
- **Docker before a database exists.** A venv is faster for pure-Python work.
- **A UI before the numbers exist.** Nothing worth showing yet.
- **More statistics on the event study.** The controls are sound; the input is
  the problem.
