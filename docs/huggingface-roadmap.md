# Hugging Face roadmap

A plan for turning the LLM-only extractor into a supervised transformer system,
with DeepSeek demoted to an annotation assistant and comparison baseline.

**Status (2026-12-10): Phases 1–4 complete, Phases 5–7 not started.** Phase 2
trained and compared binary classifiers (best F1 0.659; target 0.90 not met).
Phase 3 traced the four empty classes to a corpus reader that skipped 8-K
exhibits, now fixed. Phase 4 decided against a hybrid filter: DeepSeek alone
stays the extractor. Next: Phase 5, supervised multiclass.

Approved decisions (2026-11-29): two-stage architecture; fresh test set from
unused issuers; retain and re-label `events_precision`; CPU-compatible training;
FinBERT and DistilBERT first; DeepSeek retained as annotation assistant,
benchmark and optional second stage; all previous results preserved.

Every claim below is tagged:

- **[verified]** — checked against the repository or the filing text during this
  audit.
- **[assumption]** — believed true but not checked; verify before relying on it.
- **[recommendation]** — a judgement call that needs your approval.

---

## 1. Current project state

### What exists and works

| Layer | Module | State |
|---|---|---|
| Market data | `app/ingestion/market.py` | working |
| SEC retrieval | `app/ingestion/sec.py`, `collect.py` | working |
| Filing index | `app/ingestion/store.py` | 2 034 filings, 41 issuers, 2013–2026 **[verified]** |
| HTML → text | `app/extraction/html.py` | working |
| Sections | `app/extraction/sections.py` | working |
| Rule events | `app/extraction/events.py` | working, precision 0.055 |
| Event study | `app/quant/event_study.py`, `corpus_study.py` | working, no signal |
| Evaluation | `app/evaluation/` | working |
| Zero-shot NLI | `app/models/zero_shot.py` | working, precision 0.156 |
| LLM annotation | `app/annotation/` | working, precision 0.789 on test |

Test suite: 566 tests, all passing, no network, no model download **[verified]**.

### The taxonomy

`EVENT_TYPES` in `app/extraction/events.py` defines nine event classes
**[verified]**:

```
guidance_raise, guidance_cut, earnings_beat, earnings_miss,
acquisition, divestiture, management_change, restructuring,
legal_or_regulatory
```

`app/annotation/schema.py` adds `none` and `skip`, giving eleven labels
**[verified]**. The brief lists ten classes and omits `skip`. `skip` is an
abstention, not a class — it is excluded from every metric. **Recommendation:**
keep `skip` out of the model's output space and treat it as "excluded from
evaluation", which is what the code already does.

### The current extractor

DeepSeek, prompted with the rubric from `docs/methodology.md`, returning
validated JSON. It is the only extractor with usable precision.

---

## 2. Components to reuse, modify, or leave alone

### Reuse unchanged

| Component | Why |
|---|---|
| `app/ingestion/*` | Nothing about the corpus changes. |
| `app/extraction/html.py`, `sections.py` | The transformer consumes the same text. |
| `app/evaluation/precision.py` (Wilson intervals) | Correct and already used everywhere. |
| `app/evaluation/gold.py` | The snippet format is the training-data format. |
| `app/quant/*` | The event study is sound; only its input changes. |
| `app/annotation/schema.py` | The label index is frozen and shared. |

### Modify

| Component | Change |
|---|---|
| `app/extraction/events.py` | Keep as baseline. Add a `Classifier` protocol so the pipeline can swap backends. |
| `app/models/zero_shot.py` | Keep as baseline. No change needed. |
| `app/quant/event_study.py` | `events_from_index` hard-codes the rule extractor **[verified]**. Needs a pluggable extractor. |
| `Makefile` | Add `train`, `evaluate-models`, `predict` targets. |
| `pyproject.toml` | Add `torch`/`transformers` to the mypy ignore list (already partly done). |

### Leave alone

`app/annotation/llm.py` — DeepSeek stays as an annotation assistant and
comparison baseline. No change.

---

## 3. Dataset readiness

### What is labelled today **[verified]**

| File | Rows | Distinct texts | Labels |
|---|---|---|---|
| `events_gold.jsonl` | 60 | 60 | none 47, legal 8, acquisition 5 |
| `events_precision.jsonl` | 149 | 118 | none 136, acquisition 6, skip 3, legal 2, mgmt 2 |
| `holdout_development.jsonl` | 80 | 65 | none 51, acquisition 18, legal 8, divestiture 2, restructuring 1 |
| `holdout_test.jsonl` | 70 | 59 | none 55, acquisition 8, restructuring 5, legal 2 |
| `passages_events.jsonl` | 38 | 38 | none 36, mgmt 1, acquisition 1 |

### The usable pool

Deduplicating by normalised text across all five files gives **303 distinct
labelled texts** **[verified]**:

| label | count |
|---|---|
| none | 248 |
| acquisition | 35 |
| legal_or_regulatory | 14 |
| restructuring | 3 |
| management_change | 2 |
| divestiture | 1 |
| guidance_raise | 0 |
| guidance_cut | 0 |
| earnings_beat | 0 |
| earnings_miss | 0 |

### Problems this audit found

**1. Six texts carry contradictory labels across files [verified].**

| text | labels |
|---|---|
| "On March 31, 2025 … we completed the acquisition of ZT Group" | `none` (events_precision) vs `acquisition` (holdout_test) |
| "In February 2025, we completed the acquisition of the noncontrolling interests in Cruise" | `none` vs `acquisition` |
| "On March 4, 2022, we completed our acquisition of Nuance Communications" | `none` vs `acquisition` |
| "On July 1, 2024, we sold the EUC business to KKR" | `none` ×2 vs `divestiture` |
| "On December 22, 2022, the parties entered into a settlement agreement" | `none` ×4 vs `legal_or_regulatory` ×5 |
| "In the fourth quarter of fiscal 2026, we announced a restructuring plan" | `management_change` ×2 vs `restructuring` |

The `events_precision` labels are the older ones and predate the rubric rules
added in `2026-11-22.2`. **Recommendation:** re-label the `events_precision`
side of each conflict before training. Do not train on contradictory labels.

**2. Four classes have zero examples [verified].** `guidance_raise`,
`guidance_cut`, `earnings_beat`, `earnings_miss` appear in no labelled file.
A ten-class classifier cannot be trained on six classes.

**3. `events_precision` and the holdout files reuse the same id namespace
[verified].** 142 ids appear in more than one file with different text. This is
harmless for evaluation (each file is read separately) but **fatal for a
combined training set** — a naive `concat` would silently merge unrelated rows.
**Recommendation:** prefix ids by source file when building the training set.

**4. Duplicate texts within files [verified].** `events_precision` has 149 rows
but 118 distinct texts; `holdout_test` has 70 rows but 59 distinct texts. The
sampler was fixed in `3de1a88` but the existing files were not regenerated.

### Leakage check **[verified]**

- Development and test partitions share **zero** texts.
- They share **zero** tickers (dev: 18 issuers, test: 12 issuers).
- The split is grouped by ticker, as `split_holdout.py` intends.

**This is clean.** The test partition is a genuine holdout.

### Is the data sufficient?

**No, not for a ten-class classifier.** 303 texts with 248 `none` and four empty
classes will produce a model that predicts `none` and nothing else.

**Recommendation:** start with a **binary** event/non-event model, which has
55 positives and 248 negatives — enough for a first experiment. Add multiclass
only after the dataset is expanded.

---

## 4. Recommended models

### Verified facts about each candidate

| model | params | pretraining | head | max len | licence |
|---|---|---|---|---|---|
| `ProsusAI/finbert` | 110 M | FinBERT: 4.9 B tokens of financial text (Reuters, 10-K/10-Q, earnings calls) | 3-way sentiment (positive/negative/neutral) | 512 | Apache-2.0 |
| `distilbert/distilbert-base-uncased` | 66 M | DistilBERT: distilled from BERT-base on Wikipedia + BooksCorpus | MLM, no task head | 512 | Apache-2.0 |
| `FacebookAI/roberta-base` | 125 M | RoBERTa: BERT architecture, 160 GB of web text, no NSP | MLM, no task head | 512 | MIT |
| `microsoft/deberta-v3-base` | 86 M (backbone) + 98 M (embedding) | DeBERTa-v3: ELECTRA-style pretraining, disentangled attention | MLM, no task head | 512 | MIT |

**[assumption]** Parameter counts and pretraining corpora are from the model
cards as of 2026-11; verify against the cards before citing them.

### The critical caveat

**FinBERT is a sentiment classifier, not an event classifier [verified from its
model card].** Its head outputs three sentiment logits. It cannot be used
zero-shot for event detection, and its pretrained head must be discarded and
replaced with a fresh classification head. What it offers is a **financial-domain
encoder** — the weights below the head saw 10-K and 10-Q language during
pretraining.

That is still valuable: `acquisition`, `divestiture` and `restructuring` are
financial-register words, and a domain encoder should need less data to learn
them. But it is not a shortcut, and the brief is right to flag the assumption.

### Recommendation

**Start with two models:**

1. **`ProsusAI/finbert`** — financial-domain encoder. Tests the hypothesis that
   domain pretraining helps on a small dataset.
2. **`distilbert/distilbert-base-uncased`** — general-purpose, smallest, fastest.
   The control, and the cheapest to iterate on.

**Defer `roberta-base` and `deberta-v3-base`** until the first two have learning
curves. DeBERTa-v3 needs `sentencepiece`, which has no wheel on every platform
**[verified from `requirements-ml.txt`]** — a model you cannot install is not a
baseline.

**Why not a larger model:** 303 training texts. A 125 M-parameter model will
overfit before a 340 M one does, and the bottleneck is data, not capacity.

---

## 5. Recommended architecture

### Single multiclass vs two-stage

| | single multiclass | two-stage |
|---|---|---|
| Data needed | ≥ 50 per class × 10 classes | ≥ 50 positives for stage 1, then per class |
| Handles empty classes | no — cannot learn a class with 0 examples | yes — stage 1 works with 55 positives |
| Error propagation | none | stage 1 errors are unrecoverable |
| Complexity | one model, one head | two models, two training runs |
| Matches current data | no | yes |

**Recommendation: two-stage.**

- **Stage 1** — binary `event` vs `none`. 55 positives, 248 negatives. Trainable
  now.
- **Stage 2** — multiclass over the six classes that have examples. Defer until
  each has ≥ 30 examples.

This is driven by the data, not by architectural preference. A single
ten-class head on 303 texts with four empty classes would be a model that
predicts `none`.

**Fallback:** if stage 1 reaches ≥ 0.9 F1, a single multiclass head becomes
viable once the dataset is expanded — revisit then.

### Input representation

The brief asks whether surrounding context helps. The snippet format already
carries a `context` field **[verified in `gold.py`]**, and the LLM prompt uses it
**[verified in `prompt.py`]**. **Recommendation:** run the first experiment on
snippet-only, then a second with `snippet + context` truncated to 512 tokens.
Report both. Do not assume context helps — it may add noise.

---

## 6. Proposed repository structure

```
backend/app/
├── models/
│   ├── zero_shot.py          # unchanged baseline
│   ├── dataset.py            # NEW: load snippets -> HF Dataset, label encoding
│   ├── train.py              # NEW: fine-tuning loop, early stopping, checkpoints
│   ├── predict.py            # NEW: local inference, calibrated confidence
│   ├── calibrate.py          # NEW: temperature scaling on validation
│   └── compare_models.py     # NEW: the six-way comparison table
├── extraction/
│   ├── events.py             # unchanged baseline
│   └── backend.py            # NEW: Classifier protocol + registry
└── annotation/               # unchanged

backend/requirements-train.txt   # NEW: torch, transformers, datasets, accelerate
models/                          # NEW: checkpoints (git-ignored)
docs/
├── huggingface-roadmap.md       # this file
└── model-comparison.md          # NEW: results table
```

**Why a separate `requirements-train.txt`:** `torch` is ~2 GB. CI must not
install it. The existing pattern — optional extras in their own file, imported
lazily — already works for `requirements-ml.txt` and `requirements-llm.txt`
**[verified]**. Follow it.

---

## 7. Required dependencies

```
# backend/requirements-train.txt
torch>=2.2,<2.3          # matches the existing requirements-ml.txt pin
transformers>=4.40,<5    # matches the existing pin
datasets>=2.18
accelerate>=0.30
scikit-learn>=1.4        # macro F1, PR curves
```

**[assumption]** The `torch` pin is inherited from `requirements-ml.txt`, which
explains it is capped by the available wheel index. Verify on your platform
before installing.

`numpy<2` is required by the existing pin **[verified in
`requirements-ml.txt`]** and will apply here too.

---

## 8. Computational requirements

| task | hardware | time (estimate) |
|---|---|---|
| Fine-tune DistilBERT, 303 texts, 5 epochs | CPU | 10–20 min |
| Fine-tune FinBERT, same | CPU | 20–40 min |
| Fine-tune either | 1× T4 GPU | 2–5 min |
| Inference, 2 034 filings | CPU | 30–60 min |
| Inference, 2 034 filings | GPU | 3–5 min |

**[assumption]** These are order-of-magnitude estimates for 512-token inputs.
Measure before quoting.

**Recommendation:** CPU is sufficient for training at this dataset size. Do not
require a GPU. Google Colab's free tier is enough if you want faster iteration.

---

## 9. Leakage and evaluation risks

### Verified clean

- Dev/test share no texts and no tickers **[verified]**.
- The split is grouped by ticker **[verified]**.

### Risks that need handling

**1. The test partition has already been used for model selection.** The
`2026-11-29` label correction was informed by looking at test-partition
disagreements. That is a real limitation. **Recommendation:** document it in
`results.md` and, before the final transformer evaluation, draw a **fresh test
set** from tickers not in either partition. The corpus has 41 issuers; 30 are
used. Eleven remain.

**2. `events_precision` predates the rubric rules.** Its labels contradict the
current rubric in at least six places **[verified]**. Training on it as-is
teaches the model the old rubric.

**3. Id collisions across files [verified].** Prefix ids by source when
combining.

**4. Duplicate texts [verified].** Deduplicate by normalised text before
splitting, or the same sentence appears in train and validation.

**5. LLM-generated labels are not ground truth.** The brief is explicit about
this and the code already enforces it (`human_verified: false`)
**[verified in `batch.py`]**. Keep that invariant.

---

## 10. Phased implementation

Each phase has an acceptance criterion. Do not start a phase until the previous
one passes.

### Phase 1 — Dataset consolidation ✅ COMPLETE

**Built:** `app/models/consolidate.py`, `app/models/split_dataset.py`,
`tests/test_consolidate.py`, `tests/test_split_dataset.py`,
`docs/dataset-audit.md`.

**Findings** (see [`dataset-audit.md`](dataset-audit.md)):

- 397 rows → 305 distinct texts; 92 exact duplicates removed.
- 296 scored rows: 246 `none`, 50 events.
- 7 contradictory labels, reported not resolved.
- 178 pre-rubric labels flagged for review.
- 18 near-duplicate pairs, grouped so they cannot straddle a split.
- 149 colliding source ids, fixed by content-hash canonical ids.
- Four classes have zero examples.

**Acceptance:** met. 621 tests pass, lint and typecheck clean, original fixtures
unmodified.

**Blocker for Phase 2:** 178 rows need human review before training. The
review tooling is built (`make review-dataset`); the review itself is not done.

**Resolved since Phase 1:** the restructuring / management_change ambiguity.
The rubric now defines both classes and adds a one-label-per-passage rule
(`2026-11-29.1`).

**Also written:** [`missing-categories.md`](missing-categories.md) and
[`test-set-strategy.md`](test-set-strategy.md).

### Phase 2 — Binary Hugging Face classifier ✅ COMPLETE (acceptance not met)

**Built:** `dataset.py`, `crossval.py`, `metrics.py`, `tfidf.py`, `train.py`,
`baselines.py`, `compare_binary.py`, `tests/test_training.py`,
`tests/test_phase2.py`.

**Result** (2026-12-09 re-run with nested thresholds, cached resumable fits;
see [`binary-comparison.md`](binary-comparison.md)). Pooled out-of-fold at
threshold 0.5:

| model | precision | recall | F1 | ROC AUC |
|---|---|---|---|---|
| TF-IDF + logistic regression | 0.757 | 0.583 | 0.659 | 0.863 |
| FinBERT (binary head) | 0.556 | 0.625 | 0.588 | 0.873 |
| DistilBERT (binary head) | 0.559 | 0.688 | 0.617 | 0.892 |

**Acceptance not met.** The target was F1 ≥ 0.90; the best is 0.659. The
differences between models are smaller than the fold variance, so no model is
clearly best. DistilBERT is the most stable across folds.

**Why:** 48 positives is too few, and the shared error — dated but historical
events — needs the filing date, which the model does not see.

**Recommendation:** expand the dataset (Phase 3 found candidates already on
disk), add filing context to the input, re-run at 150+ positives. Carry TF-IDF
and DistilBERT into Phase 4.

### Phase 3 — Investigate missing event categories ✅ COMPLETE

**Built:** `store.filing_documents()`; all corpus readers now scan 8-K
exhibits. Findings in [`missing-categories.md`](missing-categories.md).

**Findings:**

- **Root cause was a bug, not the corpus.** 24 earnings releases (8-K Item
  2.02, EX-99.1) were on disk, but the readers only opened the 8-K cover page.
  Fixed and tested.
- `guidance_raise`: present (META expense/tax outlook raises); the rubric does
  not say whether a raised *expense* outlook counts.
- `guidance_cut`: absent from these 24 releases; needs wider collection.
- `earnings_beat`: present only as "beat own guidance" (AMD, Intel, Microsoft);
  no release mentions consensus.
- `earnings_miss`: absent; companies do not state misses. Defer.

**Acceptance:** met — a written finding per class with corpus evidence.

**Open for the user:** two rubric decisions (`missing-categories.md` §5 step 2)
before the guidance and beat classes are labelled.

### Phase 4 — Hybrid extraction ✅ COMPLETE — decision: no hybrid

**Built:** `app/models/hybrid.py`, `tests/test_hybrid.py`, `make hybrid`.
Simulated offline from Phase 2 out-of-fold scores and stored DeepSeek answers;
no API calls. See [`hybrid-extraction.md`](hybrid-extraction.md).

**Result** (120 DeepSeek-labelled rows, 33 events; thresholds chosen on the
other 177 rows):

| configuration | LLM calls | precision | recall | false rejections |
|---|---|---|---|---|
| DeepSeek only | 120 | 0.825 | 1.000 | 0/33 |
| DistilBERT (0.05) → DeepSeek | 93 (−22%) | 0.868 | 1.000 | 0/33 [CI ≤ 0.10] |
| DistilBERT (0.15) → DeepSeek | 39 (−68%) | 0.903 | 0.848 | 5/33 |

**Decision: no hybrid.** Safe filtering saves only 22% of calls on a small
workload, by a 0.01 score margin chosen on 15 events. Bigger savings drop
15–33% of genuine events. The precision gain is two restructuring false
positives, which the prompt fix (`roadmap.md` step 1) targets more cheaply.
Revisit at 5,000+ candidates per run or 150+ labelled positives.

**Acceptance:** met — a documented decision with the cost delta (−22% calls,
about 3,300 input tokens per call) and the false-rejection rate.

### Phase 5 — Supervised multiclass classification

**Tasks**
1. Train a multiclass head once every class has ≥ 30 verified examples.
2. Compare four architectures: HF binary + DeepSeek, HF binary + HF multiclass,
   single-stage HF multiclass, DeepSeek-only.

**Acceptance:** a selection justified by measured performance, latency and cost.

**Effort:** 2 days.

### Phase 6 — Independent evaluation

**Strategy written:** [`test-set-strategy.md`](test-set-strategy.md).

**Tasks**
1. Collect 12 issuers across under-represented sectors (financials, industrials,
   energy, healthcare, telecoms, retail).
2. Draw a representative passage sample and a separate enriched challenge
   sample. Never combine their metrics.
3. Label with the frozen rubric `2026-11-29.1`.
4. Freeze model, thresholds and inference configuration.
5. Report end-to-end performance including per-stage errors.

**Acceptance:** a test-set number with a Wilson interval, on data never used for
selection, with zero overlap against the training pool verified by test.

**Effort:** half a day of human time, mostly labelling.

### Phase 7 — Financial event study

**Tasks**
1. Run the study on the validated extractor's output.
2. Preserve the existing statistical methodology exactly.
3. Report honestly, including "no effect".

**Acceptance:** a `results.md` entry with the same controls as the original
study.

**Effort:** 1 day.

---

## 11. Decisions

### Approved (2026-11-29)

| # | decision | outcome |
|---|---|---|
| 1 | Two-stage vs single multiclass | **two-stage** |
| 2 | Which models first | **FinBERT + DistilBERT** |
| 3 | Fresh test set | **yes**, from unused issuers |
| 4 | `events_precision` | **retain and re-label** |
| 5 | GPU | **CPU-compatible** |
| 6 | DeepSeek's role | **annotation assistant, benchmark, optional second stage** |
| 7 | Previous results | **preserved** |

### Still open

1. **The restructuring / management_change ambiguity.** One contradictory row
   is a genuine class question, not a label error: "we announced a restructuring
   plan to allow us to invest in key growth opportunities" was labelled
   `management_change` in one file and `restructuring` in another. The rubric
   does not say which wins. Needs a rubric decision.

2. **Where checkpoints live.** `models/` in the repo (git-ignored) or outside
   it? A 110 M-parameter checkpoint is ~440 MB.

3. **How to get a fresh test set.** Only NFLX and NKE are unused by any labelled
   file. Options in [`dataset-audit.md`](dataset-audit.md) §9. Recommendation:
   collect more filings.

4. **Whether to review all 178 pre-rubric labels or sample them.** Reviewing all
   is safest and slowest. Sampling 50 and finding no contradictions would be
   evidence the rest are fine.

---

## What this plan does not claim

- It does not claim a transformer will beat DeepSeek. DeepSeek scores 0.789
  precision on the test partition; a 66 M-parameter model trained on 296 rows
  may well score lower.
- It does not claim the event study will find anything. Better extraction does
  not imply market reaction.
- It does not claim the estimates in section 8 are accurate. They are
  order-of-magnitude guesses.

The honest framing: **this is an experiment to find out whether a small
supervised model can match a large prompted one on a small dataset.** The answer
may be no, and that is a publishable result.
