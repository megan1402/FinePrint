# Hugging Face roadmap

A plan for turning the LLM-only extractor into a fine-tuned Hugging Face
event extraction pipeline. DeepSeek serves as teacher (silver labels),
annotation assistant and benchmark.

**Status (2026-12-10): Phases 1–4 complete; Phases 5–10 replanned, not
started.** Phase 2 trained binary classifiers on 48 positives. The best overall
was TF-IDF (F1 0.659) and the best transformer DistilBERT (0.617); the 0.90
target was not met. Phase 3 traced the four empty classes to a corpus reader
that skipped 8-K exhibits, now fixed. Phase 4 decided against a hybrid filter,
so DeepSeek remains the **interim** extractor. Phases 5–10 now build a
DeepSeek-labelled silver dataset and train HF models against a replacement
gate (§10, "Revised plan"). Next: Phase 5, prepare the teacher.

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

**Best overall classifier:** TF-IDF + logistic regression (F1 0.659, precision
0.757), the only non-transformer. **Best HF transformer:** DistilBERT (F1
0.617, ROC AUC 0.892, the lowest fold variance, F1 ± 0.090). FinBERT is
behind on every pooled metric.

**Acceptance not met.** The target was F1 ≥ 0.90; the best is 0.659. The
differences between models are smaller than the fold variance, so neither
ranking is settled. On the 120 rows DeepSeek labelled with the current prompt,
all models were scored on identical rows: DeepSeek F1 0.904, TF-IDF 0.750,
DistilBERT 0.710, FinBERT 0.698.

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

**Interim, not final.** This settles DeepSeek's cost question only. Keeping
DeepSeek as the extractor holds until an HF pipeline passes the Phase 9 gate.
Under the revised plan the binary model becomes stage one of the HF pipeline,
not a filter in front of DeepSeek.

**Acceptance:** met — a documented decision with the cost delta (−22% calls,
about 3,300 input tokens per call) and the false-rejection rate.

### Revised plan for Phases 5–10 (2026-12-10)

**Objective.** A Hugging Face pipeline for financial event extraction. DeepSeek
is the **teacher** (silver labels), the **annotation assistant** (human
labelling is faster with its proposals), and the **benchmark** the HF models are
measured against. Keeping DeepSeek as the only extractor (Phase 4) is an interim
decision. It holds until an HF pipeline passes the replacement gate in Phase 9.

**Why a teacher.** Phase 2 showed the limit is data, not model size: 48
human-verified positives, about 10 per fold, and four classes with too few
examples to train (≤ 8 each) plus four with none. DeepSeek reaches F1 0.904 on
the current prompt, so it is good enough to label at scale if its errors are
measured.

**Rules for every remaining phase:**

1. **Identical evaluation sets.** DeepSeek and every HF model are scored on
   exactly the same rows, with the same gold labels, in the same table. A
   comparison on different rows is not reported as a comparison. (Phase 2's
   DeepSeek table already did this on 120 rows; Phase 5 extends it to all gold
   rows.)
2. **Gold is for evaluation; silver is for training only.** No metric is ever
   computed against silver labels. Where a passage has both, the gold label wins
   and the silver copy is dropped.
3. **No silver leakage into the test partition.** The fresh test issuers are
   reserved *before* any silver labelling. Silver is never drawn from a reserved
   issuer. A test asserts zero overlap of issuer, filing, canonical id and
   near-duplicate group between silver and test.
4. **No silver leakage across cross-validation folds.** Silver rows get the
   same grouping as gold (issuer, then near-duplicate group). A silver row from
   an issuer or group in the validation fold is excluded from that fold's
   training data. Silver is de-duplicated against gold (exact and near-duplicate)
   before folds are built. A test asserts no group straddles a fold's train and
   validation sides, with silver included.
5. **Report both winners.** Each comparison names the best overall classifier
   and the best HF transformer separately (Phase 2: TF-IDF and DistilBERT).

### Phase 5 — Prepare the teacher ✅ COMPLETE (flash provisional teacher; gold re-review shelved, 28 rows quarantined)

**Done (2026-12-10), no API calls made:**
- **Test issuers reserved first:** GS, BAC, HON, RTX, COP, SLB, PFE, MRK, TMUS,
  CMCSA, TGT, COST (`app/evaluation/reserved.py`). None is in the corpus or any
  labelled file. Both samplers drop them, and a test fails if a fixture contains
  one.
- **Rubric `2026-12-10.1`** in `docs/methodology.md` §1: guidance and earnings
  classes, tags, conflicting-change precedence, and the historical-restatement
  rule with covered periods per form. Annotations gain an optional `tags` field.
- **Prompt `2026-12-10.1`:** embeds only the rubric section, and adds form,
  filing date and period of report. Snapshot in
  `tests/fixtures/prompts/2026-12-10.1.md`.
- **Gold rows to re-review:** `make rubric-review-queue` flags 28 of 297
  (16 guidance or beat vocabulary, 7 possible historical restatements, 5 events
  with no filing metadata). `make review-rubric` writes `rubric_reviewed.jsonl`,
  which consolidation applies after `reviewed.jsonl`.
- **Gold evaluation runner:** `app/annotation/gold_eval.py` (`make gold-estimate`,
  `gold-run`, `gold-score`). One answer file and manifest per model and prompt
  version, API token usage recorded, per-class P/R/F1 and counts, and HF models
  scored on exactly the rows DeepSeek answered.

**Teacher runs (2026-12-10/11, prompt and rubric `2026-12-10.1`, temperature 0,
off-peak, approved budget USD 1.40). PROVISIONAL until the gold re-review.**

| model (served, fingerprint) | rows | event-vs-none P / R / F1 | typed macro-F1 | cost |
|---|---|---|---|---|
| `deepseek-flash` (`bc19ba97…`) | 297 | 0.673 / 0.688 / 0.680 | 0.726 | $0.122 measured |
| `deepseek-v4-pro` (`d400d062…`) | 297 | 0.689 / 0.646 / 0.667 | 0.699 | ~$0.80 (first 233 rows unrecorded, crash) |
| TF-IDF (Phase 2 OOF, same rows) | 297 | 0.757 / 0.583 / 0.659 | — | — |

- Both models are correct on 266 rows. They agree on 96% of rows
  (kappa 0.854), and neither ever picks the wrong event class: every error is
  event versus none.
- Of 42 rows where either model is wrong, 25 are shared errors. Most of them
  are disagreements between the gold labels and the new historical rule, not
  model mistakes:
  - Restated events before the covered period are labelled `none` by both
    models (e.g. ZT Systems or Cruise in a later 10-Q), but gold says event.
  - Events inside the covered period are labelled event by both models
    (VMware, Activision and Xilinx in the filing that covers them), but gold
    says `none`.
  - Gold is inconsistent: the ZT Systems acquisition is `none` in the 10-K that
    covers it, and an event in a later 10-Q.
- Only 6 of the 25 shared errors are in the 28-row re-review queue. The flagger
  misses fiscal-quarter phrases ("in the first quarter of fiscal 2026") and
  in-period events that gold calls `none`.
- Cost per row: flash about $0.0004, v4-pro about $0.0026. v4-pro averages
  about 1,135 output tokens per call (reasoning); flash's median is 232.
- Reports: `data/models/phase5/teacher_comparison.md`,
  `data/models/phase5/deepseek-*/report.md`. Answers, per-call usage and
  manifests are in `tests/fixtures/llm_gold_deepseek-*_2026-12-10.1.*`.
- Provisional recommendation: teacher = `deepseek-flash`. Its accuracy is no
  worse than v4-pro's, at about one-sixth the cost.

**Targeted gold review (no API calls, no label changed automatically):**
`make teacher-review-queue` writes `data/consolidated/teacher_review_queue.jsonl`,
77 rows. Each row shows the gold label, both models' answers with tags and
dates, the filing's dates and covered period, the stored context, and why it was
queued. Rows are ranked:
1. historical-rule conflicts that both models also miss (16);
2. other historical-rule conflicts (3);
3. other shared model errors (9);
4. disagreements between the models (10);
5. remaining rows from the 28-row rubric queue (19);
6. a seeded sample of 20 rows where both models agree with gold (10 events,
   10 `none`).

Review with `make review-teacher`, the existing CLI. Verdicts go to
`rubric_reviewed.jsonl`. Then `make teacher-rescore` applies them and re-scores
both models from their cached answers.

**Decision (2026-12-11):** `deepseek-flash` is the provisional teacher. The
user chose not to re-review gold further; the 77-row queue is shelved.
- **Quarantine:** `make quarantine` lists the 28 flagged rows in
  `data/consolidated/quarantine.jsonl`. Their human labels are unchanged;
  scoring leaves them out by default (`--include-quarantined` to keep them).
  - On the remaining 269 rows, event-vs-none F1 is 0.684 for Flash and 0.701
    for v4-pro (27 true positives each; 16 vs 14 false positives).
- **Known gold inconsistencies,** left in place: about 10 in-period
  acquisitions labelled `none`; restated events labelled as events; the ZT
  Systems acquisition labelled both ways; and passing acquisition mentions.
  - They depress measured precision and recall for teachers and students
    alike. Gold is therefore a development set only.

### Silver expansion, steps 1–2 (in progress, no API calls)
- **Collector:** now records 8-K item codes (new `items` column, migrated in
  place) and takes `--since`. `make collect-expansion` downloads:
  - 8-Ks since 2019 for all 105 issuers;
  - 10-K and 10-Q filings since 2021 for 64 new issuers across 11 sectors
    (`app/evaluation/expansion.py`; none reserved, enforced by test).
  - It needs `SEC_USER_AGENT` in `.env`: EDGAR returns 403 without a contact.
- **Pool:** `make silver-pool` (`app/evaluation/silver_pool.py`) samples:
  - 40% random passages, at most 3 per document;
  - 60% targeted passages, by 8-K item (2.01, 5.02, 2.05, 1.01, 2.02,
    7.01/8.01) and by legal, restructuring and guidance keywords.
  - Issuers are drawn round-robin. Reserved issuers, the 215 filings that
    supplied gold rows, and gold text are all excluded.
  - Strata decide only what is sampled; the teacher labels blind.
- **Collection result (2026-12-11, 63 min at 8 req/s):**
  - 10,660 filings downloaded; 3 transient 502/504 failures (NKE, GILD, CVS);
    data/ is 8.8 GiB.
  - EA and WBD are no longer in EDGAR's ticker map (taken private / sold in
    2026), so 62 new issuers were collected. Communication remains thin.
  - Banks such as MS list few 8-Ks: EDGAR's submissions "recent" list holds
    only about the last 1,000 filings.
- **Pool v1** (`data/silver/pool_v1.jsonl`, 26 min, 15,720 documents read):
  - 1,000 passages from 103 issuers; largest issuer share 2.5%; no reserved
    issuers; no gold filings.
  - Strata: random 400, kw_legal 96, 2.01 acquisitions 84, 5.02 officers 72,
    guidance 72, restructuring 72, 2.02 results 60, 2.05 exit costs 48,
    1.01 agreements 48, 7.01/8.01 news 48.
  - Scarce strata (available): 2.01 = 127, 2.05 = 155. They cap a larger pool.
  - Forms: 875 8-K, 77 10-Q, 48 10-K. Years 2019–2026 (62 to 209 per year).
  - Median passage 203 chars (gold 173).
  - Keyword strata are noisy (e.g. "economic outlook" in a credit-loss line);
    the teacher labels them blind, so this costs only money.
- **Measured flash cost** (`app.annotation.silver_estimate`, from the gold
  run: 1.23 calls per row, ~3.4k cached + 0.56k uncached input, 0.4k output
  tokens per call): 1,000 passages $0.44 off-peak ($0.87 peak); 5,000
  passages $2.18 ($4.37).

### Silver labelling, step 3 (done 2026-12-13, $1.29)
- **Tooling:** `app/annotation/silver_label.py` (`make silver-label`,
  `silver-audit`, `silver-summary`). `annotate_batch` takes `--workers`
  (concurrent calls; one writer); `RunGuard` is thread-safe and reserves budget
  for every call in flight. Labels go to `data/silver/labels/`, never gold.
- **Flash on pool_v1:** 1,000/1,000 labelled, 0 failures, 1,008 calls, $0.369,
  10 minutes at 4 workers (fingerprint bc19ba97…, same as the gold run).
  - Labels: none 844, skip 31, management_change 36, restructuring 23,
    guidance_raise 21, divestiture 17, acquisition 17, legal_or_regulatory 8,
    earnings_beat 2, guidance_cut 1 (125 events, 12.5%).
- **v4-pro audit** (`audit_ids_v1.json`: every passage in a class with < 30
  Flash labels = 89, plus a seeded random 100): all 189 done, $0.925, 218
  calls (fingerprint d400d062…).
  - First run (4,096-token cap) stopped at the budget after 135: v4-pro wrote
    ~2,000 output tokens a call here (1,135 on gold) and 28 calls hit the cap.
    The rest ran at 8,192 tokens: 54/54, 0 failures, $0.203.
  - Agreement 91.0% (172/189). Of Flash's 95 events, v4-pro gives the same
    class to 84. By Flash class: none 88/91, restructuring 20/23,
    guidance_raise 17/21, acquisition 16/17, divestiture 17/17, legal 5/8,
    management_change 6/6, earnings_beat 2/2, guidance_cut 1/1, skip 0/3.
  - Main disagreements: Flash event -> v4-pro none (guidance_raise 3, legal 3,
    restructuring 2). The 17 disagreements are left out of training.
  - Total step 3 spend: $1.29 (approved $1.10 + $0.35).


**Tasks**
1. Settle the rubric definitions (§11, "Proposed rubric definitions"), version
   the rubric, and re-render the prompt.
2. Fix the restructuring false positives in the prompt (`roadmap.md` step 1).
   A student trained on silver labels inherits the teacher's systematic errors.
3. Run DeepSeek with the fixed prompt on **all** 297 gold rows (today only 120
   have current-prompt answers), so every later comparison is on identical rows.
4. Reserve the fresh test issuers (Phase 9) and record them in a tracked file
   that the silver sampler reads.

**Acceptance:** teacher precision and recall on all gold rows, per class, with
Wilson intervals. Test issuers reserved and enforced by test.

### Phase 6 — Silver dataset and first students ✅ COMPLETE (2026-12-14)

**Done:** corpus widened (10,660 filings, 103 issuers); pool_v1 of 1,000
passages; Flash labels on all, v4-pro audit of 189 ($1.29 total); binary
students trained on gold, silver and both. Snapshot of the gitignored data:
`data/snapshots/2026-12-13-step3.tar.gz` (+ `.sha256`).

**Silver audit** (`make silver-quality`,
report `data/silver/labels/audit_report.md`):
- Flash vs v4-pro agreement 172/189 = 0.91 [0.86, 0.94]. Weakest classes:
  legal 5/8, guidance_raise 17/21, restructuring 20/23.
- Flash's `requires_review` flag predicts disagreement: agreement 10/22 = 0.45
  where set, 162/167 = 0.97 elsewhere. It is the usable confidence signal
  (the annotation's `label` field is a class index, not a score).
- Miss rate: 3 of 91 random Flash `none` rows are events for v4-pro (0.033
  [0.011, 0.093]): about 25 hidden events (CI 8–70) in the 753 unaudited
  `none` rows, against 114 training events.

**Student comparison** (`make compare-silver DEVICE=mps`; report
`data/models/phase6/report.md`; `make student-errors` writes `errors.md`). 269 eligible gold rows
(36 events: acquisition 26, legal 5, restructuring 4, divestiture 1), 4
issuer-grouped folds; per fold, silver rows sharing an issuer, filing or
near-duplicate text with the evaluation rows are dropped (73–103 per fold,
all by issuer). Leakage check empty. Threshold 0.5, one seed.

| model | gold F1 / AP | silver F1 / AP | combined F1 / AP |
|---|---|---|---|
| TF-IDF | **0.605** / 0.562 | 0.462 / 0.431 | 0.581 / 0.545 |
| DistilBERT | 0.543 / 0.550 | 0.549 / **0.647** | **0.612** / 0.514 |
| FinBERT | 0.533 / 0.506 | 0.582 / 0.608 | 0.600 / 0.536 |
| DeepSeek-flash (same rows) | 0.684 (P 0.628, R 0.750) | | |
| DeepSeek-v4-pro (same rows) | 0.701 (P 0.659, R 0.750) | | |

- Silver helps the transformers: DistilBERT combined vs gold ΔF1 +0.068
  [+0.007, +0.135] (paired group bootstrap, P(Δ ≤ 0) = 0.015); FinBERT
  +0.067 [−0.054, +0.208]. It does not help TF-IDF (−0.024).
- Silver-only transformers rank best (AP 0.647, 0.608) and reach recall
  0.86–0.89, but at precision 0.40–0.43: they over-call relative to the human
  rubric.
- Best student (DistilBERT combined) is 0.072 F1 below Flash.

**Bottleneck diagnosis**
1. **Task inputs / methodology (primary).** 17 of the best student's 23 false
   positives cite a year before the filing year. Against the rubric's covered
   period (Phase 7 re-count, `phase7.before_period`), 11 are historical: 9
   with every date before the period, 2 partly before. The other 6 that cite
   an earlier year fall inside a fiscal year that spans two calendar years.
   The rubric labels historical restatements `none` by comparing the event
   date with the filing's **period of report**, which DeepSeek's prompt
   carries and the students' input does not.
2. **Label quality (secondary, sets the ceiling).** Of the 7 rows every
   student gets wrong, 4 are gold errors under the rubric (ZT Systems and
   VMware in-period acquisitions labelled `none`; a Q3 10-Q Alphawave
   restatement and a META boilerplate row labelled events). The other 3 (Hess,
   Wiz, the FY2026 10-K Alphawave) are labelled correctly: those are student
   errors. See the Phase 7 gold review. The teacher itself scores only 0.684 F1 against human gold, which
   bounds what silver can teach under the current rubric reading.
3. **Quantity (tertiary).** More silver helped the transformers by +0.07, but
   silver-only does not beat combined, and the gain comes with precision loss.
4. **Architecture (not the bottleneck).** DistilBERT ≈ FinBERT within noise;
   domain pre-training gave nothing.
5. **Measurement.** 36 evaluation events in 4 classes: 95% intervals on ΔF1
   are about ±0.1. Differences under ~0.07 cannot be resolved on gold; the
   test set (Phase 9) is needed for the gate, not just for independence.

**Artifacts:** fold file, out-of-fold predictions, fits cache and metrics in
`data/models/phase6/`; final models trained on all eligible rows in
`models/phase6/<gold|silver|combined>/<tfidf|distilbert|finbert>` (2.0 GB,
each with `provenance.json`: rows, events, label sources, data hashes).

### Phase 7 — Close the gap to DeepSeek (binary) ✅ COMPLETE (2026-12-15) — candidate: 7.4 × 3 seeds + historical rule

**Runner:** `make phase7 EXP=... [LABELS=corrected] DEVICE=mps`
(`backend/app/models/phase7.py`); report `make phase7-report` →
`data/models/phase7/<original|corrected>/report.md`. Each experiment writes
`config.json` (data hashes, corrections hash, spec, training config),
`run.json`, `metrics.json`, `oof.jsonl` and `probe.json`. Folds are built
from the original labels and checked against `5eab9c0f78c30140`, so a label
correction never moves a row. The baseline reuses Phase 6's cached fits
exactly (F1 0.612 reproduced). Metadata runs use `max_length` 160 = the
passage's 128 + 32 for the prefix (at most 25 tokens), so the passage keeps
Phase 6's budget. The test pools in `data/test/` are not read by any of this.

**Gold review (7 rows every student gets wrong; 4 corrections approved 2026-12-14).**
`data/consolidated/gold_corrections.jsonl` records each row's original label,
proposed label, rubric rule and evidence. All 7 are `approved` (4 change a
label, 3 confirm it). Only approved rows apply,
on load, under `--labels corrected`; `dataset.jsonl` is never edited.

| row | filing | gold | proposed | rule |
|---|---|---|---|---|
| AMD ZT Systems closed 2025-03-31 | 10-K, FY to 2025-12-27 | none | **acquisition** | in-period |
| AVGO VMware closed 2023-11-22 | 10-K, FY to 2024-11-03 | none | **acquisition** | in-period |
| QCOM Alphawave, fiscal Q1 2026 (+$88M) | 10-Q, Q3 to 2026-06-28 | acquisition | **none** | historical restatement |
| META "Critical Accounting Estimates" boilerplate | 10-Q | acquisition | **none** | no event in passage |
| CVX Hess closed July 2025 | 10-Q, Q2 to 2026-06-30 | none | keep | historical |
| GOOGL Wiz "expected to close in 2026" | 10-K | none | keep | unclosed transaction |
| QCOM Alphawave, fiscal Q1 2026 (+$235M) | 10-K, FY to 2026-09-27 | acquisition | keep | in-period descriptive mention |

The event count stays 36. Not reviewed here: 19 rows in
`teacher_review_queue.jsonl` carry a `historical_conflict_*` reason (the same
kind of disagreement); they are candidates for a later pass.

**Results so far (original gold labels; report `data/models/phase7/original/report.md`):**

| experiment | P | R | F1 | AP | FP | FP with all dates before period (of 25 such `none` rows) | probe Δ (in-period − past) |
|---|---|---|---|---|---|---|---|
| baseline (Phase 6 DistilBERT combined) | 0.531 | 0.722 | 0.612 | 0.514 | 23 | 9 | — |
| 7.1 metadata prefix | 0.553 | 0.722 | 0.627 | 0.506 | 21 | 7 | +0.001 |
| 7.1b + computed date relation | 0.568 | 0.694 | 0.625 | 0.531 | 19 | 7 | +0.061 (92% higher, 6 flips) |
| **baseline + historical rule** | 0.650 | 0.722 | **0.684** | 0.578 | 14 | 0 | — |
| 7.1b + historical rule | 0.676 | 0.694 | 0.685 | 0.574 | 12 | 0 | — |
| DeepSeek-flash (same rows) | 0.628 | 0.750 | 0.684 | — | 16 | — | — |

- **7.1 fails its criteria.** ΔF1 +0.015 [−0.040, +0.072], P(Δ ≤ 0) 0.33;
  historical FPs fall 22% (9 → 7), not 50%.
- **The model is not learning temporal relevance from raw dates.** Moving a
  passage's fabricated filing facts from in-period to three years later
  changes its mean score by +0.001 and flips no decision. Dates tokenize as
  `202 ##6 - 08 - 06`, and comparing them is not learned from about 130
  historical rows.
- The signal is there: every gold row whose dates all precede the covered
  period is `none` (25/25), as are 107 of 111 such silver rows. So **7.1b**
  gives the model the comparison directly: the prefix adds
  `dates <before period | partly before | in period | no date | no filing facts>`,
  computed from the text and filing facts (never from a label, so it is also
  available at inference). Limitation: the date parser misses fiscal-quarter
  phrases such as "in the first quarter of fiscal 2026".
- **7.1b: the model now reads the relation, but too weakly.** Probe Δ
  +0.061, in-period copy higher for 92% of rows, 6 decisions flip; the mean
  score on historical `none` rows falls 0.35 → 0.25. F1 is unchanged
  (+0.013 [−0.059, +0.084]) because the clearest cases (Hess, CA, Brocade,
  BodyArmor: "completed the acquisition") still score 0.88–0.98. Event
  vocabulary outweighs one date token.
- **7.1c: the rubric's historical rule as a fixed post-processing step**
  (`phase7.historical_override`): if every date in the passage precedes the
  covered period, the answer is `none`. It is the rubric's own rule ("however
  precisely it is dated"), computed from text and filing facts only, and
  needs no training. On the baseline's out-of-fold predictions: **F1 0.612 →
  0.684 (+0.072 [+0.026, +0.136], P(Δ ≤ 0) = 0.0005)**, precision 0.531 →
  0.650, recall unchanged, equal to DeepSeek-flash's 0.684. It overrides 9
  rows, all `none` in gold. On silver, 4 of the 111 rows it fires on are
  Flash events, so it is about 96% right there.
  With the rule in place, metadata adds nothing (+0.000 / +0.001).
- **Answer to "is the model learning temporal relevance?"** No, not from raw
  dates. Only slightly from an explicit relation token. The reliable fix is
  structural: the rule handles the date comparison and the model handles
  whether an event is described. All later experiments report the rule
  operating point, and the selection uses it.
- Caveat: the diagnosis that led to the rule came from these same gold rows,
  so the +0.072 is somewhat optimistic. The rule was not tuned (no threshold,
  no parameters), and the test set will check it. The parser's misses
  (fiscal-quarter phrases, undated restatements) are what remain.

**Sequence on corrected labels** (`make phase7-sequence DEVICE=mps`,
resumable, about 10 hours; log `data/models/phase7/sequence_corrected.log`).
Every choice is pre-registered as "highest pooled F1 on the gold OOF rows,
ties to the simpler setup" (`phase7 best`):
1. baseline, 7.1 and 7.1b retrained on corrected gold;
2. 7.2, 7.3 and 7.4, **each alone** on top of the best of baseline, 7.1 and
   7.1b (ties to the simpler), so each contribution is measured against the
   same base. Since 7.1c, "F1" in every selection means F1 **with the
   historical rule** (the deployed decision). This change was made before any
   corrected-label result existed;
3. 7.5: F1 threshold from inner CV on the best of step 2;
4. 7.6: seeds 1 and 2 of whichever of step 3 or its base is better.
Selection uses the same gold rows the results are reported on. That is mild
optimism, and it is why Phase 9's untouched test set makes the gate decision.

**Results on corrected gold** (`data/models/phase7/corrected/report.md`; F1 with
the historical rule; DeepSeek-flash on the same corrected rows: P 0.674 / R
0.806 / **F1 0.734**):

| experiment | P | R | F1 | AP | ΔF1 vs baseline [95% CI] |
|---|---|---|---|---|---|
| baseline (seed 20261129) | 0.725 | 0.806 | 0.763 | 0.705 | — |
| 7.1 metadata | 0.707 | 0.806 | 0.753 | 0.672 | −0.010 [−0.077, +0.054] |
| 7.1b date relation | 0.711 | 0.750 | 0.730 | 0.679 | −0.033 [−0.125, +0.050] |
| 7.2 confident silver | 0.674 | 0.806 | 0.734 | 0.711 | −0.029 [−0.095, +0.025] |
| 7.3 gold ×3 | 0.667 | 0.667 | 0.667 | 0.660 | −0.097 [−0.195, −0.014] |
| 7.4 silver → gold | 0.737 | 0.778 | 0.757 | **0.768** | −0.006 [−0.055, +0.044] |
| 7.5 inner-CV F1 threshold | 0.659 | 0.806 | 0.725 | 0.705 | −0.038 [−0.085, 0.000] |
| 7.6 baseline seed 1 | 0.545 | 0.833 | 0.659 | 0.732 | −0.104 |
| 7.6 baseline seed 2 | 0.527 | 0.806 | 0.637 | 0.736 | −0.126 |
| **baseline, 3-seed mean score** | 0.600 | 0.833 | **0.698** | **0.743** | (no selection) |

**Phase 7 conclusions**
1. **Seed variance dominates every single-run comparison.** The same
   configuration scores F1 0.637–0.763 across three seeds (sd 0.067). The
   selected baseline was the luckiest seed, a winner's curse from picking the
   best single run. No experiment in 7.1–7.5 differs from the baseline by more
   than that spread, so **none has a demonstrated effect**. The bootstrap
   intervals above cover sampling noise only, not seed noise.
2. **What is stable is ranking.** AP is 0.705–0.736 across seeds, while
   precision at 0.5 swings 0.53–0.73 at the same recall. The instability is in
   where scores sit relative to 0.5 (calibration), not in what the model
   learned. Averaging the three seeds' scores (no selection) gives F1 0.698
   and AP 0.743.
3. **The historical rule is the one robust gain:** +0.07 F1 on every
   configuration and seed, deterministic, from the rubric.
4. **Gold ×3 hurts** (recall 0.667, CI excludes 0). Over-weighting about 200
   gold rows overfits. Dropped.
5. **Inner-CV threshold (7.5) does not help:** it picks lower thresholds and
   adds false positives. Fixed 0.5 stays.
6. **Sequential silver → gold (7.4) has the best AP (0.768)**, the most
   seed-stable metric, but on one seed. It is the only candidate worth
   multi-seed confirmation (done in 7.7 below: adopted).
7. **Temporal relevance:** confirmed again on corrected labels. The model
   ignores raw dates (probe Δ 0.000) and reads the relation token weakly
   (+0.042, 5 flips). The rule does the work.

**Status vs acceptance before 7.7** (within 0.05 of Flash = F1 ≥ 0.684 here, recall ≥
0.75): the 3-seed ensemble (0.698 / 0.833) and the 3-seed mean (0.687) pass
narrowly. Individual seeds do not reliably pass. Gap to Flash: about 0.04 F1.

**7.7 — 7.4 seed confirmation and the final candidate (2026-12-15).** 7.4
re-run with seeds 1 and 2 (same folds, corrected labels, historical rule).
Report: `data/models/phase7/corrected/stability.md` (`make phase7-stability`,
cached predictions only).

| family | seed F1 (20261129 / 1 / 2) | mean F1 ± sd | mean P | mean R | mean AP ± sd | ensemble P / R / F1 | ens. AP | ens. ECE |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.763 / 0.659 / 0.637 | 0.687 ± 0.067 | 0.599 | 0.815 | 0.724 ± 0.017 | 0.600 / 0.833 / 0.698 | 0.743 | 0.127 |
| **7.4 silver → gold** | 0.757 / 0.716 / 0.684 | **0.719 ± 0.036** | 0.677 | 0.769 | 0.725 ± 0.037 | **0.744 / 0.806 / 0.773** | 0.751 | **0.073** |
| DeepSeek-flash | | | | | | 0.674 / 0.806 / 0.734 | | |

Ensemble vs ensemble (paired group bootstrap): ΔF1 +0.076 [−0.002, +0.161],
P(Δ ≤ 0) = 0.026; ΔAP +0.008 [−0.059, +0.062].

**Findings**
1. **Seed instability is mainly calibration.** Baseline seeds rank equally
   well (ROC AUC 0.946–0.950, 25–27 events in the top 36) but differ in ECE
   (0.093–0.147), rows flagged at 0.5 (40 vs 55) and oracle threshold (0.45 vs
   0.95); 38 of 42 decision disagreements are gold `none` rows pushed over
   0.5. 7.4 is better calibrated on every seed (ECE 0.067–0.084, oracle
   thresholds 0.55–0.85) and its spread halves (sd 0.036). Its remaining
   variation is partly ability: seed 2's ROC AUC is 0.933.
2. **A calibrated single model does not match the ensemble.** Training-fold
   calibration (Platt, isotonic, F1 threshold, prevalence, fitted on inner
   out-of-fold scores of each outer training fold) was possible only for the
   baseline seed with cached inner fits: best F1 0.757 (Platt, gold + silver
   inner rows), not above its own 0.763 at 0.5. The seeds that need
   calibration have no inner fits (≈ 3 hours to make); not run, since 7.4
   already reduces the calibration error that motivated it and the ensemble
   (0.773) is above every single-model number. A single 7.4 model at 0.5
   averages 0.719 ± 0.036, and which seed you get is luck.
3. **Pre-registered criterion not met, adopted anyway, with reasons.** The
   rule was "adopt 7.4 if its 3-seed mean beats the baseline's by more than
   1 sd": +0.032 vs 0.067. 7.4 is still chosen because the deployed object is
   the ensemble, and both ensembles cost the same to run (same architecture,
   size, inference path; sequential training only changes training). At equal
   cost 7.4 is better or equal on every measure: mean F1, sd, ensemble F1
   (P = 0.026, CI touching 0), AP, ECE. The evidence is suggestive, not
   conclusive; Phase 9 decides.

**Inference cost** (`make candidate-benchmark`, 256 silver passages, 8 GB
M1, the Mac under memory pressure from other work; batch 1 latency, batch
16 throughput):

| members | device | load s | latency p50 / p90 ms | passages/s | peak RSS MB | weights MB |
|---|---|---|---|---|---|---|
| 1 | CPU | 5.8 | 182 / 251 | 5.7 | 866 | 268 |
| 3 | CPU | 5.5 | 563 / 756 | 1.4 | 1,086 | 803 |
| 1 | MPS | 6.1 | 31 / 40 | 34.6 | 430 | 268 |
| 3 | MPS | 7.8 | 117 / 149 | 11.5 | 408 | 803 |

The ensemble costs about 3–4× the compute and 3× the disk; memory grows only
~25% on CPU. Even on CPU, 1.4 passages/s is enough for a filing pipeline
(≈ 5,000 passages an hour) and far cheaper than an API call.

**Final candidate (frozen for Phase 9):** `models/phase7/candidate/`
(`make candidate`, ≈ 50 min on MPS). Three DistilBERT members (seeds
20261129, 1, 2), each trained on 955 agreed silver rows, then on all 269
corrected gold rows (2 epochs, LR 1e-5); mean event probability, threshold
0.5, then the historical rule. `manifest.json` records the spec, members,
rule, training rows (1,224; 150 events), provenance, the CV estimate (F1
0.773) and `test_sets_used: false`. `candidate predict` refuses `data/test/`
without `--phase9`. Fallback if efficiency matters more than stability: a
single member (seed 20261129), at the cost of seed luck.

**Phase 7 acceptance:** met on CV. Ensemble F1 0.773 vs Flash 0.734 on the
same 269 rows (+0.039 above Flash), recall 0.806 ≥ 0.75.
Recall is still short of the Phase 9 gate's 0.90; that gate is decided on the
test set only.

**Next: Phase 9.** Blind human labelling of `data/test/` (≈ 3–4 hours,
432 passages), then the frozen candidate and DeepSeek-flash (≈ $0.20, needs
approval) on identical rows.

**Temporal probe.** For metadata runs, each of the 112 dated evaluation rows
is also scored by the same fold model under fabricated filing facts: once
with its latest date inside the covered period, once three years later. Only
scored, never trained on. If the model uses the metadata, the in-period copy
scores higher.

Every experiment reuses Phase 6's folds (`5eab9c0f78c30140`), leakage guard,
evaluation rows and bootstrap; no API calls; DistilBERT first (fastest and
best), FinBERT only for the winning setup. Each transformer regime takes 1–2.5
hours on the 8 GB M1, so they run one at a time, cheapest first.

| # | experiment | change | success criterion (vs DistilBERT combined, 0.612) |
|---|---|---|---|
| 7.1 | **Filing-metadata input** | prefix `<form> filed <date> period <period of report> <section> \| ` (the facts DeepSeek's prompt gets; gold from the filing index, silver from the pool; 48 gold rows without facts get `unknown`) | FPs with every date before the covered period fall by ≥ 50% (baseline 9 of 25 such `none` rows); ΔF1 ≥ +0.03 with P(Δ ≤ 0) < 0.2; probe in-period > past |
| 7.2 | **Confidence-filtered silver** | drop Flash `requires_review` rows (42); variant: keep only audited-agree events + all `none` | precision ≥ +0.03 at equal recall |
| 7.3 | **Gold-weighted** | gold rows ×3 (oversampled) in combined | ΔF1 ≥ +0.02; report whether it matters |
| 7.4 | **Sequential** | fine-tune on silver (stage 1, per fold), then on the fold's gold (stage 2, 2 epochs, LR 1e-5) | ΔF1 ≥ +0.02 over 7.1–7.3's best |
| 7.5 | **Threshold from inner CV** | F1-maximising threshold from grouped inner CV on each training fold only (`nested_threshold(metric="f1")`) | turns the silver models' AP into F1 |
| 7.6 | **Seed variance** | best setup × 3 seeds | reported std; decisions need Δ > 2 std |

Order: 7.1 (largest expected effect, addresses the diagnosed cause) → 7.5
(TF-IDF and cached scores first, nearly free) → 7.2 → 7.3 → 7.4 → 7.6.
Architecture (RoBERTa-base, DeBERTa-v3) only if 7.1–7.5 stall below the
target; memory on the 8 GB M1 is the constraint.

**Phase 7 acceptance:** binary F1 within 0.05 of DeepSeek-flash on the 269
gold rows (≥ 0.634) with recall ≥ 0.75, chosen without touching the test set.
**More silver** only if 7.1–7.3 leave F1 rising with data (learning curve
250/500/955) and a paid-batch estimate is approved.

### Phase 8 — Event type classification

**Tasks**
1. Train only classes with ≥ 30 combined examples, at least 10 of them gold.
   Classes below this stay out and are reported as out of scope, not as zero.
2. Handle class imbalance: class-weighted loss, a threshold per class, and
   macro-F1 plus per-class precision and recall. Accuracy is not a headline.
3. Compare a two-stage pipeline (Phase 7 binary, then type) against a single
   model that predicts the type directly. The single model becomes viable with
   silver data.
4. DeepSeek's typed answers on the same rows are the benchmark.

**Acceptance:** per-class precision and recall on gold, next to DeepSeek's,
and a chosen architecture.

### Phase 9 — Independent evaluation and the replacement gate ✅ RUN (2026-12-16) — gate FAIL on recall only; candidate ≥ Flash on F1

**Result (2026-12-16).** Report: `data/test/phase9/report.md`
(`make phase9-predict`, `phase9-teacher` [$0.15], `phase9-queue`,
`phase9-review`, `phase9-score`; module `app/evaluation/phase9.py`).
Labelling by **discrepancy adjudication** instead of a full pass: where the
frozen candidate and Flash agree (event vs none) that answer is the
reference; the 39 of 432 passages where they disagree were labelled by the
user, blind to both answers (0 skipped). Bias: rows both systems get wrong
the same way are never seen, so absolute recall is optimistic for both; the
comparison between them is the reliable part.

| pool | system | events | P [95% CI] | R [95% CI] | F1 |
|---|---|---|---|---|---|
| representative (300) | **candidate** | 14 | 1.000 [0.74, 1.00] | 0.786 [0.52, 0.92] | **0.880** |
| representative (300) | Flash | 14 | 1.000 [0.72, 1.00] | 0.714 [0.45, 0.88] | 0.833 |
| challenge (132) | candidate | 23 | 1.000 [0.78, 1.00] | 0.609 [0.41, 0.78] | 0.757 |
| challenge (132) | Flash | 23 | 0.950 [0.76, 0.99] | 0.826 [0.63, 0.93] | **0.884** |

- **Gate:** F1 within 0.05 of Flash — yes (+0.047 above it); recall ≥ 0.90 —
  no (0.786). **FAIL on recall**, which Flash fails too (0.714). With 14
  representative events the intervals are wide.
- On ordinary filings the local model matches or beats Flash with no false
  alarms. On the challenge pool it misses rarer kinds Flash catches
  (guidance raise 3, restructuring 2, acquisition 2, guidance cut 1, legal 1);
  Flash's misses were mostly management changes (3) on the representative
  pool.
- Decision for the user: the recall ≥ 0.90 bar was set before knowing the
  teacher itself scores ~0.71–0.83; a gate relative to Flash ("F1 and recall
  no worse than Flash − 0.05") would pass on the representative pool and
  fail on the challenge pool (recall −0.22).


**Strategy written:** [`test-set-strategy.md`](test-set-strategy.md).

**Prepared 2026-12-14 (unlabelled):** the 12 reserved issuers' filings are
collected (`make collect-reserved`: 1,224 filings, 8-Ks since 2019, 10-K/Q
since 2021; BAC 15 and GS 25 are thin, EDGAR's listing limit).
`make test-pool` (`app/evaluation/test_pool.py`) wrote two disjoint, blind
files from reserved issuers only, excluding every gold and silver row:
- `data/test/representative_v1.jsonl`: 300 random passages, 12 issuers,
  largest share 8.3%. Expect ~4% events (the silver random stratum's rate),
  i.e. ~12 events: enough for precision and false-alarm rate, not for a
  recall ≥ 0.90 claim on its own.
- `data/test/challenge_v1.jsonl`: 132 targeted passages (quota 150) over 13
  strata aimed at all nine classes (`CLASS_STRATA`). Short of candidates:
  completed 2.01 acquisitions 1, guidance-cut wording 8, 2.05 exit costs 11.
  `guidance_cut` and `earnings_miss` may still be absent after labelling.
- **Remaining:** blind human labelling with the frozen rubric (≈ 3–4 hours
  for 432 passages); then DeepSeek-flash on the same rows (≈ $0.20, needs
  approval). Phase 7 has frozen its candidate (`models/phase7/candidate/`,
  2026-12-15) without touching the test set, so labelling can start.

**Tasks**
1. Collect the reserved issuers: 12 across under-represented sectors
   (financials, industrials, energy, healthcare, telecoms, retail). Label a fresh
   test set from them with the frozen rubric (the Phase 5 version): a
   representative sample and a separate enriched challenge sample. Their metrics
   are never combined.
2. Freeze the HF pipeline (model, thresholds, inference config).
3. Score the frozen HF pipeline and DeepSeek on **identical** test rows.
4. Report end to end, with per-stage errors.

**Provisional replacement gate:** on the representative test sample, the HF
pipeline's F1 is within 0.05 of DeepSeek's **and** its recall is ≥ 0.90.

**Acceptance:** the gate decided with Wilson intervals, on data never used for
training or selection. Zero overlap with the gold and silver training pool is
verified by test. If it passes, the HF pipeline becomes the extractor and
DeepSeek stays the benchmark. If it fails, DeepSeek stays the interim
extractor, and the learning curve says whether more silver could close the gap.

### Phase 10 — Financial event study

**Tasks**
1. Run the study on the extractor chosen in Phase 9, with DeepSeek's output as
   a comparison run.
2. Preserve the existing statistical methodology exactly.
3. Report honestly, including "no effect".

**Acceptance:** a `results.md` entry with the same controls as the original
study.

### Stretch — Structured attribute extraction

Extract event attributes (event date, counterparty, amount, guidance metric
and period) as span extraction or token classification. Silver spans come from
DeepSeek's stored `evidence` and `event_date`. Starts only after Phase 9 passes.
Evaluated on gold spans with exact and partial match.

### Superseded

The earlier Phase 5 (multiclass at 30 verified examples per class), Phase 6
(independent evaluation) and Phase 7 (event study) are folded into Phases 8, 9
and 10 above. Their acceptance criteria are kept, and stricter where noted.
The "HF binary + DeepSeek" architecture that the old Phase 5 compared was
settled by Phase 4.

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

### Approved (2026-12-10)

| # | decision | outcome |
|---|---|---|
| 8 | Project objective | **Fine-tuned HF pipeline**; DeepSeek is teacher, annotation assistant and benchmark |
| 9 | DeepSeek as sole extractor | **interim**, until an HF pipeline passes the Phase 9 gate |
| 10 | Replacement gate (provisional) | **F1 within 0.05 of DeepSeek, and recall ≥ 0.90**, on identical fresh test rows |
| 11 | Silver set size | **1,000 passages is a first milestone**, extended by the learning curve and per-class counts |
| 12 | Silver audit | **covers negatives**: predicted `none` passages are audited for missed events |
| 13 | Attribute extraction | **stretch goal**, after Phase 9 |

### Proposed rubric definitions (not applied)

Proposed for rubric version `2026-12-xx.1`. **Not yet applied:**
`docs/methodology.md` is unchanged, and so is the prompt's rubric hash. On
approval, they go into the methodology rubric and the stored labels in these
classes are re-checked.

**Shared terms**

- *Guidance*: a forward-looking figure the **issuer itself** publishes (a point
  or a range) for a period that has not ended. Analyst estimates are never
  guidance.
- *Revenue or earnings guidance*: guidance for revenue or net sales, gross or
  operating margin, operating income, net income, EBITDA, or earnings per
  share, GAAP or non-GAAP.
- *Expense guidance*: guidance for operating expenses, cost of revenue, capital
  expenditure, tax rate, interest expense, or share count.
- *Direction* of a range is judged by its **midpoint**. A widened range with an
  unchanged midpoint has no direction.

**`guidance_raise`**: the issuer states that it has increased its own
previously published *revenue or earnings guidance* for a period not yet ended.
- Requires an explicit comparison with the earlier figure (*"raising"*, *"up
  from our prior outlook of …"*, *"now expects … compared with …"*), or both
  figures in the passage.
- Raising only the low end counts (the midpoint rises).
- **Not** `guidance_raise`: first guidance for a new period (issuance, `none`);
  reaffirmed guidance (`none`); actual results; a change to *expense guidance*
  (see below); analyst figures; hypotheticals and risk factors.

**`guidance_cut`**: the mirror image. The issuer states that it has decreased
its own previously published *revenue or earnings guidance*, or **withdrawn or
suspended** it (sub-decision A).

**Expense guidance changes**: a raised or lowered *expense guidance* figure,
e.g. META's *"We are raising our expense outlook to incorporate the $9.9
billion charge"*. Proposed: **label `none`, tagged `expense_guidance` in the
review notes.** It is not merged into `guidance_raise` or `guidance_cut`, because
a higher expense outlook is not good news, and the direction of the figure is
not the direction of the news. It becomes its own class only if it reaches the
Phase 8 minimum (sub-decision B).

**`earnings_beat`**: the issuer states that reported results for a **completed**
period came in **above its own previously published guidance** (above the
range, at or above the high end, or *"exceeded our guidance/outlook"*).
- The comparison must name the issuer's guidance, in the passage or in context
  the passage clearly refers to.
- *"Exceeded expectations"* with no referent is `none` (sub-decision C covers
  Microsoft's case, where the referent is in another paragraph).
- *"In line with"* or *"within"* guidance is `none`.

**`earnings_miss`**: the mirror image, results stated **below** the issuer's
own guidance range. Expected to be rare: Phase 3 found no such statement.

**Beats and misses against analyst consensus**: results stated relative to
analyst consensus or Street estimates. Proposed: **labelled `none`, tagged
`consensus_reference`**, and **not inferred from text**. Phase 3 found no
consensus references in any of the 24 earnings releases, and a consensus beat
cannot be checked without consensus data. If a consensus source is licensed
later, these become separate classes (`consensus_beat`, `consensus_miss`),
computed numerically from reported versus consensus figures.

**Sub-decisions needed**

- **A.** Does withdrawn or suspended guidance count as `guidance_cut`?
  Recommendation: yes. It is economically a cut, and it is rare enough not to
  distort the class.
- **B.** Should expense guidance changes become a class
  (`expense_guidance_change`) if they reach the minimum? Recommendation:
  decide at Phase 8, from the silver counts.
- **C.** How far can the referent of *"expectations"* be from the claim?
  Recommendation: the same passage or its stored context window only.
  Otherwise `none`.

### Still open

1. **Resolved (rubric `2026-11-29.1`):** the restructuring / management_change
   ambiguity. Kept for the record. One contradictory row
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
  may well score lower. The gate asks for F1 within 0.05 of DeepSeek, not a
  win.
- It does not claim silver labels will close the gap. A student can learn the
  teacher's errors. The silver audit and the learning curve exist to measure
  that, not to assume it.
- It does not claim the event study will find anything. Better extraction does
  not imply market reaction.
- It does not claim the estimates in section 8 are accurate. They are
  order-of-magnitude guesses.

The honest framing: **this is an experiment to find out whether a small
supervised model can match a large prompted one on a small dataset.** The answer
may be no, and that is a publishable result.
