# Binary classifier comparison

Phase 2 of the Hugging Face roadmap: can a fine-tuned encoder beat a linear
baseline at deciding *is this a genuine event?*

**Measured on grouped 5-fold cross-validation over 297 verified rows. The
held-out test partition was not used.** Run of 2026-12-09; full report in
`data/models/phase2/report.md`.

---

## 1. Protocol

| | |
|---|---|
| Dataset | `data/consolidated/dataset.jsonl` (sha `181c565cfe22`), after the 2026-11-29 review |
| Rows | 297 (48 event, 249 none) |
| Folds | 5, stratified and grouped by issuer and near-duplicate text (folds hash `9136601f75d7a73e`) |
| Leakage check | no group, text or ticker overlap between folds (`leakage.json`); training refuses to start otherwise |
| Operating points | **primary**: fixed threshold 0.5. **precision-first**: threshold chosen per outer fold on 3 inner folds, maximising F0.5 |
| Class balance | inverse-frequency class weights per training fold; no oversampling |
| Transformers | 3 epochs, batch 8, lr 2e-5, weight decay 0.01, warmup 0.1, max 128 tokens (p99 of inputs is 111), no early stopping |
| TF-IDF | word 1–2-grams, min_df 2, logistic regression C=1, balanced |
| Baselines | majority class, rule detector, zero-shot NLI |
| Hardware | Apple M1, MPS; seed 20261129 |

Thresholds are never tuned on the fold being scored: the earlier run picked one
threshold on pooled out-of-fold predictions, which leaks. This run fixes that.

## 2. Results

Pooled out-of-fold, primary operating point (threshold 0.5):

| model | precision [95% CI] | recall [95% CI] | F1 | PR AUC | ROC AUC |
|---|---|---|---|---|---|
| majority | — | 0.000 | 0.000 | 0.152 | 0.463 |
| rules | 0.207 [0.16, 0.27] | 0.896 [0.78, 0.95] | 0.336 | 0.187 | 0.586 |
| zero-shot NLI | 0.168 [0.13, 0.22] | 1.000 [0.93, 1.00] | 0.288 | 0.257 | 0.688 |
| **TF-IDF + LR** | **0.757** [0.60, 0.87] | 0.583 [0.44, 0.71] | **0.659** | 0.663 | 0.863 |
| FinBERT | 0.556 [0.42, 0.68] | 0.625 [0.48, 0.75] | 0.588 | 0.579 | 0.873 |
| **DistilBERT** | 0.559 [0.43, 0.68] | **0.688** [0.55, 0.80] | 0.617 | 0.633 | **0.892** |

Across folds (mean ± sample std):

| model | F1 | PR AUC | ROC AUC |
|---|---|---|---|
| TF-IDF + LR | 0.644 ± 0.207 | 0.743 ± 0.129 | 0.870 ± 0.050 |
| FinBERT | 0.566 ± 0.247 | 0.698 ± 0.237 | 0.881 ± 0.119 |
| DistilBERT | 0.615 ± 0.090 | 0.755 ± 0.148 | 0.916 ± 0.055 |

The precision-first operating point did not help: it moved each model by at
most 0.05 F1, and made TF-IDF worse (0.535). Nested thresholds were unstable
across folds (FinBERT: 0.20 to 0.80).

## 3. What the numbers say

### No model is clearly best

F1 spans 0.588–0.659 against fold standard deviations of 0.09–0.25, and the
precision intervals overlap. **The differences between models are smaller than
the variance within each model.**

### Different strengths

| model | behaviour |
|---|---|
| TF-IDF | Most precise (0.757; 9 false positives). Misses 20 of 48 events. |
| DistilBERT | Most stable across folds and best ranking (ROC AUC 0.916). Best recall. |
| FinBERT | Weakest and least stable here. Domain pretraining did not show through on 48 positives. |

### The shared error is "dated but historical"

Seven false positives are made by **all three** trained models, and every one
is a dated, completed, *past* acquisition stated as background:
"On November 22, 2023, we completed the acquisition of VMware", "On February
14, 2022, we completed the acquisition of Xilinx". The rubric labels these
`none` (they are not new in that filing). Telling them apart needs the filing
date, which no model sees. See `data/models/phase2/error_analysis.md`.

### Against DeepSeek

On the 120 rows DeepSeek labelled with prompt `2026-11-22.2`, DeepSeek leads
(F1 0.904, recall 1.000) and the best classifier is TF-IDF (F1 0.750, precision
0.913). The classifiers are not a replacement for the LLM; Phase 4 tests them as
a cheap pre-filter in front of it.

## 4. Why the scores are low

1. **The dataset is tiny.** 48 positives is about 10 per fold; one row moves fold
   F1 by roughly 0.1.
2. **The task needs context the input lacks.** Current vs historical depends on
   the filing date, not the sentence.
3. **The labels are still noisy.** The review corrected 19 of 178 flagged rows;
   unflagged rows were not re-reviewed.

## 5. What this does not show

- **Not a test-set result.** The held-out partition is untouched.
- **Not a verdict on transformers.** A larger dataset could change the ranking.
- **Not a production estimate.** 297 rows from about 30 issuers is not the
  production population.

## 6. Recommendation

1. **Do not pick a winner yet.** Re-run at 150+ positives. Phase 3 found
   uncollected candidates already on disk (8-K earnings-release exhibits), which
   is the cheapest way there.
2. **Give the model the filing date** (or the section and form) alongside the
   sentence. That targets the one error all three models share.
3. **For Phase 4**, carry TF-IDF (precision) and DistilBERT (recall, stability)
   as pre-filter candidates. Drop FinBERT unless more data changes the picture.
4. **Do not deploy any of them.** F1 around 0.6 cannot drive an event study.

## 7. Reproducing

```bash
pip install -r backend/requirements-train.txt
make consolidate
make compare-binary DEVICE=mps            # all models
make compare-binary DEVICE=mps ARGS="--models distilbert"   # rerun one, reuse the rest
```

Fits are cached in `data/models/phase2/fits/` keyed by config, folds and
dataset, so an interrupted run resumes; keep the same `DEVICE` to reuse them.
Runtime on an M1: TF-IDF seconds; DistilBERT about 8 minutes per fold; FinBERT
about 15–20 minutes per fold.

Outputs in `data/models/phase2/`: `report.md`, `metrics.json`,
`oof_predictions.jsonl`, `error_analysis.md`, `config.json`, `folds.jsonl`.
