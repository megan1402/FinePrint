# Binary classifier comparison

Phase 2 of the Hugging Face roadmap: can a fine-tuned encoder beat a linear
baseline at deciding *is this a genuine event?*

**Measured on grouped 5-fold cross-validation over 297 verified rows. The
held-out test partition was not used.**

---

## 1. Protocol

| | |
|---|---|
| Dataset | `data/consolidated/dataset.jsonl`, after the 2026-11-29 review |
| Rows | 297 (48 event, 249 none) |
| Folds | 5, grouped by issuer and near-duplicate text |
| Fold sizes | 59–60 rows, 5–13 positives |
| Threshold | chosen on pooled out-of-fold predictions, maximising F1 |
| Hardware | CPU (Apple M1, x86_64 Python 3.12) |
| Seed | 20261129 |

Grouped folds matter: two rows from the same issuer, or two near-duplicate
sentences, are not independent. A random split would put them on both sides and
inflate the score.

## 2. Results

| model | precision | recall | F1 | specificity | PR AUC | threshold |
|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.671 ± 0.251 | 0.608 ± 0.253 | 0.605 ± 0.189 | 0.945 ± 0.034 | 0.699 ± 0.204 | 0.55 |
| FinBERT (binary head) | 0.548 ± 0.136 | 0.855 ± 0.121 | **0.656 ± 0.098** | 0.864 ± 0.059 | 0.685 ± 0.164 | 0.50 |
| DistilBERT (binary head) | 0.504 ± 0.096 | 0.803 ± 0.221 | 0.599 ± 0.090 | 0.856 ± 0.036 | **0.737 ± 0.115** | 0.45 |

Mean ± sample standard deviation across the five folds.

## 3. What the numbers say

### No model is clearly best

The F1 spread is 0.599 to 0.656 — a range of 0.057, against a fold-to-fold
standard deviation of 0.09 to 0.19. **The differences between models are
smaller than the variance within each model.** Ranking them would be reading
noise.

### The models fail in different directions

| model | behaviour |
|---|---|
| TF-IDF | Conservative: precision 0.671, recall 0.608. Misses events, rarely false-alarms. |
| FinBERT | Aggressive: precision 0.548, recall 0.855. Finds nearly every event, over-fires. |
| DistilBERT | In between, with the best ranking quality (PR AUC 0.737). |

This is the useful finding. If the downstream pipeline can tolerate false
positives — and a second-stage classifier can filter them — **FinBERT's recall
is the better operating point**. If it cannot, TF-IDF's precision is.

### Domain pretraining did not clearly help

FinBERT's F1 (0.656) beats DistilBERT's (0.599) by 0.057, but FinBERT's
precision is *worse* (0.548 vs 0.504 — actually similar) and its PR AUC is
lower (0.685 vs 0.737). The financial-domain encoder did not produce a
decisive advantage on 297 rows.

**This is the expected result at this dataset size.** 48 positives is not
enough for pretraining to show through. It is not evidence that FinBERT is
worse — it is evidence that the dataset cannot distinguish them.

### The linear baseline is competitive

TF-IDF reaches F1 0.605 with no pretraining, no GPU, and a training time
measured in seconds. A transformer that cannot beat it by more than the fold
variance has not earned its 440 MB download.

**This is the honest headline: at 297 rows, the transformer is not clearly
better than logistic regression over word bigrams.**

## 4. Why the scores are low

F1 around 0.6 is not a good classifier. Three causes, in order of importance:

**1. The dataset is tiny.** 48 positives across 5 folds is 10 per fold. A
single misclassified row moves fold F1 by 0.1.

**2. The task is genuinely hard.** The rubric asks the model to distinguish
"we completed the acquisition of Acme" from "our acquisition strategy focuses
on tuck-in deals" and from "in 2019 we acquired Mellanox". Those differ by a
date and a tense, not by vocabulary. A bag-of-words model cannot see the
difference; a small fine-tuned encoder struggles.

**3. The labels are still noisy.** The review corrected 19 of 178 flagged rows
— a 10.7% error rate on the flagged subset. The unflagged rows were not
re-reviewed.

## 5. What this does not show

- **Not a test-set result.** These are cross-validation folds over development
  data. The held-out partition is untouched.
- **Not a verdict on transformers.** A larger dataset could change the ranking.
  This experiment cannot.
- **Not a production estimate.** 297 rows from 30 issuers is not the
  production population.

## 6. Recommendation

**Do not pick a winner yet.** The evidence does not support one.

Instead:

1. **Expand the dataset first.** Phase 3 (guidance collection) and the fresh
   test set both add data. Re-run this comparison at 150+ positives.
2. **If a model must be chosen now**, choose on the operating point the
   pipeline needs:
   - Second-stage classifier available → **FinBERT** (recall 0.855).
   - No second stage → **TF-IDF** (precision 0.671, and 100× cheaper).
3. **Do not deploy any of them.** F1 0.6 is not good enough to drive an event
   study.

## 7. Reproducing

```bash
pip install -r backend/requirements-train.txt
make consolidate
cd backend && ../.venv/bin/python -m app.models.compare_binary
```

Runtime on CPU: about 3 minutes for TF-IDF, 25 minutes for DistilBERT, 45
minutes for FinBERT.

Outputs: `data/models/binary-comparison.md` and `.json`.
