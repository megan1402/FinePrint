# Hybrid extraction

Phase 4 of the Hugging Face roadmap: should a cheap binary classifier filter
passages before DeepSeek classifies them?

**Decision: no hybrid for now.** Revisit when candidate volume makes LLM cost
matter, or when the dataset reaches 150+ positives (2026-12-10).

**Scope of this decision.** It settles only whether to filter in front of
DeepSeek. DeepSeek remains the extractor **in the interim**. The project goal
is a fine-tuned Hugging Face pipeline, with DeepSeek as teacher, annotation
assistant and benchmark. See the revised plan in
[`huggingface-roadmap.md`](huggingface-roadmap.md) §10.

**Simulated offline: no API calls, no new training.** Run with `make hybrid`;
output in `data/models/phase4/`.

---

## 1. Method

A hybrid answer is DeepSeek's stored answer if the filter passes the passage,
else `none`. That is exactly what a live hybrid would have returned, so the
simulation reuses what already exists:

| input | source |
|---|---|
| Filter scores | Phase 2 out-of-fold scores (`oof_predictions.jsonl`): each row scored by a model that never trained on it |
| LLM answers | stored DeepSeek annotations, prompt `2026-11-22.2` (the current prompt) |
| Truth | reviewed labels in `data/consolidated/dataset.jsonl` |
| Evaluation rows | the 120 rows DeepSeek labelled (33 events) |
| Threshold selection | the other 177 rows (15 events): the highest threshold keeping filter recall ≥ target |

The threshold is never chosen on the rows it is scored on.

**Cost.** Every call embeds the full rubric: the rendered prompt is 13,097
characters median (range 12,973–13,430 over 150 stored passages), about
3,300 input tokens, plus about 150 output tokens. Per-call cost is near
constant, so **the cost delta equals the call delta**. No price is assumed;
`make hybrid ARGS="--input-price IN --output-price OUT"` converts to dollars.

## 2. Results

| configuration | threshold | LLM calls | calls saved | precision | recall | F1 | false rejections [95% CI] |
|---|---|---|---|---|---|---|---|
| **DeepSeek only** | — | 120 | — | 0.825 | **1.000** | 0.904 | 0/33 [0.00, 0.10] |
| TF-IDF → DeepSeek | 0.25 | 95 | 21% | 0.846 | 1.000 | 0.917 | 0/33 [0.00, 0.10] |
| **DistilBERT → DeepSeek** | 0.05 | 93 | **22%** | 0.868 | **1.000** | **0.930** | 0/33 [0.00, 0.10] |
| DistilBERT → DeepSeek | 0.15 | 39 | 68% | 0.903 | 0.848 | 0.875 | 5/33 [0.07, 0.31] |
| FinBERT → DeepSeek | 0.05 | 46 | 62% | 0.931 | 0.818 | 0.871 | 6/33 [0.09, 0.34] |
| DistilBERT → DeepSeek | 0.50 | 29 | 76% | 0.917 | 0.667 | 0.772 | 11/33 [0.20, 0.50] |

Full table, including every recall target, in `data/models/phase4/report.md`.

Every event the filter rejected was one DeepSeek would have found. Every true
positive the hybrid kept had DeepSeek's class right (no class errors in any
configuration).

## 3. What the numbers say

### Safe filtering saves about a fifth of the calls

The configurations that lose no events (TF-IDF at 0.25, DistilBERT at 0.05)
cut calls by 21–22%. On all 297 rows, DistilBERT at 0.05 still passes 77% of
rows, so the saving is a 23% cut, not an order of magnitude.

### Large savings cost events

Every configuration that saves more than about 25% of calls throws away
15–33% of genuine events (5–11 of 33). For an event study, a dropped event is
worse than a false alarm: false alarms are reviewable, dropped events are
invisible. DeepSeek alone has recall 1.000.

### The safe threshold is fragile

DistilBERT at 0.05 loses nothing only by a margin of about 0.01: two genuine
events score 0.051 and 0.053. The threshold sits at the bottom of the search
grid and was chosen on 15 events. A filter retrained on all rows would have a
different score distribution, and this margin would not carry over.

FinBERT never reached its recall target on the selection rows (0.867 at the
lowest threshold), so its rows are a fallback, not a tuned operating point.

### The precision gain is real but narrow

DistilBERT at 0.05 removes 2 of DeepSeek's 7 false positives: both are
undated restructuring-expense lines (*"Restructuring expenses in the first
quarter of fiscal 2026 primarily related to employee severance"*, scores
0.039 and 0.042). That is the class `roadmap.md` already targets with a prompt
fix ("Remove the restructuring false positives"), which costs nothing at run
time and does not risk recall.

## 4. Decision

| criterion | DeepSeek only | best safe hybrid (DistilBERT, 0.05) |
|---|---|---|
| Recall | 1.000 | 1.000 on 33 events, by a 0.01 margin |
| Precision | 0.825 | 0.868 |
| LLM calls | 100% | 78% (−22%) |
| False-rejection rate | 0 | 0 observed; up to 10% at 95% confidence |
| Extra machinery | none | a 66M-parameter model, a checkpoint, a threshold to maintain |

**No hybrid.** The cost saving is 22% of calls on a workload that is already
small (the corpus-wide candidate stream is 508 passages, about 1.7M input
tokens for a full DeepSeek pass). It is bought with a filter whose safe
operating point is not stable, and it would put a model in front of the one
component with recall 1.000.

**Do instead:**

1. Fix the restructuring false positives in the prompt (roadmap step 1). That
   gets the same precision gain the filter gives, without the recall risk.
2. Keep the filter scores as a **review priority**, not a gate: send every
   candidate to DeepSeek, and review low-filter-score positives first.

**Revisit the hybrid when** either:

- the candidate stream grows past roughly 10× today's (5,000+ passages per
  run), so a 20–25% call cut is real money; or
- the dataset reaches 150+ positives and a filter trained on all rows can be
  validated on a held-out set with a stable threshold.

## 5. Limits

- **120 evaluation rows, 33 events.** A 0/33 false-rejection count bounds the
  true rate only below 10%.
- **The evaluation rows are not the production stream.** 27.5% of them are
  events; in the dataset as a whole 16% are, and in raw detector output fewer.
  With fewer events, a filter passes fewer rows and saves more. The saving
  measured here is a lower bound; the false-rejection risk does not shrink.
- **Out-of-fold scores come from five different models.** A deployed filter is
  one model trained on everything; its thresholds would need re-validating.
- **Token counts are estimates** (4 characters per token); call counts are
  exact.
- **Filter run time was not measured.** It is local and not billed.
