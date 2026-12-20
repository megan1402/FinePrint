# Results

Every measurement in the project, in the order it was made. Each entry states
what was measured, what it showed, and what it does **not** show.

The short version: **a local DistilBERT ensemble is now the extractor.** On a
blind test it was level with its DeepSeek teacher on typical filings (F1 0.880
against 0.833, a difference of one event) and behind it on hard cases (0.757
against 0.884). It misses the 0.90 recall target. The event study has not been
re-run on model-extracted events.

| # | Measurement | Result |
|---|---|---|
| 1 | Rule detector, precision | 0.055 |
| 2 | Rule detector, recall | 0.000 |
| 3 | Event study, 41 issuers | no abnormal returns (on rule-detected events) |
| 4 | Zero-shot NLI | precision 0.156, recall 0.500 |
| 5 | DeepSeek LLM, old dev set | precision 0.153, recall 0.917 |
| 6 | DeepSeek LLM, dev partition (corrected labels) | precision 0.967, recall 1.000 |
| 7 | DeepSeek LLM, first test partition | precision 0.789, recall 1.000 |
| 8 | First fine-tuned classifiers (gold only) | best F1 0.659 (TF-IDF); DistilBERT 0.617 |
| 9 | DistilBERT as a filter in front of DeepSeek | 22% fewer calls; not adopted |
| 10 | Students trained on gold + silver | DistilBERT F1 0.612, DeepSeek-flash 0.684 |
| 11 | Final ensemble, cross-validated | F1 0.773, DeepSeek-flash 0.734 |
| 12 | **Final ensemble, blind test** | **F1 0.880 representative, 0.757 challenge** |

Entries 5–7 and 8–12 use different passages and, in part, different DeepSeek
models and prompts. Compare systems within an entry, not across entries.

---

## 1. Rule detector — precision 0.055

**Measured:** 149 stratified detected events, labelled by hand.

| class | precision | 95% CI |
|---|---|---|
| acquisition | 0.076 | 0.035 – 0.156 |
| legal_or_regulatory | 0.105 | 0.029 – 0.314 |
| restructuring | 0.000 | 0.000 – 0.176 |
| divestiture | 0.000 | 0.000 – 0.278 |
| five others | 0.000 | uninterpretable (n < 10) |

**Pooled: 0.055 [0.028, 0.104].** Of 149 detected events, 8 were real.

**Why:** the rules match vocabulary, not events. "Acquisitions, net of cash
acquired and divestitures (516)" is a cash-flow row. "Shares acquired under the
repurchase programme" is a buyback.

**Does not show:** that filings do not move prices. It shows the detector finds
almost no real events.

---

## 2. Rule detector — recall 0.000

**Measured:** 38 event-bearing passages, sampled independently of the detector.

| class | found | recall |
|---|---|---|
| acquisition | 0 of 1 | 0.000 |
| management_change | 0 of 1 | 0.000 |

It also fired on 2 of 36 event-free passages.

**Why:** the misses are semantic, not lexical. *"Following Mr. Huang's
resignation, the Board appointed..."* puts the verb before the role; the pattern
requires the reverse.

**Does not show:** a precise recall estimate. With 2 real events the interval is
0.000–0.793.

---

## 3. Event study — no abnormal returns

**Measured:** 41 issuers, 516 filings, 297 events, 118 distinct anchor dates.

| class | n_dates | median 1d | p (1d) |
|---|---|---|---|
| acquisition | 105 | 0.000 | 0.98 |
| restructuring | 39 | −0.004 | 0.79 |
| legal_or_regulatory | 22 | +0.001 | 0.98 |
| divestiture | 12 | +0.009 | 0.59 |

Every p-value between 0.59 and 0.99. Event medians sit at the 31st–70th
percentile of ordinary trading days.

**Why this is not a finding about the market:** the events measured were mostly
not events. Precision was 0.055, so the study tested noise.

**Does not show:** that filing events do not predict returns. That remains
untested.

---

## 4. Zero-shot NLI — precision 0.156, recall 0.500

**Measured:** `cross-encoder/nli-distilroberta-base`, threshold swept 0.0–0.9.

| threshold | predicted | precision | recall |
|---|---|---|---|
| 0.0 | 146 | 0.055 | 0.800 |
| 0.5 | 45 | **0.156** | 0.700 |
| 0.7 | 8 | 0.125 | 0.100 |

**Why it fails:** precision peaks at 0.156 and then *falls*. If the scores
carried signal, confidence would correlate with correctness. It does not.

**Does not show:** a verdict on LLMs. This is a 330 MB NLI model, not a
frontier model.

---

## 5. DeepSeek LLM — precision 0.153, recall 0.917

**Measured:** `deepseek-chat`, all 187 human-labelled passages, blind to labels
and detector output.

| metric | value | 95% CI |
|---|---|---|
| precision | 0.153 | 0.088 – 0.253 |
| recall | 0.917 | 0.646 – 0.985 |
| specificity | 0.645 | 0.571 – 0.713 |
| accuracy | 0.663 | 0.592 – 0.727 |

**The LLM finds events the rules miss entirely** — 11 of 12, versus 0. But it
over-fires by roughly 6×.

**Accuracy 0.663 is below the always-`none` baseline of 0.935.** The dataset is
93% `none`, so accuracy is not the metric to quote.

**Why it fails:** three rubric gaps, not model failure — undated acquisitions,
announced-but-unclosed transactions, and section headings. The model applies the
rubric correctly where the rubric is silent.

**Does not show:** a test-set result. These 187 labels are a development set the
rubric was tuned on.

---

## 6. DeepSeek LLM, development partition — precision 0.967, recall 1.000

**Measured:** the same model and prompt, on 80 labelled snippets from 18
companies, after three rubric rules were added (undated events, unclosed
transactions, headings).

The labels were corrected on 2026-11-29 after checking each disputed passage
against the filing text in `data/raw/`. Ten labels changed: six real, dated
acquisitions had been labelled `none`, and four headings had been labelled
`acquisition`. The rubric was not changed — the labels were brought into line
with it.

| metric | value | 95% CI |
|---|---|---|
| precision | **0.967** | 0.833 – 0.994 |
| recall | **1.000** | 0.883 – 1.000 |
| specificity | 0.980 | 0.897 – 0.997 |
| accuracy | 0.988 | 0.933 – 0.998 |

Per class:

| class | support | predicted | precision | recall |
|---|---|---|---|---|
| acquisition | 18 | 18 | 1.000 | 1.000 |
| legal_or_regulatory | 8 | 9 | 0.889 | 1.000 |
| divestiture | 2 | 2 | 1.000 | 1.000 |
| restructuring | 1 | 1 | 1.000 | 1.000 |
| none | 51 | 50 | 0.980 | 0.980 |

**One error remains:** a single `none` passage predicted `legal_or_regulatory`.

**What the earlier 0.767 / 0.852 figure was measuring.** Before the correction,
the ten mislabelled passages accounted for every disagreement. The model was
following the rubric; the labels were not. The gap between 0.767 and 0.967 is
annotator error, not model error.

**Does not show:** a test-set result. These 80 snippets are development data —
the rubric was refined while labelling them.

---

## 7. DeepSeek LLM, test partition — precision 0.789, recall 1.000

**Measured:** the same model and prompt, on the 70-snippet test partition from
12 companies. This partition was held out from rubric development and was
labelled separately.

The labels were corrected on 2026-11-29 against the filing text, the same way as
the development partition. Eleven labels changed.

| metric | value | 95% CI |
|---|---|---|
| precision | **0.789** | 0.567 – 0.915 |
| recall | **1.000** | 0.796 – 1.000 |
| specificity | 0.927 | 0.827 – 0.971 |
| accuracy | 0.943 | 0.862 – 0.978 |

Per class:

| class | support | predicted | precision | recall |
|---|---|---|---|---|
| acquisition | 8 | 8 | 1.000 | 1.000 |
| legal_or_regulatory | 2 | 2 | 1.000 | 1.000 |
| restructuring | 5 | 9 | 0.556 | 1.000 |
| none | 55 | 51 | 1.000 | 0.927 |

**Every error is one class.** The model produced four `restructuring` false
positives and nothing else. All four are undated expense lines — the same
failure mode the rubric's undated-event rule was written to catch:

| id | passage |
|---|---|
| ev0136 | "Restructuring and other expenses in fiscal 2026 consist of employee severance costs…" |
| ev0137 | "…we recognized $12 million in restructuring charges…" |
| ev0143 | "Restructuring expenses in the first quarter of fiscal 2026 primarily related to…" |

The model applies the undated-event rule correctly for acquisitions and
incorrectly for restructuring. That is a prompt problem with a known shape, not
a data problem.

**Does not show:** that the model generalises beyond 12 large-cap issuers. The
test partition is 70 snippets; the interval on precision is 0.567 – 0.915.

---

## 8. First fine-tuned classifiers — best F1 0.659

**Measured:** event or no event, 5-fold cross-validation on 297 hand-labelled
passages (48 events), threshold 0.5.

| model | precision | recall | F1 | ROC AUC |
|---|---|---|---|---|
| TF-IDF + logistic regression | 0.757 | 0.583 | **0.659** | 0.863 |
| DistilBERT | 0.559 | 0.688 | 0.617 | 0.892 |
| FinBERT | 0.556 | 0.625 | 0.588 | 0.873 |

The target was F1 ≥ 0.90, so this failed. 48 events is too few to train on.

**Does not show:** a ranking of the models. The differences are smaller than the
variation between folds. Details: [`binary-comparison.md`](binary-comparison.md).

---

## 9. DistilBERT as a filter for DeepSeek — not adopted

**Measured:** offline simulation on 120 passages (33 events).

| configuration | LLM calls | precision | recall |
|---|---|---|---|
| DeepSeek only | 120 | 0.825 | 1.000 |
| DistilBERT (0.05) → DeepSeek | 93 (−22%) | 0.868 | 1.000 |
| DistilBERT (0.15) → DeepSeek | 39 (−68%) | 0.903 | 0.848 |

The safe setting saves little; the cheaper one loses 5 of 33 events. Details:
[`hybrid-extraction.md`](hybrid-extraction.md).

---

## 10. Students trained on gold + silver — F1 0.612

**Measured:** DeepSeek-flash labelled 1,000 more passages ("silver"). Students
were scored on 269 hand-labelled passages (36 events), 4 issuer-grouped folds,
one seed.

| model | gold only F1 | silver only F1 | gold + silver F1 |
|---|---|---|---|
| TF-IDF | 0.605 | 0.462 | 0.581 |
| DistilBERT | 0.543 | 0.549 | **0.612** |
| FinBERT | 0.533 | 0.582 | 0.600 |

DeepSeek-flash scored 0.684 on the same passages.

- Adding silver improved DistilBERT by 0.068 F1 [+0.007, +0.135]. It did not
  help TF-IDF.
- **Silver quality:** a second model, DeepSeek-v4-pro, agreed on 172 of 189
  audited labels (0.91 [0.86, 0.94]).

**Why it trailed:** 9 of DistilBERT's 23 false positives described events dated
entirely before the period the filing covers. The rubric calls these `none`, and
the model did not see the filing's period.

---

## 11. Final ensemble, cross-validated — F1 0.773

**Measured:** the same 269 passages and folds, after four approved label
corrections.

| system | precision | recall | F1 |
|---|---|---|---|
| **Ensemble: 3 seeds, silver then gold, date rule** | 0.744 | 0.806 | **0.773** |
| Ensemble: 3 seeds, gold + silver together, date rule | 0.600 | 0.833 | 0.698 |
| DeepSeek-flash | 0.674 | 0.806 | 0.734 |

- **The date rule was the one robust gain.** If every date in a passage precedes
  the covered period, the answer is `none`. On the original labels it raised F1
  from 0.612 to 0.684 (+0.072 [+0.026, +0.136]) with recall unchanged.
- **Feeding the model the dates did not work.** Adding filing dates to the input
  left its decisions unchanged when the dates were altered.
- **Seeds matter more than most experiments.** One configuration scored
  0.637–0.763 across three seeds, so single-run differences mean little. That is
  why the final model averages three seeds.

**Does not show:** independent performance. The date rule and the final
configuration were chosen using these passages. The chosen training order also
missed its pre-registered bar (+0.032 mean F1, against a required 0.067). It was
adopted because it costs the same to run and its ensemble scored higher.

---

## 12. Final ensemble, blind test — F1 0.880 and 0.757

**Measured:** the frozen ensemble and DeepSeek-flash on 432 passages from 12
issuers reserved from all training. The pools are reported separately.

| pool | system | events | precision [95% CI] | recall [95% CI] | F1 |
|---|---|---|---|---|---|
| representative (300) | **ensemble** | 14 | 1.000 [0.74, 1.00] | 0.786 [0.52, 0.92] | **0.880** |
| representative (300) | DeepSeek-flash | 14 | 1.000 [0.72, 1.00] | 0.714 [0.45, 0.88] | 0.833 |
| challenge (132) | ensemble | 23 | 1.000 [0.78, 1.00] | 0.609 [0.41, 0.78] | 0.757 |
| challenge (132) | **DeepSeek-flash** | 23 | 0.950 [0.76, 0.99] | 0.826 [0.63, 0.93] | **0.884** |

**The replacement gate failed.** It required F1 within 0.05 of DeepSeek-flash
(met) and recall ≥ 0.90 (not met) on the representative pool. DeepSeek-flash
misses the recall bar too. The ensemble was deployed with this limitation
accepted.

**Where it fails:** on the challenge pool it misses rarer kinds of event that
DeepSeek-flash catches: guidance changes, restructuring, acquisitions and legal.

**How it was labelled:** where the two systems agreed, their answer was taken as
correct. The 39 passages where they disagreed were labelled by hand, blind to
both answers.

**Does not show:**
- **True recall.** Events both systems missed were never seen, so recall is
  optimistic for both. The comparison between them is more reliable.
- **That the ensemble beats DeepSeek.** The representative lead is 11 events
  found against 10.
- **Event type accuracy.** The test covers event or no event only.

---

## What the results mean together

- **Rules and zero-shot models do not work here.** Precision was 0.055 and 0.156.
- **A small local model can come close to its LLM teacher on ordinary filings**,
  with no API cost per passage. It is not a full replacement: it is weaker on
  rare event types.
- **Labels and task definition mattered more than architecture.** Corrected
  labels, silver data and the date rule moved the score. FinBERT's financial
  pre-training gave no measurable benefit over DistilBERT.

## What has not been measured

- **Whether filing events predict returns.** The only event study (entry 3) ran
  on rule-detected events that were mostly not events.
- **Precision on the live feed.** The blind test found no false alarms on its
  representative pool, but the feed contains some: a read of 60 untyped events
  (2026-12-20) found many that were executive quotes or product news. 103 untyped
  events from plain earnings releases are now hidden, not deleted.
- **Event typing on the blind test.** Types come from rules. With rules-2, 143 of
  the 537 events shown on the site (27%) are `unclassified`; before, 281 of 630.
- **Recall against a full hand-labelled test set.**
- **Small caps, ADRs and delisted companies.**
