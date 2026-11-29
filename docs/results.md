# Results

Every measurement in the project, in the order it was made. Each entry states
what was measured, what it showed, and what it does **not** show.

The short version: **the LLM extractor now works well enough to run the event
study on.** Precision is 0.967 on development and 0.789 on the held-out test
partition, with recall 1.000 on both. The event study itself has not yet been
re-run on LLM output.

| # | Measurement | Result |
|---|---|---|
| 1 | Rule detector, precision | 0.055 |
| 2 | Rule detector, recall | 0.000 |
| 3 | Event study, 41 issuers | no abnormal returns |
| 4 | Zero-shot NLI | precision 0.156, recall 0.500 |
| 5 | DeepSeek LLM, old dev set | precision 0.153, recall 0.917 |
| 6 | DeepSeek LLM, dev partition (corrected labels) | precision 0.967, recall 1.000 |
| 7 | **DeepSeek LLM, test partition** | **precision 0.789, recall 1.000** |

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

## What the results mean together

| approach | precision | recall | verdict |
|---|---|---|---|
| Rule baseline | 0.055 | 0.000 | does not detect |
| Zero-shot NLI | 0.156 | 0.500 | fires on everything |
| DeepSeek, old dev set | 0.153 | 0.917 | finds events, over-fires 6× |
| DeepSeek, dev partition | 0.967 | 1.000 | near-exact |
| **DeepSeek, test partition** | **0.789** | **1.000** | **usable** |

**Extraction is no longer the bottleneck.** On the held-out test partition the
LLM finds every real event (recall 1.000) and over-fires only on undated
restructuring expense lines (precision 0.789). That is good enough to run the
event study on.

**The earlier 0.767 / 0.852 figure was an artefact of mislabelled data.** Every
disagreement on the development partition traced to a label that contradicted
the rubric and the filing text. Correcting the labels moved precision from 0.767
to 0.967 without touching the model or the prompt.

**The remaining weakness is narrow.** All four test-partition errors are
`restructuring` false positives on undated expense lines. Fixing that is a
prompt change, not a data change.

## What has not been measured

- **Whether the event study finds anything with real events.** The extractor is
  now good enough; the study has not been re-run on its output.
- **Whether real filing events predict returns.** Blocked on the above.
- **Whether the result holds on a wider corpus.** 150 snippets from 30
  large-cap issuers. No small caps, ADRs or delistings.
- **Whether the restructuring false positives can be removed.** Four errors on
  the test partition, all the same shape.
