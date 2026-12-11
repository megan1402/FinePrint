# Methodology

How every number in this project is produced, and what each safeguard protects
against. Read this before quoting a result.

- [1. Annotation rubric](#1-annotation-rubric) — how a passage is labelled
- [2. Sampling](#2-sampling) — how passages are chosen
- [3. Event study](#3-event-study) — how returns are measured
- [4. Statistical controls](#4-statistical-controls) — what makes a result credible
- [5. LLM annotation](#5-llm-annotation) — how AI labels are produced and kept separate

---

## 1. Annotation rubric

The rubric is the contract between every annotator — human or model. This
section, and only this section, is embedded verbatim in the LLM prompt, so the
two cannot drift apart. Rubric version `2026-12-10.1`.

### Label it as an event when

- The filing **reports** the event as having happened or being agreed:
  *"We completed the acquisition of Acme Corp."*
- The company **states** a change to its own revenue or earnings guidance:
  *"We raised our full-year revenue guidance."* (Defined precisely under
  "Guidance and earnings classes".)
- A named role or person changed: *"Our CFO resigned effective immediately."*
- A legal outcome is reported: *"We recorded a settlement of $50 million."*

### Label it `none` when

| Category | Example | Why |
|---|---|---|
| Boilerplate | "Our acquisition strategy focuses on tuck-in deals." | A policy, not an event |
| Accounting | "Property and equipment acquired was $1.2 billion." | Capex, not a corporate action |
| Hypothetical | "An acquisition could harm our business." | Conditional, not reported |
| Historical | "In 2019 we acquired Mellanox." | Real, but not this filing's event (tag `historical_restatement`) |
| Forward-looking | "We will need to accurately forecast components." | Forecasting as an activity |
| Cross-reference | "See Item 1A for litigation risk." | Points elsewhere |
| Different class | Detected `acquisition`, actually a divestiture | Label the correct class |

### Label it `skip` when

The passage is truncated, or the event is real but the class is genuinely
arguable. Skipped items are excluded from every metric rather than scored as
errors.

### Class definitions

Two classes are routinely confused, so they are defined explicitly.

**`restructuring`** — an announced organisational, operational or workforce
restructuring. Includes plans to exit product lines, close sites, reduce
headcount, or reorganise a segment. The announcement is the event; the expense
line that later reports its cost is not.

**`management_change`** — an identifiable appointment, departure or replacement
of management personnel. A named role or person must change. A restructuring
plan that reduces headcount without naming a role is `restructuring`, not
`management_change`.

| Passage | Label | Why |
|---|---|---|
| "We announced a restructuring plan to allow us to invest in key growth opportunities" | `restructuring` | Organisational change, no named role |
| "Our CFO resigned effective immediately" | `management_change` | A named role changed |
| "The Board appointed Jane Doe as Chief Executive Officer" | `management_change` | A named role changed |

### Guidance and earnings classes

Rubric `2026-12-10.1`. These four classes depend on words that also appear in
risk factors, accounting notes and expense commentary, so they are defined
narrowly.

**Terms**

- **Guidance**: a forward-looking figure (a point or a range) that the
  **issuer itself** publishes, for a period that has **not yet ended**.
  Analyst estimates, consensus and "the Street" are never guidance.
- **Revenue or earnings guidance**: guidance for revenue or net sales, gross or
  operating margin, operating income, net income, EBITDA, or earnings per share
  (GAAP or non-GAAP).
- **Expense guidance**: guidance for operating expenses, cost of revenue,
  capital expenditure, tax rate, interest expense, or share count.
- **Direction** of a range is judged by its **midpoint**. A point estimate is
  its own midpoint.
- **Evidence window**: the passage and its stored surrounding context. Every
  comparison these classes need (old against new guidance, or results against
  guidance) must be stated inside the window. Do not infer a comparison from
  general knowledge, from figures outside the window, or from tone.

**`guidance_raise`**: the issuer states that it has **increased** its own
previously published *revenue or earnings guidance* for a period not yet ended.
The window must show the increase: a word of change (*"raising"*, *"increase
from our prior outlook"*, *"now expects … compared with …"*) or both the old
and new figures. Raising only the low end counts if the midpoint rises.

**`guidance_cut`**: the mirror image. The issuer states that it has
**decreased** its own previously published *revenue or earnings guidance* for a
period not yet ended.

**`earnings_beat`**: the issuer states that reported results for a
**completed** period were **above its own previously published guidance**:
above the range, at or above its high end, or *"exceeded our
guidance/outlook"*. The window must name the issuer's own guidance as the
reference. *"Exceeded expectations"* with no reference in the window is
`none`.

**`earnings_miss`**: the mirror image. The issuer states that results for a
completed period were **below** its own previously published guidance range.

| Passage | Label | Tags | Why |
|---|---|---|---|
| "We are raising our full-year revenue outlook to $10.4–10.6 billion from $10.0–10.4 billion" | `guidance_raise` | | Revenue guidance, midpoint up |
| "We now expect fourth-quarter revenue of $73–76 billion" (no prior figure in the window) | `none` | | First guidance for the period, not a change |
| "We reaffirm our full-year guidance" | `none` | | Unchanged |
| "We are narrowing our EPS range to $4.10–4.30 from $4.00–4.40" | `none` | `guidance_range_change` | Midpoint unchanged |
| "We are withdrawing our full-year outlook given uncertainty" | `none` | `guidance_withdrawal` | Withdrawal is not a cut |
| "We are raising our expense outlook to incorporate the $9.9 billion charge" | `none` | `expense_guidance_raise` | Expense guidance is tracked, not classed |
| "We expect our tax rate to be 15–17%, an increase from our prior outlook of 13–16%" | `none` | `expense_guidance_raise` | Tax rate is expense guidance |
| "Revenue exceeded the high end of our guidance" | `earnings_beat` | | Results above the issuer's own guidance |
| "Results were in line with our outlook" | `none` | | Neither above nor below |
| "EPS of $2.10 beat the consensus estimate of $1.95" | `none` | `consensus_reference` | Consensus is not the issuer's guidance |
| "Results exceeded expectations" (no reference in the window) | `none` | | No evidence of whose expectations |

**Not guidance events:** first-time guidance for a new period; reaffirmed or
restated guidance; guidance attributed to analysts; hypotheticals and risk
factors (*"results may fall below our outlook"*); a description of how guidance
is prepared; and any change to *expense guidance*. Expense changes keep their
direction as a tag.

**Unchanged midpoint.** A range that is widened or narrowed around the same
midpoint is not a raise or a cut. Label `none` and tag `guidance_range_change`.

**Withdrawn or suspended guidance** is not `guidance_cut`. Label `none` and tag
`guidance_withdrawal`.

**Consensus comparisons** (beating or missing analyst estimates) are not
`earnings_beat` or `earnings_miss`. Label `none` and tag `consensus_reference`.
A consensus beat cannot be checked from the filing. If a consensus data source
is added, these become separate classes computed from the figures, not from the
text.

### Conflicting guidance changes in one passage

A passage may change several guidance figures in different directions, for
example raising revenue guidance while cutting EPS guidance. The schema is
single-label, so one change sets the label and the rest are recorded as tags.
Nothing is dropped.

1. Only *revenue or earnings guidance* changes compete for the label. Expense
   guidance changes are always tags (`expense_guidance_raise`,
   `expense_guidance_cut`).
2. If every competing change has the same direction, that direction is the
   label.
3. If they conflict, the label follows the change that ranks highest on:
   1. **period**: the longest period wins (full year over quarter);
   2. **metric**, for the same period: earnings per share, then net income,
      then operating income or EBITDA, then margin, then revenue (the bottom
      line wins).
4. Tag the passage `guidance_mixed`. Add `secondary_guidance_raise` and/or
   `secondary_guidance_cut` for each direction that did not set the label, and
   name the overridden changes in `reason`.

| Passage | Label | Tags |
|---|---|---|
| "We raised full-year revenue guidance and lowered full-year EPS guidance" | `guidance_cut` | `guidance_mixed`, `secondary_guidance_raise` |
| "We raised Q4 revenue guidance and lowered full-year revenue guidance" | `guidance_cut` | `guidance_mixed`, `secondary_guidance_raise` |
| "We raised full-year EPS guidance and our capex outlook" | `guidance_raise` | `expense_guidance_raise` |

### Tags

Tags record information the single label cannot carry. They never change the
label, and they are optional unless a rule above requires one.

| tag | meaning |
|---|---|
| `guidance_withdrawal` | issuer withdrew or suspended guidance |
| `guidance_range_change` | range widened or narrowed, midpoint unchanged |
| `expense_guidance_raise` | expense guidance increased |
| `expense_guidance_cut` | expense guidance decreased |
| `consensus_reference` | results compared with analyst consensus |
| `guidance_mixed` | conflicting guidance changes in one passage |
| `secondary_guidance_raise` | a raise that did not set the label |
| `secondary_guidance_cut` | a cut that did not set the label |
| `historical_restatement` | a real event from before the filing's period, restated |

### One label per passage

The schema is single-label. When a passage discloses more than one event type,
label the **primary event being disclosed** — the one the sentence exists to
report.

| Passage | Label | Why |
|---|---|---|
| "We announced a restructuring plan and our CFO will step down" | `restructuring` | The plan is the subject; the departure is a consequence |
| "We completed the acquisition of Acme and appointed a new CFO" | `acquisition` | The acquisition is the subject |

Independently material events may be extracted separately in a future version
of the schema. Until then, one label per passage, and the primary event wins.

### The four disambiguating rules

These exist because each one was a real disagreement between annotators.

**Historical reference.** A real event from a prior period is not an event of
this filing. The event study anchors returns on the filing date, so a 2024 event
dated 2026 would corrupt the measurement.

An event is labelled only when **this filing reports it as new**: it occurred
within the period the filing covers, or between that period's end and the
filing date. The period is taken from *Form*, *Period of report* and *Filing
date* in the filing metadata:

| form | period covered |
|---|---|
| 10-Q | the fiscal quarter ending on the period of report |
| 10-K | the fiscal year ending on the period of report |
| 8-K and its exhibits | the event or results the 8-K reports |

So an event from the first quarter, restated in the third-quarter 10-Q's
year-to-date discussion, is historical. If the metadata is missing and the
window does not establish the period, apply the undated-event rule. An
event that occurred **before** that period and is **restated** (as background,
a comparison, a reason for a change in results, or the history of a business)
is `none`, tagged `historical_restatement`. This holds however precisely it is
dated and however prominently it is described.

| Passage (filing) | Label | Why |
|---|---|---|
| "On November 22, 2023, we completed the acquisition of VMware" (FY2026 10-K) | `none`, `historical_restatement` | Completed before the period |
| "Revenue grew due to the acquisition of Hess in July 2025" (Q3 2026 10-Q) | `none`, `historical_restatement` | Explains results; the event is old |
| "In March 2026, we completed the acquisition of a wafer fab" (Q1 2026 10-Q) | `acquisition` | Inside the period |
| "On October 3, 2026, we completed the sale of our EUC business" (10-Q for the quarter ended September 28, filed October 30) | `divestiture` | After the period end, before filing |

**Undated event.** If the passage does not state when the event occurred, and
the context does not establish it as in-period, label `none`. An undated event
cannot be anchored in time and is unusable regardless of whether it happened.

| Passage | Label | Why |
|---|---|---|
| "Sales from GMS, which was acquired on September 4, 2025" | `none` | Date precedes the period |
| "Growth in customers of our acquired fiber business" | `none` | No date, no actor |
| "In March 2026, we completed the acquisition of a wafer fab" | `acquisition` | Dated, in-period |

**Unclosed transaction.** An announced but not-yet-completed deal is `none`. The
study measures what happened after a filing; a deal that may still fail has no
outcome to measure.

| Passage | Label | Why |
|---|---|---|
| "The acquisition of Wiz is expected to close in 2026" | `none` | Not completed |
| "We entered into a definitive agreement to acquire Acme" | `none` | Agreed, not closed |
| "We completed the acquisition of Acme on 3 March 2026" | `acquisition` | Closed |

**Heading.** A heading, table-of-contents entry or table row is `none`. These
label content elsewhere; they are not statements about events.

| Passage | Label | Why |
|---|---|---|
| "Acquisition of Silicon Labs" | `none` | A heading |
| "Acquisitions, net of cash acquired and divestitures (516) (291)" | `none` | A cash-flow row |

**Descriptive mention.** If the filing reports an acquisition that occurred in
the period, label it `acquisition` even when the sentence is descriptive rather
than an announcement — *"Our acquisition of Semrush in April 2026 enhances our
offerings."*

---

## 2. Sampling

Two samples, answering different questions. Neither can answer the other's.

### Precision sample — drawn from detections

Stratified by event class, seeded, so rare classes are represented rather than
swamped by acquisitions. Answers: *of the events the detector reported, how many
are real?*

It **cannot** measure recall: the events the detector missed are absent by
construction.

### Recall sample — drawn from passages

Paragraphs sampled independently of the detector, then filtered to those
mentioning event vocabulary. Answers: *of the real events present, how many did
the detector find?*

The filter is deliberately generous — it over-includes rather than missing a
real event, because under-inclusion would bias recall upward.

### Held-out batch

A second precision sample drawn with `--exclude`, so no passage is judged twice.
This is the only clean set: the development set's rubric was tuned against it.

### Known limits

- Large-cap US issuers only, 2025–2026. No small caps, ADRs or delistings.
- One annotator, so the noise floor of the labels is unknown.
- Passage-level, not document-level: a document with one event among fifty
  paragraphs contributes one positive passage.

---

## 3. Event study

### Where the clock starts

EDGAR accepts filings after the close — `acceptance_datetime` is typically
20:00–22:00 UTC. The last price that could **not** have reacted is that
session's close, so each event is anchored on the **last session whose close
precedes the acceptance timestamp**:

```
close(t0)  ->  close(t0 + h) / close(t0) - 1        t0 = anchor close
```

A 21:00 acceptance anchors on the same session; a 10:00 one anchors on the
previous session, so the whole of the following day counts as reaction.

Two mistakes this rules out:

- anchoring on the *next* session, which discards the overnight gap where most
  of the reaction happens;
- dating the event by `filing_date` and counting a return that begins *before*
  the news — look-ahead bias.

Anchoring at or before the close does not claim you could have traded at that
close. It fixes the window in which the market digested the news.

### Clustering

Ten mega-caps file within days of each other, so 827 events can sit on 52
distinct dates. Events sharing an anchor date share a return window and are not
independent trials. Events are averaged within `(event_type, event_date)` first,
so the sample size is the number of dates.

---

## 4. Statistical controls

Three controls, each removing a specific way a result could be spurious.

**Benchmark adjustment.** A −1% median after *every* class is a statement about
the sample period, not about events:

```
abnormal_h = return_h(stock) - return_h(benchmark)
```

The benchmark is aligned to the same anchor date. A missing benchmark bar gives
`NaN`, never a silent fallback to the raw return.

**Clustering.** See above. `n_dates` is printed next to every statistic because
it, not the event count, is the effective sample size.

**Null distribution.** 1 000 seeded draws of non-filing days per ticker, with
any day within 30 calendar days of a real anchor excluded. Reports the event
median against the null's 5th/95th percentiles and a two-sided empirical
p-value — distribution-free, because these returns are fat-tailed.

### What counts as a result

A class is only called significant if **all** hold:

1. the empirical p-value is small after benchmark adjustment;
2. the sample size is the number of dates, not events;
3. the effect is not explained by the null distribution;
4. the direction is stable across horizons.

Anything else is reported as "no measurable effect in this sample".

### Intervals

Proportions use **Wilson score intervals**, not the normal approximation, which
produces bounds outside [0, 1] at small samples and near 0 or 1. A class with 5
items and 5 correct answers has a true precision plausibly anywhere from 0.57 to
1.0.

---

## 5. LLM annotation

### What the model sees

The prompt contains the rubric (section 1 only), the class list, filing
metadata (ticker, accession, section, form, filing date, period of report) and
the passage.
It **never** contains the human label, the detector's prediction, or any other
annotator's output. A test asserts that two passages with identical text but
different labels produce byte-identical prompts.

### Structured output

Responses are validated by a Pydantic schema before storage:

- `label` is an integer index into a frozen class list, so the model cannot
  invent a class;
- `event_date` accepts ISO dates only — `"April 2026"` and `"Q3"` are rejected,
  forcing `null`, because a guessed date would corrupt the event study;
- `label` and `event_type` must agree, and `is_genuine_event` must be consistent
  with the class.

### Provenance

Every stored annotation records the model id, prompt version, rubric hash,
timestamp, source filing, sampling method and `human_verified: false`.

### AI labels are never ground truth

`human_verified` stays `false` until a human overrides it. The comparison module
treats human labels as the reference, never the reverse.

### Evaluation safeguards

- Never train on evaluation examples.
- Grouped splits by company and underlying event, so passages from one filing
  never straddle train and test.
- Freeze the test set before model development.
- Do not repeatedly optimise prompts against the held-out set.
- Keep enriched and representative sampling results separate.
- Never report precision measured on an enriched sample as corpus-wide
  precision.
