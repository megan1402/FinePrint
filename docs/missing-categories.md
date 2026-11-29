# Missing event categories

Why four of the ten event classes have no labelled examples, and what to do
about it.

**Status: investigation complete. No data collected, no labels fabricated.**

---

## 1. The four classes

| class | labelled examples |
|---|---|
| `guidance_raise` | 0 |
| `guidance_cut` | 0 |
| `earnings_beat` | 0 |
| `earnings_miss` | 0 |

Every other class has at least one. This is not a sampling accident — the
sampler stratifies by class and would have drawn these if the detector had
produced them.

## 2. What was checked

### The rules exist and fire

`app/extraction/events.py` has patterns for all four classes
**[verified]**:

```
guidance_raise  \b(?:rais|increas|lift|boost)\w*\b[^.]{0,40}\b(?:guidance|outlook|forecast)\b
guidance_cut    \b(?:lower|reduc|cut|trim|slash)\w*\b[^.]{0,40}\b(?:guidance|outlook|forecast)\b
earnings_beat   \b(?:exceeded|beat|surpassed|topped|ahead of|above)\b[^.]{0,30}\b(?:expectations?|consensus|estimates?)\b
earnings_miss   \b(?:missed|below|short of|fell short of)\b[^.]{0,30}\b(?:expectations?|consensus|estimates?)\b
```

### They match, but on the wrong sentences

Running the patterns over the 516 locally stored filings **[verified]**:

| class | filings matched |
|---|---|
| guidance_raise | 31 |
| guidance_cut | 20 |
| earnings_beat | 68 |
| earnings_miss | 107 |

So the vocabulary is present. The matches are not events. Every example
inspected was boilerplate:

| class | matched text | why it is not an event |
|---|---|---|
| guidance_raise | "we will also need to accurately **forecast**, purchase, warehouse and transport components" | "forecast" as a verb, not a guidance revision |
| guidance_cut | "Our future revenue and profitability may be substantially **reduced** relative to this **outlook**" | a risk factor, not a guidance cut |
| earnings_beat | "amounts **above** management's **expectations**" | an indemnification clause |
| earnings_miss | "if our operating results are **below** the **expectations** of securities analysts" | a risk factor |

**This is the same failure mode as the rest of the rule detector** — matching
vocabulary rather than events. The difference is that for acquisitions the
sampler still produced enough real positives to label; here it did not.

### The corpus does not contain the right filing type

The index holds 10-K, 10-Q and 8-K filings **[verified]**:

| form | count |
|---|---|
| 10-K | 293 |
| 10-Q | 906 |
| 8-K | 835 |

Guidance revisions are announced in **earnings press releases**, which are
filed as **8-K Item 2.02** (Results of Operations and Financial Condition) with
an exhibit 99.1. The 8-Ks in the corpus were collected for other items.

**[assumption]** The 8-Ks present are mostly Item 5.02 (management changes) and
Item 8.01 (other events). This was not verified per filing.

## 3. Diagnosis

| possible cause | verdict |
|---|---|
| Candidate-generation rules | **contributing** — the patterns match boilerplate |
| Filing types | **primary** — earnings releases are not in the corpus |
| Sampling methodology | not the cause — stratification would have drawn them |
| Annotation definitions | not the cause — the rubric defines all four |
| Missing financial reference data | **contributing** for beat/miss |

**The primary cause is the corpus.** Guidance and beat/miss events live in
earnings releases, and the corpus does not contain them.

**The secondary cause is the rules.** Even with the right filings, the current
patterns would match risk factors. A rule that fires on "may be substantially
lower than expected" is not detecting a guidance cut.

## 4. What beat and miss actually require

A beat or a miss is a comparison against an **expectation**. The filing rarely
states the expectation; it states the result.

| source of expectation | available? |
|---|---|
| Analyst consensus (e.g. IBES, Zacks) | no — commercial data |
| Company's own prior guidance | sometimes, in the prior quarter's release |
| Management's stated expectation in the same release | sometimes |

**Recommendation:** do not attempt `earnings_beat` / `earnings_miss` without a
consensus source. A model trained on "revenue grew 12%" labelled as a beat would
learn that growth equals a beat, which is false — a company can grow and still
miss.

**This class pair should be deferred, not faked.**

## 5. Targeted collection plan

### For `guidance_raise` and `guidance_cut`

1. **Collect 8-K Item 2.02 filings.** These are earnings releases. The existing
   collector supports form filtering; Item filtering needs a small extension to
   `app/ingestion/collect.py`.
2. **Target 20–30 issuers** across sectors, 2 years, to get ~100 releases.
3. **Extract the guidance sentence** — usually in the outlook section, phrased
   as "we expect", "we now expect", "we are raising/lowering our outlook".
4. **Label with the frozen rubric.** A guidance revision is an event when the
   company states a change in expectation, not when it restates the prior
   quarter's.

**Expected yield:** roughly 30–50% of earnings releases contain a guidance
statement. 100 releases should give 30–50 examples, enough for a class.

### For `earnings_beat` and `earnings_miss`

**Defer.** Without consensus data there is no ground truth. Options if the class
is required later:

1. Buy or license consensus estimates.
2. Use the company's own prior guidance as the expectation, and label
   "reported above/below its own prior guidance" — a different, narrower class.
3. Drop the two classes from the taxonomy.

**Recommendation:** option 3 for now. A six-class taxonomy with real examples
beats a ten-class taxonomy with four empty classes.

## 6. What this means for the roadmap

- **Phase 2 (binary)** is unaffected. Event vs non-event does not need these
  classes.
- **Phase 3** becomes: collect 8-K Item 2.02 filings, label guidance revisions,
  defer beat/miss.
- **Phase 5 (multiclass)** should target **six classes**, not ten, until
  consensus data exists.

## 7. What was not done

- No filings were collected.
- No labels were created.
- No examples were synthesised.

The counts in section 2 are rule matches, not events. They are reported to show
that the vocabulary is present and the rules are wrong, not to suggest the
classes are populated.
