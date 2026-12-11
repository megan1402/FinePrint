# Missing event categories

Why four of the ten event classes have no labelled examples, and what to do
about it. Phase 3 of the Hugging Face roadmap.

**Status: investigation complete (2026-12-10). One pipeline bug fixed; no new
filings collected, no labels created.**

---

## 1. The four classes

| class | labelled examples (of 297) |
|---|---|
| `guidance_raise` | 0 |
| `guidance_cut` | 0 |
| `earnings_beat` | 0 |
| `earnings_miss` | 0 |

## 2. Headline: the documents were on disk and never read

An earlier version of this file blamed the corpus ("earnings releases are not
in it"). **That was wrong.** Checked against the index and the files
**[verified]**:

| | count |
|---|---|
| 8-K filings indexed | 835 |
| 8-K filings with the primary document on disk | 60 |
| of those, Item 2.02 (Results of Operations) | **24**, from 10 issuers |
| of those, with the EX-99.1 press release on disk | **24** |
| labelled rows that come from any 8-K | 3 |

The collector saves each EX-99.1 next to its 8-K's primary document. But every
corpus reader (`sample_events.collect_events`, `sample_passages.collect_documents`,
`event_study.events_from_index`) read only the index's `local_path`, which is
the **8-K cover page**. For an earnings release that page says *"see Exhibit
99.1"* and nothing else. The press release, with the results and the outlook,
was never scanned, so no candidates came from it and nothing was sampled for
labelling.

**Fixed:** `store.filing_documents()` returns the primary document and its
stored exhibits, and all three readers use it. Test
`test_events_from_index_reads_an_8k_exhibit` fails on the old behaviour.

### Candidates the fix adds

Rule-detector candidates in the 24 press-release exhibits (precision filters
on). Before the fix none of these could be sampled **[verified]**:

| class | candidates |
|---|---|
| acquisition | 7 |
| earnings_beat | 4 |
| guidance_raise | 3 |
| guidance_cut | 3 |
| divestiture | 2 |
| restructuring | 2 |

These are rule matches, not events: §3 shows which are real.

Corpus-wide, all forms (508 candidates in total). The exhibit column was 0
before the fix; it includes exhibits of non-earnings 8-Ks as well:

| class | 10-K | 10-Q | 8-K cover | 8-K exhibit |
|---|---|---|---|---|
| acquisition | 149 | 177 | 1 | 9 |
| restructuring | 28 | 27 | 0 | 2 |
| legal_or_regulatory | 26 | 36 | 0 | 0 |
| divestiture | 8 | 12 | 0 | 2 |
| guidance_raise | 3 | 4 | 0 | 3 |
| guidance_cut | 1 | 3 | 0 | 3 |
| earnings_beat | 2 | 3 | 0 | 4 |
| earnings_miss | 3 | 0 | 0 | 0 |
| management_change | 1 | 0 | 0 | 1 |

The guidance and beat/miss matches in 10-Ks and 10-Qs are boilerplate
("adoption of this new [accounting] guidance", risk factors), as the
earlier audit found. The real examples are in the exhibits.

## 3. Finding per class

Evidence below is from the 24 Item 2.02 press releases, read in full.

### `guidance_raise` — present, rare, rubric gap

- **Evidence:** META raises an outlook in both releases: *"We are raising our
  expense outlook to incorporate the $9.9 billion charge related to legal
  proceedings"* (2026-10-21); *"we expect our tax rate … to be between 15-17%,
  an increase from our prior outlook of 13-16%"* (2026-07-29).
- **Not found:** a revenue or earnings guidance raise. No issuer in the corpus
  revises full-year revenue guidance in these releases.
- **Rubric gap:** the rubric says only *"the company states a change in
  outlook"*. Raising an **expense** or **tax-rate** outlook is negative news;
  whether it is a `guidance_raise` is undefined. This must be settled before
  labelling, or the class will mean two opposite things.
- **Cause of zero labels:** the exhibit bug (primary). Rare in this corpus
  (secondary).

### `guidance_cut` — absent from this corpus

- **Evidence:** no guidance cut in any of the 24 releases. The single pattern
  match (META, 2026-07-29) is *"raising the lower-end of our expense outlook"*:
  a raise, not a cut.
- **Cause:** the filings. Ten large-cap technology issuers in a strong 2026
  did not cut guidance. Not a sampling, rubric or detector problem.
- **Collection needed:** yes. Cuts come from weaker periods or sectors; see §5.

### `earnings_beat` — present, but only against the company's own guidance

- **Evidence:** five releases state results against the issuer's own prior
  guidance: AMD (*"revenue exceeding the high end of our guidance"*,
  2026-11-03), Intel twice (*"exceeding our financial guidance"*, 2026-07-23;
  *"Revenue, gross margin and earnings per share exceeded guidance"*,
  2026-10-29), Microsoft twice (*"Results exceeded expectations across revenue,
  operating income, and earnings per share"*, 2026-10-28; the 2026-07-29
  release compares results with *"our forward-looking guidance provided on
  April 29, 2026"*).
- **Not found:** any reference to analyst consensus. Zero releases mention
  consensus or Street estimates.
- **Cause of zero labels:** the exhibit bug. Also a definition problem: the
  rubric does not say whether "beat" means beat consensus or beat own guidance.
  Only the second is observable in filings.

### `earnings_miss` — absent, and structurally unlikely

- **Evidence:** no release says results fell short of guidance or
  expectations.
- **Cause:** companies state beats and stay silent on misses. A miss is
  observable only by comparing reported results with the prior quarter's
  guidance range, numerically, not from a sentence.
- **Collection would not fix it.** It needs a numeric comparison, not more
  text.

### Also found: guidance *issuance* is common

12 of 24 releases (AMD, Amazon, Broadcom, Intel, META, NVIDIA, two each) issue
new numeric guidance (*"Revenue is expected to be
$108.0 billion"* NVIDIA; *"We expect fourth quarter 2026 total revenue to be in
the range of $73-76 billion"* META). These are not raises or cuts: next
quarter's guidance has no prior figure to compare against. Apple, Alphabet,
Tesla and Microsoft give no numeric guidance in the release at all (Microsoft
gives it on the call).

## 4. Diagnosis

| possible cause | verdict |
|---|---|
| Corpus reader ignored exhibits | **primary, fixed** |
| Filing selection (issuers, period) | **primary for `guidance_cut`** |
| Rubric definition | **blocking** for `guidance_raise` direction and `earnings_beat` reference point |
| Candidate-generation rules | contributing: patterns also match risk-factor boilerplate in 10-Ks |
| Sampling methodology | not the cause: stratification draws every class it is given |
| Missing reference data | **blocking** for consensus-based beat and for `earnings_miss` |

## 5. Recommended next steps

In order of cost:

1. **Label what is already on disk.** Re-run `make sample-events` now that
   exhibits are read, and label the press-release candidates with the frozen
   rubric. No collection needed.
2. **Settle the rubric before labelling the guidance classes.** Two decisions:
   - does a raised expense or tax-rate outlook count as `guidance_raise`?
     (Recommendation: no. Restrict both guidance classes to revenue, earnings or
     margin guidance; label others `none`.)
   - does `earnings_beat` mean "beat own prior guidance"? (Recommendation: yes,
     and say so; it is the only version observable in filings.)
3. **Collect more 8-K Item 2.02 filings** for `guidance_cut`: widen beyond
   large-cap tech and back to 2022–2023, when cuts were common. The collector
   already fetches EX-99.1; only the 60 of 835 indexed 8-Ks are on disk, so
   start by downloading the rest.
4. **Defer `earnings_miss`**, and consensus-based beats, until there is a
   numeric guidance-vs-actual comparison or a consensus source. Do not label
   growth as a beat.

**For Phase 8** (event type classification, formerly Phase 5): train only the
classes that reach the minimum count. Precise definitions for the guidance and
beat classes, separating expense guidance from revenue or earnings guidance and
consensus beats from guidance beats, are proposed in
[`huggingface-roadmap.md`](huggingface-roadmap.md) §11 and not yet applied.

## 6. What was not done

- No new filings collected; no labels created; no examples synthesised.
- The rubric was not changed; §5 step 2 is a proposal for the user.
- The other 775 indexed 8-Ks were not downloaded, so their item mix is unknown.
