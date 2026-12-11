# Fresh test set collection strategy

How to build an independent test set that has never influenced model selection.

**Status: strategy only. No filings collected, no labels created.**

---

## 1. Why a fresh set is needed

The current test partition (`holdout_test.jsonl`, 70 rows, 12 issuers) has been
used for model selection. The label correction on 2026-11-29 was informed by
looking at test-partition disagreements. That makes it a development set in
everything but name.

A final evaluation on it would be optimistic by an unknown amount.

## 2. The constraint

The corpus has 41 issuers. 30 are used by the development and test partitions.
**Only NFLX and NKE are unused by any labelled file** **[verified]**.

Two issuers is not a test set. The universe has to grow.

## 3. Collection plan

### Target

**10–20 additional issuers**, across sectors not already represented.

Current coverage is heavy in semiconductors (AMD, NVDA, AMAT, LRCX, KLAC, MU,
QCOM, TXN, INTC), software (MSFT, GOOGL, META, CRM, ADBE) and consumer (KO, PEP,
PG, WMT, MCD, NKE).

Under-represented: **financials, industrials, energy, healthcare, telecoms,
retail (non-consumer-staples)**.

### Suggested universe

| sector | candidates | why |
|---|---|---|
| Financials | JPM, GS, BAC | Different event vocabulary; heavy legal/regulatory |
| Industrials | CAT, GE, HON | Restructuring and divestiture heavy |
| Energy | XOM, CVX | Already have CVX; add XOM for a pair |
| Healthcare | JNJ, PFE, MRK | JNJ present; add PFE, MRK |
| Telecoms | T, VZ | VZ present; add T |
| Retail | HD, TGT, COST | HD present; add TGT, COST |

**Recommendation:** 12 issuers, 2 per sector, none already in any labelled file.

### Forms and volume

| form | per issuer | why |
|---|---|---|
| 10-K | 2 | Annual: restructuring, divestiture, legal |
| 10-Q | 4 | Quarterly: acquisitions, guidance |
| 8-K | 4 | Event-driven: management, legal, earnings |

**Total:** 12 issuers × 10 filings = 120 filings.

### Command

```bash
export SEC_USER_AGENT="Your Name your@email.com"
make collect TICKERS="JPM GS CAT GE PFE MRK T TGT COST XOM HON" LIMIT=10
make index
```

**[assumption]** `LIMIT=10` returns the 10 most recent filings per issuer,
which will be a mix of forms. Verify the form distribution after collection and
top up if 8-Ks are missing.

## 4. Sampling

Two samples, kept separate.

### Representative sample

Drawn from **passages**, not from detections, so it measures what the extractor
misses as well as what it finds. This is the number that describes production
performance.

- 3 passages per filing × 120 filings = 360 candidate passages
- Deduplicated by normalised text
- Expected: ~300 distinct passages, ~15% events

### Enriched challenge sample

Drawn from **detections**, stratified by class, so rare classes are represented.
This measures precision on what the extractor claims.

- 150 detected events, stratified
- Includes hard negatives: historical references, headings, boilerplate

**The two must never be combined into one number.** A representative sample
gives corpus-wide precision; an enriched sample gives precision on detections.
Mixing them produces a figure that describes neither.

## 5. Independence guarantees

| guarantee | how |
|---|---|
| No training overlap | Issuers chosen from outside all labelled files |
| No validation overlap | Same |
| No exact duplicates | Deduplicate by content hash |
| No near-duplicates | Jaccard ≥ 0.9 against the training pool |
| Frozen rubric | Label with `2026-11-29.1`, no changes during labelling |
| Provenance | Filing date, accession, issuer, section recorded per row |

**Verification step:** after sampling, run the consolidation module against the
new set plus the training pool and assert zero overlap. This is a test, not a
manual check.

## 6. What must not happen

- **No model selection on this set.** Not for choosing between FinBERT and
  DistilBERT, not for threshold tuning, not for prompt changes.
- **No rubric refinement.** If a passage is ambiguous, label it `skip` and note
  it. Do not change the rubric and re-label.
- **No peeking.** The set is labelled, frozen, and only then scored.

## 7. Sequencing

The brief is explicit that this does not block Phase 2. The order is:

1. **Now:** collect the filings, so they are in the index.
2. **Phase 2:** train the binary classifier on the existing consolidated data.
3. **Phase 9** (formerly Phase 6): label the fresh set, freeze the model,
   evaluate once.

Under the revised roadmap (2026-12-10), the fresh issuers are **reserved in
Phase 5**, before any DeepSeek silver labelling. **Reserved on 2026-12-10:** GS,
BAC (financials); HON, RTX (industrials); COP, SLB (energy); PFE, MRK
(healthcare); TMUS, CMCSA (telecoms); TGT, COST (retail). None is in the
corpus. This replaces the suggested universe above, which included issuers
already in the corpus (JPM, CAT, GE, XOM, T, HD). The list lives in
`backend/app/evaluation/reserved.py`. Silver is never drawn from
them, and DeepSeek and the HF pipeline are scored on identical test rows.

Collecting early is cheap and means the set exists when it is needed. Labelling
early would risk contaminating it with knowledge from Phase 2.

## 8. Cost

| step | effort |
|---|---|
| Collection | 10 minutes, automated |
| Passage sampling | 5 minutes |
| Labelling, representative | ~300 passages, 2–3 hours |
| Labelling, enriched | ~150 events, 1–2 hours |
| Verification | automated |

**Total:** half a day of human time, mostly labelling.

## 9. Open question

**Should the fresh set replace `holdout_test.jsonl` or sit alongside it?**

- **Replace:** one test set, clean. The old one becomes development data.
- **Alongside:** two test sets, one contaminated and one clean. More confusing.

**Recommendation:** replace. Rename the current `holdout_test.jsonl` to
`holdout_test_contaminated.jsonl` and document why, so the history is visible
but nothing accidentally scores against it.
