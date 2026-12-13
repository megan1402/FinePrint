"""Building the silver candidate pool (offline; no corpus, no API)."""

from __future__ import annotations

import hashlib
from collections import Counter

from app.evaluation.silver_pool import (
    Document,
    build_pool,
    candidates,
    item_codes,
    quotas,
)

FILLER = (
    " This sentence pads the paragraph to a usable passage length for tests."
    " A second sentence keeps every line above the minimum."
)


def h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def by_heading(text: str) -> list[tuple[str, str]]:
    """Sections are blocks separated by '##KEY' lines; none -> whole document."""
    if "##" not in text:
        return [("item_document", text)]
    sections = []
    for block in text.split("##")[1:]:
        key, _, body = block.partition("\n")
        sections.append((key.strip(), body))
    return sections


def doc(
    ticker: str,
    text: str,
    *,
    form: str = "8-K",
    items: str | None = None,
    name: str = "primary",
    accession: str = "acc",
) -> Document:
    return Document(
        ticker=ticker,
        accession_number=f"{accession}-{ticker}",
        form=form,
        filing_date="2025-03-01",
        report_date=None,
        items=items,
        name=name,
        text=text,
    )


def test_item_codes_split_the_edgar_string():
    assert item_codes("2.01,9.01") == ["2.01", "9.01"]
    assert item_codes(None) == []


def test_an_item_section_lands_in_its_stratum_and_in_random():
    text = "##item_5.02\nOur chief financial officer resigned." + FILLER
    found = candidates(
        doc("ACME", text, items="5.02,9.01"), content_hash=h, sections=by_heading
    )

    assert len(found["8k_officer_change"]) == 1
    assert len(found["random"]) == 1


def test_a_press_release_of_a_results_filing_is_in_the_results_stratum():
    text = "Revenue grew and the company raised its full-year outlook." + FILLER
    found = candidates(
        doc("ACME", text, items="2.02,9.01", name="ex99.htm"),
        content_hash=h,
        sections=by_heading,
    )

    assert "8k_results" in found
    assert "kw_guidance" in found


def test_keywords_target_legal_passages_in_periodic_filings():
    text = "The company reached a settlement of the class action lawsuit." + FILLER
    found = candidates(
        doc("ACME", text, form="10-Q"), content_hash=h, sections=by_heading
    )

    assert "kw_legal" in found
    assert "kw_guidance" not in found  # guidance is searched in 8-Ks only


def test_quotas_add_up_and_keep_the_random_share():
    plan = quotas(1000, 0.4)

    assert sum(plan.values()) == 1000
    assert plan["random"] >= 400


def test_pool_excludes_gold_text_balances_issuers_and_never_repeats():
    docs = [
        doc(t, f"{t} passage number {i}.{FILLER}", form="10-K", accession=f"a{i}")
        for t in ("AAA", "BBB", "CCC")
        for i in range(30)
    ]
    gold_text = f"AAA passage number 0.{FILLER}"

    pool, available = build_pool(
        docs,
        total=30,
        random_share=1.0,
        seed=1,
        excluded_ids={h(gold_text)},
        sectors={"AAA": "energy"},
        content_hash=h,
        sections=by_heading,
    )

    ids = [p.id for p in pool]
    assert len(ids) == len(set(ids)) == 30
    assert h(gold_text) not in ids
    assert set(Counter(p.ticker for p in pool).values()) == {10}
    assert available["random"] == 3 * 30 - 1  # one passage each, gold excluded


def test_pool_is_reproducible_with_the_same_seed():
    docs = [doc("AAA", "\n".join(f"Line {i}.{FILLER}" for i in range(50)), form="10-K")]

    def run() -> list[str]:
        pool, _ = build_pool(
            docs,
            total=10,
            random_share=1.0,
            seed=7,
            excluded_ids=set(),
            sectors={},
            content_hash=h,
            sections=by_heading,
        )
        return [p.id for p in pool]

    assert run() == run()


def test_random_keeps_only_a_few_passages_per_document():
    text = "\n".join(f"Line {i}.{FILLER}" for i in range(50))
    found = candidates(
        doc("AAA", text, form="10-K"), content_hash=h, sections=by_heading
    )

    assert len(found["random"]) == 3
