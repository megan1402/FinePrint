"""Finding the gold rows that rubric 2026-12-10.1 may change."""

from __future__ import annotations

from datetime import date

import pytest

from app.models.rubric_review import (
    FilingFacts,
    GoldRow,
    covered_period_start,
    flag_row,
    mentioned_dates,
)


def gold(
    text: str,
    label: str = "acquisition",
    *,
    accession: str | None = "acc-1",
) -> GoldRow:
    return GoldRow(
        canonical_id="c1",
        text=text,
        label=label,
        original_labels=(label,),
        source_files=("holdout_test",),
        source_ids=("ev0001",),
        accession_numbers=(accession,),
        section_keys=("part_i_item_2",),
        ticker="ACME",
    )


QUARTER = FilingFacts(
    form="10-Q", filing_date=date(2026, 10, 30), report_date=date(2026, 9, 28)
)
ANNUAL = FilingFacts(
    form="10-K", filing_date=date(2027, 2, 20), report_date=date(2026, 12, 31)
)


# --- dates ------------------------------------------------------------------


def test_mentioned_dates_reads_full_dates_and_month_years():
    text = "On November 22, 2023, we closed; in July 2025 we sold; 3 March 2026 too."

    # A month without a day is read as its last day: the latest it could be.
    assert mentioned_dates(text) == [
        date(2023, 11, 22),
        date(2025, 7, 31),
        date(2026, 3, 3),
    ]


def test_mentioned_dates_reads_years_after_a_preposition():
    assert mentioned_dates("In 2019 we acquired Mellanox; during fiscal 2024 too.") == [
        date(2019, 12, 31),
        date(2024, 12, 31),
    ]


def test_mentioned_dates_ignores_bare_numbers():
    assert mentioned_dates("We paid $2023 million for 1,500 units.") == []


@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        (QUARTER, date(2026, 6, 29)),  # fiscal quarter: 3 months back
        (ANNUAL, date(2026, 1, 1)),  # fiscal year: 12 months back
        # An 8-K earnings release reports a quarter: also 3 months back.
        (
            FilingFacts(
                form="8-K", filing_date=date(2026, 5, 1), report_date=date(2026, 4, 29)
            ),
            date(2026, 1, 30),
        ),
    ],
)
def test_covered_period_start_by_form(facts: FilingFacts, expected: date):
    assert covered_period_start(facts) == expected


def test_covered_period_start_unknown_without_report_date():
    assert (
        covered_period_start(
            FilingFacts(form="10-Q", filing_date=None, report_date=None)
        )
        is None
    )


# --- flags ------------------------------------------------------------------


def test_a_dated_event_before_the_period_is_flagged_historical():
    row = gold("On November 22, 2023, we completed the acquisition of VMware.")

    assert flag_row(row, QUARTER) == ["possible_historical_restatement"]


def test_an_event_inside_the_period_is_not_flagged():
    row = gold("In August 2026, we completed the acquisition of Acme.")

    assert flag_row(row, QUARTER) == []


def test_a_none_row_is_not_flagged_historical():
    row = gold("On November 22, 2023, we completed the acquisition of VMware.", "none")

    assert flag_row(row, QUARTER) == []


def test_an_event_without_filing_facts_is_flagged_for_lack_of_them():
    row = gold("In August 2026, we completed the acquisition of Acme.", accession=None)

    assert flag_row(row, None) == ["event_without_filing_metadata"]


@pytest.mark.parametrize(
    "text",
    [
        "We are raising our full-year revenue outlook.",
        "Revenue exceeded the high end of our guidance.",
        "EPS beat the consensus estimate.",
        "We are withdrawing our guidance.",
        "Results exceeded expectations.",
    ],
)
def test_guidance_and_beat_vocabulary_is_flagged_for_any_label(text: str):
    assert "guidance_or_beat_vocabulary" in flag_row(gold(text, "none"), QUARTER)


def test_accounting_guidance_is_not_guidance_vocabulary():
    row = gold("In September 2025, the FASB issued accounting guidance.", "none")

    assert flag_row(row, QUARTER) == []


def test_plain_forward_looking_text_is_not_guidance_vocabulary():
    row = gold("We expect to continue investing in research.", "none")

    assert flag_row(row, QUARTER) == []
