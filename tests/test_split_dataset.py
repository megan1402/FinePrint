"""Tests for :mod:`app.models.split_dataset`.

Every case builds its own snippets, so the assertions describe the grouping
rules rather than the current contents of ``data/consolidated``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.models import split_dataset as mod
from app.models.consolidate import CanonicalSnippet, SourceRecord, content_hash


def snippet(
    text: str,
    label: str = "none",
    *,
    ticker: str | None = None,
    source_id: str | None = None,
) -> CanonicalSnippet:
    canonical_id = content_hash(text)
    record = SourceRecord(
        source_file="test",
        source_id=source_id or canonical_id,
        label=label,
        ticker=ticker,
        accession_number=None,
        section_key=None,
        detected_type=None,
    )
    return CanonicalSnippet(
        canonical_id=canonical_id,
        text=text,
        label=label,
        sources=(record,),
    )


# --- Grouping --------------------------------------------------------------


def test_rows_with_the_same_ticker_share_a_group():
    snippets = [
        snippet("First sentence.", ticker="AMD"),
        snippet("Second sentence.", ticker="AMD"),
    ]

    groups = mod.group_near_duplicates(snippets)

    assert len(set(groups.values())) == 1


def test_rows_with_different_tickers_are_separate_groups():
    snippets = [
        snippet("First sentence.", ticker="AMD"),
        snippet("Second sentence.", ticker="NVDA"),
    ]

    groups = mod.group_near_duplicates(snippets)

    assert len(set(groups.values())) == 2


def test_near_duplicates_share_a_group_even_with_different_tickers():
    snippets = [
        snippet(
            "Our business is exposed to the burden and risks associated with "
            "litigation, investigations, and regulatory proceedings.",
            ticker="AMD",
        ),
        snippet(
            "Our business is exposed to the burden and risks associated with "
            "litigation, investigations and regulatory proceedings.",
            ticker="NVDA",
        ),
    ]

    groups = mod.group_near_duplicates(snippets, threshold=0.9)

    assert len(set(groups.values())) == 1


def test_grouping_is_transitive():
    snippets = [
        snippet("alpha beta gamma delta epsilon", ticker="A"),
        snippet("alpha beta gamma delta zeta", ticker="B"),
        snippet("alpha beta gamma delta eta", ticker="C"),
    ]

    groups = mod.group_near_duplicates(snippets, threshold=0.5)

    assert len(set(groups.values())) == 1


def test_rows_without_a_ticker_are_their_own_group():
    snippets = [
        snippet("First sentence."),
        snippet("Second sentence."),
    ]

    groups = mod.group_near_duplicates(snippets)

    assert len(set(groups.values())) == 2


def test_group_key_is_the_smallest_canonical_id():
    snippets = [
        snippet("First sentence.", ticker="AMD"),
        snippet("Second sentence.", ticker="AMD"),
    ]

    groups = mod.group_near_duplicates(snippets)

    assert set(groups.values()) == {min(groups)}


# --- Splitting -------------------------------------------------------------


def test_split_keeps_every_row():
    snippets = [
        snippet(f"Sentence {index}.", ticker=f"T{index}") for index in range(10)
    ]

    split = mod.split_grouped(snippets, validation_fraction=0.2)

    assert len(split.train) + len(split.validation) == len(snippets)


def test_split_does_not_put_a_group_on_both_sides():
    snippets = [
        snippet(f"Sentence {index}.", ticker=f"T{index}") for index in range(10)
    ]

    split = mod.split_grouped(snippets, validation_fraction=0.2)

    assert set(split.train_groups).isdisjoint(split.validation_groups)


def test_split_keeps_same_ticker_rows_together():
    snippets = [
        snippet("AMD one.", ticker="AMD"),
        snippet("AMD two.", ticker="AMD"),
        snippet("NVDA one.", ticker="NVDA"),
        snippet("MSFT one.", ticker="MSFT"),
    ]

    split = mod.split_grouped(snippets, validation_fraction=0.5)

    amd_in_train = all(
        any(record.ticker == "AMD" for record in item.sources) for item in split.train
    )
    amd_in_validation = all(
        any(record.ticker == "AMD" for record in item.sources)
        for item in split.validation
    )
    assert amd_in_train or amd_in_validation


def test_split_is_reproducible_for_a_seed():
    snippets = [
        snippet(f"Sentence {index}.", ticker=f"T{index}") for index in range(10)
    ]

    first = mod.split_grouped(snippets, seed=7)
    second = mod.split_grouped(snippets, seed=7)

    assert first.validation_groups == second.validation_groups


def test_split_differs_for_a_different_seed():
    snippets = [
        snippet(f"Sentence {index}.", ticker=f"T{index}") for index in range(20)
    ]

    first = mod.split_grouped(snippets, seed=1)
    second = mod.split_grouped(snippets, seed=2)

    assert first.validation_groups != second.validation_groups


def test_split_never_empties_either_side():
    snippets = [snippet("One.", ticker="A"), snippet("Two.", ticker="B")]

    split = mod.split_grouped(snippets, validation_fraction=0.99)

    assert split.train
    assert split.validation


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.5])
def test_split_rejects_an_invalid_fraction(fraction: float):
    snippets = [snippet("One.", ticker="A"), snippet("Two.", ticker="B")]

    with pytest.raises(ValueError, match="validation_fraction"):
        mod.split_grouped(snippets, validation_fraction=fraction)


def test_split_requires_two_groups():
    snippets = [snippet("One.", ticker="A"), snippet("Two.", ticker="A")]

    with pytest.raises(ValueError, match="at least two groups"):
        mod.split_grouped(snippets)


# --- Writing ---------------------------------------------------------------


def test_write_split_creates_both_files(tmp_path: Path):
    snippets = [
        snippet(f"Sentence {index}.", ticker=f"T{index}") for index in range(10)
    ]
    split = mod.split_grouped(snippets, validation_fraction=0.2)

    mod.write_split(split, tmp_path)

    assert (tmp_path / "train.jsonl").exists()
    assert (tmp_path / "validation.jsonl").exists()


def test_write_split_records_the_ticker(tmp_path: Path):
    snippets = [snippet("One.", ticker="AMD"), snippet("Two.", ticker="NVDA")]
    split = mod.split_grouped(snippets, validation_fraction=0.5)

    mod.write_split(split, tmp_path)

    rows = [
        json.loads(line)
        for name in ("train", "validation")
        for line in (tmp_path / f"{name}.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert {row["ticker"] for row in rows} == {"AMD", "NVDA"}


# --- Round trip ------------------------------------------------------------


def test_load_dataset_round_trips_provenance(tmp_path: Path):
    path = tmp_path / "dataset.jsonl"
    path.write_text(
        json.dumps(
            {
                "canonical_id": "abc123",
                "text": "We raised guidance.",
                "label": "guidance_raise",
                "source_files": ["a", "b"],
                "source_ids": ["x1", "y1"],
                "ticker": "AMD",
            }
        )
        + "\n"
    )

    snippets = mod._load_dataset(path)

    assert len(snippets) == 1
    assert snippets[0].canonical_id == "abc123"
    assert [record.source_file for record in snippets[0].sources] == ["a", "b"]
    assert [record.source_id for record in snippets[0].sources] == ["x1", "y1"]
