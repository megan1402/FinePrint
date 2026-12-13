from pathlib import Path

import pytest

from app.annotation.silver_label import (
    agreement_summary,
    labels_path,
    pool_inputs,
    select_audit,
)


def pool_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "id": "x1",
        "text": "The Company completed the acquisition of Acme on March 3, 2024.",
        "context": "Item 2.01",
        "ticker": "JNJ",
        "accession_number": "0000-24-1",
        "form": "8-K",
        "filing_date": "2024-03-05",
        "report_date": "2024-03-03",
        "items": "2.01",
        "section_key": "item_2_01",
        "stratum": "8k_acquisition_or_disposal",
    }
    row.update(overrides)
    return row


def test_pool_inputs_carry_text_and_dates_but_no_label():
    [(snippet, filing)] = pool_inputs([pool_row()])

    assert snippet.id == "x1" and snippet.label is None
    assert snippet.context == "Item 2.01"
    assert (filing.form, filing.filing_date) == ("8-K", "2024-03-05")


def test_pool_inputs_refuse_reserved_issuers():
    with pytest.raises(ValueError, match="reserved"):
        pool_inputs([pool_row(ticker="GS")])


def test_select_audit_takes_every_rare_class_and_a_random_share():
    labels = {f"n{i:02}": "none" for i in range(80)}
    labels |= {f"o{i:02}": "officer_change" for i in range(15)}
    labels |= {"a1": "acquisition", "a2": "acquisition", "s1": "skip"}

    chosen = select_audit(labels, share=0.1, rare_below=3, seed=1)

    assert chosen["a1"] == chosen["a2"] == "rare:acquisition"
    assert "s1" not in chosen or chosen["s1"] == "random"
    assert sum(1 for why in chosen.values() if why == "random") == round(0.1 * 98)
    # Seeded: the same call gives the same sample.
    assert select_audit(labels, share=0.1, rare_below=3, seed=1) == chosen


def test_agreement_summary_counts_only_shared_passages():
    first = {"a": "none", "b": "acquisition", "c": "officer_change", "d": "none"}
    second = {"a": "none", "b": "acquisition", "c": "none"}

    result = agreement_summary(first, second)

    assert result["shared"] == 3
    assert result["agree"] == 2
    assert result["both_events_same_class"] == 1
    assert result["disagreements"] == {"officer_change -> none": 1}


def test_labels_path_is_outside_the_gold_fixtures():
    path = labels_path("deepseek-flash")

    assert path.parts[-3:-1] == ("silver", "labels")
    assert "fixtures" not in path.parts


def test_relative_resolves_paths_given_relative_to_backend(monkeypatch):
    from app.annotation.silver_label import ROOT, _relative

    monkeypatch.chdir(ROOT / "backend")

    assert _relative(Path("../data/silver/x.json")) == "data/silver/x.json"
