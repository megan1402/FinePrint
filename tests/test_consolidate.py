"""Tests for :mod:`app.models.consolidate`.

No network, no model, no fixture files on disk: every case builds its own
snippets so the assertions describe the consolidation rules rather than the
current contents of ``tests/fixtures``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.evaluation.gold import GoldSnippet
from app.models import consolidate as mod


def snippet(
    snippet_id: str,
    text: str,
    label: str | None = None,
    *,
    ticker: str | None = None,
) -> GoldSnippet:
    return GoldSnippet(id=snippet_id, text=text, label=label, ticker=ticker)


# --- Normalisation and hashing ---------------------------------------------


def test_normalise_collapses_whitespace_and_case():
    assert mod.normalise("  We  Raised\nGuidance. ") == "we raised guidance."


def test_content_hash_ignores_whitespace_and_case():
    assert mod.content_hash("We raised guidance.") == mod.content_hash(
        "  we   RAISED guidance.  "
    )


def test_content_hash_differs_for_different_text():
    assert mod.content_hash("We raised guidance.") != mod.content_hash(
        "We cut guidance."
    )


def test_content_hash_is_twelve_hex_characters():
    value = mod.content_hash("anything")
    assert len(value) == 12
    assert all(character in "0123456789abcdef" for character in value)


# --- Merging ---------------------------------------------------------------


def test_identical_texts_merge_into_one_canonical_snippet():
    sources = [
        ("a", [snippet("x1", "We raised guidance.", "guidance_raise")]),
        ("b", [snippet("y1", "we  raised   guidance.", "guidance_raise")]),
    ]

    canonical, audit = mod.consolidate(sources)

    assert len(canonical) == 1
    assert audit.rows_read == 2
    assert audit.distinct_texts == 1
    assert audit.exact_duplicates == 1
    assert len(canonical[0].sources) == 2


def test_canonical_id_is_the_content_hash():
    sources = [("a", [snippet("x1", "We raised guidance.", "guidance_raise")])]

    canonical, _ = mod.consolidate(sources)

    assert canonical[0].canonical_id == mod.content_hash("We raised guidance.")


def test_canonical_id_is_independent_of_source_ids():
    first, _ = mod.consolidate([("a", [snippet("ev0001", "Same text.", "none")])])
    second, _ = mod.consolidate([("b", [snippet("zz9999", "Same text.", "none")])])

    assert first[0].canonical_id == second[0].canonical_id


def test_source_records_keep_provenance():
    sources = [
        (
            "holdout_test",
            [
                snippet(
                    "ev0051",
                    "We completed the acquisition.",
                    "acquisition",
                    ticker="AMD",
                )
            ],
        )
    ]

    canonical, _ = mod.consolidate(sources)

    record = canonical[0].sources[0]
    assert record.source_file == "holdout_test"
    assert record.source_id == "ev0051"
    assert record.ticker == "AMD"


def test_first_seen_text_wins():
    sources = [
        ("a", [snippet("x1", "We  raised guidance.", "guidance_raise")]),
        ("b", [snippet("y1", "We raised guidance.", "guidance_raise")]),
    ]

    canonical, _ = mod.consolidate(sources)

    assert canonical[0].text == "We  raised guidance."


# --- Contradictions --------------------------------------------------------


def test_contradictory_labels_are_reported_not_resolved():
    sources = [
        ("a", [snippet("x1", "We completed the acquisition.", "none")]),
        ("b", [snippet("y1", "We completed the acquisition.", "acquisition")]),
    ]

    canonical, audit = mod.consolidate(sources)

    assert canonical[0].label is None
    assert canonical[0].is_contradictory
    assert len(audit.contradictory) == 1


def test_contradictory_rows_are_excluded_from_the_scored_count():
    sources = [
        ("a", [snippet("x1", "Text one.", "none")]),
        ("b", [snippet("y1", "Text one.", "acquisition")]),
    ]

    _, audit = mod.consolidate(sources)

    assert audit.scored_before == 2
    assert audit.scored_after == 0


def test_skip_counts_as_a_label_for_contradiction_detection():
    sources = [
        ("a", [snippet("x1", "Ambiguous text.", "skip")]),
        ("b", [snippet("y1", "Ambiguous text.", "legal_or_regulatory")]),
    ]

    canonical, audit = mod.consolidate(sources)

    assert canonical[0].is_contradictory
    assert len(audit.contradictory) == 1


def test_agreement_on_skip_is_not_a_contradiction():
    sources = [
        ("a", [snippet("x1", "Ambiguous text.", "skip")]),
        ("b", [snippet("y1", "Ambiguous text.", "skip")]),
    ]

    canonical, audit = mod.consolidate(sources)

    assert not canonical[0].is_contradictory
    assert canonical[0].label == "skip"
    assert not canonical[0].is_scored
    assert audit.scored_after == 0


# --- Unlabelled rows -------------------------------------------------------


def test_unlabelled_rows_are_reported():
    sources = [("a", [snippet("x1", "No label yet.")])]

    canonical, audit = mod.consolidate(sources)

    assert canonical[0].is_unlabelled
    assert len(audit.unlabelled) == 1


def test_a_labelled_row_merged_with_an_unlabelled_one_takes_the_label():
    sources = [
        ("a", [snippet("x1", "Same text.", None)]),
        ("b", [snippet("y1", "Same text.", "acquisition")]),
    ]

    canonical, _ = mod.consolidate(sources)

    assert canonical[0].label == "acquisition"
    assert not canonical[0].is_contradictory


# --- Pre-rubric flagging ---------------------------------------------------


def test_labels_from_pre_rubric_files_are_flagged():
    sources = [("events_precision", [snippet("x1", "Text.", "none")])]

    canonical, audit = mod.consolidate(sources)

    assert canonical[0].is_pre_rubric
    assert len(audit.pre_rubric) == 1


def test_labels_from_current_files_are_not_flagged():
    sources = [("holdout_test", [snippet("x1", "Text.", "none")])]

    canonical, audit = mod.consolidate(sources)

    assert not canonical[0].is_pre_rubric
    assert audit.pre_rubric == []


def test_unlabelled_rows_in_a_pre_rubric_file_are_not_flagged():
    sources = [("events_precision", [snippet("x1", "Text.", None)])]

    canonical, _ = mod.consolidate(sources)

    assert not canonical[0].is_pre_rubric


# --- Id collisions ---------------------------------------------------------


def test_colliding_ids_across_files_are_reported():
    sources = [
        ("a", [snippet("ev0001", "First text.", "none")]),
        ("b", [snippet("ev0001", "Second text.", "none")]),
    ]

    _, audit = mod.consolidate(sources)

    assert audit.id_collisions == {"ev0001": ["a", "b"]}


def test_ids_unique_to_one_file_are_not_reported():
    sources = [
        ("a", [snippet("ev0001", "First text.", "none")]),
        ("b", [snippet("ev0002", "Second text.", "none")]),
    ]

    _, audit = mod.consolidate(sources)

    assert audit.id_collisions == {}


# --- Near duplicates -------------------------------------------------------


def test_near_duplicates_are_found_above_the_threshold():
    sources = [
        (
            "a",
            [
                snippet(
                    "x1",
                    "Our business is exposed to the burden and risks associated "
                    "with litigation, investigations, and regulatory proceedings.",
                    "none",
                ),
                snippet(
                    "x2",
                    "Our business is exposed to the burden and risks associated "
                    "with litigation, investigations and regulatory proceedings.",
                    "none",
                ),
            ],
        )
    ]

    _, audit = mod.consolidate(sources, near_duplicate_threshold=0.9)

    assert len(audit.near_duplicates) == 1
    _, _, similarity = audit.near_duplicates[0]
    assert similarity >= 0.9


def test_unrelated_texts_are_not_near_duplicates():
    sources = [
        (
            "a",
            [
                snippet("x1", "We raised our full-year guidance.", "guidance_raise"),
                snippet(
                    "x2",
                    "The board appointed a new chief financial officer.",
                    "management_change",
                ),
            ],
        )
    ]

    _, audit = mod.consolidate(sources, near_duplicate_threshold=0.9)

    assert audit.near_duplicates == []


def test_near_duplicates_are_sorted_by_similarity_descending():
    sources = [
        (
            "a",
            [
                snippet("x1", "alpha beta gamma delta epsilon", "none"),
                snippet("x2", "alpha beta gamma delta zeta", "none"),
                snippet("x3", "alpha beta gamma delta eta", "none"),
            ],
        )
    ]

    _, audit = mod.consolidate(sources, near_duplicate_threshold=0.5)

    similarities = [similarity for _, _, similarity in audit.near_duplicates]
    assert similarities == sorted(similarities, reverse=True)


# --- Class distributions ---------------------------------------------------


def test_class_distributions_are_counted_before_and_after():
    sources = [
        ("a", [snippet("x1", "One.", "none"), snippet("x2", "Two.", "acquisition")]),
        ("b", [snippet("y1", "One.", "none")]),
    ]

    _, audit = mod.consolidate(sources)

    assert audit.labels_before["none"] == 2
    assert audit.labels_before["acquisition"] == 1
    assert audit.labels_after["none"] == 1
    assert audit.labels_after["acquisition"] == 1


# --- Output files ----------------------------------------------------------


def test_write_dataset_contains_only_scored_rows(tmp_path: Path):
    sources = [
        (
            "a",
            [
                snippet("x1", "Scored.", "none"),
                snippet("x2", "Skipped.", "skip"),
                snippet("x3", "Unlabelled.", None),
            ],
        )
    ]
    canonical, _ = mod.consolidate(sources)
    path = tmp_path / "dataset.jsonl"

    mod.write_dataset(canonical, path)

    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert [row["text"] for row in rows] == ["Scored."]


def test_write_dataset_records_provenance(tmp_path: Path):
    sources = [("holdout_test", [snippet("ev0051", "Scored.", "none")])]
    canonical, _ = mod.consolidate(sources)
    path = tmp_path / "dataset.jsonl"

    mod.write_dataset(canonical, path)

    row = json.loads(path.read_text().strip())
    assert row["source_files"] == ["holdout_test"]
    assert row["source_ids"] == ["ev0051"]
    assert row["canonical_id"] == mod.content_hash("Scored.")


def test_write_dataset_preserves_original_labels_after_a_verdict(tmp_path: Path):
    sources = [
        ("events_precision", [snippet("x1", "Contradicted.", "none")]),
        ("holdout_test", [snippet("y1", "Contradicted.", "acquisition")]),
    ]
    canonical, _ = mod.consolidate(sources)
    resolved = mod.apply_verdicts(
        canonical, {mod.content_hash("Contradicted."): "acquisition"}
    )
    path = tmp_path / "dataset.jsonl"

    mod.write_dataset(resolved, path)

    row = json.loads(path.read_text().strip())
    assert row["label"] == "acquisition"
    assert row["original_labels"] == ["none", "acquisition"]
    assert len(row["accession_numbers"]) == 2


def test_write_review_queue_lists_each_reason(tmp_path: Path):
    sources = [
        ("events_precision", [snippet("x1", "Contradicted.", "none")]),
        ("holdout_test", [snippet("y1", "Contradicted.", "acquisition")]),
    ]
    canonical, _ = mod.consolidate(sources)
    path = tmp_path / "queue.jsonl"

    mod.write_review_queue(canonical, path)

    row = json.loads(path.read_text().strip())
    assert "contradictory" in row["reasons"]
    assert "pre_rubric" in row["reasons"]
    assert row["labels"] == ["acquisition", "none"]


def test_write_review_queue_is_empty_when_nothing_needs_review(tmp_path: Path):
    sources = [("holdout_test", [snippet("x1", "Clean.", "none")])]
    canonical, _ = mod.consolidate(sources)
    path = tmp_path / "queue.jsonl"

    mod.write_review_queue(canonical, path)

    assert path.read_text() == ""


def test_write_report_includes_the_totals(tmp_path: Path):
    sources = [("holdout_test", [snippet("x1", "Clean.", "none")])]
    _, audit = mod.consolidate(sources)
    path = tmp_path / "report.md"

    mod.write_report(audit, path)

    text = path.read_text()
    assert "rows read:            1" in text
    assert "## Contradictory labels" in text


# --- Loading ---------------------------------------------------------------


def test_load_sources_skips_missing_files(tmp_path: Path):
    (tmp_path / "events_gold.jsonl").write_text(
        json.dumps({"id": "a", "text": "Text.", "label": "none"}) + "\n"
    )

    sources = mod.load_sources(tmp_path, files=("events_gold", "does_not_exist"))

    assert [name for name, _ in sources] == ["events_gold"]


def test_load_sources_returns_nothing_for_an_empty_directory(tmp_path: Path):
    assert mod.load_sources(tmp_path) == []


# --- End to end ------------------------------------------------------------


def test_consolidation_does_not_modify_the_input_files(tmp_path: Path):
    path = tmp_path / "events_gold.jsonl"
    original = json.dumps({"id": "a", "text": "Text.", "label": "none"}) + "\n"
    path.write_text(original)

    sources = mod.load_sources(tmp_path, files=("events_gold",))
    canonical, _ = mod.consolidate(sources)
    mod.write_dataset(canonical, tmp_path / "out" / "dataset.jsonl")

    assert path.read_text() == original


@pytest.mark.parametrize("label", ["none", "acquisition", "skip"])
def test_every_valid_label_survives_consolidation(label: str):
    sources = [("holdout_test", [snippet("x1", "Text.", label)])]

    canonical, _ = mod.consolidate(sources)

    assert canonical[0].label == label


# --- Applying reviewed verdicts --------------------------------------------


def test_apply_verdicts_overrides_the_agreed_label():
    sources = [("a", [snippet("x1", "Text.", "none")])]
    canonical, _ = mod.consolidate(sources)

    applied = mod.apply_verdicts(canonical, {canonical[0].canonical_id: "acquisition"})

    assert applied[0].label == "acquisition"


def test_apply_verdicts_leaves_unreviewed_rows_alone():
    sources = [("a", [snippet("x1", "Text.", "none")])]
    canonical, _ = mod.consolidate(sources)

    applied = mod.apply_verdicts(canonical, {})

    assert applied[0].label == "none"


def test_apply_verdicts_can_resolve_a_contradiction():
    sources = [
        ("a", [snippet("x1", "Text.", "none")]),
        ("b", [snippet("y1", "Text.", "acquisition")]),
    ]
    canonical, _ = mod.consolidate(sources)
    assert canonical[0].label is None

    applied = mod.apply_verdicts(canonical, {canonical[0].canonical_id: "acquisition"})

    assert applied[0].label == "acquisition"
    assert applied[0].is_scored


def test_apply_verdicts_can_mark_a_row_skip():
    sources = [("a", [snippet("x1", "Text.", "none")])]
    canonical, _ = mod.consolidate(sources)

    applied = mod.apply_verdicts(canonical, {canonical[0].canonical_id: "skip"})

    assert applied[0].label == "skip"
    assert not applied[0].is_scored


def test_apply_verdicts_does_not_mutate_the_input():
    sources = [("a", [snippet("x1", "Text.", "none")])]
    canonical, _ = mod.consolidate(sources)

    mod.apply_verdicts(canonical, {canonical[0].canonical_id: "acquisition"})

    assert canonical[0].label == "none"


def test_load_verdicts_of_a_missing_file_is_empty(tmp_path: Path):
    assert mod._load_verdicts(tmp_path / "nope.jsonl") == {}


def test_load_verdicts_reads_canonical_id_to_verdict(tmp_path: Path):
    path = tmp_path / "reviewed.jsonl"
    path.write_text(
        json.dumps({"canonical_id": "abc", "verdict": "acquisition"}) + "\n"
    )

    assert mod._load_verdicts(path) == {"abc": "acquisition"}


def test_recount_updates_the_after_distribution():
    sources = [("a", [snippet("x1", "Text.", "none")])]
    canonical, audit = mod.consolidate(sources)
    applied = mod.apply_verdicts(canonical, {canonical[0].canonical_id: "acquisition"})

    recounted = mod._recount(applied, audit)

    assert recounted.labels_after["acquisition"] == 1
    assert recounted.labels_after["none"] == 0
    assert recounted.scored_after == 1


def test_later_verdict_files_override_earlier_ones(tmp_path):
    from app.models.consolidate import load_verdict_files

    first = tmp_path / "reviewed.jsonl"
    second = tmp_path / "rubric_reviewed.jsonl"
    first.write_text(
        '{"canonical_id": "a", "verdict": "acquisition"}\n'
        '{"canonical_id": "b", "verdict": "none"}\n',
        encoding="utf-8",
    )
    second.write_text('{"canonical_id": "a", "verdict": "none"}\n', encoding="utf-8")

    merged = load_verdict_files([first, second, tmp_path / "missing.jsonl"])

    assert merged == {"a": "none", "b": "none"}
