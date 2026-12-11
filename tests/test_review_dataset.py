"""Tests for :mod:`app.models.review_dataset`.

No prompting: every case drives the pure helpers, so the assertions describe the
review rules rather than a terminal session.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.models import review_dataset as mod


def item(
    canonical_id: str = "abc123",
    *,
    reasons: tuple[str, ...] = ("pre_rubric",),
    labels: tuple[str, ...] = ("none",),
    text: str = "We raised guidance.",
    sources: tuple[dict[str, object], ...] = (),
) -> mod.QueueItem:
    return mod.QueueItem(
        canonical_id=canonical_id,
        text=text,
        reasons=reasons,
        labels=labels,
        sources=sources,
    )


# --- Answer resolution -----------------------------------------------------


def test_enter_accepts_the_original_label():
    assert mod.resolve_answer("", "acquisition") == "acquisition"


def test_a_accepts_the_original_label():
    assert mod.resolve_answer("a", "acquisition") == "acquisition"


def test_accepting_with_no_original_label_is_invalid():
    assert mod.resolve_answer("", None) is None


def test_digit_selects_a_label():
    assert mod.resolve_answer("1", "none") == "guidance_raise"


def test_digit_out_of_range_is_invalid():
    assert mod.resolve_answer("99", "none") is None


def test_n_selects_none():
    assert mod.resolve_answer("n", "acquisition") == "none"


def test_s_selects_skip():
    assert mod.resolve_answer("s", "acquisition") == "skip"


def test_b_is_back():
    assert mod.resolve_answer("b", "none") == "back"


def test_q_is_quit():
    assert mod.resolve_answer("q", "none") == "quit"


def test_full_label_name_is_accepted():
    assert mod.resolve_answer("restructuring", "none") == "restructuring"


def test_unknown_answer_is_invalid():
    assert mod.resolve_answer("zzz", "none") is None


# --- Queue item semantics --------------------------------------------------


def test_original_label_is_the_single_label():
    assert item(labels=("acquisition",)).original_label == "acquisition"


def test_original_label_is_none_when_contradictory():
    assert item(labels=("acquisition", "none")).original_label is None


def test_original_label_is_none_when_unlabelled():
    assert item(labels=()).original_label is None


def test_contradictions_sort_first():
    assert item(reasons=("contradictory",)).priority == 0


def test_outdated_positives_sort_second():
    assert item(reasons=("pre_rubric",), labels=("acquisition",)).priority == 1


def test_outdated_negatives_sort_third():
    assert item(reasons=("pre_rubric",), labels=("none",)).priority == 2


def test_other_reasons_sort_last():
    assert item(reasons=("unlabelled",), labels=()).priority == 3


# --- Loading ---------------------------------------------------------------


def write_queue(path: Path, *items: dict[str, object]) -> Path:
    path.write_text(
        "\n".join(json.dumps(entry) for entry in items) + "\n", encoding="utf-8"
    )
    return path


def test_load_queue_reads_every_row(tmp_path: Path):
    path = write_queue(
        tmp_path / "queue.jsonl",
        {
            "canonical_id": "a",
            "text": "One.",
            "reasons": ["pre_rubric"],
            "labels": ["none"],
            "sources": [],
        },
        {
            "canonical_id": "b",
            "text": "Two.",
            "reasons": ["contradictory"],
            "labels": ["none", "acquisition"],
            "sources": [],
        },
    )

    items = mod.load_queue(path)

    assert len(items) == 2


def test_load_queue_sorts_contradictions_first(tmp_path: Path):
    path = write_queue(
        tmp_path / "queue.jsonl",
        {
            "canonical_id": "a",
            "text": "One.",
            "reasons": ["pre_rubric"],
            "labels": ["none"],
            "sources": [],
        },
        {
            "canonical_id": "b",
            "text": "Two.",
            "reasons": ["contradictory"],
            "labels": ["none", "acquisition"],
            "sources": [],
        },
    )

    items = mod.load_queue(path)

    assert [entry.canonical_id for entry in items] == ["b", "a"]


def test_load_queue_raises_when_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="make consolidate"):
        mod.load_queue(tmp_path / "nope.jsonl")


def test_load_reviewed_of_a_missing_file_is_empty(tmp_path: Path):
    assert mod.load_reviewed(tmp_path / "nope.jsonl") == {}


# --- Persistence -----------------------------------------------------------


def test_save_and_load_reviewed_round_trips(tmp_path: Path):
    path = tmp_path / "reviewed.jsonl"
    verdict = mod.Verdict.build(item(), "acquisition")

    mod.save_reviewed({"abc123": verdict}, path)
    loaded = mod.load_reviewed(path)

    assert loaded["abc123"].verdict == "acquisition"
    assert loaded["abc123"].original_labels == ["none"]


def test_verdict_records_the_rubric_version():
    verdict = mod.Verdict.build(item(), "none")

    assert verdict.rubric_version == mod.CURRENT_RUBRIC_VERSION


def test_verdict_records_the_reasons():
    verdict = mod.Verdict.build(item(reasons=("contradictory", "pre_rubric")), "none")

    assert verdict.reasons == ["contradictory", "pre_rubric"]


def test_verdict_records_a_timestamp():
    verdict = mod.Verdict.build(item(), "none")

    assert verdict.reviewed_at.endswith("+00:00")


def test_save_reviewed_sorts_by_id(tmp_path: Path):
    path = tmp_path / "reviewed.jsonl"
    verdicts = {
        "zzz": mod.Verdict.build(item("zzz"), "none"),
        "aaa": mod.Verdict.build(item("aaa"), "none"),
    }

    mod.save_reviewed(verdicts, path)

    ids = [json.loads(line)["canonical_id"] for line in path.read_text().splitlines()]
    assert ids == ["aaa", "zzz"]


def test_progress_defaults_to_zero(tmp_path: Path):
    assert mod.load_progress(tmp_path / "nope.json") == 0


def test_progress_round_trips(tmp_path: Path):
    path = tmp_path / "progress.json"

    mod.save_progress(42, path)

    assert mod.load_progress(path) == 42


# --- Pending ---------------------------------------------------------------


def test_pending_excludes_reviewed_rows():
    queue = [item("a"), item("b")]
    reviewed = {"a": mod.Verdict.build(item("a"), "none")}

    pending = mod.pending_items(queue, reviewed)

    assert [entry.canonical_id for entry in pending] == ["b"]


def test_pending_is_everything_when_nothing_is_reviewed():
    queue = [item("a"), item("b")]

    assert len(mod.pending_items(queue, {})) == 2


def test_pending_is_empty_when_everything_is_reviewed():
    queue = [item("a")]
    reviewed = {"a": mod.Verdict.build(item("a"), "none")}

    assert mod.pending_items(queue, reviewed) == []


# --- Provenance display ----------------------------------------------------


def test_first_source_value_finds_the_ticker():
    entry = item(
        sources=(
            {"source_file": "a", "source_id": "x", "ticker": None},
            {"source_file": "b", "source_id": "y", "ticker": "AMD"},
        )
    )

    assert mod._first_source_value(entry, "ticker") == "AMD"


def test_first_source_value_returns_none_when_absent():
    assert mod._first_source_value(item(), "ticker") is None


def test_load_queue_orders_by_rank_and_keeps_details(tmp_path: Path):
    row = {"text": "T.", "reasons": ["shared_model_error"], "labels": ["none"]}
    path = write_queue(
        tmp_path / "queue.jsonl",
        {**row, "canonical_id": "a", "rank": 2, "details": ["flash: none"]},
        {**row, "canonical_id": "b", "rank": 0},
    )

    items = mod.load_queue(path)

    assert [item.canonical_id for item in items] == ["b", "a"]
    assert items[1].details == ("flash: none",)
