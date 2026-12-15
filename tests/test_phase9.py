import pytest

from app.evaluation.phase9 import (
    QUEUE_REASON,
    Scores,
    build_queue,
    estimate_usd,
    gate,
    needs_review,
    reference_labels,
    score,
    teacher_binary,
)


def test_teacher_binary_maps_types_none_and_skip():
    assert teacher_binary("acquisition") == 1
    assert teacher_binary("none") == 0
    assert teacher_binary("skip") is None


def test_needs_review_on_disagreement_or_abstention():
    assert not needs_review(1, 1)
    assert not needs_review(0, 0)
    assert needs_review(1, 0)
    assert needs_review(0, None)


def test_reference_uses_agreement_then_verdicts():
    candidate = {"a": 1, "b": 0, "c": 1, "d": 0, "e": 1}
    teacher = {"a": 1, "b": 0, "c": 0, "d": None, "e": 0}
    verdicts = {"c": "none", "d": "acquisition", "e": "skip"}
    reference, pending, skipped = reference_labels(candidate, teacher, verdicts)
    assert reference == {"a": 1, "b": 0, "c": 0, "d": 1}
    assert pending == []
    assert skipped == ["e"]


def test_reference_lists_unreviewed_disagreements():
    _, pending, _ = reference_labels({"a": 1}, {"a": 0}, {})
    assert pending == ["a"]


def test_score_counts_and_treats_abstention_as_none():
    reference = {"a": 1, "b": 1, "c": 0, "d": 0}
    result = score({"a": 1, "b": None, "c": 1, "d": 0}, reference)
    assert (result.tp, result.fp, result.fn) == (1, 1, 1)
    assert result.precision == pytest.approx(0.5)
    assert result.recall == pytest.approx(0.5)
    assert result.f1 == pytest.approx(0.5)
    assert result.events == 2
    assert 0 < result.recall_low < 0.5 < result.recall_high < 1


def _scores(f1: float, recall: float) -> Scores:
    return Scores(10, 5, 4, 1, 1, 0.8, recall, f1, 0.4, 0.9, 0.4, 0.9)


def test_gate_needs_both_f1_margin_and_recall():
    assert gate(_scores(0.80, 0.95), _scores(0.84, 0.9))["passes"]
    assert not gate(_scores(0.80, 0.85), _scores(0.84, 0.9))["passes"]
    assert not gate(_scores(0.70, 0.95), _scores(0.84, 0.9))["passes"]


def test_queue_holds_disagreements_without_answers():
    rows = [
        {"id": "a", "text": "agree", "form": "8-K"},
        {"id": "b", "text": "disagree", "form": "10-Q", "context": "more  text"},
    ]
    items = build_queue(rows, "pool", {"a": 1, "b": 1}, {"a": 1, "b": 0})
    assert [i["canonical_id"] for i in items] == ["b"]
    item = items[0]
    assert item["labels"] == []
    assert item["reasons"] == [QUEUE_REASON]
    assert "context: more text" in item["details"]
    assert not any("event" in line.split(":")[0] for line in item["details"])


def test_queue_requires_teacher_answers():
    with pytest.raises(ValueError, match="teacher"):
        build_queue([{"id": "a", "text": "x"}], "pool", {"a": 1}, {})


def test_estimate_scales_measured_cost_per_passage():
    manifest = {"total_usd": 0.4, "requested_passages": 1000}
    assert estimate_usd(432, manifest) == pytest.approx(0.1728)
