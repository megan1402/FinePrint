"""Phase 4 hybrid simulation: a binary filter in front of the LLM.

Hand-built rows only; no model, no API, no files except ``tmp_path``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.models.hybrid import (
    HybridRow,
    choose_threshold,
    evaluate_hybrid,
    filter_recall,
    load_oof_scores,
)


def row(
    cid: str, truth: str, score: float, llm: str, *, label: int | None = None
) -> HybridRow:
    return HybridRow(
        canonical_id=cid,
        reviewed_label=truth,
        label=int(truth != "none") if label is None else label,
        filter_score=score,
        llm_event_type=llm,
    )


#: Two true events, three non-events.
#: e1: filter keeps it, LLM right.   e2: filter rejects it, LLM right (lost).
#: n1: filter keeps it, LLM wrong.   n2: filter rejects it, LLM wrong (saved).
#: n3: filter rejects it, LLM right.
ROWS = [
    row("e1", "acquisition", 0.9, "acquisition"),
    row("e2", "restructuring", 0.2, "restructuring"),
    row("n1", "none", 0.8, "acquisition"),
    row("n2", "none", 0.1, "divestiture"),
    row("n3", "none", 0.3, "none"),
]


def test_llm_only_calls_every_row():
    result = evaluate_hybrid(ROWS, threshold=None)

    assert result.calls == 5
    assert result.call_rate == 1.0
    # LLM alone: e1, e2 found; n1, n2 false alarms.
    assert (result.tp, result.fp, result.fn, result.tn) == (2, 2, 0, 1)
    assert result.false_rejections == 0
    assert result.false_rejection_rate == 0.0


def test_filter_sends_only_survivors_to_the_llm():
    result = evaluate_hybrid(ROWS, threshold=0.5)

    assert result.calls == 2  # e1, n1
    assert result.call_rate == pytest.approx(0.4)
    # e2 rejected by the filter -> fn; n2 rejected -> saved false positive.
    assert (result.tp, result.fp, result.fn, result.tn) == (1, 1, 1, 2)
    assert result.precision == pytest.approx(0.5)
    assert result.recall == pytest.approx(0.5)


def test_false_rejections_count_events_the_filter_drops():
    result = evaluate_hybrid(ROWS, threshold=0.5)

    assert result.false_rejections == 1  # e2
    assert result.false_rejection_rate == pytest.approx(0.5)  # 1 of 2 events
    # e2 is an event the LLM would have found: the filter's real cost.
    assert result.lost_llm_hits == 1
    assert 0.0 <= result.false_rejection_low <= 0.5 <= result.false_rejection_high


def test_threshold_is_inclusive():
    result = evaluate_hybrid(ROWS, threshold=0.9)

    assert result.calls == 1  # e1 at exactly 0.9 survives


def test_typed_hits_require_the_right_class():
    rows = [
        row("e1", "acquisition", 0.9, "acquisition"),
        row("e2", "restructuring", 0.9, "management_change"),
    ]
    result = evaluate_hybrid(rows, threshold=0.5)

    assert result.tp == 2  # both called events
    assert result.typed_correct == 1  # only e1 has the right class


def test_skipped_llm_answers_count_as_none():
    rows = [row("e1", "acquisition", 0.9, "skip")]
    result = evaluate_hybrid(rows, threshold=None)

    assert (result.tp, result.fn) == (0, 1)


def test_empty_rows_are_rejected():
    with pytest.raises(ValueError, match="empty"):
        evaluate_hybrid([], threshold=None)


# --- choose_threshold --------------------------------------------------------


def test_choose_threshold_keeps_the_target_recall_with_fewest_calls():
    scores = [0.9, 0.6, 0.4, 0.3, 0.2, 0.1]
    labels = [1, 1, 1, 0, 0, 0]
    grid = (0.1, 0.2, 0.3, 0.4, 0.5)

    # Recall 1.0 needs 0.4 or lower; the highest such is 0.4.
    assert choose_threshold(scores, labels, min_recall=1.0, grid=grid) == 0.4
    # Recall 2/3 allows 0.5.
    assert choose_threshold(scores, labels, min_recall=0.6, grid=grid) == 0.5


def test_choose_threshold_falls_back_to_the_lowest_grid_point():
    # No grid point reaches recall 1.0 (the event scores 0.05).
    assert choose_threshold([0.05, 0.9], [1, 0], min_recall=1.0, grid=(0.1, 0.5)) == 0.1


def test_choose_threshold_needs_positives():
    with pytest.raises(ValueError, match="positive"):
        choose_threshold([0.5], [0], min_recall=1.0)


# --- load_oof_scores ---------------------------------------------------------


def test_load_oof_scores_reads_one_model(tmp_path: Path):
    path = tmp_path / "oof.jsonl"
    lines = [
        {"canonical_id": "a", "tfidf": {"score": 0.7}, "distilbert": {"score": 0.2}},
        {"canonical_id": "b", "tfidf": {"score": 0.1}},
    ]
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")

    assert load_oof_scores(path, "tfidf") == {"a": 0.7, "b": 0.1}
    assert load_oof_scores(path, "distilbert") == {"a": 0.2}


def test_filter_recall_is_the_share_of_positives_kept():
    assert filter_recall([0.9, 0.4, 0.1], [1, 1, 0], 0.5) == pytest.approx(0.5)
    assert filter_recall([0.1], [0], 0.5) == 0.0
