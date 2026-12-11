"""Choosing gold rows to re-review before picking the teacher (no API calls)."""

from __future__ import annotations

from datetime import date
from typing import Any

from app.models.rubric_review import FilingFacts, GoldRow
from app.models.teacher_review import (
    Candidate,
    Context,
    entry,
    historical_signal,
    select,
)

QUARTER = FilingFacts(
    form="10-Q", filing_date=date(2026, 10, 30), report_date=date(2026, 9, 28)
)


def gold(cid: str, text: str, label: str, accession: str = "acc") -> GoldRow:
    return GoldRow(
        canonical_id=cid,
        text=text,
        label=label,
        original_labels=(label,),
        source_files=("events_gold",),
        source_ids=(cid,),
        accession_numbers=(accession,),
        section_keys=("part_i_item_2",),
        ticker="ACME",
    )


def answer(event_type: str, *tags: str) -> dict[str, Any]:
    return {"event_type": event_type, "tags": list(tags)}


OLD = "On March 31, 2025, we completed the acquisition of Widget Co."
CURRENT = "On August 4, 2026, we completed the acquisition of Widget Co."


def test_an_event_before_the_covered_period_conflicts_with_gold_event():
    signal = historical_signal(gold("a", OLD, "acquisition"), QUARTER, [])

    assert signal == "historical_conflict_gold_event"


def test_a_restatement_tag_flags_a_gold_event_the_dates_miss():
    row = gold(
        "a", "In the first quarter of fiscal 2026, we acquired X.", "acquisition"
    )

    signal = historical_signal(row, QUARTER, [answer("none", "historical_restatement")])

    assert signal == "historical_conflict_gold_event"


def test_a_current_event_gold_calls_none_is_flagged_when_a_model_says_event():
    row = gold("a", CURRENT, "none")

    assert (
        historical_signal(row, QUARTER, [answer("acquisition")])
        == "historical_conflict_gold_none"
    )
    assert historical_signal(row, QUARTER, [answer("none")]) is None


def test_select_ranks_shared_historical_errors_first_and_samples_agreements():
    rows = [
        gold("hist", OLD, "acquisition"),
        gold("shared", "We settled the lawsuit.", "none"),
        gold("split", "We restructured.", "restructuring"),
        *(gold(f"ok{i}", f"Nothing {i}.", "none") for i in range(5)),
    ]
    flash = {
        "hist": answer("none", "historical_restatement"),
        "shared": answer("legal_or_regulatory"),
        "split": answer("restructuring"),
        **{f"ok{i}": answer("none") for i in range(5)},
    }
    pro = {**flash, "split": answer("skip")}

    chosen = select(
        rows,
        {"acc": QUARTER},
        flash,
        pro,
        flagged={},
        sample_events=0,
        sample_none=2,
    )

    ranked = [(c.row.canonical_id, c.rank) for c in chosen if c.rank < 5]
    assert ranked == [("hist", 0), ("shared", 2), ("split", 3)]
    assert sum(c.rank == 5 for c in chosen) == 2


def test_select_is_reproducible_and_never_changes_labels():
    rows = [gold(f"ok{i}", f"Nothing {i}.", "none") for i in range(20)]
    answers = {r.canonical_id: answer("none") for r in rows}

    def pick() -> list[str]:
        return [
            c.row.canonical_id
            for c in select(rows, {}, answers, answers, flagged={}, sample_none=5)
        ]

    assert pick() == pick()
    assert all(r.label == "none" for r in rows)


def test_entry_keeps_the_gold_label_and_shows_both_answers_and_context():
    row = gold("hist", OLD, "acquisition")
    line = entry(
        Candidate(row, ("historical_conflict_gold_event",), 1, "why text"),
        Context(facts=QUARTER, surrounding="Earlier  paragraph."),
        (("flash", answer("none", "historical_restatement")), ("pro", answer("none"))),
    )

    assert line["labels"] == ["acquisition"]
    assert isinstance(line["details"], list)
    details = "\n".join(line["details"])
    assert "10-Q filed 2026-10-30" in details
    assert "flash: none" in details and "pro: none" in details
    assert "context: Earlier paragraph." in details
