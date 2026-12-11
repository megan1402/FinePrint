"""Find the gold rows that rubric ``2026-12-10.1`` may relabel, for human review.

The rubric revision changes three things that can flip an existing label:

* **Historical restatement**: an event dated before the period its filing
  covers is now explicitly ``none``. Flagged when a row labelled as an event
  mentions a date before the covered period's start
  (``possible_historical_restatement``), or has no filing metadata to check
  against (``event_without_filing_metadata``).
* **Guidance and earnings classes**: expense guidance, withdrawals, unchanged
  midpoints and consensus comparisons are now ``none`` with tags. Every row
  using that vocabulary is flagged, whatever its label
  (``guidance_or_beat_vocabulary``), because a ``none`` row may now be an event
  and an event row may now be ``none``.

This is a **flagger, not a labeller**: it over-flags on purpose and changes no
label. The output is a review queue in the format ``app.models.review_dataset``
reads. Verdicts go to ``rubric_reviewed.jsonl``, which consolidation applies
after ``reviewed.jsonl``.

Run: ``make rubric-review-queue``, then ``make review-rubric``.
"""

from __future__ import annotations

import calendar
import json
import re
import sqlite3
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Final

from app.evaluation.gold import NONE_LABEL, SKIP_LABEL

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_DATASET: Final[Path] = ROOT / "data" / "consolidated" / "dataset.jsonl"
DEFAULT_INDEX: Final[Path] = ROOT / "data" / "index" / "filings.db"
DEFAULT_QUEUE: Final[Path] = (
    ROOT / "data" / "consolidated" / "rubric_review_queue.jsonl"
)

_MONTHS: Final[str] = "|".join(calendar.month_name[1:])
_MONTH_NUMBER: Final[dict[str, int]] = {
    name.lower(): number for number, name in enumerate(calendar.month_name) if name
}

#: "November 22, 2023" and "22 November 2023".
_FULL_DATE: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:(?P<m1>{_MONTHS})\s+(?P<d1>\d{{1,2}}),?\s+(?P<y1>(?:19|20)\d{{2}})"
    rf"|(?P<d2>\d{{1,2}})\s+(?P<m2>{_MONTHS}),?\s+(?P<y2>(?:19|20)\d{{2}}))\b",
    re.IGNORECASE,
)
#: "July 2025".
_MONTH_YEAR: Final[re.Pattern[str]] = re.compile(
    rf"\b(?P<m>{_MONTHS})\s+(?P<y>(?:19|20)\d{{2}})\b", re.IGNORECASE
)
#: "in 2019", "during fiscal 2024": a year needs a preposition before it, so
#: amounts like "$2023 million" do not count.
_YEAR: Final[re.Pattern[str]] = re.compile(
    r"\b(?:in|during|since|of|by)\s+(?:fiscal\s+(?:year\s+)?)?(?P<y>(?:19|20)\d{2})\b",
    re.IGNORECASE,
)

_GUIDANCE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:guidance|outlook|consensus|expectations|street\s+estimates?"
    r"|analysts?'?\s+estimates?)\b",
    re.IGNORECASE,
)
#: Accounting-standard "guidance" is not issuer guidance.
_ACCOUNTING: Final[re.Pattern[str]] = re.compile(
    r"\b(?:FASB|accounting\s+(?:standard|guidance|pronouncement)|ASU\s+\d{4})",
    re.IGNORECASE,
)

#: Months covered by each form, counted back from the period of report.
_PERIOD_MONTHS: Final[dict[str, int]] = {"10-Q": 3, "10-K": 12, "8-K": 3}


@dataclass(frozen=True)
class FilingFacts:
    """What the index knows about the filing a row came from."""

    form: str | None
    filing_date: date | None
    report_date: date | None


@dataclass(frozen=True)
class GoldRow:
    """One row of ``data/consolidated/dataset.jsonl``."""

    canonical_id: str
    text: str
    label: str
    original_labels: tuple[str, ...]
    source_files: tuple[str, ...]
    source_ids: tuple[str, ...]
    accession_numbers: tuple[str | None, ...]
    section_keys: tuple[str | None, ...]
    ticker: str | None

    @property
    def accession(self) -> str | None:
        """The first source's accession number that is known."""
        return next((a for a in self.accession_numbers if a), None)


def _last_day(year: int, month: int) -> date:
    return date(year, month, calendar.monthrange(year, month)[1])


def mentioned_dates(text: str) -> list[date]:
    """Dates in ``text``, each at the latest day it could mean, in order.

    A full date is itself; a month and year is the month's last day; a year
    after a preposition is 31 December. Overlapping matches count once.
    """
    found: list[tuple[int, date]] = []
    taken: list[range] = []

    def add(start: int, end: int, value: date) -> None:
        if any(start in span or end - 1 in span for span in taken):
            return
        taken.append(range(start, end))
        found.append((start, value))

    for match in _FULL_DATE.finditer(text):
        month = (match["m1"] or match["m2"]).lower()
        day = int(match["d1"] or match["d2"])
        year = int(match["y1"] or match["y2"])
        try:
            add(match.start(), match.end(), date(year, _MONTH_NUMBER[month], day))
        except ValueError:
            continue
    for match in _MONTH_YEAR.finditer(text):
        add(
            match.start(),
            match.end(),
            _last_day(int(match["y"]), _MONTH_NUMBER[match["m"].lower()]),
        )
    for match in _YEAR.finditer(text):
        add(match.start("y"), match.end("y"), date(int(match["y"]), 12, 31))

    return [value for _, value in sorted(found)]


def _months_back(day: date, months: int) -> date:
    month_index = day.year * 12 + day.month - 1 - months
    year, month = divmod(month_index, 12)
    month += 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def covered_period_start(facts: FilingFacts) -> date | None:
    """First day of the period the filing covers, or ``None`` if unknown.

    Fiscal periods are approximated by calendar months back from the period of
    report. Good enough to flag for review; a human decides.
    """
    if facts.report_date is None:
        return None
    months = _PERIOD_MONTHS.get((facts.form or "").upper(), 3)
    return _months_back(facts.report_date, months) + timedelta(days=1)


def flag_row(row: GoldRow, facts: FilingFacts | None) -> list[str]:
    """Reasons rubric ``2026-12-10.1`` may change this row's label."""
    reasons: list[str] = []
    is_event = row.label not in (NONE_LABEL, SKIP_LABEL)

    if is_event:
        start = covered_period_start(facts) if facts else None
        if start is None:
            reasons.append("event_without_filing_metadata")
        elif any(day < start for day in mentioned_dates(row.text)):
            reasons.append("possible_historical_restatement")

    if _GUIDANCE.search(row.text) and not _ACCOUNTING.search(row.text):
        reasons.append("guidance_or_beat_vocabulary")

    return reasons


# --- I/O --------------------------------------------------------------------


def load_rows(path: Path = DEFAULT_DATASET) -> list[GoldRow]:
    """Read the consolidated dataset."""
    rows: list[GoldRow] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        rows.append(
            GoldRow(
                canonical_id=payload["canonical_id"],
                text=payload["text"],
                label=payload["label"],
                original_labels=tuple(payload["original_labels"]),
                source_files=tuple(payload["source_files"]),
                source_ids=tuple(payload["source_ids"]),
                accession_numbers=tuple(payload["accession_numbers"]),
                section_keys=tuple(payload["section_keys"]),
                ticker=payload.get("ticker"),
            )
        )
    return rows


def _parse_date(value: object) -> date | None:
    if not isinstance(value, str) or len(value) < 10:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def load_filing_facts(index: Path = DEFAULT_INDEX) -> dict[str, FilingFacts]:
    """``accession -> FilingFacts`` from the filing index."""
    connection = sqlite3.connect(index)
    try:
        rows = connection.execute(
            "SELECT accession_number, form, filing_date, report_date FROM filings"
        ).fetchall()
    finally:
        connection.close()
    return {
        str(accession): FilingFacts(
            form=str(form) if form else None,
            filing_date=_parse_date(filing_date),
            report_date=_parse_date(report_date),
        )
        for accession, form, filing_date, report_date in rows
    }


def queue_entry(row: GoldRow, reasons: Sequence[str]) -> dict[str, object]:
    """One line in the ``review_dataset`` queue format."""
    return {
        "canonical_id": row.canonical_id,
        "text": row.text,
        "reasons": list(reasons),
        # The current (reviewed) label is what the reviewer confirms or changes.
        "labels": [row.label],
        "sources": [
            {
                "source_file": source_file,
                "source_id": source_id,
                "label": label,
                "ticker": row.ticker,
                "accession_number": accession,
                "section_key": section,
                "detected_type": None,
            }
            for source_file, source_id, label, accession, section in zip(
                row.source_files,
                row.source_ids,
                row.original_labels,
                row.accession_numbers,
                row.section_keys,
                strict=True,
            )
        ],
    }


def main() -> None:
    """Manual entry point: ``python -m app.models.rubric_review``."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--output", type=Path, default=DEFAULT_QUEUE)
    args = parser.parse_args()

    rows = load_rows(args.dataset)
    facts = load_filing_facts(args.index)
    flagged = [
        (row, reasons)
        for row in rows
        if (reasons := flag_row(row, facts.get(row.accession or "")))
    ]

    args.output.write_text(
        "".join(
            json.dumps(queue_entry(row, reasons), ensure_ascii=False) + "\n"
            for row, reasons in flagged
        ),
        encoding="utf-8",
    )

    by_reason: Counter[str] = Counter(r for _, reasons in flagged for r in reasons)
    by_label: Counter[str] = Counter(row.label for row, _ in flagged)
    print(f"{len(flagged)} of {len(rows)} gold rows flagged for review")
    for reason, count in by_reason.most_common():
        print(f"  {reason}: {count}")
    print(f"  by current label: {dict(by_label.most_common())}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
