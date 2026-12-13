"""Gold rows held out of scoring until resolved (2026-12-11).

The 28 rows flagged by ``rubric_review`` may change label under rubric
``2026-12-10.1``, and the user chose not to re-review them. They are quarantined:
their human labels stay untouched in the dataset, but scoring leaves them out
by default. Nothing here reads model predictions, so the quarantine cannot
favour either teacher.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_QUARANTINE: Final[Path] = ROOT / "data" / "consolidated" / "quarantine.jsonl"
DEFAULT_SOURCE: Final[Path] = (
    ROOT / "data" / "consolidated" / "rubric_review_queue.jsonl"
)


def build_quarantine(queue: Path = DEFAULT_SOURCE) -> list[dict[str, object]]:
    """One entry per flagged row: id, current label and the flag reasons."""
    entries: list[dict[str, object]] = []
    stamp = datetime.now(UTC).date().isoformat()
    for line in queue.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        entries.append(
            {
                "canonical_id": payload["canonical_id"],
                "label": payload["labels"][0] if payload["labels"] else None,
                "reasons": payload["reasons"],
                "quarantined_on": stamp,
            }
        )
    return entries


def load_quarantine(path: Path = DEFAULT_QUARANTINE) -> set[str]:
    """Quarantined canonical ids; empty when there is no quarantine file."""
    if not path.exists():
        return set()
    return {
        json.loads(line)["canonical_id"]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def main() -> None:
    """Manual entry point: ``python -m app.models.quarantine``."""
    entries = build_quarantine()
    DEFAULT_QUARANTINE.write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries),
        encoding="utf-8",
    )
    print(f"quarantined {len(entries)} gold rows -> {DEFAULT_QUARANTINE}")


if __name__ == "__main__":
    main()
