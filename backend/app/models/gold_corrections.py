"""Reviewed corrections to gold labels, applied on load, never in place.

``data/consolidated/gold_corrections.jsonl`` holds one line per reviewed row:
the original label, the proposed label, the rubric rule and the evidence, and
a ``status``. Only rows with ``status: "approved"`` change a label; proposals
waiting for a human decision change nothing. ``dataset.jsonl`` is never edited,
so the original labels remain the reproducible record.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

from app.evaluation.gold import NONE_LABEL, SKIP_LABEL
from app.models.dataset import EVENT, NON_EVENT, Example

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_CORRECTIONS: Final[Path] = (
    ROOT / "data" / "consolidated" / "gold_corrections.jsonl"
)
APPROVED: Final[str] = "approved"


@dataclass(frozen=True)
class Correction:
    """One reviewed gold row."""

    canonical_id: str
    original_label: str
    proposed_label: str
    status: str


def load_corrections(path: Path = DEFAULT_CORRECTIONS) -> list[Correction]:
    """Every reviewed row, whatever its status; empty when there is no file."""
    if not path.exists():
        return []
    return [
        Correction(
            canonical_id=row["canonical_id"],
            original_label=row["original_label"],
            proposed_label=row["proposed_label"],
            status=row["status"],
        )
        for row in (
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    ]


def approved(corrections: Sequence[Correction]) -> dict[str, Correction]:
    """Approved corrections that change a label, by canonical id."""
    return {
        c.canonical_id: c
        for c in corrections
        if c.status == APPROVED and c.proposed_label != c.original_label
    }


def corrections_hash(changes: Mapping[str, Correction]) -> str:
    """A short digest of the applied changes; ``"none"`` when there are none."""
    if not changes:
        return "none"
    payload = json.dumps(
        sorted(
            (c.canonical_id, c.original_label, c.proposed_label)
            for c in changes.values()
        )
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def apply_corrections(
    examples: Sequence[Example], changes: Mapping[str, Correction]
) -> list[Example]:
    """``examples`` with approved labels applied.

    Raises
    ------
    ValueError
        If a correction's original label does not match the row (the dataset
        changed under the review), or it sets ``skip``, which the binary
        framing cannot train on.
    """
    by_id = {e.canonical_id: e for e in examples}
    for change in changes.values():
        example = by_id.get(change.canonical_id)
        if example is not None and example.reviewed_label != change.original_label:
            raise ValueError(
                f"{change.canonical_id}: correction expects "
                f"{change.original_label!r}, dataset has {example.reviewed_label!r}."
            )
        if change.proposed_label == SKIP_LABEL:
            raise ValueError(f"{change.canonical_id}: cannot correct a row to skip.")
    result: list[Example] = []
    for example in examples:
        found = changes.get(example.canonical_id)
        if found is None:
            result.append(example)
            continue
        result.append(
            replace(
                example,
                label=NON_EVENT if found.proposed_label == NONE_LABEL else EVENT,
                reviewed_label=found.proposed_label,
                label_source="human:corrected",
            )
        )
    return result
