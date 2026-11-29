"""Load the consolidated dataset for supervised training.

The training input is ``data/consolidated/dataset.jsonl``, written by
:mod:`app.models.consolidate` after the human review. This module turns it into
the two things a trainer needs: a list of texts with binary labels, and a list
of group keys for grouped cross-validation.

Binary framing
--------------
Phase 2 asks one question: *is this a genuine event?* Every event class maps to
``1``; ``none`` maps to ``0``. ``skip`` is excluded — it is an abstention, not a
negative.

Grouping
--------
Cross-validation must not put two rows from the same issuer, or two
near-duplicate sentences, on opposite sides of a fold. The group key is the
same connected component :mod:`app.models.split_dataset` uses, so the CV folds
and the held-out split agree about what "related" means.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from app.evaluation.gold import NONE_LABEL, SKIP_LABEL
from app.models.consolidate import DEFAULT_OUTPUT_DIR
from app.models.split_dataset import (
    DEFAULT_NEAR_DUPLICATE_THRESHOLD,
    _load_dataset,
    group_near_duplicates,
)

#: The consolidated dataset, after review.
DEFAULT_DATASET_PATH: Final[Path] = DEFAULT_OUTPUT_DIR / "dataset.jsonl"

#: The positive class. Every event type collapses to this.
EVENT: Final[int] = 1

#: The negative class.
NON_EVENT: Final[int] = 0


@dataclass(frozen=True)
class Example:
    """One training row.

    Attributes
    ----------
    canonical_id:
        Content hash, stable across runs.
    text:
        The passage.
    label:
        ``1`` for a genuine event, ``0`` for ``none``.
    group:
        The CV group key. Rows sharing a group never straddle a fold.
    ticker:
        The issuer, when known.
    """

    canonical_id: str
    text: str
    label: int
    group: str
    ticker: str | None


def load_examples(
    path: Path = DEFAULT_DATASET_PATH,
    *,
    near_duplicate_threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
) -> list[Example]:
    """Read the consolidated dataset as binary examples.

    Rows labelled ``skip`` are dropped: they are excluded from every metric, and
    a binary classifier has no way to express abstention.

    Raises
    ------
    FileNotFoundError
        If the dataset has not been generated. Run ``make consolidate`` first.
    ValueError
        If a row carries a label the binary framing cannot express.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Run `make consolidate` first.")

    snippets = _load_dataset(path)
    groups = group_near_duplicates(snippets, threshold=near_duplicate_threshold)

    examples: list[Example] = []
    for snippet in snippets:
        if snippet.label is None:
            continue
        if snippet.label == SKIP_LABEL:
            continue
        label = NON_EVENT if snippet.label == NONE_LABEL else EVENT

        examples.append(
            Example(
                canonical_id=snippet.canonical_id,
                text=snippet.text,
                label=label,
                group=groups[snippet.canonical_id],
                ticker=_first_ticker(snippet),
            )
        )

    return examples


def _first_ticker(snippet: object) -> str | None:
    """The ticker of the first source record that has one."""
    sources = getattr(snippet, "sources", ())
    for record in sources:
        ticker = getattr(record, "ticker", None)
        if ticker:
            return str(ticker)
    return None


def class_counts(examples: Sequence[Example]) -> dict[str, int]:
    """Positive and negative counts, for reporting."""
    positives = sum(1 for example in examples if example.label == EVENT)
    return {
        "total": len(examples),
        "event": positives,
        "none": len(examples) - positives,
    }


def write_examples(examples: Sequence[Example], path: Path) -> None:
    """Write examples as JSON Lines, for inspection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "canonical_id": example.canonical_id,
                "text": example.text,
                "label": example.label,
                "group": example.group,
                "ticker": example.ticker,
            },
            ensure_ascii=False,
        )
        for example in examples
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
