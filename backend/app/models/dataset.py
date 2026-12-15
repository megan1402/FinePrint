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
and the held-out split agree about what "related" means. Grouping by issuer
also keeps every filing, and every event an issuer reports more than once, on
one side of a fold.

Rows with no ticker would otherwise each form a group of one. Their issuer is
recovered from provenance where it is known (:data:`PROVENANCE_TICKERS`); any
that remain are grouped by source file, which is conservative: it can only
merge groups, never split them.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

from app.evaluation.gold import NONE_LABEL, SKIP_LABEL
from app.models.consolidate import DEFAULT_OUTPUT_DIR, CanonicalSnippet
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

#: Issuer of source files whose rows carry no ticker. ``events_gold`` was mined
#: from four NVDA filings (commit ``2a66eb3``) and stores no ticker or
#: accession number. Without this its 56 rows are 56 singleton groups, free to
#: land in a different fold from the NVDA rows of other files.
PROVENANCE_TICKERS: Final[dict[str, str]] = {"events_gold": "NVDA"}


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
        The issuer, when known (or recovered from provenance).
    reviewed_label:
        The fine-grained label after review, e.g. ``acquisition``.
    original_labels:
        Every source file's label before review, in source order.
    source_files, source_ids:
        Provenance, in source order.
    section_key:
        The filing section of the first source that records one.
    label_source:
        Who assigned ``label``: ``human`` for the reviewed gold set, or
        ``teacher:<model>`` for silver labels.
    """

    canonical_id: str
    text: str
    label: int
    group: str
    ticker: str | None
    reviewed_label: str = ""
    original_labels: tuple[str | None, ...] = ()
    source_files: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    section_key: str | None = None
    label_source: str = "human"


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

    snippets = [_with_provenance_ticker(snippet) for snippet in _load_dataset(path)]
    groups = group_near_duplicates(snippets, threshold=near_duplicate_threshold)
    provenance = _provenance(path)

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
                reviewed_label=snippet.label,
                original_labels=tuple(
                    provenance[snippet.canonical_id].get("original_labels", ())
                ),
                source_files=tuple(r.source_file for r in snippet.sources),
                source_ids=tuple(r.source_id for r in snippet.sources),
                section_key=next(
                    (
                        key
                        for key in provenance[snippet.canonical_id].get(
                            "section_keys", ()
                        )
                        if key
                    ),
                    None,
                ),
            )
        )

    return examples


def _with_provenance_ticker(snippet: CanonicalSnippet) -> CanonicalSnippet:
    """Fill a missing ticker from :data:`PROVENANCE_TICKERS`, else the file.

    The pseudo-ticker ``source:<file>`` groups the remaining untickered rows of
    one file together rather than leaving each in a group of its own.
    """
    if any(record.ticker for record in snippet.sources):
        return snippet
    files = {record.source_file for record in snippet.sources}
    tickers = {PROVENANCE_TICKERS.get(name) for name in files}
    fallback = (
        tickers.pop()
        if len(tickers) == 1 and None not in tickers
        else "source:" + "+".join(sorted(files))
    )
    sources = tuple(replace(record, ticker=fallback) for record in snippet.sources)
    return replace(snippet, sources=sources)


def _provenance(path: Path) -> dict[str, dict[str, Any]]:
    """``canonical_id -> raw row``, for the fields the snippet model drops."""
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            payload = json.loads(line)
            rows[payload["canonical_id"]] = payload
    return rows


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
