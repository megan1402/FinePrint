"""Leakage-resistant splitting of the consolidated dataset.

The rule this enforces: **a snippet used to fit or tune a model cannot also be
used to evaluate it.** Three things can leak across a split, and each needs a
different guard:

* **The same text.** Handled upstream by consolidation, which merges exact
  duplicates into one canonical row.
* **Near-duplicate text.** A sentence that differs by a clause is still the same
  judgement. :func:`group_near_duplicates` puts such rows in one group so they
  cannot straddle the boundary.
* **The same issuer.** Two filings from one company share vocabulary, section
  structure and often the same underlying event. Grouping by ticker is what
  :mod:`app.evaluation.split_holdout` already does for the holdout batch.

The split is therefore **grouped by connected component** of the union of
"same ticker" and "near-duplicate" relations. A component is assigned whole to
one partition.

Rows with no ticker cannot be grouped by issuer. They are placed in training,
because a row that cannot be grouped reliably must not be allowed to define the
evaluation set.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from app.models.consolidate import (
    DEFAULT_OUTPUT_DIR,
    CanonicalSnippet,
    find_near_duplicates,
)

#: Default seed. Fixed so a reported split is reproducible.
DEFAULT_SEED: Final[int] = 20261129

#: Fraction of *groups* held out for validation.
DEFAULT_VALIDATION_FRACTION: Final[float] = 0.2

#: Jaccard similarity above which two rows are treated as the same judgement.
DEFAULT_NEAR_DUPLICATE_THRESHOLD: Final[float] = 0.9


@dataclass(frozen=True)
class Split:
    """A grouped train/validation partition."""

    train: list[CanonicalSnippet]
    validation: list[CanonicalSnippet]
    train_groups: tuple[str, ...]
    validation_groups: tuple[str, ...]

    def summary(self) -> str:
        """One-line description of the partition."""
        return (
            f"train: {len(self.train)} snippet(s) from "
            f"{len(self.train_groups)} group(s); "
            f"validation: {len(self.validation)} snippet(s) from "
            f"{len(self.validation_groups)} group(s)"
        )


class _UnionFind:
    """Minimal union-find over string keys."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, key: str) -> str:
        self._parent.setdefault(key, key)
        root = key
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[key] != root:
            self._parent[key], key = root, self._parent[key]
        return root

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self._parent[right_root] = left_root


def group_near_duplicates(
    snippets: Sequence[CanonicalSnippet],
    *,
    threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
) -> dict[str, str]:
    """Map each canonical id to a group key.

    Two rows share a group when they have the same ticker or are near-duplicates
    of each other, transitively. The group key is the smallest canonical id in
    the component, so it is stable across runs.
    """
    union = _UnionFind()
    for snippet in snippets:
        union.find(snippet.canonical_id)

    by_ticker: dict[str, str] = {}
    for snippet in snippets:
        ticker = _ticker_of(snippet)
        if ticker is None:
            continue
        if ticker in by_ticker:
            union.union(by_ticker[ticker], snippet.canonical_id)
        else:
            by_ticker[ticker] = snippet.canonical_id

    for id_a, id_b, _ in find_near_duplicates(snippets, threshold=threshold):
        union.union(id_a, id_b)

    components: dict[str, list[str]] = {}
    for snippet in snippets:
        components.setdefault(union.find(snippet.canonical_id), []).append(
            snippet.canonical_id
        )

    return {
        member: min(members) for members in components.values() for member in members
    }


def _ticker_of(snippet: CanonicalSnippet) -> str | None:
    """The ticker of the first source record that has one."""
    for record in snippet.sources:
        if record.ticker:
            return record.ticker
    return None


def split_grouped(
    snippets: Sequence[CanonicalSnippet],
    *,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    seed: int = DEFAULT_SEED,
    threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
) -> Split:
    """Partition ``snippets`` by group, so no group straddles the boundary.

    Parameters
    ----------
    snippets:
        The consolidated, scored rows.
    validation_fraction:
        Share of *groups* to hold out, in ``(0, 1)``.
    seed:
        Seed for the group shuffle.
    threshold:
        Near-duplicate threshold passed to :func:`group_near_duplicates`.

    Returns
    -------
    Split
        The two partitions and the groups in each.

    Raises
    ------
    ValueError
        If ``validation_fraction`` is outside ``(0, 1)`` or there are fewer than
        two groups.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError(
            f"validation_fraction must be in (0, 1), got {validation_fraction!r}."
        )

    groups = group_near_duplicates(snippets, threshold=threshold)
    group_keys = sorted(set(groups.values()))
    if len(group_keys) < 2:
        raise ValueError(f"Need at least two groups to split, found {len(group_keys)}.")

    rng = np.random.default_rng(seed)
    shuffled = list(group_keys)
    rng.shuffle(shuffled)

    # Clamp to [1, len - 1]: a split that empties either side is not a split.
    count = min(max(1, round(len(shuffled) * validation_fraction)), len(shuffled) - 1)
    validation_groups = tuple(sorted(shuffled[:count]))
    train_groups = tuple(sorted(shuffled[count:]))

    validation_set = set(validation_groups)
    train = [
        snippet
        for snippet in snippets
        if groups[snippet.canonical_id] not in validation_set
    ]
    validation = [
        snippet
        for snippet in snippets
        if groups[snippet.canonical_id] in validation_set
    ]

    return Split(
        train=train,
        validation=validation,
        train_groups=train_groups,
        validation_groups=validation_groups,
    )


def write_split(split: Split, directory: Path) -> None:
    """Write ``train.jsonl`` and ``validation.jsonl`` into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", split.train), ("validation", split.validation)):
        lines = [
            json.dumps(
                {
                    "canonical_id": snippet.canonical_id,
                    "text": snippet.text,
                    "label": snippet.label,
                    "ticker": _ticker_of(snippet),
                },
                ensure_ascii=False,
            )
            for snippet in rows
        ]
        (directory / f"{name}.jsonl").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )


def main() -> None:
    """Manual entry point: ``python -m app.models.split_dataset``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=DEFAULT_OUTPUT_DIR / "dataset.jsonl"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--validation-fraction", type=float, default=DEFAULT_VALIDATION_FRACTION
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--near-duplicate-threshold",
        type=float,
        default=DEFAULT_NEAR_DUPLICATE_THRESHOLD,
    )
    args = parser.parse_args()

    snippets = _load_dataset(args.dataset)
    split = split_grouped(
        snippets,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        threshold=args.near_duplicate_threshold,
    )
    write_split(split, args.output)
    print(split.summary())


def _load_dataset(path: Path) -> list[CanonicalSnippet]:
    """Read ``dataset.jsonl`` back into canonical snippets.

    The file is a projection of :class:`CanonicalSnippet`, so the source records
    are reconstructed from the stored provenance.
    """
    from app.models.consolidate import SourceRecord

    snippets: list[CanonicalSnippet] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        sources = tuple(
            SourceRecord(
                source_file=source_file,
                source_id=source_id,
                label=payload["label"],
                ticker=payload.get("ticker"),
                accession_number=None,
                section_key=None,
                detected_type=None,
            )
            for source_file, source_id in zip(
                payload["source_files"], payload["source_ids"], strict=True
            )
        )
        snippets.append(
            CanonicalSnippet(
                canonical_id=payload["canonical_id"],
                text=payload["text"],
                label=payload["label"],
                sources=sources,
            )
        )
    return snippets


if __name__ == "__main__":
    main()
