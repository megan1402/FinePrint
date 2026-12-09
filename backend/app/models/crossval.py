"""Grouped cross-validation for the binary event classifier.

Why cross-validation rather than one split
------------------------------------------
The dataset has 48 positives. A single 20% validation split holds out about 10
of them, and a model comparison on 10 positives is noise. Five-fold grouped CV
uses every positive for validation exactly once, so the variance across folds
is measurable rather than hidden.

Why grouped
-----------
Two rows from the same issuer, or two near-duplicate sentences, are not
independent. If they straddle a fold boundary the model is tested on something
it effectively trained on, and the score is optimistic. The group key comes from
:mod:`app.models.split_dataset`, so CV and the held-out split agree.

Stratification
--------------
Plain grouped folds can put every positive in one fold. The splitter here
assigns whole groups greedily — most positives first, then largest — each to
the fold that keeps both the positive count and the row count closest to their
per-fold targets. That keeps the positive rate roughly equal across folds
without breaking the grouping.

Fold count
----------
:func:`choose_fold_count` reduces ``k`` until every validation fold holds
enough positives to measure precision and recall at all.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Final

from app.models.consolidate import normalise
from app.models.dataset import EVENT, Example

#: Default number of folds. Five is the usual choice: enough to see variance,
#: few enough that each fold still has positives.
DEFAULT_FOLDS: Final[int] = 5

#: Fewest positives a validation fold may hold before ``k`` is reduced.
DEFAULT_MIN_POSITIVES: Final[int] = 5


@dataclass(frozen=True)
class Fold:
    """One train/validation split of the examples."""

    index: int
    train: list[Example]
    validation: list[Example]

    @property
    def positives_in_validation(self) -> int:
        return sum(1 for example in self.validation if example.label == EVENT)


def grouped_folds(
    examples: Sequence[Example],
    *,
    folds: int = DEFAULT_FOLDS,
) -> list[Fold]:
    """Partition ``examples`` into ``folds`` grouped, stratified folds.

    Parameters
    ----------
    examples:
        The training rows.
    folds:
        Number of folds. Must be at least 2 and at most the number of groups.

    Returns
    -------
    list[Fold]
        One entry per fold, in index order.

    Raises
    ------
    ValueError
        If ``folds`` is out of range, or there are fewer groups than folds.
    """
    if folds < 2:
        raise ValueError(f"folds must be at least 2, got {folds}.")

    by_group: dict[str, list[Example]] = {}
    for example in examples:
        by_group.setdefault(example.group, []).append(example)

    if len(by_group) < folds:
        raise ValueError(
            f"Need at least {folds} groups for {folds}-fold CV, found {len(by_group)}."
        )

    total_positives = sum(1 for example in examples if example.label == EVENT)
    target_positives = max(total_positives / folds, 1.0)
    target_size = len(examples) / folds

    def positives_in(members: Sequence[Example]) -> int:
        return sum(1 for example in members if example.label == EVENT)

    # Most positives first, then largest, so the groups that are hardest to
    # place are placed while the folds are still empty. Ties break on group key
    # for reproducibility.
    ordered = sorted(
        by_group.items(),
        key=lambda item: (-positives_in(item[1]), -len(item[1]), item[0]),
    )

    fold_groups: list[list[str]] = [[] for _ in range(folds)]
    fold_positives = [0] * folds
    fold_sizes = [0] * folds

    for group, members in ordered:
        positives = positives_in(members)

        def cost(
            index: int, positives: int = positives, size: int = len(members)
        ) -> float:
            # Squared relative overshoot of both targets, if the group went here.
            pos = (fold_positives[index] + positives) / target_positives
            rows = (fold_sizes[index] + size) / target_size
            return pos * pos + rows * rows

        target = min(range(folds), key=lambda index: (cost(index), index))
        fold_groups[target].append(group)
        fold_positives[target] += positives
        fold_sizes[target] += len(members)

    result: list[Fold] = []
    for index in range(folds):
        held_out = set(fold_groups[index])
        validation = [example for example in examples if example.group in held_out]
        train = [example for example in examples if example.group not in held_out]
        result.append(Fold(index=index, train=train, validation=validation))

    return result


def choose_fold_count(
    examples: Sequence[Example],
    *,
    max_folds: int = DEFAULT_FOLDS,
    min_positives: int = DEFAULT_MIN_POSITIVES,
) -> int:
    """The largest ``k <= max_folds`` whose every fold has enough of each class.

    Each validation fold needs at least ``min_positives`` events and at least
    one non-event, or its precision and recall are undefined or meaningless.

    Raises
    ------
    ValueError
        If not even two folds satisfy the constraint.
    """
    for folds in range(max_folds, 1, -1):
        try:
            candidate = grouped_folds(examples, folds=folds)
        except ValueError:
            continue
        if all(
            fold.positives_in_validation >= min_positives
            and fold.positives_in_validation < len(fold.validation)
            for fold in candidate
        ):
            return folds
    raise ValueError(
        f"No fold count from {max_folds} down to 2 gives every fold "
        f"{min_positives} positives."
    )


def fold_assignments(folds: Sequence[Fold]) -> dict[str, int]:
    """``canonical_id -> validation fold``, to be saved and reused verbatim."""
    return {
        example.canonical_id: fold.index
        for fold in folds
        for example in fold.validation
    }


def _tokens(text: str) -> frozenset[str]:
    return frozenset(normalise(text).split())


def leakage_report(
    folds: Sequence[Fold],
    *,
    near_duplicate_threshold: float = 0.6,
) -> dict[str, object]:
    """Check that no fold's validation rows are related to its training rows.

    Four checks, each of which should come back empty:

    * a group in both train and validation;
    * an issuer (ticker) in both;
    * the same normalised text in both;
    * a cross-fold pair with word-set Jaccard >= ``near_duplicate_threshold``.

    The threshold is deliberately lower than the 0.9 used for grouping, so it
    catches paraphrases the grouping missed. Pairs found are reported, not
    fixed: they are for a human to judge.
    """
    group_overlap: list[str] = []
    ticker_overlap: list[str] = []
    text_overlap: list[str] = []
    similar: list[dict[str, object]] = []

    for fold in folds:
        train_groups = {example.group for example in fold.train}
        train_tickers = {example.ticker for example in fold.train if example.ticker}
        train_texts = {normalise(example.text) for example in fold.train}
        train_tokens = [(example, _tokens(example.text)) for example in fold.train]

        for example in fold.validation:
            if example.group in train_groups:
                group_overlap.append(example.canonical_id)
            if example.ticker and example.ticker in train_tickers:
                ticker_overlap.append(example.canonical_id)
            if normalise(example.text) in train_texts:
                text_overlap.append(example.canonical_id)

            tokens = _tokens(example.text)
            for other, other_tokens in train_tokens:
                union = tokens | other_tokens
                if not union:
                    continue
                score = len(tokens & other_tokens) / len(union)
                if score >= near_duplicate_threshold:
                    similar.append(
                        {
                            "fold": fold.index,
                            "validation_id": example.canonical_id,
                            "train_id": other.canonical_id,
                            "jaccard": round(score, 3),
                        }
                    )

    return {
        "group_overlap": group_overlap,
        "ticker_overlap": ticker_overlap,
        "text_overlap": text_overlap,
        "near_duplicate_threshold": near_duplicate_threshold,
        "similar_pairs": similar,
    }


def iter_folds(
    examples: Sequence[Example],
    *,
    folds: int = DEFAULT_FOLDS,
) -> Iterator[Fold]:
    """Yield the folds one at a time."""
    yield from grouped_folds(examples, folds=folds)


def describe_folds(folds: Sequence[Fold]) -> str:
    """A short table of fold sizes and positive counts."""
    lines = ["fold  train  val  val+"]
    for fold in folds:
        lines.append(
            f"{fold.index:4d}  {len(fold.train):5d}  {len(fold.validation):3d}"
            f"  {fold.positives_in_validation:4d}"
        )
    return "\n".join(lines)
