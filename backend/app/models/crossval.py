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
assigns groups to folds greedily, largest positive count first, always to the
fold with the fewest positives so far. That keeps the positive rate roughly
equal across folds without breaking the grouping.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Final

from app.models.dataset import EVENT, Example

#: Default number of folds. Five is the usual choice: enough to see variance,
#: few enough that each fold still has positives.
DEFAULT_FOLDS: Final[int] = 5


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

    # Largest groups first, so the big ones are placed while the folds are
    # still empty. Placing them last would dump a 29-row group into whichever
    # fold happened to be smallest, producing folds of wildly different size.
    # Ties break on group key for reproducibility.
    ordered = sorted(by_group.items(), key=lambda item: (-len(item[1]), item[0]))

    fold_groups: list[list[str]] = [[] for _ in range(folds)]
    fold_positives = [0] * folds
    fold_sizes = [0] * folds

    for group, members in ordered:
        positives = sum(1 for example in members if example.label == EVENT)
        # Smallest fold first, so sizes stay even. Positives break ties, so the
        # positive rate stays roughly equal too.
        target = min(
            range(folds),
            key=lambda index: (fold_sizes[index], fold_positives[index], index),
        )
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
