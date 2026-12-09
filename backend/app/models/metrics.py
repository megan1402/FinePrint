"""Metrics for the binary event classifier.

The project already has Wilson intervals (:mod:`app.evaluation.precision`) and
per-class tables (:mod:`app.annotation.compare`). This module adds what the
supervised comparison needs and those do not provide:

* **Precision-recall AUC**, which is the right summary for an imbalanced
  problem — ROC AUC flatters a model that mostly predicts the majority class.
* **Threshold sweep**, so a decision threshold can be chosen on validation
  rather than assumed to be 0.5.
* **Fold aggregation**, so a cross-validated result is reported as mean ± std
  rather than a single number that hides the variance.

Every function takes plain arrays, so it works for any model that produces a
probability.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.evaluation.precision import wilson_interval
from app.models.dataset import EVENT, NON_EVENT

#: Thresholds swept when choosing a decision boundary.
DEFAULT_THRESHOLDS: Final[tuple[float, ...]] = tuple(
    round(value, 2) for value in np.arange(0.05, 0.96, 0.05)
)


@dataclass(frozen=True)
class BinaryMetrics:
    """Binary classification metrics at one threshold.

    Attributes
    ----------
    threshold:
        The probability above which a row is called an event.
    precision, recall, f1:
        Event-class metrics.
    specificity:
        True-negative rate, i.e. non-event recall.
    accuracy:
        Overall, reported for completeness — it is misleading at 84% ``none``.
    tp, fp, fn, tn:
        The confusion matrix.
    precision_low, precision_high:
        Wilson interval on precision.
    recall_low, recall_high:
        Wilson interval on recall.
    pr_auc:
        Average precision, threshold-independent.
    roc_auc:
        Area under the ROC curve, threshold-independent. Flattering at this
        class balance; reported because it is standard, not because it is the
        headline.
    f05:
        F-beta with beta 0.5: weights precision twice as heavily as recall.
        The selection criterion for the precision-first operating point.
    """

    threshold: float
    precision: float
    recall: float
    f1: float
    specificity: float
    accuracy: float
    tp: int
    fp: int
    fn: int
    tn: int
    precision_low: float
    precision_high: float
    recall_low: float
    recall_high: float
    pr_auc: float
    roc_auc: float = 0.0
    f05: float = 0.0

    @property
    def support(self) -> int:
        """Number of positives."""
        return self.tp + self.fn

    @property
    def predicted(self) -> int:
        """Number of rows called positive."""
        return self.tp + self.fp


def evaluate(
    labels: Sequence[int],
    probabilities: Sequence[float],
    *,
    threshold: float = 0.5,
    predictions: Sequence[int] | None = None,
) -> BinaryMetrics:
    """Compute :class:`BinaryMetrics` at ``threshold``.

    ``predictions`` overrides the thresholded scores for the confusion-matrix
    metrics, for models with their own decision rule (an argmax, an LLM's hard
    label). The ranking metrics still use ``probabilities``.

    Raises
    ------
    ValueError
        If the inputs are empty or of different lengths.
    """
    y_true = np.asarray(labels, dtype=int)
    y_score = np.asarray(probabilities, dtype=float)
    if y_true.size == 0:
        raise ValueError("Cannot evaluate an empty set.")
    if y_true.shape != y_score.shape:
        raise ValueError(
            f"labels and probabilities differ in length: "
            f"{y_true.size} vs {y_score.size}."
        )

    y_pred = (
        (y_score >= threshold).astype(int)
        if predictions is None
        else np.asarray(predictions, dtype=int)
    )
    if y_pred.shape != y_true.shape:
        raise ValueError("predictions and labels differ in length.")

    tp = int(np.sum((y_true == EVENT) & (y_pred == EVENT)))
    fp = int(np.sum((y_true == NON_EVENT) & (y_pred == EVENT)))
    fn = int(np.sum((y_true == EVENT) & (y_pred == NON_EVENT)))
    tn = int(np.sum((y_true == NON_EVENT) & (y_pred == NON_EVENT)))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    accuracy = (tp + tn) / y_true.size
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    precision_low, precision_high = wilson_interval(tp, tp + fp)
    recall_low, recall_high = wilson_interval(tp, tp + fn)

    # Average precision is undefined when there are no positives; report 0.0
    # rather than NaN so a fold with no positives does not poison the mean.
    both_classes = bool(np.any(y_true == EVENT) and np.any(y_true == NON_EVENT))
    pr_auc = (
        float(average_precision_score(y_true, y_score))
        if np.any(y_true == EVENT)
        else 0.0
    )
    # ROC AUC needs both classes; 0.0, not NaN, for the same reason as above.
    roc_auc = float(roc_auc_score(y_true, y_score)) if both_classes else 0.0
    f05 = fbeta(precision, recall, beta=0.5)

    return BinaryMetrics(
        threshold=threshold,
        precision=precision,
        recall=recall,
        f1=f1,
        specificity=specificity,
        accuracy=accuracy,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision_low=precision_low,
        precision_high=precision_high,
        recall_low=recall_low,
        recall_high=recall_high,
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        f05=f05,
    )


def fbeta(precision: float, recall: float, *, beta: float) -> float:
    """F-beta from precision and recall; ``0.0`` when both are zero."""
    weight = beta * beta
    denominator = weight * precision + recall
    return (1 + weight) * precision * recall / denominator if denominator else 0.0


def sweep_thresholds(
    labels: Sequence[int],
    probabilities: Sequence[float],
    *,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> list[BinaryMetrics]:
    """Evaluate at every threshold, in ascending order."""
    return [
        evaluate(labels, probabilities, threshold=threshold) for threshold in thresholds
    ]


def best_threshold(
    labels: Sequence[int],
    probabilities: Sequence[float],
    *,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    metric: str = "f1",
) -> BinaryMetrics:
    """The threshold that maximises ``metric``.

    Ties break toward the higher threshold, which is the more conservative
    choice: it predicts fewer events, so a false positive costs more than a
    false negative in the tie-break.

    Raises
    ------
    ValueError
        If ``metric`` is not a field of :class:`BinaryMetrics`.
    """
    results = sweep_thresholds(labels, probabilities, thresholds=thresholds)
    if not results:
        raise ValueError("No thresholds to sweep.")
    if not hasattr(results[0], metric):
        raise ValueError(f"Unknown metric {metric!r}.")

    return max(results, key=lambda result: (getattr(result, metric), result.threshold))


def confusion(
    labels: Sequence[int], probabilities: Sequence[float], *, threshold: float = 0.5
) -> np.ndarray:
    """The 2×2 confusion matrix, rows true, columns predicted."""
    y_true = np.asarray(labels, dtype=int)
    y_pred = (np.asarray(probabilities, dtype=float) >= threshold).astype(int)
    return confusion_matrix(y_true, y_pred, labels=[NON_EVENT, EVENT])


@dataclass(frozen=True)
class FoldSummary:
    """Mean and spread of one metric across folds."""

    metric: str
    mean: float
    std: float
    values: tuple[float, ...]

    def format(self) -> str:
        """``0.812 ± 0.061``."""
        return f"{self.mean:.3f} ± {self.std:.3f}"


def summarise_folds(
    results: Sequence[BinaryMetrics],
    *,
    metric: str = "f1",
) -> FoldSummary:
    """Aggregate one metric across folds.

    The standard deviation is the sample standard deviation (``ddof=1``) when
    there are at least two folds, and ``0.0`` otherwise.
    """
    values = tuple(float(getattr(result, metric)) for result in results)
    if not values:
        raise ValueError("No fold results to summarise.")
    array = np.asarray(values)
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return FoldSummary(
        metric=metric,
        mean=float(array.mean()),
        std=std,
        values=values,
    )


def macro_f1(
    labels: Sequence[int], probabilities: Sequence[float], *, threshold: float = 0.5
) -> float:
    """Macro F1 over both classes.

    Reported alongside event F1 because a model that predicts ``none`` for
    everything scores 0.0 here and 0.91 on accuracy.
    """
    y_true = np.asarray(labels, dtype=int)
    y_pred = (np.asarray(probabilities, dtype=float) >= threshold).astype(int)
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def event_precision(
    labels: Sequence[int], probabilities: Sequence[float], *, threshold: float = 0.5
) -> float:
    """Precision on the event class."""
    y_true = np.asarray(labels, dtype=int)
    y_pred = (np.asarray(probabilities, dtype=float) >= threshold).astype(int)
    return float(precision_score(y_true, y_pred, pos_label=EVENT, zero_division=0))


def event_recall(
    labels: Sequence[int], probabilities: Sequence[float], *, threshold: float = 0.5
) -> float:
    """Recall on the event class."""
    y_true = np.asarray(labels, dtype=int)
    y_pred = (np.asarray(probabilities, dtype=float) >= threshold).astype(int)
    return float(recall_score(y_true, y_pred, pos_label=EVENT, zero_division=0))
