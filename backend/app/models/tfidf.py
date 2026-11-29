"""TF-IDF + logistic regression baseline for binary event detection.

This is the classical baseline the transformers have to beat. It is cheap, it
trains in seconds on a CPU, and it has no pretrained knowledge — so if a
fine-tuned transformer cannot beat it, the transformer is not earning its
download.

Why it matters here
-------------------
With 48 positives, a 66 M-parameter model can overfit before it learns anything.
A linear model over word n-grams is a strong baseline on small text datasets and
gives an honest floor. Reporting the transformer's score without it would leave
open the question of whether the pretraining helped at all.

Class imbalance
---------------
``none`` is 84% of the data. The model uses ``class_weight="balanced"``, which
weights the loss inversely to class frequency. That is the cheapest correction
and it does not duplicate rows, so the validation set stays honest.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.models.dataset import EVENT, Example

#: Word n-grams. Unigrams and bigrams catch "completed the acquisition" without
#: the vocabulary exploding.
NGRAM_RANGE: Final[tuple[int, int]] = (1, 2)

#: Minimum document frequency. A term in one document cannot generalise.
MIN_DF: Final[int] = 2

#: Regularisation strength. Small dataset, so a moderate C.
DEFAULT_C: Final[float] = 1.0

#: Fixed seed for the solver.
DEFAULT_SEED: Final[int] = 20261129


@dataclass(frozen=True)
class TfidfBaseline:
    """A fitted TF-IDF + logistic regression pipeline."""

    pipeline: Pipeline

    @classmethod
    def fit(
        cls,
        examples: Sequence[Example],
        *,
        c: float = DEFAULT_C,
        seed: int = DEFAULT_SEED,
    ) -> TfidfBaseline:
        """Fit on ``examples``.

        Raises
        ------
        ValueError
            If ``examples`` is empty or contains only one class.
        """
        if not examples:
            raise ValueError("Cannot fit on an empty example set.")

        labels = {example.label for example in examples}
        if len(labels) < 2:
            raise ValueError(f"Need both classes to fit, found only {sorted(labels)}.")

        pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=NGRAM_RANGE,
                        min_df=MIN_DF,
                        sublinear_tf=True,
                        lowercase=True,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=c,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        )
        pipeline.fit(
            [example.text for example in examples],
            [example.label for example in examples],
        )
        return cls(pipeline=pipeline)

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        """Predicted labels, ``0`` or ``1``."""
        return np.asarray(self.pipeline.predict(list(texts)))

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Probability of the positive class, one per text."""
        probabilities = self.pipeline.predict_proba(list(texts))
        classes = list(self.pipeline.named_steps["clf"].classes_)
        return np.asarray(probabilities[:, classes.index(EVENT)])
