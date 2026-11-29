"""Fine-tune a Hugging Face encoder for binary event detection.

Two models, one loop:

* ``ProsusAI/finbert`` — a financial-domain encoder. Its pretrained head is a
  3-way sentiment classifier, so it is discarded and replaced with a fresh
  binary head. What is kept is the encoder, which saw 10-K and 10-Q language
  during pretraining.
* ``distilbert/distilbert-base-uncased`` — a general-purpose encoder, smaller
  and faster. The control.

Why the head is replaced
------------------------
FinBERT's head outputs positive/negative/neutral sentiment logits. Those are
not event logits, and reusing them would mean training a sentiment classifier
to answer a different question. ``AutoModelForSequenceClassification`` with
``num_labels=2`` builds a new head and leaves the encoder weights intact.

Class imbalance
---------------
``none`` is 84% of the data. The loss is weighted inversely to class frequency,
computed from the training fold only — computing it from the whole dataset
would leak the validation distribution into training.

Reproducibility
---------------
Seeds are set for Python, NumPy and torch. CPU training is deterministic for
these models; GPU training is not, and the config records which was used.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np

from app.models.dataset import EVENT, Example

#: The two models Phase 2 compares.
FINBERT: Final[str] = "ProsusAI/finbert"
DISTILBERT: Final[str] = "distilbert/distilbert-base-uncased"

#: Maximum tokens per passage. The snippets are single sentences; 256 is ample
#: and halves the cost of 512.
DEFAULT_MAX_LENGTH: Final[int] = 256

#: Default training configuration. Chosen for a CPU and 260 training rows.
DEFAULT_EPOCHS: Final[int] = 5
DEFAULT_BATCH_SIZE: Final[int] = 8
DEFAULT_LEARNING_RATE: Final[float] = 2e-5
DEFAULT_SEED: Final[int] = 20261129
DEFAULT_PATIENCE: Final[int] = 2


@dataclass(frozen=True)
class TrainingConfig:
    """Everything needed to reproduce a training run.

    Written next to the checkpoint so a model is never separated from the
    settings that produced it.
    """

    model_name: str
    epochs: int = DEFAULT_EPOCHS
    batch_size: int = DEFAULT_BATCH_SIZE
    learning_rate: float = DEFAULT_LEARNING_RATE
    max_length: int = DEFAULT_MAX_LENGTH
    seed: int = DEFAULT_SEED
    patience: int = DEFAULT_PATIENCE
    device: str = "cpu"
    dataset_hash: str = ""
    train_size: int = 0
    train_positives: int = 0
    validation_size: int = 0
    validation_positives: int = 0
    fold: int | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"


@dataclass
class TrainingResult:
    """What a training run produced."""

    config: TrainingConfig
    validation_probabilities: list[float] = field(default_factory=list)
    validation_labels: list[int] = field(default_factory=list)
    best_epoch: int = 0
    best_validation_loss: float = float("inf")
    history: list[dict[str, float]] = field(default_factory=list)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:  # pragma: no cover - torch is a training dependency
        pass


def _require_torch() -> Any:
    """Import torch, or explain how to install it."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "torch is not installed. Install the training extras with "
            "`pip install -r backend/requirements-train.txt`."
        ) from exc
    return torch


def _require_transformers() -> Any:
    """Import transformers, or explain how to install it."""
    try:
        import transformers
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "transformers is not installed. Install the training extras with "
            "`pip install -r backend/requirements-train.txt`."
        ) from exc
    return transformers


def class_weights(labels: Sequence[int]) -> list[float]:
    """Inverse-frequency weights for the two classes.

    Computed from the training labels only. A fold with 218 negatives and 42
    positives gives roughly ``[0.60, 3.10]``.
    """
    counts = {0: 0, 1: 0}
    for label in labels:
        counts[label] += 1
    total = sum(counts.values())
    if total == 0:
        raise ValueError("Cannot compute class weights for an empty set.")
    return [
        total / (2 * counts[0]) if counts[0] else 0.0,
        total / (2 * counts[1]) if counts[1] else 0.0,
    ]


def train(
    train_examples: Sequence[Example],
    validation_examples: Sequence[Example],
    *,
    config: TrainingConfig,
    output_dir: Path | None = None,
) -> TrainingResult:
    """Fine-tune ``config.model_name`` and return validation probabilities.

    Parameters
    ----------
    train_examples:
        The training fold.
    validation_examples:
        The validation fold. Used for early stopping and for the returned
        probabilities; never for gradient updates.
    config:
        Hyperparameters and provenance.
    output_dir:
        Where to save the checkpoint. ``None`` keeps it in memory only, which
        is what cross-validation wants — five folds should not write five
        checkpoints.

    Returns
    -------
    TrainingResult
        Validation probabilities, labels and the training history.

    Raises
    ------
    ValueError
        If either set is empty or the training set has only one class.
    """
    if not train_examples:
        raise ValueError("Cannot train on an empty set.")
    if not validation_examples:
        raise ValueError("Cannot validate on an empty set.")
    if len({example.label for example in train_examples}) < 2:
        raise ValueError("Training set must contain both classes.")

    torch = _require_torch()
    transformers = _require_transformers()

    set_seed(config.seed)

    tokenizer = transformers.AutoTokenizer.from_pretrained(config.model_name)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=2,
        ignore_mismatched_sizes=True,
    )
    model.to(config.device)

    train_encodings = tokenizer(
        [example.text for example in train_examples],
        truncation=True,
        padding=True,
        max_length=config.max_length,
        return_tensors="pt",
    )
    validation_encodings = tokenizer(
        [example.text for example in validation_examples],
        truncation=True,
        padding=True,
        max_length=config.max_length,
        return_tensors="pt",
    )

    train_labels = torch.tensor([example.label for example in train_examples])
    validation_labels = torch.tensor([example.label for example in validation_examples])

    weights = torch.tensor(class_weights([e.label for e in train_examples]))
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    result = TrainingResult(config=config)
    best_state: dict[str, Any] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        permutation = torch.randperm(len(train_examples))
        epoch_loss = 0.0

        for start in range(0, len(train_examples), config.batch_size):
            indices = permutation[start : start + config.batch_size]
            batch = {key: value[indices] for key, value in train_encodings.items()}
            labels = train_labels[indices]

            optimizer.zero_grad()
            outputs = model(**batch)
            loss = loss_fn(outputs.logits, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(indices)

        model.eval()
        with torch.no_grad():
            validation_outputs = model(**validation_encodings)
            validation_loss = float(
                loss_fn(validation_outputs.logits, validation_labels).item()
            )

        result.history.append(
            {
                "epoch": float(epoch),
                "train_loss": epoch_loss / len(train_examples),
                "validation_loss": validation_loss,
            }
        )

        if validation_loss < result.best_validation_loss:
            result.best_validation_loss = validation_loss
            result.best_epoch = epoch
            best_state = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        logits = model(**validation_encodings).logits
        probabilities = torch.softmax(logits, dim=-1)[:, EVENT]

    result.validation_probabilities = [float(p) for p in probabilities]
    result.validation_labels = [int(label) for label in validation_labels]

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        (output_dir / "training_config.json").write_text(
            config.to_json(), encoding="utf-8"
        )

    return result


def load_for_inference(model_dir: Path, *, device: str = "cpu") -> Any:
    """Load a saved checkpoint for local inference.

    Returns
    -------
    tuple[Any, Any]
        ``(tokenizer, model)``, ready for :func:`predict`.
    """
    _require_torch()
    transformers = _require_transformers()

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()
    return tokenizer, model


def predict(
    tokenizer: Any,
    model: Any,
    texts: Sequence[str],
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
    device: str = "cpu",
) -> list[float]:
    """Probability of the event class for each text."""
    torch = _require_torch()

    encodings = tokenizer(
        list(texts),
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encodings = {key: value.to(device) for key, value in encodings.items()}

    with torch.no_grad():
        logits = model(**encodings).logits
        probabilities = torch.softmax(logits, dim=-1)[:, EVENT]

    return [float(p) for p in probabilities]
