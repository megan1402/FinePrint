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

No early stopping
-----------------
The recipe is fixed in advance: a set number of epochs, a linear learning-rate
schedule, and the weights from the final epoch. The validation fold is used for
one thing only — scoring the finished model. Choosing the epoch by validation
loss would tune on the fold being reported, and the reported score would be
optimistic.

Reproducibility
---------------
Seeds are set for Python, NumPy and torch. CPU training is deterministic for
these models; MPS and CUDA are not bit-for-bit, and the config records which
device was used.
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

#: Maximum tokens per passage. The longest passage in the dataset is 131
#: FinBERT tokens and the 99th percentile 117, so 128 truncates at most one.
DEFAULT_MAX_LENGTH: Final[int] = 128

#: Pad every batch to a multiple of this. On MPS each distinct tensor shape
#: compiles and caches a graph; padding to the batch's own longest row creates
#: dozens of shapes and exhausts an 8 GB machine within one fold.
PAD_MULTIPLE: Final[int] = 32

#: Default training configuration, fixed before any transformer result was
#: seen: the standard BERT fine-tuning recipe (2e-5, batch 8, 3 epochs, weight
#: decay 0.01, 10% linear warm-up) sized for ~240 training rows.
DEFAULT_EPOCHS: Final[int] = 3
DEFAULT_WEIGHT_DECAY: Final[float] = 0.01
DEFAULT_BATCH_SIZE: Final[int] = 8
DEFAULT_LEARNING_RATE: Final[float] = 2e-5
DEFAULT_WARMUP_RATIO: Final[float] = 0.1
DEFAULT_SEED: Final[int] = 20261129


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
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    max_length: int = DEFAULT_MAX_LENGTH
    warmup_ratio: float = DEFAULT_WARMUP_RATIO
    seed: int = DEFAULT_SEED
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
    init_from: Path | None = None,
) -> TrainingResult:
    """Fine-tune ``config.model_name`` and score ``validation_examples``.

    Parameters
    ----------
    train_examples:
        The training fold.
    validation_examples:
        Rows to score with the finished model. Never used for gradient updates,
        early stopping or any other choice.
    config:
        Hyperparameters and provenance.
    output_dir:
        Where to save the checkpoint. ``None`` keeps it in memory only, which
        is what cross-validation wants.
    init_from:
        A saved checkpoint to continue fine-tuning from (sequential training),
        instead of the pretrained ``config.model_name``. The tokenizer is
        always ``config.model_name``'s.

    Returns
    -------
    TrainingResult
        Validation probabilities, labels and the training-loss history.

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
        str(init_from) if init_from is not None else config.model_name,
        num_labels=2,
        ignore_mismatched_sizes=True,
    )
    model.to(config.device)

    texts = [example.text for example in train_examples]
    train_labels = torch.tensor([example.label for example in train_examples])

    # Weights from this training fold only.
    weights = torch.tensor(class_weights([e.label for e in train_examples]))
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(config.device))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    steps_per_epoch = -(-len(train_examples) // config.batch_size)
    total_steps = steps_per_epoch * config.epochs
    scheduler = transformers.get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * config.warmup_ratio),
        num_training_steps=total_steps,
    )

    result = TrainingResult(config=config)
    generator = torch.Generator().manual_seed(config.seed)

    for epoch in range(1, config.epochs + 1):
        model.train()
        permutation = torch.randperm(len(train_examples), generator=generator)
        epoch_loss = 0.0

        for start in range(0, len(train_examples), config.batch_size):
            indices = permutation[start : start + config.batch_size].tolist()
            batch = tokenizer(
                [texts[index] for index in indices],
                truncation=True,
                padding=True,
                max_length=config.max_length,
                pad_to_multiple_of=PAD_MULTIPLE,
                return_tensors="pt",
            ).to(config.device)
            labels = train_labels[indices].to(config.device)

            optimizer.zero_grad()
            outputs = model(**batch)
            loss = loss_fn(outputs.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.item()) * len(indices)

        result.history.append(
            {"epoch": float(epoch), "train_loss": epoch_loss / len(train_examples)}
        )
        release_memory(config.device)

    model.eval()
    result.validation_probabilities = predict(
        tokenizer,
        model,
        [example.text for example in validation_examples],
        max_length=config.max_length,
        device=config.device,
    )
    result.validation_labels = [example.label for example in validation_examples]

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        (output_dir / "training_config.json").write_text(
            config.to_json(), encoding="utf-8"
        )

    # Cross-validation builds dozens of models in one process. Without this the
    # MPS allocator keeps every one's memory cached and runs out after a fold.
    del model, optimizer, scheduler
    release_memory(config.device)
    return result


def release_memory(device: str) -> None:
    """Return cached accelerator memory after a model is discarded."""
    import gc

    gc.collect()
    torch = _require_torch()
    if device.startswith("mps"):
        torch.mps.empty_cache()
    elif device.startswith("cuda"):
        torch.cuda.empty_cache()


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
    batch_size: int = 16,
) -> list[float]:
    """Probability of the event class for each text, in input order."""
    torch = _require_torch()

    probabilities: list[float] = []
    for start in range(0, len(texts), batch_size):
        encodings = tokenizer(
            list(texts[start : start + batch_size]),
            truncation=True,
            padding=True,
            max_length=max_length,
            pad_to_multiple_of=PAD_MULTIPLE,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = model(**encodings).logits
            batch = torch.softmax(logits.float(), dim=-1)[:, EVENT]
        probabilities.extend(float(p) for p in batch.cpu().tolist())

    return probabilities
