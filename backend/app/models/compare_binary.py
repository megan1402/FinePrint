"""Compare the binary event classifiers under grouped cross-validation.

Three models, one protocol:

1. **TF-IDF + logistic regression** — the classical baseline.
2. **FinBERT** with a fresh binary head.
3. **DistilBERT** with a fresh binary head.

Every model sees the same folds, so the comparison is paired. The result is
reported as mean ± std across folds, not a single number, because 48 positives
across 5 folds is 10 per fold and a single number would hide that.

What this does not do
---------------------
It does not touch the held-out test partition. Model selection happens on the
cross-validation folds; the test partition is scored once, later, by a frozen
model. Running this script cannot contaminate it.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Final

from app.models.crossval import DEFAULT_FOLDS, Fold, describe_folds, grouped_folds
from app.models.dataset import (
    DEFAULT_DATASET_PATH,
    class_counts,
    load_examples,
)
from app.models.metrics import (
    BinaryMetrics,
    best_threshold,
    evaluate,
    summarise_folds,
)
from app.models.tfidf import TfidfBaseline
from app.models.train import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_LENGTH,
    DEFAULT_PATIENCE,
    DEFAULT_SEED,
    DISTILBERT,
    FINBERT,
    TrainingConfig,
    train,
)

#: Where comparison reports are written.
DEFAULT_OUTPUT_DIR: Final[Path] = (
    Path(__file__).resolve().parents[3] / "data" / "models"
)

#: The models compared, in report order.
MODELS: Final[tuple[str, ...]] = ("tfidf", "finbert", "distilbert")


@dataclass
class ModelResult:
    """One model's cross-validated performance."""

    model: str
    fold_metrics: list[BinaryMetrics] = field(default_factory=list)
    chosen_threshold: float = 0.5
    error: str | None = None

    def summary(self) -> dict[str, str]:
        """Mean ± std for each headline metric."""
        if self.error or not self.fold_metrics:
            return {"error": self.error or "no folds"}
        return {
            "precision": summarise_folds(
                self.fold_metrics, metric="precision"
            ).format(),
            "recall": summarise_folds(self.fold_metrics, metric="recall").format(),
            "f1": summarise_folds(self.fold_metrics, metric="f1").format(),
            "specificity": summarise_folds(
                self.fold_metrics, metric="specificity"
            ).format(),
            "pr_auc": summarise_folds(self.fold_metrics, metric="pr_auc").format(),
        }


def _fit_predict_tfidf(
    fold: Fold,
) -> tuple[list[float], list[int]]:
    """Fit the baseline on one fold and score its validation rows."""
    model = TfidfBaseline.fit(fold.train)
    probabilities = model.predict_proba([example.text for example in fold.validation])
    labels = [example.label for example in fold.validation]
    return [float(p) for p in probabilities], labels


def _fit_predict_transformer(
    fold: Fold,
    *,
    model_name: str,
    config: TrainingConfig,
) -> tuple[list[float], list[int]]:
    """Fine-tune on one fold and score its validation rows."""
    result = train(fold.train, fold.validation, config=config)
    return result.validation_probabilities, result.validation_labels


def run_model(
    model: str,
    folds: list[Fold],
    *,
    config: TrainingConfig,
) -> ModelResult:
    """Cross-validate one model.

    Each fold is fitted once. The out-of-fold predictions are pooled to choose
    a threshold, which is the closest thing to a held-out decision available
    without touching the test partition.

    A fold that raises is recorded as an error rather than aborting the run: a
    transformer that fails on one fold should not lose the other four.
    """
    result = ModelResult(model=model)
    pooled_labels: list[int] = []
    pooled_probabilities: list[float] = []

    for fold in folds:
        try:
            if model == "tfidf":
                probabilities, labels = _fit_predict_tfidf(fold)
            elif model == "finbert":
                probabilities, labels = _fit_predict_transformer(
                    fold, model_name=FINBERT, config=config
                )
            elif model == "distilbert":
                probabilities, labels = _fit_predict_transformer(
                    fold, model_name=DISTILBERT, config=config
                )
            else:
                raise ValueError(f"Unknown model {model!r}.")
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            result.error = f"fold {fold.index}: {exc}"
            return result

        result.fold_metrics.append(evaluate(labels, probabilities))
        pooled_labels.extend(labels)
        pooled_probabilities.extend(probabilities)

    result.chosen_threshold = best_threshold(
        pooled_labels, pooled_probabilities, metric="f1"
    ).threshold
    return result


def write_report(results: list[ModelResult], path: Path, *, folds: int) -> None:
    """Write the comparison as Markdown."""
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Binary classifier comparison",
        "",
        f"Grouped {folds}-fold cross-validation. Mean ± standard deviation across",
        "folds. The held-out test partition was not used.",
        "",
        "| model | precision | recall | F1 | specificity | PR AUC | threshold |",
        "|---|---|---|---|---|---|---|",
    ]

    for result in results:
        summary = result.summary()
        if "error" in summary:
            lines.append(f"| {result.model} | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| {result.model} | {summary['precision']} | {summary['recall']} | "
            f"{summary['f1']} | {summary['specificity']} | {summary['pr_auc']} | "
            f"{result.chosen_threshold:.2f} |"
        )

    errors = [result for result in results if result.error]
    if errors:
        lines += ["", "## Errors", ""]
        for result in errors:
            lines.append(f"- **{result.model}**: {result.error}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json(results: list[ModelResult], path: Path) -> None:
    """Write the raw per-fold metrics, for later analysis."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "model": result.model,
            "chosen_threshold": result.chosen_threshold,
            "error": result.error,
            "folds": [asdict(metric) for metric in result.fold_metrics],
        }
        for result in results
    ]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Manual entry point: ``python -m app.models.compare_binary``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODELS,
        default=list(MODELS),
        help="which models to run (default: all three)",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    examples = load_examples(args.dataset)
    counts = class_counts(examples)
    print(
        f"examples: {counts['total']} ({counts['event']} event, {counts['none']} none)"
    )

    folds = grouped_folds(examples, folds=args.folds)
    print(describe_folds(folds))
    print()

    results: list[ModelResult] = []
    for model in args.models:
        print(f"--- {model} ---")
        config = TrainingConfig(
            model_name=FINBERT if model == "finbert" else DISTILBERT,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            max_length=args.max_length,
            patience=args.patience,
            seed=args.seed,
            device=args.device,
            train_size=len(examples),
            train_positives=counts["event"],
        )
        result = run_model(model, folds, config=config)
        results.append(result)

        if result.error:
            print(f"  failed: {result.error}")
        else:
            summary = result.summary()
            print(
                f"  precision {summary['precision']}  recall {summary['recall']}  "
                f"F1 {summary['f1']}  PR AUC {summary['pr_auc']}"
            )
            print(f"  threshold {result.chosen_threshold:.2f}")
        print()

    write_report(results, args.output / "binary-comparison.md", folds=args.folds)
    write_json(results, args.output / "binary-comparison.json")
    print(f"wrote {args.output / 'binary-comparison.md'}")
    print(f"wrote {args.output / 'binary-comparison.json'}")


if __name__ == "__main__":
    main()
