"""Phase 2: cross-validated comparison of binary event classifiers.

Models, all scored on the same saved folds:

* **majority** — always ``none`` (score = training event rate).
* **rules** — the regex extractor with precision filters.
* **nli** — zero-shot NLI, collapsed to binary.
* **tfidf** — TF-IDF + logistic regression.
* **finbert**, **distilbert** — encoders with fresh binary heads.

Stored DeepSeek predictions are compared separately, on the rows they cover.

Protocol
--------
* Stratified grouped k-fold (k = 5, reduced if a fold would hold too few
  events). Groups join rows sharing an issuer or near-duplicate text, so no
  filing, issuer or repeated event straddles a fold.
* Class weights are computed from each training fold. No oversampling.
* Nothing is chosen on an outer validation fold: transformers train for a
  fixed number of epochs and keep the final weights.
* Two operating points per trained model:

  - **primary** — threshold 0.5, fixed before any result was seen;
  - **precision-first** — the threshold maximising F0.5 on *inner* grouped
    cross-validation inside the outer training fold, then applied unchanged to
    the outer fold.

* Ranking metrics (average precision, ROC AUC) need no threshold.

Outputs go to ``data/models/phase2/``: fold assignments, configuration,
per-model out-of-fold predictions, metrics, a report and an error analysis.
Per-model predictions are written as each model finishes, so a long run can be
resumed with ``--models``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np

from app.models.baselines import (
    load_deepseek,
    majority_scores,
    nli_binary,
    rule_score,
)
from app.models.crossval import (
    DEFAULT_FOLDS,
    DEFAULT_MIN_POSITIVES,
    Fold,
    choose_fold_count,
    describe_folds,
    fold_assignments,
    grouped_folds,
    leakage_report,
)
from app.models.dataset import (
    DEFAULT_DATASET_PATH,
    Example,
    class_counts,
    load_examples,
)
from app.models.metrics import BinaryMetrics, best_threshold, evaluate
from app.models.tfidf import TfidfBaseline
from app.models.train import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_LENGTH,
    DEFAULT_SEED,
    DEFAULT_WARMUP_RATIO,
    DEFAULT_WEIGHT_DECAY,
    DISTILBERT,
    FINBERT,
    TrainingConfig,
    train,
)

ROOT: Final[Path] = Path(__file__).resolve().parents[3]

#: Where Phase 2 artefacts are written.
DEFAULT_OUTPUT_DIR: Final[Path] = ROOT / "data" / "models" / "phase2"

#: MPS allocator low watermark: cached buffers are released above this
#: fraction of the recommended working set.
MPS_LOW_WATERMARK: Final[str] = "0.5"

#: Outer-fold transformer checkpoints (git-ignored).
DEFAULT_CHECKPOINT_DIR: Final[Path] = ROOT / "models" / "phase2"

#: Fixtures holding stored DeepSeek annotations.
DEFAULT_FIXTURES: Final[Path] = ROOT / "tests" / "fixtures"

#: Models in report order.
MODELS: Final[tuple[str, ...]] = (
    "majority",
    "rules",
    "nli",
    "tfidf",
    "finbert",
    "distilbert",
)

#: Models fitted on each training fold (and so given a nested threshold).
TRAINED: Final[frozenset[str]] = frozenset({"tfidf", "finbert", "distilbert"})

#: Primary decision threshold, fixed in advance.
PRIMARY_THRESHOLD: Final[float] = 0.5

#: Candidate thresholds for the nested precision-first operating point.
NESTED_THRESHOLDS: Final[tuple[float, ...]] = tuple(
    round(value, 2) for value in np.arange(0.10, 0.951, 0.05)
)

#: Inner folds for threshold selection, and the fewest events each may hold.
INNER_FOLDS: Final[int] = 3
INNER_MIN_POSITIVES: Final[int] = 3


class FitPredict(Protocol):
    """Fit on ``train_rows``, return a score for each of ``score_rows``.

    ``checkpoint`` asks the model to save itself there, if it can.
    """

    def __call__(
        self,
        train_rows: Sequence[Example],
        score_rows: Sequence[Example],
        *,
        checkpoint: Path | None = None,
    ) -> list[float]: ...


class FitCache:
    """Make every fit resumable: scores are saved as soon as a fit finishes.

    The key is a hash of the configuration ``salt``, the ids trained on and the
    ids scored, so a cached result is reused only for exactly the same fit. An
    interrupted run repeats at most the one fit that was in progress.
    """

    def __init__(self, fit_predict: FitPredict, directory: Path, *, salt: str) -> None:
        self.fit_predict = fit_predict
        self.directory = directory
        self.salt = salt
        self.hits = 0

    def key(self, train_rows: Sequence[Example], score_rows: Sequence[Example]) -> str:
        payload = json.dumps(
            [
                self.salt,
                sorted(e.canonical_id for e in train_rows),
                [e.canonical_id for e in score_rows],
            ]
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:20]

    def __call__(
        self,
        train_rows: Sequence[Example],
        score_rows: Sequence[Example],
        *,
        checkpoint: Path | None = None,
    ) -> list[float]:
        path = self.directory / f"{self.key(train_rows, score_rows)}.json"
        if path.exists() and (checkpoint is None or checkpoint.exists()):
            self.hits += 1
            return [float(s) for s in json.loads(path.read_text())["scores"]]
        scores = self.fit_predict(train_rows, score_rows, checkpoint=checkpoint)
        self.directory.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp")
        partial.write_text(json.dumps({"scores": scores}), encoding="utf-8")
        partial.replace(path)
        return scores


# --- Fitting ---------------------------------------------------------------


def tfidf_fit_predict(
    train_rows: Sequence[Example],
    score_rows: Sequence[Example],
    *,
    checkpoint: Path | None = None,
) -> list[float]:
    """Fit TF-IDF + logistic regression and score ``score_rows``.

    Fits in under a second, so ``checkpoint`` is ignored.
    """
    model = TfidfBaseline.fit(train_rows)
    return [float(p) for p in model.predict_proba([e.text for e in score_rows])]


def transformer_fit_predict(config: TrainingConfig) -> FitPredict:
    """A :data:`FitPredict` that fine-tunes ``config.model_name``."""

    def fit_predict(
        train_rows: Sequence[Example],
        score_rows: Sequence[Example],
        *,
        checkpoint: Path | None = None,
    ) -> list[float]:
        result = train(train_rows, score_rows, config=config, output_dir=checkpoint)
        return result.validation_probabilities

    return fit_predict


def nested_threshold(
    train_rows: Sequence[Example],
    fit_predict: FitPredict,
    *,
    max_folds: int = INNER_FOLDS,
    min_positives: int = INNER_MIN_POSITIVES,
    thresholds: Sequence[float] = NESTED_THRESHOLDS,
    metric: str = "f05",
) -> tuple[float, int]:
    """The ``metric``-maximising threshold (F0.5 by default), from grouped CV
    inside ``train_rows``.

    Only the outer training fold is touched. Ties go to the higher threshold.

    Returns
    -------
    tuple[float, int]
        The threshold and the number of inner folds used (``0`` when the fold
        holds too few events and the primary threshold is kept).
    """
    try:
        folds = choose_fold_count(
            train_rows, max_folds=max_folds, min_positives=min_positives
        )
    except ValueError:
        # Too few events to cross-validate inside this fold: keep the fixed
        # threshold rather than tune on nothing. Recorded as 0 inner folds.
        return PRIMARY_THRESHOLD, 0
    labels: list[int] = []
    scores: list[float] = []
    for fold in grouped_folds(train_rows, folds=folds):
        scores.extend(fit_predict(fold.train, fold.validation))
        labels.extend(example.label for example in fold.validation)
    chosen = best_threshold(labels, scores, thresholds=thresholds, metric=metric)
    return chosen.threshold, folds


@dataclass
class ModelRun:
    """One model's out-of-fold output."""

    model: str
    scores: dict[str, float] = field(default_factory=dict)
    #: Decision at the primary operating point (threshold 0.5 or native rule).
    primary: dict[str, int] = field(default_factory=dict)
    #: Decision at the nested precision-first threshold (trained models only).
    nested: dict[str, int] = field(default_factory=dict)
    nested_thresholds: dict[int, float] = field(default_factory=dict)
    inner_folds: dict[int, int] = field(default_factory=dict)
    seconds: float = 0.0
    ranking: bool = True


def run_trained(
    model: str,
    folds: Sequence[Fold],
    fit_predict: FitPredict,
    *,
    nested: bool = True,
    log: Callable[[str], None] = print,
    checkpoint_dir: Path | None = None,
) -> ModelRun:
    """Cross-validate a model fitted on each training fold.

    With ``checkpoint_dir``, the model fitted on each outer training fold is
    saved to ``checkpoint_dir/fold<k>``. Inner (threshold) fits are not saved.
    """
    run = ModelRun(model=model)
    started = time.monotonic()
    for fold in folds:
        fold_started = time.monotonic()
        checkpoint = (
            checkpoint_dir / f"fold{fold.index}" if checkpoint_dir is not None else None
        )
        scores = fit_predict(fold.train, fold.validation, checkpoint=checkpoint)
        threshold: float | None = None
        if nested:
            threshold, inner = nested_threshold(fold.train, fit_predict)
            run.nested_thresholds[fold.index] = threshold
            run.inner_folds[fold.index] = inner
        for example, score in zip(fold.validation, scores, strict=True):
            run.scores[example.canonical_id] = score
            run.primary[example.canonical_id] = int(score >= PRIMARY_THRESHOLD)
            if threshold is not None:
                run.nested[example.canonical_id] = int(score >= threshold)
        log(
            f"  fold {fold.index}: done in {time.monotonic() - fold_started:.0f}s"
            + (f", nested threshold {threshold:.2f}" if threshold is not None else "")
        )
    run.seconds = time.monotonic() - started
    return run


def run_majority(folds: Sequence[Fold]) -> ModelRun:
    """The majority-class baseline, fitted per fold like a trained model."""
    run = ModelRun(model="majority")
    for fold in folds:
        scores = majority_scores(fold.train, len(fold.validation))
        for example, score in zip(fold.validation, scores, strict=True):
            run.scores[example.canonical_id] = score
            run.primary[example.canonical_id] = int(score >= PRIMARY_THRESHOLD)
    return run


def run_fixed(
    model: str,
    examples: Sequence[Example],
    decide: Callable[[Example], tuple[int, float]],
) -> ModelRun:
    """A model that needs no training: score every row once."""
    run = ModelRun(model=model)
    started = time.monotonic()
    for example in examples:
        prediction, score = decide(example)
        run.scores[example.canonical_id] = score
        run.primary[example.canonical_id] = prediction
    run.seconds = time.monotonic() - started
    return run


def rules_decide(example: Example) -> tuple[int, float]:
    """The rule baseline: an event when any filtered rule fires."""
    score = rule_score(example.text, example.section_key)
    return int(score > 0.0), score


def torch_zero_shot(model_name: str, *, device: str = "cpu") -> Any:
    """A zero-shot classifier with the pipeline's single-label maths, torch only.

    ``transformers.pipeline("zero-shot-classification")`` converts logits to
    NumPy, which fails when the installed NumPy is newer than the one torch was
    built against. This computes the same thing without NumPy: one entailment
    logit per (passage, ``"This text is about {hypothesis}."``) pair, softmaxed
    across hypotheses.
    """
    import torch
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        model_name
    ).to(device)
    model.eval()
    entailment = next(
        index
        for label, index in model.config.label2id.items()
        if label.lower().startswith("entail")
    )

    def classify(text: str, hypotheses: Sequence[str]) -> dict[str, Any]:
        premises = [text] * len(hypotheses)
        templated = [f"This text is about {h}." for h in hypotheses]
        encodings = tokenizer(
            premises,
            templated,
            truncation="only_first",
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = model(**encodings).logits[:, entailment].float()
            scores = torch.softmax(logits, dim=0).cpu().tolist()
        ranked = sorted(zip(hypotheses, scores, strict=True), key=lambda p: -p[1])
        return {"labels": [h for h, _ in ranked], "scores": [s for _, s in ranked]}

    return classify


def nli_decider(*, device: str = "cpu") -> Callable[[Example], tuple[int, float]]:
    """Load the zero-shot model once and return a binary decider."""
    from app.models.zero_shot import DEFAULT_MODEL, ZeroShotEventClassifier

    classifier = ZeroShotEventClassifier(
        classifier=torch_zero_shot(DEFAULT_MODEL, device=device)
    )

    def decide(example: Example) -> tuple[int, float]:
        return nli_binary(classifier.scores(example.text))

    return decide


# --- Metrics ---------------------------------------------------------------


def _metrics(
    examples: Sequence[Example], run: ModelRun, decisions: dict[str, int]
) -> BinaryMetrics:
    labels = [example.label for example in examples]
    scores = [run.scores[example.canonical_id] for example in examples]
    predicted = [decisions[example.canonical_id] for example in examples]
    return evaluate(labels, scores, predictions=predicted)


def _summary(metrics: BinaryMetrics, *, ranking: bool) -> dict[str, Any]:
    payload = asdict(metrics)
    payload.pop("threshold")
    if not ranking:
        payload["pr_auc"] = None
        payload["roc_auc"] = None
    return payload


def model_metrics(
    run: ModelRun, folds: Sequence[Fold], examples: Sequence[Example]
) -> dict[str, Any]:
    """Pooled and per-fold metrics at each available operating point."""
    result: dict[str, Any] = {"model": run.model, "seconds": round(run.seconds, 1)}
    points = {"primary": run.primary}
    if run.nested:
        points["precision_first"] = run.nested
        result["nested_thresholds"] = run.nested_thresholds
        result["inner_folds"] = run.inner_folds
    for name, decisions in points.items():
        per_fold = [
            _summary(_metrics(fold.validation, run, decisions), ranking=run.ranking)
            for fold in folds
        ]
        pooled = _summary(_metrics(examples, run, decisions), ranking=run.ranking)
        spread: dict[str, dict[str, float]] = {}
        for key in ("precision", "recall", "f1", "f05", "pr_auc", "roc_auc"):
            values = [fold[key] for fold in per_fold if fold[key] is not None]
            if values:
                spread[key] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                }
        result[name] = {"pooled": pooled, "folds": per_fold, "fold_spread": spread}
    return result


def deepseek_comparison(
    examples: Sequence[Example],
    runs: Sequence[ModelRun],
    fixtures: Path,
) -> list[dict[str, Any]]:
    """Every model against DeepSeek, on exactly the rows DeepSeek labelled.

    One block per prompt version, because the versions predate and postdate the
    rubric change and are not the same system. A row annotated more than once
    under one version keeps its first annotation; disagreements are counted.
    """
    predictions = load_deepseek(fixtures, examples)
    by_id = {example.canonical_id: example for example in examples}
    blocks: list[dict[str, Any]] = []
    for version in sorted({p.prompt_version for p in predictions}):
        chosen: dict[str, int] = {}
        conflicts = 0
        files: Counter[str] = Counter()
        for prediction in predictions:
            if prediction.prompt_version != version:
                continue
            files[prediction.annotation_file] += 1
            if prediction.canonical_id in chosen:
                conflicts += chosen[prediction.canonical_id] != prediction.prediction
                continue
            chosen[prediction.canonical_id] = prediction.prediction

        subset = [by_id[canonical_id] for canonical_id in chosen]
        labels = [example.label for example in subset]
        deepseek = evaluate(
            labels,
            [float(chosen[e.canonical_id]) for e in subset],
            predictions=[chosen[e.canonical_id] for e in subset],
        )
        rows = {"deepseek": _summary(deepseek, ranking=False)}
        for run in runs:
            rows[run.model] = _summary(
                _metrics(subset, run, run.primary), ranking=run.ranking
            )
            if run.nested:
                rows[f"{run.model} (precision-first)"] = _summary(
                    _metrics(subset, run, run.nested), ranking=False
                )
        blocks.append(
            {
                "prompt_version": version,
                "annotation_files": dict(files),
                "rows": len(subset),
                "events": sum(labels),
                "duplicate_conflicts": conflicts,
                "metrics": rows,
            }
        )
    return blocks


# --- Persistence -----------------------------------------------------------


def dataset_hash(path: Path) -> str:
    """SHA-256 of the dataset file, so results name the data they came from."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def folds_hash(assignments: dict[str, int]) -> str:
    """A short digest of the fold assignment, to detect stale predictions."""
    payload = json.dumps(sorted(assignments.items())).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def save_run(run: ModelRun, path: Path, *, fold_digest: str) -> None:
    """Write one model's out-of-fold output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(run) | {"folds_hash": fold_digest}
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def load_run(path: Path, *, fold_digest: str) -> ModelRun | None:
    """Read a saved run, or ``None`` if missing or made on different folds."""
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.pop("folds_hash", None) != fold_digest:
        return None
    payload["nested_thresholds"] = {
        int(k): v for k, v in payload["nested_thresholds"].items()
    }
    payload["inner_folds"] = {int(k): v for k, v in payload["inner_folds"].items()}
    return ModelRun(**payload)


def write_folds(
    examples: Sequence[Example], assignments: dict[str, int], path: Path
) -> None:
    """One line per row: its fold, group and provenance."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "canonical_id": example.canonical_id,
                "fold": assignments[example.canonical_id],
                "group": example.group,
                "ticker": example.ticker,
                "label": example.label,
                "reviewed_label": example.reviewed_label,
                "source_files": list(example.source_files),
            },
            ensure_ascii=False,
        )
        for example in examples
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_predictions(
    examples: Sequence[Example],
    assignments: dict[str, int],
    runs: Sequence[ModelRun],
    path: Path,
) -> None:
    """Out-of-fold predictions for every model, with labels and provenance."""
    lines: list[str] = []
    for example in examples:
        row: dict[str, Any] = {
            "canonical_id": example.canonical_id,
            "fold": assignments[example.canonical_id],
            "label": example.label,
            "reviewed_label": example.reviewed_label,
            "original_labels": list(example.original_labels),
            "source_files": list(example.source_files),
            "source_ids": list(example.source_ids),
            "ticker": example.ticker,
            "text": example.text,
        }
        for run in runs:
            cid = example.canonical_id
            row[run.model] = {
                "score": round(run.scores[cid], 6),
                "primary": run.primary[cid],
            } | ({"precision_first": run.nested[cid]} if run.nested else {})
        lines.append(json.dumps(row, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- Reports ---------------------------------------------------------------


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def _spread(spread: dict[str, dict[str, float]], key: str) -> str:
    if key not in spread:
        return "—"
    return f"{spread[key]['mean']:.3f} ± {spread[key]['std']:.3f}"


def write_report(
    metrics: Sequence[dict[str, Any]],
    deepseek: Sequence[dict[str, Any]],
    config: dict[str, Any],
    path: Path,
) -> None:
    """The comparison as Markdown."""
    lines = [
        "# Phase 2 — binary classifier comparison",
        "",
        f"Dataset `{config['dataset_sha256'][:12]}`: {config['counts']['total']} rows "
        f"({config['counts']['event']} event, {config['counts']['none']} none). "
        f"Stratified grouped {config['folds']}-fold CV, folds `{config['folds_hash']}`.",
        "",
        "## Pooled out-of-fold metrics",
        "",
        "| model | point | precision [95% CI] | recall [95% CI] | F1 | F0.5 | AP | "
        "ROC AUC | accuracy | TP | FP | FN | TN |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for entry in metrics:
        for point in ("primary", "precision_first"):
            if point not in entry:
                continue
            m = entry[point]["pooled"]
            interval = (
                f"[{m['precision_low']:.2f}, {m['precision_high']:.2f}]"
                if m["tp"] + m["fp"]
                else "[—]"
            )
            lines.append(
                f"| {entry['model']} | {point} | {m['precision']:.3f} {interval} | "
                f"{m['recall']:.3f} [{m['recall_low']:.2f}, {m['recall_high']:.2f}] | "
                f"{m['f1']:.3f} | {m['f05']:.3f} | {_fmt(m['pr_auc'])} | "
                f"{_fmt(m['roc_auc'])} | {m['accuracy']:.3f} | {m['tp']} | {m['fp']} | "
                f"{m['fn']} | {m['tn']} |"
            )
    lines += [
        "",
        "## Across folds (mean ± sample std)",
        "",
        "| model | point | precision | recall | F1 | AP | ROC AUC |",
        "|---|---|---|---|---|---|---|",
    ]
    for entry in metrics:
        for point in ("primary", "precision_first"):
            if point not in entry:
                continue
            s = entry[point]["fold_spread"]
            lines.append(
                f"| {entry['model']} | {point} | {_spread(s, 'precision')} | "
                f"{_spread(s, 'recall')} | {_spread(s, 'f1')} | "
                f"{_spread(s, 'pr_auc')} | {_spread(s, 'roc_auc')} |"
            )
    nested = [entry for entry in metrics if "nested_thresholds" in entry]
    if nested:
        lines += ["", "## Nested thresholds (chosen on inner folds)", ""]
        for entry in nested:
            values = ", ".join(
                f"{value:.2f}"
                for _, value in sorted(entry["nested_thresholds"].items())
            )
            lines.append(f"- **{entry['model']}**: {values}")
    for block in deepseek:
        lines += [
            "",
            f"## Against DeepSeek, prompt {block['prompt_version']}",
            "",
            f"{block['rows']} rows ({block['events']} events) from "
            f"{', '.join(f'`{k}`' for k in block['annotation_files'])}; "
            f"{block['duplicate_conflicts']} duplicate-annotation conflicts. "
            "Every model scored on exactly these rows.",
            "",
            "| model | precision | recall | F1 | TP | FP | FN | TN |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name, m in block["metrics"].items():
            lines.append(
                f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | "
                f"{m['f1']:.3f} | {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_error_analysis(
    examples: Sequence[Example], runs: Sequence[ModelRun], path: Path
) -> None:
    """False positives and negatives of the trained models, with context."""
    trained = [run for run in runs if run.model in TRAINED]
    lines = ["# Phase 2 — error analysis (primary operating point)", ""]
    if not trained:
        path.write_text("\n".join(lines) + "No trained models.\n", encoding="utf-8")
        return

    def errors(run: ModelRun, kind: str) -> set[str]:
        want_label = 0 if kind == "FP" else 1
        return {
            e.canonical_id
            for e in examples
            if e.label == want_label and run.primary[e.canonical_id] != e.label
        }

    by_id = {example.canonical_id: example for example in examples}
    for kind in ("FP", "FN"):
        sets = {run.model: errors(run, kind) for run in trained}
        union = set().union(*sets.values())
        shared = set.intersection(*sets.values())
        lines += [
            f"## {'False positives' if kind == 'FP' else 'False negatives'}",
            "",
            "| model | count |",
            "|---|---|",
            *(f"| {model} | {len(ids)} |" for model, ids in sets.items()),
            f"| made by every trained model | {len(shared)} |",
            f"| made by any trained model | {len(union)} |",
            "",
        ]
        breakdown: Counter[str] = Counter()
        sources: Counter[str] = Counter()
        relabelled = 0
        for cid in union:
            example = by_id[cid]
            breakdown[example.reviewed_label] += 1
            sources.update(set(example.source_files))
            original = {label for label in example.original_labels if label}
            relabelled += original != {example.reviewed_label}
        lines += [
            f"By reviewed label: {dict(breakdown.most_common())}. "
            f"By source file: {dict(sources.most_common())}. "
            f"Label changed in review: {relabelled} of {len(union)}.",
            "",
            "| models | reviewed label | original labels | ticker | text |",
            "|---|---|---|---|---|",
        ]
        ordered = sorted(
            union,
            key=lambda cid: (-sum(cid in ids for ids in sets.values()), cid),
        )
        for cid in ordered:
            example = by_id[cid]
            who = ", ".join(model for model, ids in sets.items() if cid in ids)
            text = example.text.replace("|", "/").replace("\n", " ")
            if len(text) > 220:
                text = text[:217] + "..."
            original_labels = ", ".join(str(label) for label in example.original_labels)
            lines.append(
                f"| {who} | {example.reviewed_label} | {original_labels} | "
                f"{example.ticker} | {text} |"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# --- Entry point -----------------------------------------------------------


def token_length_summary(
    texts: Sequence[str], model_names: Sequence[str]
) -> dict[str, dict[str, int]]:
    """Token-count percentiles per tokenizer, to justify ``max_length``."""
    try:
        import transformers
    except ImportError:  # pragma: no cover - optional extras
        return {}
    summary: dict[str, dict[str, int]] = {}
    for name in model_names:
        tokenizer = transformers.AutoTokenizer.from_pretrained(name)
        lengths = sorted(len(tokenizer(text)["input_ids"]) for text in texts)
        summary[name] = {
            "p50": lengths[len(lengths) // 2],
            "p90": lengths[int(0.9 * (len(lengths) - 1))],
            "p99": lengths[int(0.99 * (len(lengths) - 1))],
            "max": lengths[-1],
            "over_128": sum(length > 128 for length in lengths),
        }
    return summary


def _versions() -> dict[str, str]:
    import sklearn

    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
    }
    for name in ("torch", "transformers"):
        try:
            module = __import__(name)
            versions[name] = module.__version__
        except ImportError:  # pragma: no cover - optional extras
            continue
    return versions


def main() -> None:
    """Manual entry point: ``python -m app.models.compare_binary``."""
    # Must be set before torch initialises the MPS allocator. Measured on an
    # 8 GB M1: one FinBERT fit peaks at 5.6 GB with the default (1.4) and 4.4
    # GB at 0.5, at about 30% more time. The default pushed the machine into
    # swap until the run was killed.
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", MPS_LOW_WATERMARK)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--max-folds", type=int, default=DEFAULT_FOLDS)
    parser.add_argument("--min-positives", type=int, default=DEFAULT_MIN_POSITIVES)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODELS,
        default=list(MODELS),
        help="models to (re)run; others are loaded from saved predictions",
    )
    parser.add_argument(
        "--no-nested", action="store_true", help="skip nested thresholds"
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="smoke test: use only the first N rows",
    )
    parser.add_argument(
        "--only-folds",
        nargs="+",
        type=int,
        default=None,
        help="run only these outer folds of the trained models (cached for resume); "
        "no report is written",
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR,
        help="where outer-fold transformer checkpoints are saved",
    )
    args = parser.parse_args()

    examples = load_examples(args.dataset)
    if args.limit:
        examples = examples[: args.limit]
    counts = class_counts(examples)
    print(
        f"examples: {counts['total']} ({counts['event']} event, {counts['none']} none)"
    )

    k = choose_fold_count(
        examples, max_folds=args.max_folds, min_positives=args.min_positives
    )
    folds = grouped_folds(examples, folds=k)
    assignments = fold_assignments(folds)
    digest = folds_hash(assignments)
    leakage = leakage_report(folds)
    print(describe_folds(folds))
    print(
        "leakage: "
        + ", ".join(
            f"{key} {len(value)}"
            for key, value in leakage.items()
            if isinstance(value, list)
        )
    )
    if leakage["group_overlap"] or leakage["text_overlap"] or leakage["ticker_overlap"]:
        raise SystemExit("Leakage check failed; refusing to train.")

    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)
    write_folds(examples, assignments, output / "folds.jsonl")
    (output / "leakage.json").write_text(
        json.dumps(leakage, indent=1) + "\n", encoding="utf-8"
    )

    def transformer_config(model_name: str) -> TrainingConfig:
        return TrainingConfig(
            model_name=model_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            max_length=args.max_length,
            seed=args.seed,
            device=args.device,
            dataset_hash=dataset_hash(args.dataset)[:12],
        )

    config: dict[str, Any] = {
        "dataset": str(args.dataset),
        "dataset_sha256": dataset_hash(args.dataset),
        "limit": args.limit,
        "counts": counts,
        "folds": k,
        "max_folds": args.max_folds,
        "min_positives_per_fold": args.min_positives,
        "folds_hash": digest,
        "primary_threshold": PRIMARY_THRESHOLD,
        "nested": {
            "enabled": not args.no_nested,
            "inner_folds": INNER_FOLDS,
            "inner_min_positives": INNER_MIN_POSITIVES,
            "criterion": "F0.5, ties to the higher threshold",
            "candidates": list(NESTED_THRESHOLDS),
        },
        "class_weights": "inverse frequency, per training fold; no oversampling",
        "tfidf": {
            "ngram_range": [1, 2],
            "min_df": 2,
            "C": 1.0,
            "class_weight": "balanced",
        },
        "transformers": {
            name: asdict(transformer_config(model_id))
            for name, model_id in (("finbert", FINBERT), ("distilbert", DISTILBERT))
        },
        "token_lengths": token_length_summary(
            [example.text for example in examples], (FINBERT, DISTILBERT)
        ),
        "warmup_ratio": DEFAULT_WARMUP_RATIO,
        "mps_low_watermark_ratio": os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"],
        "early_stopping": False,
        "versions": _versions(),
    }
    (output / "config.json").write_text(
        json.dumps(config, indent=1) + "\n", encoding="utf-8"
    )

    runs_dir = output / "runs"
    runs: list[ModelRun] = []
    for model in MODELS:
        path = runs_dir / f"{model}.json"
        if model not in args.models:
            saved = load_run(path, fold_digest=digest)
            if saved is not None:
                runs.append(saved)
            continue
        print(f"--- {model} ---")
        if model == "majority":
            run = run_majority(folds)
        elif model == "rules":
            run = run_fixed("rules", examples, rules_decide)
        elif model == "nli":
            run = run_fixed("nli", examples, nli_decider(device=args.device))
        else:
            if model == "tfidf":
                fit: FitPredict = tfidf_fit_predict
                salt = json.dumps(config["tfidf"])
                checkpoints = None
            else:
                training = transformer_config(
                    FINBERT if model == "finbert" else DISTILBERT
                )
                fit = transformer_fit_predict(training)
                salt = training.to_json()
                checkpoints = args.checkpoints / model
            cache = FitCache(
                fit,
                output / "fits" / model,
                salt=f"{salt}|{digest}|{config['dataset_sha256']}",
            )
            selected = [
                fold
                for fold in folds
                if args.only_folds is None or fold.index in args.only_folds
            ]
            run = run_trained(
                model,
                selected,
                cache,
                nested=not args.no_nested,
                checkpoint_dir=checkpoints,
            )
            print(f"  reused {cache.hits} cached fit(s)")
            if args.only_folds is not None:
                for fold in selected:
                    m = _metrics(fold.validation, run, run.primary)
                    print(
                        f"  fold {fold.index} at 0.5: precision {m.precision:.3f} "
                        f"recall {m.recall:.3f} F1 {m.f1:.3f} AP {m.pr_auc:.3f} "
                        f"ROC AUC {m.roc_auc:.3f}"
                    )
                continue
        save_run(run, path, fold_digest=digest)
        runs.append(run)

    if args.only_folds is not None:
        print("partial run: fits cached, no report written")
        return

    metrics = [model_metrics(run, folds, examples) for run in runs]
    deepseek = deepseek_comparison(examples, runs, args.fixtures)
    (output / "metrics.json").write_text(
        json.dumps({"models": metrics, "deepseek": deepseek}, indent=1) + "\n",
        encoding="utf-8",
    )
    write_predictions(examples, assignments, runs, output / "oof_predictions.jsonl")
    write_report(metrics, deepseek, config, output / "report.md")
    write_error_analysis(examples, runs, output / "error_analysis.md")
    print((output / "report.md").read_text(encoding="utf-8"))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
