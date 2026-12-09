"""Tests for the Phase 2 training modules.

No model download, no torch: the transformer trainer is exercised only through
its pure helpers. The TF-IDF baseline and the metrics are real, because they are
cheap and their arithmetic is what the comparison rests on.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.models import crossval, dataset, metrics, tfidf
from app.models.dataset import EVENT, NON_EVENT, Example


def example(
    text: str,
    label: int,
    *,
    group: str = "g1",
    canonical_id: str | None = None,
) -> Example:
    return Example(
        canonical_id=canonical_id or text[:8],
        text=text,
        label=label,
        group=group,
        ticker=None,
    )


# --- Dataset ---------------------------------------------------------------


def write_dataset(path: Path, *rows: dict[str, object]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_load_examples_maps_events_to_one(tmp_path: Path):
    path = write_dataset(
        tmp_path / "dataset.jsonl",
        {
            "canonical_id": "a",
            "text": "We completed the acquisition.",
            "label": "acquisition",
            "source_files": ["x"],
            "source_ids": ["1"],
            "ticker": "AMD",
        },
    )

    examples = dataset.load_examples(path)

    assert examples[0].label == EVENT


def test_load_examples_maps_none_to_zero(tmp_path: Path):
    path = write_dataset(
        tmp_path / "dataset.jsonl",
        {
            "canonical_id": "a",
            "text": "Ordinary results.",
            "label": "none",
            "source_files": ["x"],
            "source_ids": ["1"],
            "ticker": None,
        },
    )

    assert dataset.load_examples(path)[0].label == NON_EVENT


def test_load_examples_drops_skip(tmp_path: Path):
    path = write_dataset(
        tmp_path / "dataset.jsonl",
        {
            "canonical_id": "a",
            "text": "Ambiguous.",
            "label": "skip",
            "source_files": ["x"],
            "source_ids": ["1"],
            "ticker": None,
        },
    )

    assert dataset.load_examples(path) == []


def test_load_examples_raises_when_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="make consolidate"):
        dataset.load_examples(tmp_path / "nope.jsonl")


def test_class_counts():
    examples = [
        example("a", EVENT),
        example("b", NON_EVENT),
        example("c", NON_EVENT),
    ]

    assert dataset.class_counts(examples) == {"total": 3, "event": 1, "none": 2}


# --- Cross-validation ------------------------------------------------------


def make_examples(
    groups: int, per_group: int, positives_per_group: int
) -> list[Example]:
    examples: list[Example] = []
    for group in range(groups):
        for index in range(per_group):
            label = EVENT if index < positives_per_group else NON_EVENT
            examples.append(example(f"text {group} {index}", label, group=f"g{group}"))
    return examples


def test_folds_cover_every_example_exactly_once():
    examples = make_examples(10, 4, 1)

    folds = crossval.grouped_folds(examples, folds=5)

    seen = [item.canonical_id for fold in folds for item in fold.validation]
    assert sorted(seen) == sorted(item.canonical_id for item in examples)


def test_folds_do_not_split_a_group():
    examples = make_examples(10, 4, 1)

    folds = crossval.grouped_folds(examples, folds=5)

    for fold in folds:
        validation_groups = {item.group for item in fold.validation}
        train_groups = {item.group for item in fold.train}
        assert validation_groups.isdisjoint(train_groups)


def test_folds_are_roughly_balanced_in_size():
    examples = make_examples(20, 5, 1)

    folds = crossval.grouped_folds(examples, folds=5)

    sizes = [len(fold.validation) for fold in folds]
    assert max(sizes) - min(sizes) <= 5


def test_folds_are_roughly_balanced_in_positives():
    examples = make_examples(20, 5, 1)

    folds = crossval.grouped_folds(examples, folds=5)

    positives = [fold.positives_in_validation for fold in folds]
    assert max(positives) - min(positives) <= 2


def test_folds_are_reproducible():
    examples = make_examples(20, 5, 1)

    first = crossval.grouped_folds(examples, folds=5)
    second = crossval.grouped_folds(examples, folds=5)

    assert [f.validation for f in first] == [f.validation for f in second]


def test_folds_reject_too_few_groups():
    examples = make_examples(2, 3, 1)

    with pytest.raises(ValueError, match="at least 5 groups"):
        crossval.grouped_folds(examples, folds=5)


def test_folds_reject_a_single_fold():
    with pytest.raises(ValueError, match="at least 2"):
        crossval.grouped_folds(make_examples(5, 2, 1), folds=1)


def test_describe_folds_lists_every_fold():
    folds = crossval.grouped_folds(make_examples(10, 4, 1), folds=5)

    text = crossval.describe_folds(folds)

    assert text.count("\n") == 5


# --- Metrics ---------------------------------------------------------------


def test_evaluate_counts_the_confusion_matrix():
    labels = [1, 1, 0, 0]
    probabilities = [0.9, 0.2, 0.8, 0.1]

    result = metrics.evaluate(labels, probabilities, threshold=0.5)

    assert (result.tp, result.fp, result.fn, result.tn) == (1, 1, 1, 1)


def test_evaluate_computes_precision_and_recall():
    labels = [1, 1, 0, 0]
    probabilities = [0.9, 0.2, 0.8, 0.1]

    result = metrics.evaluate(labels, probabilities, threshold=0.5)

    assert result.precision == pytest.approx(0.5)
    assert result.recall == pytest.approx(0.5)
    assert result.specificity == pytest.approx(0.5)


def test_evaluate_reports_zero_not_nan_for_an_empty_class():
    labels = [0, 0]
    probabilities = [0.1, 0.2]

    result = metrics.evaluate(labels, probabilities)

    assert result.recall == 0.0
    assert result.pr_auc == 0.0


def test_evaluate_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="differ in length"):
        metrics.evaluate([1, 0], [0.5])


def test_evaluate_rejects_an_empty_set():
    with pytest.raises(ValueError, match="empty"):
        metrics.evaluate([], [])


def test_threshold_changes_the_prediction():
    labels = [1, 0]
    probabilities = [0.6, 0.4]

    low = metrics.evaluate(labels, probabilities, threshold=0.3)
    high = metrics.evaluate(labels, probabilities, threshold=0.7)

    assert low.predicted == 2
    assert high.predicted == 0


def test_sweep_returns_one_result_per_threshold():
    results = metrics.sweep_thresholds([1, 0], [0.6, 0.4], thresholds=[0.3, 0.5, 0.7])

    assert len(results) == 3


def test_best_threshold_maximises_f1():
    labels = [1, 1, 0, 0]
    probabilities = [0.9, 0.6, 0.4, 0.1]

    best = metrics.best_threshold(labels, probabilities, metric="f1")

    assert best.f1 == pytest.approx(1.0)


def test_best_threshold_rejects_an_unknown_metric():
    with pytest.raises(ValueError, match="Unknown metric"):
        metrics.best_threshold([1, 0], [0.6, 0.4], metric="nonsense")


def test_confusion_matrix_shape():
    matrix = metrics.confusion([1, 0], [0.9, 0.1])

    assert matrix.shape == (2, 2)


def test_summarise_folds_reports_mean_and_std():
    results = [
        metrics.evaluate([1, 0], [0.9, 0.1]),
        metrics.evaluate([1, 0], [0.9, 0.1]),
    ]

    summary = metrics.summarise_folds(results, metric="f1")

    assert summary.mean == pytest.approx(1.0)
    assert summary.std == pytest.approx(0.0)


def test_summarise_folds_std_is_zero_for_one_fold():
    summary = metrics.summarise_folds(
        [metrics.evaluate([1, 0], [0.9, 0.1])], metric="f1"
    )

    assert summary.std == 0.0


def test_summarise_folds_rejects_an_empty_list():
    with pytest.raises(ValueError, match="No fold results"):
        metrics.summarise_folds([])


def test_macro_f1_penalises_predicting_only_none():
    labels = [1, 1, 0, 0]
    probabilities = [0.1, 0.1, 0.1, 0.1]

    assert metrics.macro_f1(labels, probabilities) < 0.5


# --- TF-IDF baseline -------------------------------------------------------


def training_set() -> list[Example]:
    return [
        example("We completed the acquisition of Acme Corp.", EVENT, group="a"),
        example("We acquired Beta Systems in March 2026.", EVENT, group="b"),
        example("The company completed the purchase of Gamma.", EVENT, group="c"),
        example("Our revenue grew twelve percent this quarter.", NON_EVENT, group="d"),
        example("Operating expenses were flat year over year.", NON_EVENT, group="e"),
        example("The board declared a quarterly dividend.", NON_EVENT, group="f"),
    ]


def test_tfidf_fits_and_predicts():
    model = tfidf.TfidfBaseline.fit(training_set())

    predictions = model.predict(["We completed the acquisition of Delta."])

    assert predictions[0] == EVENT


def test_tfidf_predicts_none_for_an_ordinary_sentence():
    model = tfidf.TfidfBaseline.fit(training_set())

    predictions = model.predict(["Revenue was flat this quarter."])

    assert predictions[0] == NON_EVENT


def test_tfidf_probabilities_are_in_range():
    model = tfidf.TfidfBaseline.fit(training_set())

    probabilities = model.predict_proba(["We acquired Delta."])

    assert 0.0 <= probabilities[0] <= 1.0


def test_tfidf_rejects_an_empty_set():
    with pytest.raises(ValueError, match="empty"):
        tfidf.TfidfBaseline.fit([])


def test_tfidf_rejects_a_single_class():
    with pytest.raises(ValueError, match="both classes"):
        tfidf.TfidfBaseline.fit([example("a", EVENT), example("b", EVENT)])


def test_tfidf_is_deterministic():
    first = tfidf.TfidfBaseline.fit(training_set()).predict_proba(
        ["We acquired Delta."]
    )
    second = tfidf.TfidfBaseline.fit(training_set()).predict_proba(
        ["We acquired Delta."]
    )

    assert np.allclose(first, second)


# --- Training helpers ------------------------------------------------------


def test_class_weights_are_inverse_frequency():
    from app.models.train import class_weights

    weights = class_weights([0, 0, 0, 1])

    assert weights[0] == pytest.approx(4 / (2 * 3))
    assert weights[1] == pytest.approx(4 / (2 * 1))


def test_class_weights_reject_an_empty_set():
    from app.models.train import class_weights

    with pytest.raises(ValueError, match="empty"):
        class_weights([])


def test_training_config_serialises():
    from app.models.train import TrainingConfig

    config = TrainingConfig(model_name="distilbert/distilbert-base-uncased")

    payload = json.loads(config.to_json())

    assert payload["model_name"] == "distilbert/distilbert-base-uncased"
    assert payload["epochs"] == 3
    assert payload["weight_decay"] == 0.01
    assert "patience" not in payload
