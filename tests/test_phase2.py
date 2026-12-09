"""Phase 2 protocol: grouping, folds, leakage, metrics, baselines, nesting.

Offline: no model downloads. Trained models are replaced by fakes that record
which rows they were fitted on.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from app.models import baselines, compare_binary, crossval, dataset, metrics
from app.models.dataset import EVENT, NON_EVENT, Example


def example(
    cid: str, label: int, group: str, *, ticker: str | None = None, text: str = ""
) -> Example:
    return Example(
        canonical_id=cid,
        text=text or f"distinct passage {cid}",
        label=label,
        group=group,
        ticker=ticker,
        reviewed_label="acquisition" if label else "none",
        source_files=("holdout_test",),
        source_ids=(cid,),
    )


def corpus(groups: int = 12, per_group: int = 6) -> list[Example]:
    rows: list[Example] = []
    for g in range(groups):
        for i in range(per_group):
            rows.append(
                example(
                    f"g{g}r{i}", EVENT if i < 2 else NON_EVENT, f"g{g}", ticker=f"T{g}"
                )
            )
    return rows


def row(cid: str, text: str, label: str, **extra: object) -> dict[str, object]:
    return {
        "canonical_id": cid,
        "text": text,
        "label": label,
        "source_files": ["events_gold"],
        "source_ids": [cid],
        "ticker": None,
    } | extra


# --- Dataset provenance ----------------------------------------------------


def test_untickered_gold_rows_join_their_issuer_group(tmp_path: Path):
    path = tmp_path / "dataset.jsonl"
    rows = [
        row("a", "Gold passage about revenue growth.", "none"),
        row("b", "Another gold passage on margins entirely.", "acquisition"),
        row(
            "c",
            "An NVDA holdout passage with other words.",
            "none",
            source_files=["holdout_test"],
            ticker="NVDA",
        ),
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    examples = dataset.load_examples(path)

    assert {e.ticker for e in examples} == {"NVDA"}
    assert len({e.group for e in examples}) == 1


def test_untickered_rows_of_an_unknown_file_share_one_group(tmp_path: Path):
    path = tmp_path / "dataset.jsonl"
    rows = [
        row("a", "First unrelated sentence here.", "none", source_files=["mystery"]),
        row("b", "Second wholly different words.", "none", source_files=["mystery"]),
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    examples = dataset.load_examples(path)

    assert len({e.group for e in examples}) == 1
    assert examples[0].ticker == "source:mystery"


def test_original_labels_and_section_survive_loading(tmp_path: Path):
    path = tmp_path / "dataset.jsonl"
    payload = row(
        "a",
        "We completed the acquisition of Acme.",
        "acquisition",
        source_files=["events_precision", "holdout_test"],
        source_ids=["ev1", "ev2"],
        ticker="X",
        original_labels=["none", "acquisition"],
        section_keys=[None, "part_i_item_2"],
    )
    path.write_text(json.dumps(payload) + "\n")

    (loaded,) = dataset.load_examples(path)

    assert loaded.reviewed_label == "acquisition"
    assert loaded.original_labels == ("none", "acquisition")
    assert loaded.section_key == "part_i_item_2"


# --- Folds -----------------------------------------------------------------


def test_folds_are_stratified_by_positives():
    folds = crossval.grouped_folds(corpus(), folds=4)

    positives = [fold.positives_in_validation for fold in folds]
    assert max(positives) - min(positives) <= 2


def test_fold_count_is_reduced_when_positives_are_scarce():
    rows = corpus(groups=6, per_group=4)  # 12 positives in 6 groups

    assert crossval.choose_fold_count(rows, max_folds=5, min_positives=4) == 3


def test_fold_count_raises_when_impossible():
    rows = corpus(groups=4, per_group=4)

    with pytest.raises(ValueError, match="No fold count"):
        crossval.choose_fold_count(rows, max_folds=3, min_positives=50)


def test_fold_assignments_cover_each_row_once():
    rows = corpus()
    assignments = crossval.fold_assignments(crossval.grouped_folds(rows, folds=4))

    assert sorted(assignments) == sorted(e.canonical_id for e in rows)


def test_leakage_report_is_clean_for_grouped_folds():
    report = crossval.leakage_report(crossval.grouped_folds(corpus(), folds=4))

    assert report["group_overlap"] == []
    assert report["ticker_overlap"] == []
    assert report["text_overlap"] == []
    assert report["similar_pairs"] == []


def test_leakage_report_flags_shared_issuer_and_paraphrase():
    shared = "we completed the acquisition of acme corporation in march"
    train = [example("t", EVENT, "g1", ticker="X", text=shared)]
    validation = [example("v", EVENT, "g2", ticker="X", text=shared + " 2025")]
    fold = crossval.Fold(index=0, train=train, validation=validation)

    report = crossval.leakage_report([fold])

    assert report["ticker_overlap"] == ["v"]
    assert report["similar_pairs"] != []


# --- Metrics ---------------------------------------------------------------


def test_evaluate_reports_roc_auc_and_f05():
    result = metrics.evaluate([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])

    assert result.roc_auc == pytest.approx(0.75)
    # precision 0.5, recall 0.5 -> F0.5 0.5
    assert result.f05 == pytest.approx(0.5)


def test_fbeta_weights_precision():
    assert metrics.fbeta(1.0, 0.5, beta=0.5) > metrics.fbeta(0.5, 1.0, beta=0.5)


def test_evaluate_uses_explicit_predictions():
    result = metrics.evaluate([0, 1], [0.9, 0.1], predictions=[0, 1])

    assert (result.tp, result.fp) == (1, 0)


# --- Baselines -------------------------------------------------------------


def test_majority_scores_are_the_training_rate():
    train = [
        example("a", 1, "g"),
        example("b", 0, "g"),
        example("c", 0, "g"),
        example("d", 0, "g"),
    ]

    assert baselines.majority_scores(train, 2) == [0.25, 0.25]


def test_rule_score_fires_on_a_completed_acquisition():
    assert (
        baselines.rule_score(
            "On March 3, 2025, we completed the acquisition of Acme Corp."
        )
        > 0
    )


def test_rule_score_is_zero_for_ordinary_text():
    assert (
        baselines.rule_score("Revenue increased due to higher data center demand.")
        == 0.0
    )


def test_nli_binary_uses_argmax_including_none():
    assert baselines.nli_binary({"none": 0.6, "acquisition": 0.4}) == (
        0,
        pytest.approx(0.4),
    )
    assert (
        baselines.nli_binary({"none": 0.2, "acquisition": 0.5, "divestiture": 0.3})[0]
        == 1
    )


def test_load_deepseek_maps_by_source_file_and_id(tmp_path: Path):
    annotation = {
        "passage_id": "ev0001",
        "prompt_version": "v2",
        "annotation": {"event_type": "acquisition"},
    }
    (tmp_path / "llm_test.jsonl").write_text(json.dumps(annotation) + "\n")
    rows = [example("ev0001", EVENT, "g")]

    (prediction,) = baselines.load_deepseek(tmp_path, rows)

    assert prediction.canonical_id == "ev0001"
    assert prediction.prediction == EVENT


# --- Nested protocol -------------------------------------------------------


class RecordingModel:
    """A fake fit/predict that remembers every row it was fitted on."""

    def __init__(self) -> None:
        self.fitted_on: list[set[str]] = []
        self.checkpoints: list[Path | None] = []

    def __call__(
        self,
        train: Sequence[Example],
        score: Sequence[Example],
        *,
        checkpoint: Path | None = None,
    ) -> list[float]:
        self.fitted_on.append({e.canonical_id for e in train})
        self.checkpoints.append(checkpoint)
        if checkpoint is not None:
            checkpoint.mkdir(parents=True)
        return [0.9 if e.label == EVENT else 0.2 for e in score]


def test_outer_validation_rows_never_reach_training_or_threshold_choice():
    rows = corpus()
    folds = crossval.grouped_folds(rows, folds=4)
    model = RecordingModel()

    compare_binary.run_trained("fake", folds, model, log=lambda _: None)

    # Calls come in blocks: one outer fit, then the inner fits, per fold.
    calls = iter(model.fitted_on)
    for fold in folds:
        held_out = {e.canonical_id for e in fold.validation}
        outer_fit = next(calls)
        assert outer_fit.isdisjoint(held_out)
        inner = crossval.choose_fold_count(
            fold.train,
            max_folds=compare_binary.INNER_FOLDS,
            min_positives=compare_binary.INNER_MIN_POSITIVES,
        )
        for _ in range(inner):  # pragma: no branch
            assert next(calls).isdisjoint(held_out)


def test_run_trained_produces_one_prediction_per_row():
    rows = corpus()
    folds = crossval.grouped_folds(rows, folds=4)

    run = compare_binary.run_trained(
        "fake", folds, RecordingModel(), log=lambda _: None
    )

    assert set(run.scores) == {e.canonical_id for e in rows}
    assert set(run.nested) == set(run.primary)
    assert all(0.1 <= t <= 0.95 for t in run.nested_thresholds.values())


def test_saved_run_is_rejected_on_different_folds(tmp_path: Path):
    run = compare_binary.ModelRun(model="m", scores={"a": 0.5}, primary={"a": 1})
    path = tmp_path / "m.json"
    compare_binary.save_run(run, path, fold_digest="abc")

    assert compare_binary.load_run(path, fold_digest="abc") == run
    assert compare_binary.load_run(path, fold_digest="other") is None


def test_deepseek_comparison_uses_only_annotated_rows(tmp_path: Path):
    rows = [
        example("ev1", EVENT, "g1"),
        example("ev2", NON_EVENT, "g2"),
        example("x", NON_EVENT, "g3"),
    ]
    annotations = [
        {
            "passage_id": "ev1",
            "prompt_version": "v2",
            "annotation": {"event_type": "acquisition"},
        },
        {
            "passage_id": "ev2",
            "prompt_version": "v2",
            "annotation": {"event_type": "acquisition"},
        },
    ]
    rows = [Example(**{**r.__dict__, "source_ids": (r.canonical_id,)}) for r in rows]
    (tmp_path / "llm_test.jsonl").write_text(
        "\n".join(json.dumps(a) for a in annotations)
    )
    run = compare_binary.ModelRun(
        model="m",
        scores={"ev1": 0.9, "ev2": 0.1, "x": 0.9},
        primary={"ev1": 1, "ev2": 0, "x": 1},
    )

    (block,) = compare_binary.deepseek_comparison(rows, [run], tmp_path)

    assert block["rows"] == 2
    assert block["metrics"]["deepseek"]["fp"] == 1
    assert block["metrics"]["m"]["fp"] == 0


def test_fit_cache_reuses_a_finished_fit(tmp_path: Path):
    rows = corpus()
    model = RecordingModel()
    cache = compare_binary.FitCache(model, tmp_path, salt="cfg")

    first = cache(rows[:40], rows[40:])
    second = cache(rows[:40], rows[40:])

    assert first == second
    assert len(model.fitted_on) == 1
    assert cache.hits == 1


def test_fit_cache_refits_when_the_data_or_config_changes(tmp_path: Path):
    rows = corpus()
    model = RecordingModel()
    compare_binary.FitCache(model, tmp_path, salt="cfg")(rows[:40], rows[40:])

    compare_binary.FitCache(model, tmp_path, salt="cfg")(rows[:39], rows[40:])
    compare_binary.FitCache(model, tmp_path, salt="other")(rows[:40], rows[40:])

    assert len(model.fitted_on) == 3


def test_fit_cache_refits_when_the_checkpoint_is_missing(tmp_path: Path):
    rows = corpus()
    model = RecordingModel()
    cache = compare_binary.FitCache(model, tmp_path / "fits", salt="cfg")
    checkpoint = tmp_path / "ckpt" / "fold0"
    cache(rows[:40], rows[40:], checkpoint=checkpoint)
    checkpoint.rmdir()

    cache(rows[:40], rows[40:], checkpoint=checkpoint)

    assert len(model.fitted_on) == 2


def test_resumed_run_matches_an_uninterrupted_one(tmp_path: Path):
    rows = corpus()
    folds = crossval.grouped_folds(rows, folds=4)
    model = RecordingModel()
    cache = compare_binary.FitCache(model, tmp_path, salt="cfg")

    # "Interrupted" after two folds, then the whole run again.
    compare_binary.run_trained("m", folds[:2], cache, log=lambda _: None)
    fits_before = len(model.fitted_on)
    resumed = compare_binary.run_trained("m", folds, cache, log=lambda _: None)
    fresh = compare_binary.run_trained("m", folds, RecordingModel(), log=lambda _: None)

    assert resumed.scores == fresh.scores
    assert resumed.nested_thresholds == fresh.nested_thresholds
    assert len(model.fitted_on) - fits_before < fits_before * 2  # folds 2-3 only


def test_only_outer_fits_get_a_checkpoint(tmp_path: Path):
    folds = crossval.grouped_folds(corpus(), folds=4)
    model = RecordingModel()

    compare_binary.run_trained(
        "m", folds[:1], model, log=lambda _: None, checkpoint_dir=tmp_path
    )

    assert model.checkpoints[0] == tmp_path / "fold0"
    assert all(path is None for path in model.checkpoints[1:])
