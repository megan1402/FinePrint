from app.models.student_errors import analyse, binary, cause


def test_cause_prefers_shared_teacher_errors_then_data_then_method():
    common = {"train_counts": {"acquisition": 50, "legal_or_regulatory": 2}}
    assert (
        cause(gold_label="acquisition", predicted=1, text="x", teacher=None, **common)
        is None
    )
    assert (
        cause(gold_label="acquisition", predicted=0, text="x", teacher="none", **common)
        == "teacher_also_missed"
    )
    assert (
        cause(
            gold_label="legal_or_regulatory",
            predicted=0,
            text="x",
            teacher="legal_or_regulatory",
            **common,
        )
        == "rare_class"
    )
    assert (
        cause(
            gold_label="acquisition",
            predicted=0,
            text="w " * 300,
            teacher="acquisition",
            **common,
        )
        == "truncated"
    )
    assert (
        cause(
            gold_label="acquisition",
            predicted=0,
            text="short",
            teacher="acquisition",
            **common,
        )
        == "model_miss"
    )


def test_cause_for_false_positives():
    common = {"gold_label": "none", "predicted": 1, "train_counts": {}}
    assert cause(text="x", teacher="acquisition", **common) == "teacher_also_flags"
    assert (
        cause(text="We may acquire businesses.", teacher="none", **common)
        == "hedged_or_historical"
    )
    assert (
        cause(text="The acquisition note.", teacher="none", **common)
        == "event_vocabulary"
    )
    assert cause(text="Revenue rose.", teacher="none", **common) == "model_false_alarm"


def test_teacher_rows_skip_self_and_training_checks():
    assert (
        cause(
            gold_label="legal_or_regulatory",
            predicted=0,
            text="x",
            teacher=None,
            train_counts=None,
        )
        == "model_miss"
    )


def test_binary_metrics():
    assert binary([1, 1, 0, 0], [1, 0, 1, 0]) == {
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "tp": 1,
        "fp": 1,
        "fn": 1,
        "tn": 1,
    }


def test_analyse_compares_students_and_teacher_on_the_same_rows():
    rows = [
        {"canonical_id": "a", "reviewed_label": "acquisition", "text": "Bought Acme."},
        {"canonical_id": "b", "reviewed_label": "none", "text": "Revenue rose."},
    ]
    predictions = {
        "tfidf/gold": {"a": 0, "b": 1},
        "deepseek-flash": {"a": 1, "b": 0},
    }

    lines, records = analyse(rows, predictions, {"a": "acquisition", "b": "none"}, {})

    assert {(r["model"], r["kind"]) for r in records} == {
        ("tfidf/gold", "FN"),
        ("tfidf/gold", "FP"),
    }
    assert "| deepseek-flash | 1.000 | 1.000 | 1.000 | 1 | 0 | 0 | 1 |" in lines
