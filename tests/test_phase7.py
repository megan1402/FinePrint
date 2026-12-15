import json
from datetime import date

import pytest

from app.models.crossval import Fold
from app.models.dataset import Example
from app.models.gold_corrections import (
    apply_corrections,
    approved,
    corrections_hash,
    load_corrections,
)
from app.models.phase7 import (
    ProbedFit,
    Spec,
    before_period,
    best_of,
    date_relation,
    facts_for,
    historical_override,
    metadata_prefix,
    prefix_for,
    probe_facts,
    probe_summary,
    probe_variants,
    spec_of,
    temporal_errors,
    training_rows,
    with_metadata,
)
from app.models.rubric_review import FilingFacts

TENQ = FilingFacts(
    form="10-Q", filing_date=date(2026, 8, 6), report_date=date(2026, 6, 30)
)


def ex(cid: str, label: int = 0, text: str = "", source: str = "human") -> Example:
    return Example(
        canonical_id=cid,
        text=text or f"row {cid}",
        label=label,
        group=f"g{cid}",
        ticker="T",
        reviewed_label="acquisition" if label else "none",
        section_key="item_2",
        label_source=source,
    )


def test_metadata_prefix_carries_the_prompt_facts_and_marks_unknowns():
    assert (
        metadata_prefix(TENQ, "item_2")
        == "10-Q filed 2026-08-06 period 2026-06-30 item_2 | "
    )
    assert (
        metadata_prefix(None, None) == "unknown filed unknown period unknown unknown | "
    )


def test_with_metadata_prefixes_text_and_keeps_ids():
    rows = with_metadata([ex("a", text="We acquired X.")], {"a": TENQ})
    assert rows[0].canonical_id == "a"
    assert rows[0].text.endswith("| We acquired X.")


def test_facts_for_takes_the_first_indexed_accession():
    index = {"acc-2": TENQ}
    assert facts_for({"a": {"acc-3", "acc-2"}, "b": "acc-9"}, index) == {
        "a": TENQ,
        "b": None,
    }


def test_before_period_uses_the_covered_quarter():
    assert before_period("In July 2025, we completed the acquisition of Hess.", TENQ)
    assert not before_period("On May 2, 2026, we completed the acquisition.", TENQ)
    assert before_period("We completed the acquisition.", TENQ) is None
    assert before_period("In July 2025 we did it.", None) is None


def test_probe_facts_place_the_date_inside_then_three_years_before():
    current, past = probe_facts("10-Q", date(2025, 7, 31))
    assert before_period("In July 2025, X.", current) is False
    assert before_period("In July 2025, X.", past) is True
    eightk, _ = probe_facts("8-K", date(2025, 7, 31))
    assert eightk.report_date == date(2025, 7, 31)


def test_probe_variants_only_for_dated_rows():
    rows = [ex("a", text="In July 2025, we closed it."), ex("b", text="No date here.")]
    variants = probe_variants(rows, {"a": TENQ})
    assert set(variants) == {"a"}
    assert [v.canonical_id for v in variants["a"]] == ["a#in", "a#past"]
    assert all(v.text.endswith("In July 2025, we closed it.") for v in variants["a"])


def test_training_rows_weights_gold_and_filters_unconfident_silver():
    fold = Fold(
        index=0,
        train=[ex("g1", 1), ex("s1", source="teacher:x"), ex("s2", source="teacher:x")],
        validation=[ex("v")],
    )
    rows = training_rows(fold, Spec(gold_weight=3, confident_silver=True), {"s2"})
    assert [e.canonical_id for e in rows] == ["g1", "g1", "g1", "s1"]
    assert len(training_rows(fold, Spec(), {"s2"})) == 3


def test_probed_fit_scores_variants_only_for_outer_folds():
    outer = [Fold(index=0, train=[ex("t")], validation=[ex("v")])]
    variants = {"v": [ex("v#in"), ex("v#past")], "t": [ex("t#in")]}
    seen: list[list[str]] = []

    def fit(train_rows, score_rows, *, checkpoint=None):
        seen.append([e.canonical_id for e in score_rows])
        return [0.1 * (i + 1) for i in range(len(score_rows))]

    probed = ProbedFit(fit, variants, outer)
    assert probed([ex("t")], [ex("v")]) == [0.1]
    assert probed.scores == {"v#in": 0.2, "v#past": pytest.approx(0.3)}
    assert probed([ex("v")], [ex("t")]) == [0.1]  # an inner fit: no variants
    assert seen[1] == ["t"]


def test_temporal_errors_counts_false_alarms_on_old_events():
    rows = [
        ex("old", 0, "In July 2025, we closed it."),
        ex("new", 0, "On May 2, 2026, we closed it."),
        ex("ev", 1, "On May 2, 2026, we closed it."),
    ]
    facts = dict.fromkeys(("old", "new", "ev"), TENQ)
    out = temporal_errors(rows, {"old": 1, "new": 1, "ev": 1}, facts)
    assert out == {
        "fp": 2,
        "fp_before_period": 1,
        "none_before_period": 1,
        "tn_before_period": 0,
    }


def test_probe_summary_reports_in_period_minus_past():
    rows = [ex("a", 1), ex("b", 0)]
    scores = {"a#in": 0.9, "a#past": 0.2, "b#in": 0.4, "b#past": 0.6}
    summary = probe_summary(rows, scores)
    assert summary["all"]["mean_difference"] == pytest.approx(0.25)
    assert summary["all"]["event_in_period_none_past"] == 1
    assert summary["gold_none"]["share_in_higher"] == 0.0


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def correction(cid, old, new, status):
    return {
        "canonical_id": cid,
        "original_label": old,
        "proposed_label": new,
        "status": status,
    }


def test_only_approved_label_changes_apply(tmp_path):
    path = tmp_path / "c.jsonl"
    write(
        path,
        [
            correction("a", "none", "acquisition", "approved"),
            correction("b", "acquisition", "none", "proposed"),
            correction("c", "none", "none", "approved"),
        ],
    )
    changes = approved(load_corrections(path))
    assert set(changes) == {"a"}
    rows = apply_corrections([ex("a", 0), ex("b", 1)], changes)
    assert (rows[0].label, rows[0].reviewed_label, rows[0].label_source) == (
        1,
        "acquisition",
        "human:corrected",
    )
    assert rows[1].label == 1
    assert corrections_hash({}) == "none"
    assert len(corrections_hash(changes)) == 16


def test_correction_must_match_the_current_label(tmp_path):
    path = tmp_path / "c.jsonl"
    write(path, [correction("a", "acquisition", "none", "approved")])
    with pytest.raises(ValueError, match="expects"):
        apply_corrections([ex("a", 0)], approved(load_corrections(path)))


def test_missing_corrections_file_means_no_changes(tmp_path):
    assert load_corrections(tmp_path / "absent.jsonl") == []


def test_date_relation_classifies_against_the_covered_period():
    assert date_relation("In July 2025, we closed it.", TENQ) == "before period"
    assert date_relation("On May 2, 2026, we closed it.", TENQ) == "in period"
    assert date_relation("In July 2025 and on May 2, 2026.", TENQ) == "partly before"
    assert date_relation("We closed it.", TENQ) == "no date"
    assert date_relation("In July 2025.", None) == "no filing facts"


def test_prefix_for_appends_the_relation_only_when_asked():
    text = "In July 2025, we closed it."
    assert prefix_for(TENQ, "item_2", text, relation=False) == metadata_prefix(
        TENQ, "item_2"
    )
    assert prefix_for(TENQ, "item_2", text, relation=True).endswith(
        "| dates before period | "
    )


def test_probe_variants_flip_the_relation():
    rows = [ex("a", text="In July 2025, we closed it.")]
    current, past = probe_variants(rows, {"a": TENQ}, relation=True)["a"]
    assert "dates in period" in current.text
    assert "dates before period" in past.text


def finished(directory, name, f1, spec):
    (directory / name).mkdir(parents=True)
    summary = {
        "spec": spec,
        "metrics": {"primary": {"pooled": {"f1": f1}}},
    }
    (directory / name / "metrics.json").write_text(json.dumps(summary))


def test_best_of_picks_highest_f1_and_breaks_ties_to_the_first(tmp_path):
    from dataclasses import asdict

    spec = asdict(Spec(metadata=True))
    finished(tmp_path, "a", 0.62, spec)
    finished(tmp_path, "b", 0.65, spec)
    finished(tmp_path, "c", 0.65, spec)
    assert best_of(tmp_path, ["a", "b", "c", "missing"]) == "b"


def test_spec_of_prefers_the_finished_run_then_the_preset(tmp_path):
    from dataclasses import asdict

    finished(tmp_path, "custom", 0.6, asdict(Spec(metadata=True, gold_weight=3)))
    assert spec_of(tmp_path, "custom").gold_weight == 3
    assert spec_of(tmp_path, "e71_metadata") == Spec(metadata=True)
    with pytest.raises(SystemExit):
        spec_of(tmp_path, "nope")


def test_historical_override_forces_none_only_on_old_dates():
    rows = [
        {"canonical_id": "old", "decision": 1, "score": 0.9},
        {"canonical_id": "new", "decision": 1, "score": 0.8},
        {"canonical_id": "nofacts", "decision": 1, "score": 0.7},
    ]
    texts = {
        "old": "In July 2025, we closed it.",
        "new": "On May 2, 2026, we closed it.",
        "nofacts": "In July 2025, we closed it.",
    }
    facts = {"old": TENQ, "new": TENQ, "nofacts": None}
    assert historical_override(rows, texts, facts) == [(0, 0.0), (1, 0.8), (1, 0.7)]


def test_pooled_f1_prefers_the_rule_when_present():
    from app.models.phase7 import pooled_f1

    summary = {
        "spec": {"threshold_cv": False},
        "metrics": {"primary": {"pooled": {"f1": 0.6}}},
    }
    assert pooled_f1(summary) == 0.6
    summary["rule"] = {"pooled": {"f1": 0.7}}
    assert pooled_f1(summary) == 0.7


def test_expected_calibration_error_is_zero_when_calibrated():
    import numpy as np

    from app.models.phase7_calibration import expected_calibration_error

    labels = np.array([0, 0, 1, 1])
    assert expected_calibration_error(labels, np.array([0.0, 0.0, 1.0, 1.0])) == 0.0
    assert expected_calibration_error(labels, np.array([1.0, 1.0, 1.0, 1.0])) == 0.5


def test_calibrators_use_only_the_given_training_scores():
    import numpy as np

    from app.models.phase7_calibration import calibrators

    labels = np.array([0] * 8 + [1] * 2)
    scores = np.array([0.6] * 8 + [0.95, 0.97])  # over-confident negatives
    methods = calibrators(labels, scores)
    outer = np.array([0.6, 0.96])
    for decide in methods.values():
        assert list(decide(outer)) == [False, True]


def test_no_training_refuses_to_fit():
    from app.models.phase7_calibration import NoTraining

    with pytest.raises(RuntimeError, match="never trains"):
        NoTraining()([], [])
