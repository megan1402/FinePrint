from datetime import date
from pathlib import Path

import pytest

from app.models.candidate import (
    TEST_DIR,
    _cv_estimate,
    decide,
    passage_facts,
    refuse_test_paths,
)


def test_decide_averages_members_then_applies_the_rule():
    assert decide([0.9, 0.3, 0.6], rule_fires=False)["decision"] == 1
    assert decide([0.9, 0.3, 0.1], rule_fires=False)["decision"] == 0
    fired = decide([0.99, 0.98], rule_fires=True)
    assert (fired["decision"], fired["rule_fired"]) == (0, True)
    assert fired["score"] == pytest.approx(0.985)


def test_passage_facts_parses_iso_dates_and_allows_none():
    facts = passage_facts(
        {
            "text": "x",
            "form": "10-Q",
            "filing_date": "2026-08-06",
            "report_date": "2026-06-30",
        }
    )
    assert facts is not None
    assert facts.report_date == date(2026, 6, 30)
    assert passage_facts({"text": "x"}) is None


def test_test_paths_are_refused_outside_phase9(tmp_path):
    held_out = TEST_DIR / "representative_v1.jsonl"
    with pytest.raises(SystemExit, match="Phase 9"):
        refuse_test_paths(held_out, phase9=False)
    refuse_test_paths(held_out, phase9=True)
    refuse_test_paths(tmp_path / "other.jsonl", phase9=False)


def test_test_dir_is_the_project_test_folder():
    assert TEST_DIR.parts[-2:] == ("data", "test")
    assert isinstance(TEST_DIR, Path)


def test_cv_estimate_finds_the_family_containing_the_spec_run():
    stability = {
        "rows": 269,
        "baseline": {"seeds": {"baseline": {}}, "f1_mean": 0.6, "ensemble": {}},
        "e74": {
            "seeds": {"e74_sequential": {}, "e74_sequential@seed1": {}},
            "f1_mean": 0.72,
            "f1_sd": 0.04,
            "ensemble": {"f1": 0.77},
        },
    }
    estimate = _cv_estimate(stability, "e74_sequential")
    assert estimate == {
        "family_f1_mean": 0.72,
        "family_f1_sd": 0.04,
        "ensemble": {"f1": 0.77},
    }
    assert _cv_estimate(stability, "e72_confident_silver") is None
