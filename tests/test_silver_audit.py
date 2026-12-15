from app.annotation.silver_audit import (
    agreement_by,
    build_report,
    direction,
    noise_estimate,
)


def test_direction_names_each_kind_of_disagreement():
    assert direction("acquisition", "acquisition") == "agree"
    assert direction("acquisition", "none") == "first_over_calls"
    assert direction("none", "restructuring") == "first_misses"
    assert direction("acquisition", "divestiture") == "class_confusion"
    assert direction("skip", "none") == "skip"


def test_agreement_by_counts_only_audited_passages():
    first = {"a": "none", "b": "none", "c": "acquisition"}
    second = {"a": "none", "c": "none"}

    assert agreement_by(first, first, second) == {
        "acquisition": (0, 1),
        "none": (1, 1),
    }


def test_noise_estimate_uses_only_the_random_sample():
    first = {f"r{i}": "none" for i in range(10)} | {"x": "acquisition"}
    first |= {f"u{i}": "none" for i in range(100)}
    second = {f"r{i}": "none" for i in range(10)} | {"r0": "acquisition", "x": "none"}
    reasons = {f"r{i}": "random" for i in range(10)} | {"x": "rare:acquisition"}

    result = noise_estimate(first, second, reasons)

    assert result["random_flash_none"] == 10
    assert result["random_none_but_second_event"] == 1
    assert result["unaudited_none_rows"] == 100
    assert result["expected_hidden_events"] == 10.0


def test_build_report_lists_disagreements_with_both_reasons():
    pool = [
        {
            "id": p,
            "text": f"text {p}",
            "ticker": "JNJ",
            "form": "8-K",
            "filing_date": "2024-01-02",
            "stratum": "random",
        }
        for p in ("a", "b")
    ]

    def ann(pid: str, label: str, review: bool = False) -> dict:
        return {
            "passage_id": pid,
            "annotation": {
                "event_type": label,
                "reason": f"{label} because",
                "requires_review": review,
                "tags": [],
            },
        }

    lines, records = build_report(
        pool,
        [ann("a", "acquisition", review=True), ann("b", "none")],
        [ann("a", "none"), ann("b", "none")],
        {"a": "rare:acquisition", "b": "random"},
    )

    assert [r["id"] for r in records] == ["a"]
    assert records[0]["direction"] == "first_over_calls"
    assert records[0]["v4_pro_reason"] == "none because"
    assert records[0]["flash_requires_review"] is True
    assert any(line.startswith("## Disagreements (1)") for line in lines)
