import pytest

from app.pipeline.classify import UNCLASSIFIED, classify, section_item


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("We completed the acquisition of Acme Corp. for $2.1 billion.", "acquisition"),
        (
            "The Board appointed Jane Doe as Chief Financial Officer, effective "
            "March 1, succeeding John Roe, who will retire.",
            "management_change",
        ),
        (
            "The Company approved a restructuring plan that includes a reduction "
            "in force of approximately 1,200 positions.",
            "restructuring",
        ),
        (
            "We completed the sale of our industrial coatings business to "
            "Buyer Holdings for $900 million.",
            "divestiture",
        ),
        (
            "The Company agreed to a settlement of $85 million resolving the "
            "class action.",
            "legal_or_regulatory",
        ),
        (
            "We are raising our full-year revenue outlook to $10.4-10.6 billion "
            "from $10.0-10.4 billion.",
            "guidance_raise",
        ),
        (
            "We are lowering our full-year EPS guidance to $3.10-3.20, down from "
            "$3.40-3.50 previously.",
            "guidance_cut",
        ),
        (
            "Revenue of $5.1 billion exceeded the high end of our guidance range.",
            "earnings_beat",
        ),
    ],
)
def test_rubric_examples_get_their_class(text, expected):
    assert classify(text).event_type == expected


def test_no_cue_means_unclassified_even_with_an_item_hint():
    result = classify(
        "The Company declared a quarterly dividend of $0.25 per share.",
        item_codes=["5.02"],
        section_key="item_5.02",
    )
    assert result.event_type == UNCLASSIFIED
    assert result.hints == ("management_change",)


def test_item_hint_raises_confidence_but_does_not_decide():
    text = "The Board appointed Jane Doe as Chief Financial Officer."
    plain = classify(text)
    hinted = classify(text, item_codes=["5.02"], section_key="item_5.02")
    assert plain.event_type == hinted.event_type == "management_change"
    assert hinted.method == "cues+hint"
    assert {"low": 0, "medium": 1, "high": 2}[hinted.confidence] >= {
        "low": 0,
        "medium": 1,
        "high": 2,
    }[plain.confidence]


def test_weak_cue_needs_the_items_own_section():
    text = "Mr. Smith will serve as Executive Vice President of the Company."
    weak_only = "Executive Vice President of the Company."
    assert classify(weak_only).event_type == UNCLASSIFIED
    assert (
        classify(weak_only, item_codes=["5.02"], section_key="item_5.02").event_type
        == "management_change"
    )
    assert classify(text).event_type == "management_change"


def test_a_hint_cannot_override_contrary_text():
    result = classify(
        "The Company approved a restructuring plan including a reduction in force.",
        item_codes=["5.02"],
        section_key="item_5.02",
    )
    assert result.event_type == "restructuring"


def test_section_item_parses_8k_keys():
    assert section_item("item_5.02") == "5.02"
    assert section_item("item_5_02") == "5.02"
    assert section_item("part_ii_item_1a") is None


def test_decision_to_resign_without_a_role_word_is_management_change():
    text = (
        "On January 22, 2025, Christopher D. Young informed the Company of his "
        "decision to resign from the Company."
    )
    assert classify(text).event_type == "management_change"
