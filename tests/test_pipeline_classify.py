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


@pytest.mark.parametrize(
    "text",
    [
        "Mr. Hensel decided that he will be stepping down from his role effective "
        "December 31, 2026.",
        "It was agreed that Mukesh Kumar would cease serving in such position.",
        "Ms. McCormick notified Meta that she will resign as a member of the Board.",
        "The Board approved the planned retirement of Trevor F. Lauer.",
        "He submitted his resignation from all of his positions with the Company.",
        "The Board of Directors of Amazon.com, Inc. elected Kevin R. Mandia as a "
        "director of the Company.",
        "The Board elected Dr. Jeremy (Zico) Kolter, Professor, to the Board.",
        "The Board of Directors of NVIDIA Corporation reinstated Jen-Hsun Huang.",
        "Patrick Collison has been elected to the company’s board of directors.",
        "“We are delighted to welcome KC to AMD’s Board of Directors,” said Dr. Su.",
        "Jennifer Biry will assume the role of Chief Financial Officer.",
    ],
)
def test_executive_and_board_changes_seen_in_the_live_feed(text):
    assert classify(text).event_type == "management_change"


@pytest.mark.parametrize(
    "text",
    [
        "The Committee approved equity awards for the Chief Executive Officer.",
        "The Board appointed PricewaterhouseCoopers LLP for fiscal 2027.",
        "The Board elected to delay the grant of the performance option.",
        "“We delivered a strong quarter,” said Tim Cook, Apple’s CEO.",
        "Patrick Conway has served as Chief Executive Officer of Optum since 2025.",
        "Fubo will have a majority appointed by Disney, as well as independent "
        "directors.",
    ],
)
def test_pay_auditors_quotes_and_biographies_are_not_management_changes(text):
    assert classify(text).event_type != "management_change"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "AMD announced that it has entered into a definitive agreement to sell "
            "ZT Systems’ manufacturing business to Sanmina for $3 billion.",
            "divestiture",
        ),
        (
            "Intel strengthened its leadership team with the appointments of Cindy "
            "Stoddard as senior vice president and chief information officer.",
            "management_change",
        ),
        (
            "Intel strengthened its leadership team with the appointments of Alex "
            "Katouzian to lead the Client Computing Group.",
            "management_change",
        ),
        (
            "“We delivered a record quarter with revenue exceeding the high end of "
            "our guidance,” said Dr. Lisa Su.",
            "earnings_beat",
        ),
    ],
)
def test_real_events_inside_earnings_releases_get_a_type(text, expected):
    assert classify(text).event_type == expected
