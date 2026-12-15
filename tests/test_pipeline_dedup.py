from datetime import date

from app.pipeline.dedup import (
    Flagged,
    Prior,
    group,
    identity,
    possible_repeat,
)


def flagged(pid, event_type, text, score=0.9, issuer=("apple",)):
    return Flagged(pid, event_type, score, text, identity(text, issuer))


def test_identity_keeps_names_and_amounts_drops_generic_and_issuer_words():
    found = identity(
        "On March 3, 2025, Apple Inc. completed the acquisition of Acme Robotics "
        "for $1.2 billion.",
        ["apple"],
    )
    assert {"acme", "robotics", "$1.2billion"} <= found
    assert not {"apple", "march", "inc", "acquisition"} & found


def test_two_officers_in_one_filing_are_two_events():
    a = flagged(
        "a", "management_change", "Jane Doe resigned as Chief Financial Officer."
    )
    b = flagged("b", "management_change", "Richard Roe was appointed General Counsel.")
    assert len(group([a, b])) == 2


def test_cover_page_and_press_release_about_one_deal_are_one_event():
    a = flagged("a", "acquisition", "Apple completed its acquisition of Acme Robotics.")
    b = flagged(
        "b",
        "acquisition",
        "Apple today announced it has closed the purchase of Acme Robotics, "
        "a maker of warehouse automation.",
        score=0.95,
    )
    groups = group([a, b])
    assert len(groups) == 1
    assert groups[0][0].passage_id == "b"  # strongest passage leads


def test_different_types_never_merge():
    a = flagged("a", "acquisition", "Acme Robotics acquisition completed.")
    b = flagged("b", "restructuring", "Acme Robotics restructuring announced.")
    assert len(group([a, b])) == 2


def test_passages_without_names_of_one_type_merge():
    a = flagged("a", "restructuring", "the plan includes a reduction in force.")
    b = flagged("b", "restructuring", "charges of about five hundred are expected.")
    assert len(group([a, b])) == 1


def test_periodic_report_event_links_to_recent_8k_with_shared_identity():
    prior = Prior(
        "e8k", "acquisition", date(2025, 3, 3), frozenset({"acme", "robotics"})
    )
    ident = frozenset({"acme", "robotics", "warehouse"})
    assert (
        possible_repeat("10-Q", "acquisition", date(2025, 5, 1), ident, [prior])
        == "e8k"
    )
    assert (
        possible_repeat("8-K", "acquisition", date(2025, 5, 1), ident, [prior]) is None
    )
    assert (
        possible_repeat("10-Q", "acquisition", date(2025, 12, 1), ident, [prior])
        is None
    )
    assert (
        possible_repeat("10-Q", "divestiture", date(2025, 5, 1), ident, [prior]) is None
    )
    assert (
        possible_repeat(
            "10-Q", "acquisition", date(2025, 5, 1), frozenset({"globex"}), [prior]
        )
        is None
    )
