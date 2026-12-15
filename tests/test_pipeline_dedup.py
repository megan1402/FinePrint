from datetime import date

from app.pipeline.classify import UNCLASSIFIED
from app.pipeline.dedup import (
    Flagged,
    Prior,
    group,
    group_type,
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


def test_biography_and_salary_paragraphs_join_the_appointment():
    appointment = flagged(
        "a",
        "management_change",
        "The Board appointed Kevan Parekh as Chief Financial Officer, succeeding "
        "Luca Maestri.",
    )
    no_names = flagged(
        "b", "management_change", "As part of the previously announced transition plan"
    )
    biography = flagged(
        "c",
        "management_change",
        "Prior to joining, Mr. Parekh held roles at Thomson Reuters and General Motors.",
    )
    salary = flagged(
        "d", UNCLASSIFIED, "Mr. Parekh's annual salary was increased to $1 million."
    )
    groups = group([appointment, no_names, biography, salary])
    assert len(groups) == 1
    assert group_type(groups[0]) == "management_change"
    assert groups[0][-1].passage_id == "d"  # unclassified passages last


def test_unclassified_passages_of_one_press_release_merge():
    a = Flagged(
        "a",
        UNCLASSIFIED,
        0.9,
        "Tim Cook said record quarter.",
        frozenset({"tim", "cook"}),
        "ex99.htm",
    )
    b = Flagged(
        "b",
        UNCLASSIFIED,
        0.8,
        "Kevan Parekh said margins.",
        frozenset({"kevan", "parekh"}),
        "ex99.htm",
    )
    c = Flagged(
        "c", UNCLASSIFIED, 0.8, "Other text.", frozenset({"globex"}), "main.htm"
    )
    assert len(group([a, b, c])) == 2


def test_an_unclassified_bridge_never_merges_two_types():
    deal = flagged("a", "acquisition", "Completed the acquisition of Acme Robotics.")
    cuts = flagged("b", "restructuring", "Restructuring at Globex Systems announced.")
    bridge = flagged("c", UNCLASSIFIED, "Acme Robotics and Globex Systems update.")
    groups = group([deal, cuts, bridge])
    assert len(groups) == 2
    assert {group_type(g) for g in groups} == {"acquisition", "restructuring"}
