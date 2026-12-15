import pytest

from app.evaluation.silver_pool import ITEM_STRATA, PoolPassage, quotas
from app.evaluation.test_pool import (
    CLASS_STRATA,
    TEST_KEYWORD_STRATA,
    TEST_WEIGHTS,
    check_pool,
)
from app.extraction.events import EVENT_TYPES

PATTERNS = {name: pattern for name, pattern, _ in TEST_KEYWORD_STRATA}


def passage(pid: str, ticker: str) -> PoolPassage:
    return PoolPassage(
        id=pid,
        text="t",
        context=None,
        ticker=ticker,
        sector=None,
        accession_number="a",
        form="8-K",
        filing_date="2024-01-01",
        report_date=None,
        items=None,
        section_key="s",
        stratum="random",
    )


def test_every_event_class_has_a_weighted_stratum():
    assert set(CLASS_STRATA) == set(EVENT_TYPES)
    known = set(ITEM_STRATA.values()) | set(PATTERNS)
    for event, strata in CLASS_STRATA.items():
        assert strata, event
        assert set(strata) <= known, event
        assert any(TEST_WEIGHTS.get(s, 0) > 0 for s in strata), event


def test_weights_leave_room_for_the_random_share():
    assert sum(TEST_WEIGHTS.values()) == pytest.approx(1.0)
    plan = quotas(300, 0.3, TEST_WEIGHTS)
    assert sum(plan.values()) == 300
    assert plan["random"] >= 90


@pytest.mark.parametrize(
    ("stratum", "text"),
    [
        ("kw_guidance_cut", "The Company lowered its full-year outlook."),
        ("kw_earnings", "Adjusted EPS exceeded consensus estimates."),
        ("kw_earnings", "Revenue fell short of analyst expectations."),
        ("kw_management", "The Board appointed Jane Doe as Chief Financial Officer."),
        ("kw_acquisition", "We completed the previously announced acquisition."),
    ],
)
def test_new_keyword_strata_match_their_events(stratum: str, text: str):
    assert PATTERNS[stratum].search(text)


def test_check_pool_rejects_unreserved_issuers_and_known_rows():
    good = passage("x", "GS")

    assert check_pool([good], set()) == []
    assert check_pool([passage("y", "AAPL")], set())
    assert check_pool([good], {"x"})
