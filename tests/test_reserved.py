"""The reserved test issuers stay out of every labelled and training file."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from app.evaluation.reserved import (
    RESERVED_ISSUERS,
    drop_reserved,
    is_reserved,
    reserved_in,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_twelve_issuers_two_per_sector():
    assert len(RESERVED_ISSUERS) == 12
    sectors = list(RESERVED_ISSUERS.values())
    assert {sector: sectors.count(sector) for sector in sectors} == {
        "financials": 2,
        "industrials": 2,
        "energy": 2,
        "healthcare": 2,
        "telecoms": 2,
        "retail": 2,
    }


def test_is_reserved_ignores_case_and_rejects_non_strings():
    assert is_reserved("gs")
    assert is_reserved(" COST ")
    assert not is_reserved("AAPL")
    assert not is_reserved(None)
    assert not is_reserved(float("nan"))


def test_reserved_in_lists_each_once():
    assert reserved_in(["AAPL", "gs", "GS", None, "TGT"]) == ["GS", "TGT"]


def test_drop_reserved_removes_reserved_issuers_only():
    companies = pd.DataFrame({"cik": ["0001", "0002"], "ticker": ["AAPL", "GS"]})
    filings = pd.DataFrame({"cik": ["0001", "0002", "0003"], "form": ["10-K"] * 3})

    kept = drop_reserved(filings, companies)

    # 0002 is GS (reserved); 0003 has no ticker and cannot be reserved.
    assert list(kept["cik"]) == ["0001", "0003"]


def test_drop_reserved_without_reserved_issuers_is_unchanged():
    companies = pd.DataFrame({"cik": ["0001"], "ticker": ["AAPL"]})
    filings = pd.DataFrame({"cik": ["0001"], "form": ["10-K"]})

    assert drop_reserved(filings, companies).equals(filings)


def _fixture_tickers() -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for path in sorted(FIXTURES.glob("*.jsonl")):
        tickers: set[str] = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            for key in ("ticker", "tickers"):
                value = payload.get(key)
                if isinstance(value, str):
                    tickers.add(value)
                elif isinstance(value, list):
                    tickers.update(v for v in value if isinstance(v, str))
        found[path.name] = tickers
    return found


def test_no_labelled_fixture_contains_a_reserved_issuer():
    leaks = {
        name: reserved_in(tickers)
        for name, tickers in _fixture_tickers().items()
        if reserved_in(tickers)
    }
    assert leaks == {}
