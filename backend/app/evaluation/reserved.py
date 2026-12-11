"""Issuers reserved for the independent test set (roadmap Phase 9).

Reserved on 2026-12-10, **before** any prompt tuning or silver labelling, so
that nothing used to build or tune a model or a prompt has seen them. Two per
under-represented sector, and none in the corpus or in any labelled file when
reserved (checked against ``data/index/filings.db`` and every
``tests/fixtures/*.jsonl``).

Every sampler that builds labelling, silver or training data drops these
issuers. ``tests/test_reserved.py`` checks that no labelled fixture contains
them. **Do not edit this list to make room for training data.** Changing it
breaks the independence of the Phase 9 test set.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Final

import pandas as pd

#: Date the list was fixed.
RESERVED_ON: Final[str] = "2026-12-10"

#: Ticker -> sector.
RESERVED_ISSUERS: Final[dict[str, str]] = {
    "GS": "financials",
    "BAC": "financials",
    "HON": "industrials",
    "RTX": "industrials",
    "COP": "energy",
    "SLB": "energy",
    "PFE": "healthcare",
    "MRK": "healthcare",
    "TMUS": "telecoms",
    "CMCSA": "telecoms",
    "TGT": "retail",
    "COST": "retail",
}


def is_reserved(ticker: object) -> bool:
    """Whether ``ticker`` is a reserved test issuer (case-insensitive)."""
    return isinstance(ticker, str) and ticker.strip().upper() in RESERVED_ISSUERS


def reserved_in(tickers: Iterable[object]) -> list[str]:
    """The reserved tickers among ``tickers``, sorted and de-duplicated."""
    return sorted({str(t).strip().upper() for t in tickers if is_reserved(t)})


def drop_reserved(filings: pd.DataFrame, companies: pd.DataFrame) -> pd.DataFrame:
    """``filings`` without the rows of reserved issuers.

    ``filings`` has a ``cik`` column (as from ``store.get_filings``);
    ``companies`` maps ``cik`` to ``ticker`` (as from ``store.get_companies``).
    A filing whose CIK has no known ticker is kept: it cannot be reserved,
    because the list is by ticker and every reserved issuer is collected with
    its ticker.
    """
    reserved_ciks = {
        str(cik)
        for cik, ticker in zip(companies["cik"], companies["ticker"], strict=True)
        if is_reserved(ticker)
    }
    if not reserved_ciks:
        return filings
    return filings[~filings["cik"].astype(str).isin(reserved_ciks)]
