"""Companies the public site covers.

``sp500.csv`` is a snapshot of the S&P 500 constituents (ticker, name, GICS
sector, CIK) taken from Wikipedia's "List of S&P 500 companies" on 2026-12-17.
Tickers use EDGAR's spelling (``BRK-B``, not ``BRK.B``). Refresh the file by
hand when the index changes; nothing here touches the network.

Two tiers:

* :data:`CORE` — the launch companies, processed with every form (8-K, 10-Q,
  10-K) since January 2025.
* the rest of the S&P 500 — 8-Ks only, over a rolling recent window.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Final

SP500_CSV: Final[Path] = Path(__file__).with_name("sp500.csv")

CORE: Final[tuple[str, ...]] = (
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "TSLA",
    "AVGO",
    "AMD",
    "INTC",
    "QCOM",
    "JPM",
    "WFC",
    "JNJ",
    "LLY",
    "UNH",
    "XOM",
    "CVX",
    "WMT",
    "DIS",
)


@dataclass(frozen=True)
class Company:
    ticker: str
    name: str
    sector: str
    cik: str


def sp500(path: Path = SP500_CSV) -> list[Company]:
    """The S&P 500 snapshot, sorted by ticker."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [Company(**row) for row in csv.DictReader(handle)]
    return sorted(rows, key=lambda c: c.ticker)


def by_ticker(path: Path = SP500_CSV) -> dict[str, Company]:
    return {c.ticker: c for c in sp500(path)}


def broad_tickers(path: Path = SP500_CSV) -> list[str]:
    """S&P 500 tickers outside :data:`CORE` (the 8-K-only tier)."""
    return [c.ticker for c in sp500(path) if c.ticker not in CORE]


def main() -> None:
    """Print tickers for shell use: ``python -m app.ingestion.universe [core|broad|all]``."""
    import sys

    tier = sys.argv[1] if len(sys.argv) > 1 else "all"
    tickers = {
        "core": list(CORE),
        "broad": broad_tickers(),
        "all": [c.ticker for c in sp500()],
    }[tier]
    print(" ".join(tickers))


if __name__ == "__main__":
    main()
