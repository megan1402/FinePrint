"""Issuers added for silver-label expansion (Phase 6 preparation, 2026-12-11).

The original corpus is 41 large caps, tilted to technology, with 8-Ks for only
10 of them. These issuers widen it across sectors so the teacher sees varied
event language. None is a reserved test issuer; a test enforces that.
"""

from __future__ import annotations

from typing import Final

ADDED_ON: Final[str] = "2026-12-11"

#: ``ticker -> sector``.
EXPANSION_ISSUERS: Final[dict[str, str]] = {
    # Financials
    "MS": "financials",
    "C": "financials",
    "WFC": "financials",
    "SCHW": "financials",
    "AXP": "financials",
    "BLK": "financials",
    "USB": "financials",
    "PNC": "financials",
    "MET": "financials",
    "AIG": "financials",
    # Health care
    "ABBV": "health_care",
    "LLY": "health_care",
    "BMY": "health_care",
    "AMGN": "health_care",
    "GILD": "health_care",
    "UNH": "health_care",
    "CVS": "health_care",
    "MDT": "health_care",
    "ABT": "health_care",
    "BIIB": "health_care",
    # Industrials
    "UPS": "industrials",
    "FDX": "industrials",
    "LMT": "industrials",
    "GD": "industrials",
    "DE": "industrials",
    "MMM": "industrials",
    "EMR": "industrials",
    "NOC": "industrials",
    "CSX": "industrials",
    "UNP": "industrials",
    # Energy
    "OXY": "energy",
    "EOG": "energy",
    "PSX": "energy",
    "MPC": "energy",
    "HAL": "energy",
    "DVN": "energy",
    # Consumer discretionary
    "SBUX": "consumer_discretionary",
    "LOW": "consumer_discretionary",
    "TJX": "consumer_discretionary",
    "BKNG": "consumer_discretionary",
    "MAR": "consumer_discretionary",
    "EBAY": "consumer_discretionary",
    # Consumer staples
    "MDLZ": "consumer_staples",
    "CL": "consumer_staples",
    "KHC": "consumer_staples",
    "GIS": "consumer_staples",
    "KR": "consumer_staples",
    "MO": "consumer_staples",
    # Materials
    "DOW": "materials",
    "DD": "materials",
    "FCX": "materials",
    "NEM": "materials",
    "LIN": "materials",
    # Utilities
    "NEE": "utilities",
    "DUK": "utilities",
    "SO": "utilities",
    "D": "utilities",
    "EXC": "utilities",
    # Real estate
    "AMT": "real_estate",
    "PLD": "real_estate",
    "SPG": "real_estate",
    # Communication services
    "CHTR": "communication",
    "EA": "communication",
    "WBD": "communication",
}


#: The original 41 issuers, by sector, for diversity reporting.
CORE_ISSUERS: Final[dict[str, str]] = {
    **dict.fromkeys(
        [
            "AAPL",
            "ADBE",
            "AMAT",
            "AMD",
            "AVGO",
            "CRM",
            "CSCO",
            "IBM",
            "INTC",
            "KLAC",
            "LRCX",
            "MSFT",
            "MU",
            "NVDA",
            "ORCL",
            "QCOM",
            "TXN",
        ],
        "technology",
    ),
    **dict.fromkeys(["GOOGL", "META", "NFLX", "DIS", "T", "VZ"], "communication"),
    **dict.fromkeys(
        ["AMZN", "F", "GM", "HD", "MCD", "NKE", "TSLA"], "consumer_discretionary"
    ),
    **dict.fromkeys(["KO", "PEP", "PG", "WMT"], "consumer_staples"),
    **dict.fromkeys(["BA", "CAT", "GE"], "industrials"),
    **dict.fromkeys(["CVX", "XOM"], "energy"),
    "JNJ": "health_care",
    "JPM": "financials",
}

#: Every corpus issuer's sector.
ALL_SECTORS: Final[dict[str, str]] = {**CORE_ISSUERS, **EXPANSION_ISSUERS}
