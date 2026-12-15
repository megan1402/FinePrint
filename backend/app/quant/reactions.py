"""Stock moves after each event, aligned to when the filing became public.

**Timing.** An event becomes public at EDGAR's ``acceptance_datetime``. The
*anchor* is the last regular-session close at or before that instant, the
last price that could not yet reflect the filing (the same rule as
:func:`app.quant.event_study.attach_forward_returns`):

* accepted after the 16:00 New York close (the usual case for 8-Ks): the
  anchor is that day's close, and day 1 is the next session, so the overnight
  reaction is included;
* accepted before or during a session: the anchor is the previous close, and
  day 1 is that same session;
* accepted on a weekend or holiday: the anchor is the last close before it.

A move over ``h`` sessions is ``price[anchor + h] / price[anchor] − 1``, on
the sessions both the stock and the benchmark traded. Prices are **adjusted
closes** (splits and dividends), so an ex-dividend day is not a fall.

**What is reported, and what is not.** The *benchmark-adjusted* move is the
stock's move minus the benchmark's (SPY) over the same sessions. It is not an
*abnormal return* in the event-study sense: that would subtract a
statistically estimated expected return (a market model fitted on a
pre-event window, with the stock's beta). A high-beta stock moves more than
the market on the same news, and this simple difference does not correct
for that. Nor does either number say the filing *caused* the move.

**Known simplification.** The close is taken as 16:00 every session; on the
few half-days (13:00 close) a filing accepted between 13:00 and 16:00 is
anchored one session early.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final
from zoneinfo import ZoneInfo

import pandas as pd

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_CACHE: Final[Path] = ROOT / "data" / "market"
NEW_YORK: Final[ZoneInfo] = ZoneInfo("America/New_York")
SESSION_CLOSE_HOUR: Final[int] = 16
HORIZONS: Final[tuple[int, ...]] = (1, 3, 5, 20)
BENCHMARK: Final[str] = "SPY"
SOURCE: Final[str] = "yfinance (Yahoo Finance), adjusted close"


@dataclass(frozen=True)
class Reaction:
    horizon: int
    anchor_date: date | None
    end_date: date | None
    stock_return: float | None
    benchmark_return: float | None

    @property
    def excess_return(self) -> float | None:
        if self.stock_return is None or self.benchmark_return is None:
            return None
        return self.stock_return - self.benchmark_return


def anchor_position(sessions: Sequence[date], disclosed_at: datetime) -> int | None:
    """Index of the last session whose close is at or before ``disclosed_at``.

    ``sessions`` are trading dates in ascending order. ``None`` when the
    disclosure precedes the first close, or is more than a week after the last
    one (no prices cover it yet).
    """
    if disclosed_at.tzinfo is None:
        raise ValueError("disclosed_at must be timezone-aware")
    local = disclosed_at.astimezone(NEW_YORK)
    found: int | None = None
    for index, day in enumerate(sessions):
        close = datetime(
            day.year, day.month, day.day, SESSION_CLOSE_HOUR, tzinfo=NEW_YORK
        )
        if close <= local:
            found = index
        else:
            break
    if found is None or (local.date() - sessions[found]).days > 7:
        return None
    return found


def reactions(
    disclosed_at: datetime,
    stock: pd.Series,
    benchmark: pd.Series,
    horizons: Sequence[int] = HORIZONS,
) -> list[Reaction]:
    """Moves after ``disclosed_at`` for each horizon.

    ``stock`` and ``benchmark`` are adjusted closes indexed by trading date.
    Only sessions where both have a price are used. A horizon whose end is
    beyond the last price is ``None`` (the window has not finished).
    """
    both = pd.concat({"stock": stock, "bench": benchmark}, axis=1).dropna()
    sessions = [pd.Timestamp(i).date() for i in both.index]
    anchor = anchor_position(sessions, disclosed_at) if sessions else None
    out: list[Reaction] = []
    for h in horizons:
        if anchor is None or anchor + h >= len(sessions):
            out.append(
                Reaction(
                    h,
                    sessions[anchor] if anchor is not None else None,
                    None,
                    None,
                    None,
                )
            )
            continue
        start, end = both.iloc[anchor], both.iloc[anchor + h]
        out.append(
            Reaction(
                horizon=h,
                anchor_date=sessions[anchor],
                end_date=sessions[anchor + h],
                stock_return=float(end["stock"] / start["stock"] - 1),
                benchmark_return=float(end["bench"] / start["bench"] - 1),
            )
        )
    return out


# --- Price cache -------------------------------------------------------------------


def cache_path(ticker: str, cache: Path = DEFAULT_CACHE) -> Path:
    return cache / f"{ticker.upper()}.csv"


def load_cached(
    ticker: str, cache: Path = DEFAULT_CACHE
) -> tuple[pd.Series, str] | None:
    """Adjusted closes and the date they were fetched, if cached."""
    path = cache_path(ticker, cache)
    meta = path.with_suffix(".json")
    if not path.exists() or not meta.exists():
        return None
    frame = pd.read_csv(path, parse_dates=["Date"]).set_index("Date")
    fetched = json.loads(meta.read_text(encoding="utf-8"))["fetched_on"]
    return frame["Adj Close"], str(fetched)


def fetch(
    ticker: str, start: str, cache: Path = DEFAULT_CACHE, *, today: date | None = None
) -> tuple[pd.Series, str]:
    """Adjusted closes from ``start``; refetched at most once a day."""
    today = today or datetime.now(UTC).date()
    cached = load_cached(ticker, cache)
    if cached is not None and cached[1] == today.isoformat():
        return cached
    import yfinance as yf

    data = yf.Ticker(ticker).history(start=start, interval="1d", auto_adjust=False)
    if data is None or data.empty or "Adj Close" not in data.columns:
        raise RuntimeError(f"no adjusted prices for {ticker}")
    frame = pd.DataFrame(
        {
            "Date": [pd.Timestamp(i).date() for i in data.index],
            "Adj Close": data["Adj Close"].to_numpy(),
        }
    )
    cache.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cache_path(ticker, cache), index=False)
    cache_path(ticker, cache).with_suffix(".json").write_text(
        json.dumps({"fetched_on": today.isoformat(), "source": SOURCE, "start": start}),
        encoding="utf-8",
    )
    series = pd.Series(
        frame["Adj Close"].to_numpy(), index=pd.to_datetime(frame["Date"])
    )
    return series, today.isoformat()


def reaction_rows(
    event_id: str,
    disclosed_at: str,
    stock: pd.Series,
    benchmark: pd.Series,
    prices_through: str,
) -> list[dict[str, Any]]:
    """Rows for ``events.db``'s ``reactions`` table."""
    moment = datetime.fromisoformat(disclosed_at.replace("Z", "+00:00"))
    return [
        {
            "event_id": event_id,
            "horizon": r.horizon,
            "anchor_date": r.anchor_date.isoformat() if r.anchor_date else None,
            "end_date": r.end_date.isoformat() if r.end_date else None,
            "stock_return": r.stock_return,
            "benchmark_return": r.benchmark_return,
            "excess_return": r.excess_return,
            "benchmark": BENCHMARK,
            "source": SOURCE,
            "prices_through": prices_through,
        }
        for r in reactions(moment, stock, benchmark)
    ]
