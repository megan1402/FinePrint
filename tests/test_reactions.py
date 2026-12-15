from datetime import date, datetime

import pandas as pd
import pytest

from app.quant.reactions import NEW_YORK, anchor_position, reactions

# Thu 2025-07-03 (half day, still a session), Fri 07-04 holiday, Mon 07-07 ...
SESSIONS = [
    date(2025, 7, 1),
    date(2025, 7, 2),
    date(2025, 7, 3),
    date(2025, 7, 7),
    date(2025, 7, 8),
]


def ny(*args):
    return datetime(*args, tzinfo=NEW_YORK)


def test_after_close_anchors_on_that_days_close():
    assert SESSIONS[anchor_position(SESSIONS, ny(2025, 7, 2, 17, 30))] == date(
        2025, 7, 2
    )


def test_before_open_and_intraday_anchor_on_the_previous_close():
    assert SESSIONS[anchor_position(SESSIONS, ny(2025, 7, 2, 8, 0))] == date(2025, 7, 1)
    assert SESSIONS[anchor_position(SESSIONS, ny(2025, 7, 2, 11, 0))] == date(
        2025, 7, 1
    )


def test_exactly_at_the_close_counts_as_after():
    assert SESSIONS[anchor_position(SESSIONS, ny(2025, 7, 2, 16, 0))] == date(
        2025, 7, 2
    )


def test_holiday_and_weekend_anchor_on_the_last_close_before():
    assert SESSIONS[anchor_position(SESSIONS, ny(2025, 7, 4, 10, 0))] == date(
        2025, 7, 3
    )
    assert SESSIONS[anchor_position(SESSIONS, ny(2025, 7, 6, 10, 0))] == date(
        2025, 7, 3
    )


def test_utc_timestamps_are_converted_with_daylight_saving():
    # 20:30 UTC in July is 16:30 New York (EDT): after the close.
    utc = datetime.fromisoformat("2025-07-02T20:30:00+00:00")
    assert SESSIONS[anchor_position(SESSIONS, utc)] == date(2025, 7, 2)
    # 20:30 UTC in January is 15:30 New York (EST): before the close.
    winter = [date(2025, 1, 13), date(2025, 1, 14)]
    assert (
        anchor_position(winter, datetime.fromisoformat("2025-01-14T20:30:00+00:00"))
        == 0
    )


def test_no_anchor_before_history_or_long_after_it():
    assert anchor_position(SESSIONS, ny(2025, 6, 30, 17, 0)) is None
    assert anchor_position(SESSIONS, ny(2025, 8, 30, 17, 0)) is None


def test_naive_timestamp_is_refused():
    with pytest.raises(ValueError):
        anchor_position(SESSIONS, datetime(2025, 7, 2, 17))


def series(values, days=SESSIONS):
    return pd.Series(values, index=pd.to_datetime(days))


def test_moves_count_sessions_and_subtract_the_benchmark():
    stock = series([100.0, 100.0, 110.0, 99.0, 121.0])
    bench = series([50.0, 50.0, 51.0, 51.0, 52.0])
    found = {
        r.horizon: r for r in reactions(ny(2025, 7, 2, 17), stock, bench, (1, 2, 5))
    }
    one = found[1]
    assert (one.anchor_date, one.end_date) == (date(2025, 7, 2), date(2025, 7, 3))
    assert one.stock_return == pytest.approx(0.10)
    assert one.benchmark_return == pytest.approx(0.02)
    assert one.excess_return == pytest.approx(0.08)
    assert found[2].end_date == date(2025, 7, 7)  # skips the holiday
    assert found[5].stock_return is None  # window not finished


def test_sessions_missing_from_either_series_are_skipped():
    stock = series([100.0, 100.0, 110.0, 120.0, 121.0])
    bench = series([50.0, 50.0, None, 51.0, 52.0])
    first = reactions(ny(2025, 7, 2, 17), stock, bench, (1,))[0]
    assert first.end_date == date(2025, 7, 7)
    assert first.stock_return == pytest.approx(0.20)


def test_adjusted_prices_mean_a_dividend_is_not_a_fall():
    # Adjusted closes already scale history down by the dividend; the series
    # is flat through the ex-date, so the move is zero.
    stock = series([99.0, 99.0, 99.0, 99.0, 99.0])
    bench = series([50.0] * 5)
    assert reactions(ny(2025, 7, 2, 17), stock, bench, (1,))[0].stock_return == 0
