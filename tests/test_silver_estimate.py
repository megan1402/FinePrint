"""Silver labelling cost estimate, from measured usage (no API)."""

import pytest

from app.annotation.silver_estimate import cost, measured

USAGE = [
    {
        "prompt_cache_hit_tokens": 3000,
        "prompt_cache_miss_tokens": 500,
        "completion_tokens": 200,
    },
    {
        "prompt_cache_hit_tokens": 3000,
        "prompt_cache_miss_tokens": 700,
        "completion_tokens": 400,
    },
]


def test_measured_averages_per_call_and_counts_retries():
    base = measured(USAGE, rows=1)

    assert base.calls_per_row == 2
    assert base.miss_tokens == 600
    assert base.output_tokens == 300


def test_cost_scales_with_rows_and_doubles_at_peak():
    base = measured(USAGE, rows=2)
    prices = {"input_price": 1.0, "cached_input_price": 0.1, "output_price": 2.0}

    one = cost(base, rows=1, extra_chars_per_row=0, **prices)
    assert one == pytest.approx((3000 * 0.1 + 600 * 1.0 + 300 * 2.0) / 1e6)
    assert cost(base, rows=10, extra_chars_per_row=0, **prices) == pytest.approx(
        10 * one
    )
    assert cost(
        base, rows=1, extra_chars_per_row=0, peak_multiplier=2, **prices
    ) == pytest.approx(2 * one)


def test_longer_pool_prompts_cost_more_uncached_input():
    base = measured(USAGE, rows=2)
    prices = {"input_price": 1.0, "cached_input_price": 0.0, "output_price": 0.0}

    assert cost(base, rows=1, extra_chars_per_row=350, **prices) > cost(
        base, rows=1, extra_chars_per_row=0, **prices
    )
