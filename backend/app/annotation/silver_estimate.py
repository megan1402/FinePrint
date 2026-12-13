"""Cost estimate for teacher-labelling the silver pool. No API calls.

Grounded in measurement rather than guesses: the per-call token usage that
``deepseek-flash`` actually recorded on the gold set (cache hits, misses,
output and retries) is scaled by how long the pool's prompts are compared with
the gold prompts. Only the passage-specific part of a prompt scales; the
rubric prefix is the same for both and is cached after the first call.

Run ``python -m app.annotation.silver_estimate``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_POOL: Final[Path] = ROOT / "data" / "silver" / "pool_v1.jsonl"

#: Characters per token, for scaling the passage-specific part of a prompt.
CHARS_PER_TOKEN: Final[float] = 3.5


@dataclass(frozen=True)
class Measured:
    """Per-row averages from a recorded run."""

    rows: int
    calls_per_row: float
    hit_tokens: float
    miss_tokens: float
    output_tokens: float


def measured(usage: Sequence[dict[str, Any]], rows: int) -> Measured:
    """Average token use per row, retries included."""
    calls = len(usage)
    return Measured(
        rows=rows,
        calls_per_row=calls / rows,
        hit_tokens=sum(u.get("prompt_cache_hit_tokens", 0) for u in usage) / calls,
        miss_tokens=sum(u.get("prompt_cache_miss_tokens", 0) for u in usage) / calls,
        output_tokens=sum(u.get("completion_tokens", 0) for u in usage) / calls,
    )


def cost(
    base: Measured,
    *,
    rows: int,
    extra_chars_per_row: float,
    input_price: float,
    cached_input_price: float,
    output_price: float,
    peak_multiplier: float = 1.0,
) -> float:
    """USD for ``rows`` passages. ``extra_chars_per_row`` is how much longer
    (positive) or shorter the pool's passage-specific prompt text is; that part
    is never cached."""
    miss = max(base.miss_tokens + extra_chars_per_row / CHARS_PER_TOKEN, 0.0)
    per_call = (
        base.hit_tokens * cached_input_price
        + miss * input_price
        + base.output_tokens * output_price
    ) / 1e6
    return per_call * base.calls_per_row * rows * peak_multiplier


def main() -> None:
    from app.annotation.gold_eval import (
        FIXTURES,
        annotation_path,
        build_gold_prompts,
        source_snippets,
    )
    from app.annotation.prompt import build_prompt
    from app.annotation.silver_label import pool_inputs
    from app.models.rubric_review import load_filing_facts, load_rows

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--input-price", type=float, required=True)
    parser.add_argument("--cached-input-price", type=float, required=True)
    parser.add_argument("--output-price", type=float, required=True)
    parser.add_argument("--rows", type=int, nargs="*", default=[1000, 5000])
    args = parser.parse_args()

    usage_path = annotation_path(args.model).with_suffix(".usage.jsonl")
    usage = [
        json.loads(line)
        for line in usage_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    gold_rows = load_rows()
    base = measured(usage, rows=len(gold_rows))

    gold_prompts = build_gold_prompts(
        gold_rows, source_snippets(FIXTURES), load_filing_facts()
    )
    gold_chars = sum(len(p.prompt.text) for p in gold_prompts) / len(gold_prompts)

    pool = [
        json.loads(line)
        for line in args.pool.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pool_chars = sum(
        len(build_prompt(snippet, filing=filing).text)
        for snippet, filing in pool_inputs(pool)
    ) / len(pool)
    extra = pool_chars - gold_chars

    print(f"measured on {base.rows} gold rows ({args.model}):")
    print(
        f"  calls per row {base.calls_per_row:.2f}; per call: cached "
        f"{base.hit_tokens:.0f}, uncached {base.miss_tokens:.0f}, "
        f"output {base.output_tokens:.0f} tokens"
    )
    print(
        f"prompt length: gold {gold_chars:.0f} chars, pool {pool_chars:.0f} chars "
        f"({len(pool)} passages)"
    )
    prices = {
        "input_price": args.input_price,
        "cached_input_price": args.cached_input_price,
        "output_price": args.output_price,
    }
    for rows in args.rows:
        off = cost(base, rows=rows, extra_chars_per_row=extra, **prices)
        peak = cost(
            base, rows=rows, extra_chars_per_row=extra, peak_multiplier=2, **prices
        )
        print(f"  {rows:>6} passages: off-peak ${off:.2f}, peak ${peak:.2f}")


if __name__ == "__main__":
    main()
