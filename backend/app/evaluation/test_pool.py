"""Sample the blind final-test pool from the reserved test issuers only.

The Phase 9 gate compares the local student with DeepSeek on rows neither has
been tuned on. Those rows come from the 12 reserved issuers
(``app.evaluation.reserved``), which no sampler, teacher run or training set
has touched. This module only **samples**: it writes passages with no label,
for blind human labelling later. It makes no API call.

Coverage. The gold development set holds almost only acquisitions, legal and
restructuring events. The test pool targets all nine event classes with one
or more strata each (8-K item codes and keyword patterns):

==================  ===================================================
event class         strata
==================  ===================================================
acquisition         8k_acquisition_or_disposal, 8k_material_agreement,
                    kw_acquisition
divestiture         8k_acquisition_or_disposal, kw_acquisition
management_change   8k_officer_change, kw_management
restructuring       8k_exit_costs, kw_restructuring
legal_or_regulatory kw_legal
guidance_raise      kw_guidance
guidance_cut        kw_guidance_cut, kw_guidance
earnings_beat       8k_results, kw_earnings
earnings_miss       8k_results, kw_earnings
==================  ===================================================

Strata raise the chance of each class; whether a class is covered is known
only after labelling, and the summary says how many candidates each stratum
had. Passages whose content hash matches any gold or silver row are excluded.

Two disjoint files, as ``docs/test-set-strategy.md`` requires: a
**representative** sample (random passages only) and an enriched
**challenge** sample (targeted strata; the quota rounding remainder, a few
passages, is random). Their metrics are never combined.

Run ``python -m app.evaluation.test_pool``; writes
``data/test/representative_v1.jsonl`` and ``data/test/challenge_v1.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any, Final

from app.evaluation.reserved import is_reserved
from app.evaluation.silver_pool import (
    KEYWORD_STRATA,
    PoolPassage,
    gold_exclusions,
    summarise,
)

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR: Final[Path] = ROOT / "data" / "test"
DEFAULT_DATASET: Final[Path] = ROOT / "data" / "consolidated" / "dataset.jsonl"
DEFAULT_SILVER: Final[Path] = ROOT / "data" / "silver" / "pool_v1.jsonl"
DEFAULT_SEED: Final[int] = 20261213
#: Sizes from docs/test-set-strategy.md: a representative sample (random
#: passages; production precision and recall) and an enriched challenge
#: sample (targeted strata; rare classes). Their metrics are never combined.
REPRESENTATIVE_TOTAL: Final[int] = 300
CHALLENGE_TOTAL: Final[int] = 150

_8K: Final[frozenset[str]] = frozenset({"8-K"})

#: The silver strata plus four aimed at classes the silver pool rarely found.
TEST_KEYWORD_STRATA: Final[tuple[tuple[str, re.Pattern[str], frozenset[str]], ...]] = (
    *KEYWORD_STRATA,
    (
        "kw_guidance_cut",
        re.compile(
            r"\b(lower(?:s|ed|ing)?|cut(?:s|ting)?|reduc(?:es|ed|ing)|"
            r"withdr(?:aws|ew|awn))\b[^.]{0,80}\b(outlook|guidance|forecast)\b",
            re.IGNORECASE,
        ),
        _8K,
    ),
    (
        "kw_earnings",
        re.compile(
            r"\b(exceed(?:s|ed)?|beat|surpass(?:es|ed)?|fell short|below|"
            r"missed|ahead of|above)\b[^.]{0,60}\b(expectations|consensus|"
            r"estimates?)\b",
            re.IGNORECASE,
        ),
        _8K,
    ),
    (
        "kw_management",
        re.compile(
            r"\b(appoint(?:s|ed|ment)|named|elected|resign(?:s|ed|ation)|"
            r"retire(?:s|d|ment)|step(?:s|ped)? down|succeed(?:s|ed))\b"
            r"[^.]{0,80}\b(chief|officer|CEO|CFO|president|director|chair)",
            re.IGNORECASE,
        ),
        _8K,
    ),
    (
        "kw_acquisition",
        re.compile(
            r"\b(completed|announced|entered into|agreed to)\b[^.]{0,60}"
            r"\b(acquisition|merger|sale|divestiture|spin-?off)\b",
            re.IGNORECASE,
        ),
        _8K,
    ),
)

#: Share of the targeted quota per stratum. Every class has at least one.
TEST_WEIGHTS: Final[dict[str, float]] = {
    "8k_acquisition_or_disposal": 0.08,
    "8k_material_agreement": 0.04,
    "kw_acquisition": 0.08,
    "8k_officer_change": 0.07,
    "kw_management": 0.06,
    "8k_exit_costs": 0.06,
    "kw_restructuring": 0.07,
    "kw_legal": 0.12,
    "kw_guidance": 0.10,
    "kw_guidance_cut": 0.10,
    "8k_results": 0.08,
    "kw_earnings": 0.10,
    "8k_other_news": 0.04,
}

#: Event class -> the strata aimed at it (the table in the module docstring).
CLASS_STRATA: Final[dict[str, tuple[str, ...]]] = {
    "acquisition": (
        "8k_acquisition_or_disposal",
        "8k_material_agreement",
        "kw_acquisition",
    ),
    "divestiture": ("8k_acquisition_or_disposal", "kw_acquisition"),
    "management_change": ("8k_officer_change", "kw_management"),
    "restructuring": ("8k_exit_costs", "kw_restructuring"),
    "legal_or_regulatory": ("kw_legal",),
    "guidance_raise": ("kw_guidance",),
    "guidance_cut": ("kw_guidance_cut", "kw_guidance"),
    "earnings_beat": ("8k_results", "kw_earnings"),
    "earnings_miss": ("8k_results", "kw_earnings"),
}


def check_pool(pool: Sequence[PoolPassage], excluded_ids: set[str]) -> list[str]:
    """Problems that would make the pool unusable as a blind test set."""
    problems = [
        f"{p.id}: issuer {p.ticker} is not reserved"
        for p in pool
        if not is_reserved(p.ticker)
    ]
    problems += [
        f"{p.id}: also a gold or silver row" for p in pool if p.id in excluded_ids
    ]
    return problems


def silver_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        json.loads(line)["id"]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def main() -> None:
    import os
    from concurrent.futures import ProcessPoolExecutor

    from app.evaluation.silver_pool import (
        document_refs,
        pool_from_candidates,
        read_candidates,
    )

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--representative", type=int, default=REPRESENTATIVE_TOTAL)
    parser.add_argument("--challenge", type=int, default=CHALLENGE_TOTAL)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2)
    )
    args = parser.parse_args()

    gold_ids, _ = gold_exclusions(DEFAULT_DATASET)
    excluded = gold_ids | silver_ids(DEFAULT_SILVER)
    refs = document_refs(set(), reserved_only=True)
    if not refs:
        raise SystemExit(
            "No reserved-issuer documents on disk: run `make collect-reserved`."
        )
    print(f"{len(refs)} reserved-issuer documents to read with {args.workers} workers")
    reader = partial(read_candidates, keyword_strata=TEST_KEYWORD_STRATA)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        found = list(executor.map(reader, refs, chunksize=8))

    # Representative first: random passages only, so it describes the corpus.
    representative, available = pool_from_candidates(
        found,
        total=args.representative,
        random_share=1.0,
        seed=args.seed,
        excluded_ids=excluded,
        sectors={},
        weights=TEST_WEIGHTS,
    )
    # The challenge sample never reuses a representative passage.
    challenge, _ = pool_from_candidates(
        found,
        total=args.challenge,
        random_share=0.0,
        seed=args.seed + 1,
        excluded_ids=excluded | {p.id for p in representative},
        sectors={},
        weights=TEST_WEIGHTS,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, pool, total in (
        ("representative_v1", representative, args.representative),
        ("challenge_v1", challenge, args.challenge),
    ):
        problems = check_pool(pool, excluded)
        if problems:
            raise SystemExit(f"{name} rejected:\n" + "\n".join(problems[:20]))
        path = args.output_dir / f"{name}.jsonl"
        path.write_text(
            "".join(json.dumps(asdict(p), ensure_ascii=False) + "\n" for p in pool),
            encoding="utf-8",
        )
        summary: dict[str, Any] = summarise(pool, available, total)
        summary |= {
            "seed": args.seed,
            "documents_read": len(refs),
            "excluded_gold_or_silver_ids": len(excluded),
            "labelled": False,
        }
        path.with_suffix(".summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(name, json.dumps(summary, indent=2))
    print(f"wrote {args.output_dir}")


if __name__ == "__main__":
    main()
