"""Targeted gold review before choosing the teacher (Phase 5).

Builds a review queue, in the ``review_dataset`` format, of gold rows where the
current label may conflict with rubric ``2026-12-10.1``. It reads only cached
DeepSeek answers; it makes no API calls and never changes a label. Verdicts go
to ``rubric_reviewed.jsonl``, which consolidation applies.

Rows are ranked:

0. a historical-rule conflict that both models also get wrong;
1. any other historical-rule conflict;
2. both models agree with each other and disagree with gold;
3. the two models disagree with each other;
4. rows from the 28-row rubric queue not caught above;
5. a seeded sample of rows where both models agree with gold, to catch mistakes
   all three share.

The historical-rule signal comes from dates in the passage against the period
the filing covers. It also comes from a ``historical_restatement`` tag on either
model's answer, because the date reader misses fiscal phrases like "the first
quarter of fiscal 2026". A model's answer only selects a row for review; the
reviewer decides the label.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final

from app.annotation.schema import NONE_LABEL, SKIP_LABEL
from app.models.rubric_review import (
    DEFAULT_DATASET,
    DEFAULT_INDEX,
    DEFAULT_QUEUE,
    FilingFacts,
    GoldRow,
    covered_period_start,
    load_filing_facts,
    load_rows,
    mentioned_dates,
    queue_entry,
)

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
CONSOLIDATED: Final[Path] = ROOT / "data" / "consolidated"
DEFAULT_OUTPUT: Final[Path] = CONSOLIDATED / "teacher_review_queue.jsonl"
DEFAULT_SEED: Final[int] = 20261211
DEFAULT_SAMPLE_EVENTS: Final[int] = 10
DEFAULT_SAMPLE_NONE: Final[int] = 10

HISTORICAL_TAG: Final[str] = "historical_restatement"


def is_event(label: str) -> bool:
    """True for an event class; ``none`` and ``skip`` are not events."""
    return label not in (NONE_LABEL, SKIP_LABEL)


@dataclass(frozen=True)
class Context:
    """What the reviewer sees beyond the passage itself."""

    facts: FilingFacts | None = None
    surrounding: str | None = None


@dataclass(frozen=True)
class Candidate:
    """One row chosen for review, with why and in what order."""

    row: GoldRow
    reasons: tuple[str, ...]
    rank: int
    why: str


def _period(facts: FilingFacts | None) -> tuple[date | None, date | None]:
    if facts is None:
        return None, None
    return covered_period_start(facts), facts.report_date


def historical_signal(
    row: GoldRow,
    facts: FilingFacts | None,
    answers: Sequence[Mapping[str, Any]],
) -> str | None:
    """The historical-rule conflict this row may have, or ``None``.

    ``historical_conflict_gold_event``: gold says event, but the event appears
    to predate the filing's covered period, or a model tagged it a restatement.
    ``historical_conflict_gold_none``: gold says ``none``, a model says event,
    and every date in the passage falls inside the covered period, so the
    passage may report a current event that gold excluded.
    """
    start, end = _period(facts)
    dates = mentioned_dates(row.text)
    tagged = any(HISTORICAL_TAG in (a.get("tags") or []) for a in answers)

    if is_event(row.label):
        if (start and dates and max(dates) < start) or tagged:
            return "historical_conflict_gold_event"
        return None

    predicted_event = any(is_event(a.get("event_type", NONE_LABEL)) for a in answers)
    if (
        predicted_event
        and start
        and dates
        and all(start <= d <= (end or d) for d in dates)
    ):
        return "historical_conflict_gold_none"
    return None


def select(
    rows: Sequence[GoldRow],
    facts: Mapping[str, FilingFacts],
    first: Mapping[str, Mapping[str, Any]],
    second: Mapping[str, Mapping[str, Any]],
    *,
    flagged: Mapping[str, Sequence[str]],
    sample_events: int = DEFAULT_SAMPLE_EVENTS,
    sample_none: int = DEFAULT_SAMPLE_NONE,
    seed: int = DEFAULT_SEED,
) -> list[Candidate]:
    """Choose and rank the rows to review. Rows either model skipped count as
    ``none``, as they do in scoring."""
    chosen: list[Candidate] = []
    agreed_events: list[GoldRow] = []
    agreed_none: list[GoldRow] = []

    for row in rows:
        a, b = first.get(row.canonical_id), second.get(row.canonical_id)
        if a is None or b is None:
            continue
        gold = row.label
        pa = _binary(a.get("event_type", NONE_LABEL))
        pb = _binary(b.get("event_type", NONE_LABEL))
        historical = historical_signal(row, facts.get(row.accession or ""), (a, b))
        shared_error = pa == pb != gold
        disagree = pa != pb
        rubric_flags = tuple(flagged.get(row.canonical_id, ()))

        reasons: list[str] = []
        if historical:
            reasons.append(historical)
        if shared_error:
            reasons.append("shared_model_error")
        if disagree:
            reasons.append("model_disagreement")
        reasons.extend(f"rubric_flag:{flag}" for flag in rubric_flags)

        if historical and shared_error:
            rank = 0
        elif historical:
            rank = 1
        elif shared_error:
            rank = 2
        elif disagree:
            rank = 3
        elif rubric_flags:
            rank = 4
        else:
            (agreed_events if is_event(row.label) else agreed_none).append(row)
            continue
        chosen.append(
            Candidate(row, tuple(reasons), rank, _explain(reasons, row, a, b))
        )

    rng = random.Random(seed)
    for pool, size in ((agreed_events, sample_events), (agreed_none, sample_none)):
        for row in rng.sample(pool, min(size, len(pool))):
            chosen.append(
                Candidate(
                    row,
                    ("agreement_sample",),
                    5,
                    "Both models agree with gold; sampled to check for a "
                    "mistake all three share.",
                )
            )

    chosen.sort(key=lambda c: (c.rank, c.row.canonical_id))
    return chosen


def _binary(predicted: str) -> str:
    """The predicted class, with ``skip`` as ``none``."""
    return NONE_LABEL if predicted == SKIP_LABEL else predicted


def _explain(
    reasons: Sequence[str],
    row: GoldRow,
    a: Mapping[str, Any],
    b: Mapping[str, Any],
) -> str:
    parts: list[str] = []
    if "historical_conflict_gold_event" in reasons:
        parts.append(
            "Gold says event, but the event may predate the filing's covered "
            "period (a restatement under rubric 2026-12-10.1)."
        )
    if "historical_conflict_gold_none" in reasons:
        parts.append(
            "Gold says none, but every date in the passage is inside the "
            "filing's covered period, so it may be a current event."
        )
    if "shared_model_error" in reasons:
        parts.append(
            f"Both models say {_binary(a.get('event_type', NONE_LABEL))}"
            f"; gold says {row.label}."
        )
    if "model_disagreement" in reasons:
        parts.append("The two models disagree.")
    if any(r.startswith("rubric_flag:") for r in reasons):
        parts.append("Also in the 28-row rubric queue.")
    return " ".join(parts)


def _answer_line(name: str, answer: Mapping[str, Any]) -> str:
    tags = ", ".join(answer.get("tags") or []) or "-"
    when = answer.get("event_date") or "-"
    return f"{name}: {answer.get('event_type')}  (tags: {tags}; date: {when})"


def entry(
    candidate: Candidate,
    context: Context,
    answers: Sequence[tuple[str, Mapping[str, Any]]],
) -> dict[str, object]:
    """One queue line: ``review_dataset`` format plus rank and details."""
    payload = queue_entry(candidate.row, candidate.reasons)
    facts = context.facts
    start, end = _period(facts)
    details: list[str] = []
    if facts is not None:
        details.append(
            f"filing: {facts.form or '?'} filed {facts.filing_date or '?'}, "
            f"period of report {facts.report_date or '?'}, "
            f"covered period from {start or '?'} to {end or '?'}"
        )
    else:
        details.append("filing: no metadata")
    dates = mentioned_dates(candidate.row.text)
    if dates:
        details.append(
            "dates read (year alone = Dec 31): "
            + ", ".join(d.isoformat() for d in dates)
        )
    details.extend(_answer_line(name, answer) for name, answer in answers)
    details.append(f"why: {candidate.why}")
    if context.surrounding:
        details.append("context: " + " ".join(context.surrounding.split()))

    payload["rank"] = candidate.rank
    payload["details"] = details
    payload["model_predictions"] = {name: dict(a) for name, a in answers}
    return payload


def load_flagged(path: Path = DEFAULT_QUEUE) -> dict[str, list[str]]:
    """``canonical id -> reasons`` from the 28-row rubric queue."""
    if not path.exists():
        return {}
    flagged: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            payload = json.loads(line)
            flagged[payload["canonical_id"]] = list(payload["reasons"])
    return flagged


def main() -> None:
    """Manual entry point: ``python -m app.models.teacher_review``."""
    import argparse

    from app.annotation.gold_eval import (
        annotation_path,
        build_gold_prompts,
        load_answers,
        source_snippets,
    )

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--rubric-queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument(
        "--models", nargs=2, default=["deepseek-flash", "deepseek-v4-pro"]
    )
    parser.add_argument("--sample-events", type=int, default=DEFAULT_SAMPLE_EVENTS)
    parser.add_argument("--sample-none", type=int, default=DEFAULT_SAMPLE_NONE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows = load_rows(args.dataset)
    facts = load_filing_facts(args.index)
    first_name, second_name = args.models
    first = load_answers(annotation_path(first_name))
    second = load_answers(annotation_path(second_name))
    prompts = {
        p.row.canonical_id: p
        for p in build_gold_prompts(rows, source_snippets(), facts)
    }

    candidates = select(
        rows,
        facts,
        first,
        second,
        flagged=load_flagged(args.rubric_queue),
        sample_events=args.sample_events,
        sample_none=args.sample_none,
        seed=args.seed,
    )
    lines = [
        entry(
            c,
            Context(
                facts=facts.get(c.row.accession or ""),
                surrounding=prompts[c.row.canonical_id].snippet.context
                if c.row.canonical_id in prompts
                else None,
            ),
            (
                (first_name, first[c.row.canonical_id]),
                (second_name, second[c.row.canonical_id]),
            ),
        )
        for c in candidates
    ]
    args.output.write_text(
        "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines),
        encoding="utf-8",
    )

    by_rank = Counter(c.rank for c in candidates)
    by_reason = Counter(r for c in candidates for r in c.reasons)
    with_context = sum(
        1
        for c in candidates
        if c.row.canonical_id in prompts and prompts[c.row.canonical_id].snippet.context
    )
    print(f"{len(candidates)} of {len(rows)} gold rows queued for review")
    print(f"  by rank: {dict(sorted(by_rank.items()))}")
    for reason, count in by_reason.most_common():
        print(f"  {reason}: {count}")
    print(f"  with stored context: {with_context}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
