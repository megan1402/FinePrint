"""Audit the silver labels: where the two teachers disagree, and what that
implies about label noise in the training set. No API calls.

Inputs are the stored labels of the first teacher (``deepseek-flash``, every
pool passage) and the second (``deepseek-v4-pro``, the audit sample: every
passage in a rare class plus a seeded random 10%).

Reported:

* agreement by first-teacher class, with Wilson intervals (v4-pro as the
  reference, which is an estimate of consistency, not of truth);
* agreement and event rate by sampling stratum;
* the direction of each disagreement (over-call, miss, class confusion, skip);
* an estimate of the noise left in the training rows: on the random audit
  sample, how often a Flash ``none`` is an event for v4-pro, scaled to the
  unaudited ``none`` rows;
* the first teacher's own uncertainty signals (``requires_review``, tags),
  and how they relate to disagreement;
* every disagreement, with both teachers' reasons, for reading.

Run ``python -m app.annotation.silver_audit``; writes
``data/silver/labels/audit_report.md`` and ``audit_disagreements.jsonl``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from app.evaluation.gold import NONE_LABEL, SKIP_LABEL
from app.evaluation.precision import wilson_interval

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
LABELS: Final[Path] = ROOT / "data" / "silver" / "labels"
DEFAULT_POOL: Final[Path] = ROOT / "data" / "silver" / "pool_v1.jsonl"
DEFAULT_FIRST: Final[Path] = LABELS / "deepseek-flash_2026-12-10.1.jsonl"
DEFAULT_SECOND: Final[Path] = LABELS / "deepseek-v4-pro_2026-12-10.1.jsonl"
DEFAULT_AUDIT: Final[Path] = LABELS / "audit_ids_v1.json"


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _is_event(label: str) -> bool:
    return label not in (NONE_LABEL, SKIP_LABEL)


def direction(first: str, second: str) -> str:
    """How the first teacher's label differs from the second's."""
    if first == second:
        return "agree"
    if SKIP_LABEL in (first, second):
        return "skip"
    if _is_event(first) and not _is_event(second):
        return "first_over_calls"
    if not _is_event(first) and _is_event(second):
        return "first_misses"
    return "class_confusion"


def _rate(hits: int, total: int) -> str:
    if total == 0:
        return "—"
    interval = wilson_interval(hits, total)
    return f"{hits}/{total} = {hits / total:.2f} [{interval[0]:.2f}, {interval[1]:.2f}]"


def agreement_by(
    keys: Mapping[str, str],
    first: Mapping[str, str],
    second: Mapping[str, str],
) -> dict[str, tuple[int, int]]:
    """``key -> (agreed, audited)`` over the audited passages."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for passage, label in second.items():
        key = keys[passage]
        counts[key][1] += 1
        counts[key][0] += first[passage] == label
    return {key: (agree, total) for key, (agree, total) in sorted(counts.items())}


def noise_estimate(
    first: Mapping[str, str],
    second: Mapping[str, str],
    reasons: Mapping[str, str],
) -> dict[str, Any]:
    """Label noise expected among the unaudited rows, from the random sample.

    Only the random part of the audit is representative: the rare-class part
    was chosen by the first teacher's own label.
    """
    random_ids = [p for p, why in reasons.items() if why == "random" and p in second]
    none_random = [p for p in random_ids if first[p] == NONE_LABEL]
    missed = [p for p in none_random if _is_event(second[p])]
    unaudited_none = sum(
        1 for p, label in first.items() if label == NONE_LABEL and p not in second
    )
    rate = len(missed) / len(none_random) if none_random else 0.0
    low, high = (
        wilson_interval(len(missed), len(none_random)) if none_random else (0.0, 0.0)
    )
    return {
        "random_audited": len(random_ids),
        "random_flash_none": len(none_random),
        "random_none_but_second_event": len(missed),
        "miss_rate": round(rate, 4),
        "miss_rate_interval": [round(low, 4), round(high, 4)],
        "unaudited_none_rows": unaudited_none,
        "expected_hidden_events": round(rate * unaudited_none, 1),
        "expected_hidden_events_interval": [
            round(low * unaudited_none, 1),
            round(high * unaudited_none, 1),
        ],
    }


def build_report(
    pool: Sequence[Mapping[str, Any]],
    first_rows: Sequence[Mapping[str, Any]],
    second_rows: Sequence[Mapping[str, Any]],
    reasons: Mapping[str, str],
) -> tuple[list[str], list[dict[str, Any]]]:
    """The Markdown report and the disagreement records."""
    by_id = {row["id"]: row for row in pool}
    first_ann = {r["passage_id"]: r["annotation"] for r in first_rows}
    second_ann = {r["passage_id"]: r["annotation"] for r in second_rows}
    first = {p: str(a["event_type"]) for p, a in first_ann.items()}
    second = {p: str(a["event_type"]) for p, a in second_ann.items()}

    agreed = sum(first[p] == label for p, label in second.items())
    lines = [
        "# Silver label audit: deepseek-flash vs deepseek-v4-pro",
        "",
        f"{len(first)} passages labelled by Flash; {len(second)} audited by "
        f"v4-pro ({Counter(w.split(':')[0] for w in reasons.values())}). "
        f"Agreement {_rate(agreed, len(second))}. v4-pro is a second opinion, "
        "not ground truth: agreement measures consistency.",
        "",
        "## Agreement by Flash label",
        "",
        "| Flash label | Flash count | agreement with v4-pro [95% CI] |",
        "|---|---|---|",
    ]
    totals = Counter(first.values())
    for label, (agree, total) in agreement_by(first, first, second).items():
        lines.append(f"| {label} | {totals[label]} | {_rate(agree, total)} |")

    strata = {p: str(by_id[p].get("stratum", "unknown")) for p in first}
    lines += [
        "",
        "## By sampling stratum",
        "",
        "| stratum | passages | Flash events | Flash skips | agreement (audited) |",
        "|---|---|---|---|---|",
    ]
    by_stratum = agreement_by(strata, first, second)
    for stratum in sorted(set(strata.values())):
        members = [p for p, s in strata.items() if s == stratum]
        events = sum(_is_event(first[p]) for p in members)
        skips = sum(first[p] == SKIP_LABEL for p in members)
        agree, total = by_stratum.get(stratum, (0, 0))
        lines.append(
            f"| {stratum} | {len(members)} | {events} ({events / len(members):.0%}) "
            f"| {skips} | {_rate(agree, total)} |"
        )

    directions = Counter(direction(first[p], second[p]) for p in second)
    lines += [
        "",
        "## Direction of disagreements",
        "",
        *(f"- {name}: {count}" for name, count in directions.most_common()),
        "",
        "`first_over_calls`: Flash reports an event, v4-pro says none (a likely "
        "false positive in silver). `first_misses`: the reverse. "
        "`class_confusion`: both report events of different types.",
    ]

    noise = noise_estimate(first, second, reasons)
    lines += [
        "",
        "## Noise expected in the unaudited training rows",
        "",
        f"On the random audit sample, {noise['random_none_but_second_event']} of "
        f"{noise['random_flash_none']} Flash `none` rows are events for v4-pro "
        f"(rate {noise['miss_rate']:.3f}, 95% CI {noise['miss_rate_interval']}). "
        f"Scaled to the {noise['unaudited_none_rows']} unaudited `none` rows: "
        f"about {noise['expected_hidden_events']} hidden events "
        f"(CI {noise['expected_hidden_events_interval']}), against "
        f"{sum(_is_event(v) for v in first.values())} Flash events in total.",
    ]

    review = {p for p, a in first_ann.items() if a.get("requires_review")}
    tagged: Counter[str] = Counter(
        tag for a in first_ann.values() for tag in a.get("tags") or []
    )
    review_audited = [p for p in second if p in review]
    lines += [
        "",
        "## Flash's own uncertainty signals",
        "",
        f"- `requires_review`: {len(review)} rows "
        f"({Counter(first[p] for p in review).most_common()}); "
        f"agreement where audited {_rate(sum(first[p] == second[p] for p in review_audited), len(review_audited))}; "  # noqa: E501
        f"elsewhere {_rate(sum(first[p] == second[p] for p in second if p not in review), sum(1 for p in second if p not in review))}.",  # noqa: E501
        f"- tags: {dict(tagged.most_common())}.",
    ]

    disagreements: list[dict[str, Any]] = []
    for passage in sorted(second, key=lambda p: (direction(first[p], second[p]), p)):
        if first[passage] == second[passage]:
            continue
        row = by_id[passage]
        disagreements.append(
            {
                "id": passage,
                "direction": direction(first[passage], second[passage]),
                "audit_reason": reasons.get(passage),
                "stratum": row.get("stratum"),
                "ticker": row["ticker"],
                "form": row["form"],
                "filing_date": row["filing_date"],
                "text": row["text"],
                "flash": first[passage],
                "flash_reason": first_ann[passage].get("reason"),
                "flash_requires_review": bool(
                    first_ann[passage].get("requires_review")
                ),
                "v4_pro": second[passage],
                "v4_pro_reason": second_ann[passage].get("reason"),
            }
        )
    lines += [
        "",
        f"## Disagreements ({len(disagreements)})",
        "",
        "| direction | Flash | v4-pro | stratum | ticker | text | v4-pro reason |",
        "|---|---|---|---|---|---|---|",
    ]
    for d in disagreements:
        text = d["text"].replace("|", "/").replace("\n", " ")
        text = text if len(text) <= 180 else text[:177] + "..."
        why = str(d["v4_pro_reason"] or "").replace("|", "/").replace("\n", " ")
        why = why if len(why) <= 160 else why[:157] + "..."
        lines.append(
            f"| {d['direction']} | {d['flash']} | {d['v4_pro']} | {d['stratum']} | "
            f"{d['ticker']} | {text} | {why} |"
        )
    return lines, disagreements


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--first", type=Path, default=DEFAULT_FIRST)
    parser.add_argument("--second", type=Path, default=DEFAULT_SECOND)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--output", type=Path, default=LABELS / "audit_report.md")
    args = parser.parse_args()

    reasons = json.loads(args.audit.read_text(encoding="utf-8"))["reasons"]
    lines, disagreements = build_report(
        _jsonl(args.pool), _jsonl(args.first), _jsonl(args.second), reasons
    )
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    args.output.with_name("audit_disagreements.jsonl").write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in disagreements),
        encoding="utf-8",
    )
    print("\n".join(lines[: lines.index(f"## Disagreements ({len(disagreements)})")]))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
