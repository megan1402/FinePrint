"""Phase 9: the frozen candidate vs DeepSeek-flash on the blind test pools.

Reference labels come from discrepancy adjudication: where the candidate and
Flash agree (event vs none), their shared answer is the reference; where they
disagree, or Flash abstains, a human decides, blind to both answers. This
trades a full labelling pass (432 passages) for the disagreements only.

Its known bias: a passage both systems get wrong in the same way is never
reviewed, so both look better than they are (recall most of all) and the
comparison between them is fairer than either absolute number.

Commands (``python -m app.evaluation.phase9 <command> --help``):

* ``predict`` — the frozen candidate on both pools (local, no API).
* ``estimate`` — Flash's cost for the pools, from the silver run's measured
  cost per passage. No API.
* ``teacher`` — Flash on both pools (calls the API; needs ``--confirm-cost``).
* ``queue`` — the blind review queue: disagreements only, no answers shown.
* ``score`` — precision, recall and F1 with Wilson intervals per pool, and the
  replacement gate on the representative pool.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

from app.annotation.prompt import PROMPT_VERSION
from app.evaluation.gold import NONE_LABEL, SKIP_LABEL
from app.evaluation.precision import wilson_interval
from app.evaluation.reserved import is_reserved

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
TEST_DIR: Final[Path] = ROOT / "data" / "test"
PHASE9_DIR: Final[Path] = TEST_DIR / "phase9"
POOLS: Final[tuple[str, ...]] = ("representative_v1", "challenge_v1")
#: The pool the replacement gate is decided on; the challenge pool is reported
#: separately and never combined with it.
GATE_POOL: Final[str] = "representative_v1"
GATE_F1_MARGIN: Final[float] = 0.05
GATE_RECALL: Final[float] = 0.90
SILVER_MANIFEST: Final[Path] = (
    ROOT / "data" / "silver" / "labels" / "deepseek-flash_2026-12-10.1.manifest.json"
)
DEFAULT_CANDIDATE: Final[Path] = ROOT / "models" / "phase7" / "candidate"
QUEUE_REASON: Final[str] = "phase9_blind"


def pool_path(pool: str) -> Path:
    return TEST_DIR / f"{pool}.jsonl"


def predictions_path(pool: str) -> Path:
    return PHASE9_DIR / f"candidate_{pool}.jsonl"


def teacher_path(model: str) -> Path:
    return PHASE9_DIR / f"{model}_{PROMPT_VERSION}.jsonl"


QUEUE_PATH: Final[Path] = PHASE9_DIR / "review_queue.jsonl"
REVIEWED_PATH: Final[Path] = PHASE9_DIR / "reviewed.jsonl"
PROGRESS_PATH: Final[Path] = PHASE9_DIR / "review_progress.json"
REPORT_PATH: Final[Path] = PHASE9_DIR / "report.md"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def load_pool(pool: str) -> list[dict[str, Any]]:
    """A test pool, checked to hold reserved issuers only."""
    rows = read_jsonl(pool_path(pool))
    strays = sorted({str(r["ticker"]) for r in rows if not is_reserved(r["ticker"])})
    if strays:
        raise ValueError(f"{pool} holds non-reserved issuers: {strays}.")
    return rows


# --- Binary answers --------------------------------------------------------------


def teacher_binary(event_type: str) -> int | None:
    """1 for an event, 0 for none, ``None`` for an abstention."""
    if event_type == SKIP_LABEL:
        return None
    return 0 if event_type == NONE_LABEL else 1


def verdict_binary(verdict: str) -> int | None:
    """A reviewer's label as event (1), none (0) or excluded (skip)."""
    return teacher_binary(verdict)


def needs_review(candidate: int, teacher: int | None) -> bool:
    return teacher is None or candidate != teacher


def reference_labels(
    candidate: Mapping[str, int],
    teacher: Mapping[str, int | None],
    verdicts: Mapping[str, str],
) -> tuple[dict[str, int], list[str], list[str]]:
    """Reference label per passage, the ids still awaiting review, and the ids
    excluded because the reviewer skipped them.

    Agreement is taken as the answer; every disagreement needs a verdict.
    """
    reference: dict[str, int] = {}
    pending: list[str] = []
    skipped: list[str] = []
    for pid, decision in candidate.items():
        answer = teacher.get(pid)
        if not needs_review(decision, answer):
            reference[pid] = decision
        elif pid not in verdicts:
            pending.append(pid)
        else:
            judged = verdict_binary(verdicts[pid])
            if judged is None:
                skipped.append(pid)
            else:
                reference[pid] = judged
    return reference, pending, skipped


@dataclass(frozen=True)
class Scores:
    rows: int
    events: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    precision_low: float
    precision_high: float
    recall_low: float
    recall_high: float


def score(predicted: Mapping[str, int | None], reference: Mapping[str, int]) -> Scores:
    """Binary scores on the reference rows. An abstention counts as none."""
    tp = fp = fn = 0
    for pid, truth in reference.items():
        guess = predicted.get(pid) or 0
        tp += int(guess == 1 and truth == 1)
        fp += int(guess == 1 and truth == 0)
        fn += int(guess == 0 and truth == 1)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    p_low, p_high = wilson_interval(tp, tp + fp) if tp + fp else (0.0, 1.0)
    r_low, r_high = wilson_interval(tp, tp + fn) if tp + fn else (0.0, 1.0)
    return Scores(
        rows=len(reference),
        events=tp + fn,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        precision_low=p_low,
        precision_high=p_high,
        recall_low=r_low,
        recall_high=r_high,
    )


def gate(candidate: Scores, teacher: Scores) -> dict[str, Any]:
    f1_ok = candidate.f1 >= teacher.f1 - GATE_F1_MARGIN
    recall_ok = candidate.recall >= GATE_RECALL
    return {
        "f1_within_margin": f1_ok,
        "recall_at_least": recall_ok,
        "passes": f1_ok and recall_ok,
    }


# --- Commands --------------------------------------------------------------------


def _candidate_answers(pool: str) -> dict[str, int]:
    return {
        str(r["id"]): int(r["decision"]) for r in read_jsonl(predictions_path(pool))
    }


def _teacher_answers(model: str) -> dict[str, int | None]:
    return {
        str(r["passage_id"]): teacher_binary(str(r["annotation"]["event_type"]))
        for r in read_jsonl(teacher_path(model))
    }


def command_predict(args: argparse.Namespace) -> None:
    from app.models.candidate import Candidate

    model = Candidate(args.candidate, device=args.device)
    for pool in POOLS:
        rows = load_pool(pool)
        results = model.score(rows)
        write_jsonl(
            predictions_path(pool),
            [
                {"id": row["id"], **result}
                for row, result in zip(rows, results, strict=True)
            ],
        )
        flagged = sum(int(r["decision"]) for r in results)
        print(f"{pool}: {len(rows)} passages, {flagged} flagged as events")


def estimate_usd(passages: int, manifest: Mapping[str, Any]) -> float:
    """Cost scaled from the silver run's measured cost per passage."""
    per_passage = float(manifest["total_usd"]) / int(manifest["requested_passages"])
    return per_passage * passages


def command_estimate(args: argparse.Namespace) -> None:
    manifest = json.loads(SILVER_MANIFEST.read_text(encoding="utf-8"))
    passages = sum(len(load_pool(pool)) for pool in POOLS)
    usd = estimate_usd(passages, manifest)
    print(
        f"{passages} passages; silver run: ${manifest['total_usd']:.4f} for "
        f"{manifest['requested_passages']} passages "
        f"(prices {manifest['prices_usd_per_million']})"
    )
    print(f"estimate: ${usd:.2f}; suggested budget cap: ${max(2 * usd, 0.5):.2f}")


def command_teacher(args: argparse.Namespace) -> None:
    from app.annotation.silver_label import prompt_inputs, run_teacher

    if not args.confirm_cost:
        raise SystemExit("Refusing to call the API without --confirm-cost.")
    rows = [row for pool in POOLS for row in load_pool(pool)]
    run_teacher(
        prompt_inputs(rows),
        args,
        output=teacher_path(args.model),
        sampling_method="test:" + "+".join(POOLS),
        details={"pools": list(POOLS), "requested_passages": len(rows)},
    )


def build_queue(
    rows: Sequence[Mapping[str, Any]],
    pool: str,
    candidate: Mapping[str, int],
    teacher: Mapping[str, int | None],
) -> list[dict[str, Any]]:
    """Queue items for the disagreements, with neither system's answer."""
    items = []
    for row in rows:
        pid = str(row["id"])
        if pid not in teacher:
            raise ValueError(f"{pid} has no teacher answer; run `teacher` first.")
        if not needs_review(candidate[pid], teacher[pid]):
            continue
        details = [
            f"filing: {row.get('form')} filed {row.get('filing_date')}, "
            f"period of report {row.get('report_date')}",
            "blind check: the two systems disagree here; their answers are hidden.",
        ]
        if row.get("context"):
            details.append(f"context: {' '.join(str(row['context']).split())}")
        items.append(
            {
                "canonical_id": pid,
                "text": row["text"],
                "reasons": [QUEUE_REASON],
                "labels": [],
                "sources": [
                    {
                        "source_file": pool,
                        "source_id": pid,
                        "ticker": row.get("ticker"),
                        "accession_number": row.get("accession_number"),
                        "section_key": row.get("section_key"),
                    }
                ],
                "details": details,
            }
        )
    return items


def command_queue(args: argparse.Namespace) -> None:
    teacher = _teacher_answers(args.model)
    items: list[dict[str, Any]] = []
    for pool in POOLS:
        found = build_queue(load_pool(pool), pool, _candidate_answers(pool), teacher)
        print(f"{pool}: {len(found)} passages to review")
        items.extend(found)
    write_jsonl(QUEUE_PATH, items)
    print(f"wrote {len(items)} to {QUEUE_PATH}; review with `make phase9-review`")


def command_score(args: argparse.Namespace) -> None:
    teacher = _teacher_answers(args.model)
    verdicts = (
        {str(r["canonical_id"]): str(r["verdict"]) for r in read_jsonl(REVIEWED_PATH)}
        if REVIEWED_PATH.exists()
        else {}
    )
    results: dict[str, Any] = {}
    lines = [
        "# Phase 9 — frozen candidate vs DeepSeek-flash on the blind test pools",
        "",
        "Reference: the shared answer where the candidate and Flash agree (event "
        "vs none), a blind human verdict where they disagree. Rows both systems "
        "get wrong the same way are never reviewed, so absolute numbers (recall "
        "most) are optimistic; the comparison between the two is the reliable "
        "part. The pools are reported separately, never combined.",
        "",
        "| pool | system | rows | events | P [95% CI] | R [95% CI] | F1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for pool in POOLS:
        candidate = _candidate_answers(pool)
        pool_teacher = {pid: teacher.get(pid) for pid in candidate}
        reference, pending, skipped = reference_labels(
            candidate, pool_teacher, verdicts
        )
        if pending and not args.partial:
            raise SystemExit(
                f"{pool}: {len(pending)} disagreements still need review "
                "(`make phase9-review`), or pass --partial."
            )
        ours = score(candidate, reference)
        theirs = score(pool_teacher, reference)
        reviewed = sum(
            1 for pid in candidate if needs_review(candidate[pid], pool_teacher[pid])
        )
        results[pool] = {
            "candidate": asdict(ours),
            "teacher": asdict(theirs),
            "reviewed": reviewed,
            "pending": len(pending),
            "skipped": len(skipped),
        }
        for name, s in (("candidate", ours), (args.model, theirs)):
            lines.append(
                f"| {pool} | {name} | {s.rows} | {s.events} | {s.precision:.3f} "
                f"[{s.precision_low:.2f}, {s.precision_high:.2f}] | {s.recall:.3f} "
                f"[{s.recall_low:.2f}, {s.recall_high:.2f}] | {s.f1:.3f} |"
            )
        lines.append(
            f"| {pool} | (disagreements reviewed {reviewed - len(pending)}"
            f"/{reviewed}, skipped {len(skipped)}) | | | | | |"
        )
    decided = results[GATE_POOL]
    verdict = gate(Scores(**decided["candidate"]), Scores(**decided["teacher"]))
    results["gate"] = verdict
    lines += [
        "",
        f"**Replacement gate** ({GATE_POOL}): F1 within {GATE_F1_MARGIN} of "
        f"Flash: {'yes' if verdict['f1_within_margin'] else 'no'}; recall ≥ "
        f"{GATE_RECALL}: {'yes' if verdict['recall_at_least'] else 'no'} → "
        f"**{'PASS' if verdict['passes'] else 'FAIL'}**.",
    ]
    if any(results[p]["pending"] for p in POOLS):
        lines.append("\n**Partial:** some disagreements are not yet reviewed.")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    REPORT_PATH.with_suffix(".json").write_text(
        json.dumps(results, indent=1) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    predict = commands.add_parser("predict", help="frozen candidate (no API)")
    predict.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    predict.add_argument("--device", default="cpu")

    commands.add_parser("estimate", help="Flash cost estimate (no API)")

    teacher = commands.add_parser("teacher", help="Flash on the pools (calls API)")
    teacher.add_argument("--model", default="deepseek-flash")
    teacher.add_argument("--confirm-cost", action="store_true")
    teacher.add_argument("--limit", type=int, default=None)
    teacher.add_argument("--workers", type=int, default=4)
    teacher.add_argument("--max-tokens", type=int, default=4096)
    teacher.add_argument("--budget-usd", type=float, required=True)
    for name in ("--input-price", "--cached-input-price", "--output-price"):
        teacher.add_argument(name, type=float, required=True)

    for name in ("queue", "score"):
        sub = commands.add_parser(name)
        sub.add_argument("--model", default="deepseek-flash")
        if name == "score":
            sub.add_argument("--partial", action="store_true")

    args = parser.parse_args()
    {
        "predict": command_predict,
        "estimate": command_estimate,
        "teacher": command_teacher,
        "queue": command_queue,
        "score": command_score,
    }[args.command](args)


if __name__ == "__main__":
    main()
