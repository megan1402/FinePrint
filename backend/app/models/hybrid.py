"""Phase 4: a binary filter in front of the LLM, simulated offline.

The hybrid pipeline sends a passage to DeepSeek only when a cheap binary
classifier scores it at or above a threshold; everything below is called
``none`` without an API call. This module answers whether that is worth it:
how many calls it saves, and how many genuine events the filter throws away.

**No API call is made and no model is trained.** It combines two things that
already exist:

* the Phase 2 **out-of-fold** filter scores (``oof_predictions.jsonl``): every
  row was scored by a model that never saw it in training;
* the **stored** DeepSeek annotations (``tests/fixtures/llm_*.jsonl``): what the
  LLM said about each row when it was called.

So the hybrid's answer for a row is DeepSeek's stored answer if the filter
passes it, else ``none`` — exactly what a live hybrid would have produced, at
no cost.

The filter threshold is chosen on rows DeepSeek did **not** label, then
evaluated on the rows it did, so the threshold is never tuned on the rows it is
scored on.

Cost is reported as calls. Every call embeds the full rubric (about 13,000
characters, ~3,300 input tokens, measured on the stored passages), so the
per-call cost is close to constant and the cost delta is the call delta. Pass
``--input-price`` / ``--output-price`` (USD per million tokens) to turn it into
dollars; no price is assumed.

Run: ``cd backend && ../.venv/bin/python -m app.models.hybrid``
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

from app.evaluation.gold import NONE_LABEL
from app.evaluation.precision import wilson_interval
from app.models.baselines import load_deepseek
from app.models.dataset import DEFAULT_DATASET_PATH, load_examples

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_OOF: Final[Path] = ROOT / "data" / "models" / "phase2" / "oof_predictions.jsonl"
DEFAULT_FIXTURES: Final[Path] = ROOT / "tests" / "fixtures"
DEFAULT_OUTPUT_DIR: Final[Path] = ROOT / "data" / "models" / "phase4"

#: The current annotation prompt; earlier versions predate the rubric fix.
DEFAULT_PROMPT_VERSION: Final[str] = "2026-11-22.2"

#: Filters evaluated: the Phase 2 models carried forward.
FILTERS: Final[tuple[str, ...]] = ("tfidf", "distilbert", "finbert")

#: Recall targets for the filter, chosen on the selection rows.
RECALL_TARGETS: Final[tuple[float, ...]] = (1.0, 0.95, 0.9)

#: Candidate thresholds, 0.05 to 0.95.
THRESHOLD_GRID: Final[tuple[float, ...]] = tuple(
    round(0.05 * step, 2) for step in range(1, 20)
)

#: Measured: median rendered prompt is 13,097 characters (150 stored passages).
#: Tokens are estimated at 4 characters each; output from the stored answers.
INPUT_TOKENS_PER_CALL: Final[int] = 3_300
OUTPUT_TOKENS_PER_CALL: Final[int] = 150

#: LLM answers that do not report an event.
_NOT_EVENTS: Final[frozenset[str]] = frozenset({NONE_LABEL, "skip"})


@dataclass(frozen=True)
class HybridRow:
    """One labelled passage with its filter score and the LLM's stored answer."""

    canonical_id: str
    reviewed_label: str
    label: int
    filter_score: float
    llm_event_type: str


@dataclass(frozen=True)
class HybridResult:
    """The hybrid at one threshold; ``threshold=None`` is the LLM alone.

    Attributes
    ----------
    calls, call_rate:
        Rows sent to the LLM, and as a share of all rows.
    tp, fp, fn, tn, precision, recall, f1:
        Event-vs-none metrics of the final answer against the reviewed label.
    typed_correct:
        True positives whose LLM class equals the reviewed class.
    false_rejections, false_rejection_rate:
        Genuine events the filter dropped before the LLM, and their share of
        all genuine events, with a Wilson interval.
    lost_llm_hits:
        Dropped events the LLM would have found: the filter's real cost.
    """

    threshold: float | None
    rows: int
    events: int
    calls: int
    call_rate: float
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    typed_correct: int
    false_rejections: int
    false_rejection_rate: float
    false_rejection_low: float
    false_rejection_high: float
    lost_llm_hits: int


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def evaluate_hybrid(
    rows: Sequence[HybridRow], *, threshold: float | None
) -> HybridResult:
    """Score the hybrid: the LLM sees a row only if its filter score >= threshold.

    Raises
    ------
    ValueError
        If ``rows`` is empty.
    """
    if not rows:
        raise ValueError("Cannot evaluate an empty set of rows.")

    tp = fp = fn = tn = calls = typed = rejected = lost = 0
    for row in rows:
        passed = threshold is None or row.filter_score >= threshold
        llm_event = row.llm_event_type not in _NOT_EVENTS
        called_event = passed and llm_event
        calls += passed

        if row.label:
            if called_event:
                tp += 1
                typed += row.llm_event_type == row.reviewed_label
            else:
                fn += 1
            if not passed:
                rejected += 1
                lost += llm_event
        elif called_event:
            fp += 1
        else:
            tn += 1

    events = tp + fn
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, events)
    low, high = wilson_interval(rejected, events) if events else (0.0, 0.0)
    return HybridResult(
        threshold=threshold,
        rows=len(rows),
        events=events,
        calls=calls,
        call_rate=_ratio(calls, len(rows)),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=precision,
        recall=recall,
        f1=_ratio(2 * tp, 2 * tp + fp + fn),
        typed_correct=typed,
        false_rejections=rejected,
        false_rejection_rate=_ratio(rejected, events),
        false_rejection_low=low,
        false_rejection_high=high,
        lost_llm_hits=lost,
    )


def filter_recall(
    scores: Sequence[float], labels: Sequence[int], threshold: float
) -> float:
    """Share of positive rows scoring at or above ``threshold``."""
    positives = [score for score, label in zip(scores, labels, strict=True) if label]
    return _ratio(sum(score >= threshold for score in positives), len(positives))


def choose_threshold(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    min_recall: float,
    grid: Sequence[float] = THRESHOLD_GRID,
) -> float:
    """The highest grid threshold whose filter recall is at least ``min_recall``.

    Highest, because a higher threshold sends fewer rows to the LLM. If no grid
    point reaches the target, the lowest is returned (the most permissive).

    Raises
    ------
    ValueError
        If ``labels`` has no positives.
    """
    positives = [score for score, label in zip(scores, labels, strict=True) if label]
    if not positives:
        raise ValueError("Cannot choose a recall threshold without a positive row.")

    for threshold in sorted(grid, reverse=True):
        if filter_recall(scores, labels, threshold) >= min_recall:
            return threshold
    return min(grid)


def load_oof_scores(path: Path, model: str) -> dict[str, float]:
    """``canonical_id -> score`` for one model from ``oof_predictions.jsonl``."""
    scores: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        entry = payload.get(model)
        if isinstance(entry, dict) and "score" in entry:
            scores[str(payload["canonical_id"])] = float(entry["score"])
    return scores


def estimated_cost(
    calls: int, *, input_price: float | None, output_price: float | None
) -> dict[str, Any]:
    """Tokens for ``calls`` LLM calls, and dollars when prices are given."""
    input_tokens = calls * INPUT_TOKENS_PER_CALL
    output_tokens = calls * OUTPUT_TOKENS_PER_CALL
    dollars = None
    if input_price is not None and output_price is not None:
        dollars = (input_tokens * input_price + output_tokens * output_price) / 1e6
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "usd": dollars,
    }


# --- Report -------------------------------------------------------------------


def _line(name: str, result: HybridResult, baseline: HybridResult) -> str:
    saved = 1 - _ratio(result.calls, baseline.calls)
    threshold = "—" if result.threshold is None else f"{result.threshold:.2f}"
    return (
        f"| {name} | {threshold} | {result.calls} | {saved:.0%} | "
        f"{result.precision:.3f} | {result.recall:.3f} | {result.f1:.3f} | "
        f"{result.typed_correct}/{result.tp} | "
        f"{result.false_rejections}/{result.events} "
        f"[{result.false_rejection_low:.2f}, {result.false_rejection_high:.2f}] | "
        f"{result.lost_llm_hits} | {result.fp} |"
    )


def write_report(
    payload: dict[str, Any], results: dict[str, HybridResult], path: Path
) -> None:
    """Markdown summary of every configuration against the LLM alone."""
    baseline = results["deepseek only"]
    lines = [
        "# Phase 4 — hybrid extraction (offline simulation)",
        "",
        f"Evaluation rows: {payload['evaluation_rows']} "
        f"({payload['evaluation_events']} events), DeepSeek prompt "
        f"`{payload['prompt_version']}`. Thresholds chosen on "
        f"{payload['selection_rows']} other rows "
        f"({payload['selection_events']} events).",
        "",
        "| configuration | threshold | LLM calls | calls saved | precision | "
        "recall | F1 | right class | false rejections [95% CI] | "
        "lost LLM hits | FP |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines += [_line(name, result, baseline) for name, result in results.items()]
    lines += [
        "",
        "*lost LLM hits*: genuine events the filter dropped that DeepSeek would "
        "have found. *right class*: true positives with DeepSeek's class equal "
        "to the reviewed class.",
        "",
        "## Threshold checks",
        "",
        "Filter recall on the selection rows at the chosen threshold (below the "
        "target means no grid point reached it and the lowest was used), and the "
        f"share of all {payload['evaluation_rows'] + payload['selection_rows']} "
        "rows the filter passes to the LLM.",
        "",
        "| configuration | threshold | selection recall | passed, all rows |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {name} | {check['threshold']:.2f} | {check['selection_recall']:.3f} | "
        f"{check['pass_rate_all_rows']:.0%} |"
        for name, check in payload["threshold_checks"].items()
    ]
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Manual entry point: ``python -m app.models.hybrid``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--oof", type=Path, default=DEFAULT_OOF)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prompt-version", default=DEFAULT_PROMPT_VERSION)
    parser.add_argument(
        "--input-price", type=float, default=None, help="USD per million input tokens"
    )
    parser.add_argument(
        "--output-price", type=float, default=None, help="USD per million output tokens"
    )
    args = parser.parse_args()

    examples = load_examples(args.dataset)
    by_id = {example.canonical_id: example for example in examples}

    llm: dict[str, str] = {}
    for prediction in load_deepseek(args.fixtures, examples):
        if prediction.prompt_version == args.prompt_version:
            llm.setdefault(prediction.canonical_id, prediction.event_type)
    if not llm:
        raise SystemExit(f"No DeepSeek annotations for prompt {args.prompt_version}.")

    selection = [e for e in examples if e.canonical_id not in llm]
    results: dict[str, HybridResult] = {}
    #: Per configuration: the filter's recall on the selection rows (did the
    #: chosen threshold reach its target?) and the share of all rows it passes.
    checks: dict[str, dict[str, float]] = {}

    for model in FILTERS:
        scores = load_oof_scores(args.oof, model)
        rows = [
            HybridRow(
                canonical_id=cid,
                reviewed_label=by_id[cid].reviewed_label,
                label=by_id[cid].label,
                filter_score=scores[cid],
                llm_event_type=event_type,
            )
            for cid, event_type in llm.items()
        ]
        if "deepseek only" not in results:
            results["deepseek only"] = evaluate_hybrid(rows, threshold=None)
        selection_scores = [scores[e.canonical_id] for e in selection]
        selection_labels = [e.label for e in selection]
        all_scores = [scores[e.canonical_id] for e in examples]
        configurations = [
            (
                f"{model} → deepseek (filter recall ≥ {target:.2f})",
                choose_threshold(selection_scores, selection_labels, min_recall=target),
            )
            for target in RECALL_TARGETS
        ] + [(f"{model} → deepseek (threshold 0.50)", 0.5)]
        for name, threshold in configurations:
            results[name] = evaluate_hybrid(rows, threshold=threshold)
            checks[name] = {
                "threshold": threshold,
                "selection_recall": filter_recall(
                    selection_scores, selection_labels, threshold
                ),
                "pass_rate_all_rows": _ratio(
                    sum(score >= threshold for score in all_scores), len(all_scores)
                ),
            }

    payload: dict[str, Any] = {
        "prompt_version": args.prompt_version,
        "evaluation_rows": len(llm),
        "evaluation_events": sum(by_id[cid].label for cid in llm),
        "selection_rows": len(selection),
        "selection_events": sum(e.label for e in selection),
        "tokens_per_call": {
            "input": INPUT_TOKENS_PER_CALL,
            "output": OUTPUT_TOKENS_PER_CALL,
        },
        "threshold_checks": checks,
        "results": {
            name: asdict(result)
            | {
                "cost": estimated_cost(
                    result.calls,
                    input_price=args.input_price,
                    output_price=args.output_price,
                )
            }
            for name, result in results.items()
        },
    }

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "hybrid.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_report(payload, results, args.output / "report.md")
    print((args.output / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
