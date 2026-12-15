"""Teacher-label the silver pool, audit a sample with a second model, compare.

Phase 6, step 3. Three commands:

* ``run`` — annotate pool passages with one DeepSeek model (all of them, or
  the ids in ``--ids``). Same budget and peak-hour guard as the gold run, with
  ``--workers`` concurrent calls. Resumable: a re-run skips done passages.
* ``select-audit`` — choose the passages for the second opinion: a seeded
  random share of everything the first teacher labelled, plus every passage it
  put in a rare event class. No API calls.
* ``summary`` — label distribution, and agreement between the two teachers on
  the audited passages. No API calls.

Silver labels never touch gold: they are written under ``data/silver/labels``.

Run ``python -m app.annotation.silver_label <command> --help``.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from app.annotation.prompt import PROMPT_VERSION, FilingInfo, build_prompt
from app.evaluation.gold import NONE_LABEL, SKIP_LABEL, GoldSnippet
from app.evaluation.reserved import reserved_in

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_POOL: Final[Path] = ROOT / "data" / "silver" / "pool_v1.jsonl"
LABEL_DIR: Final[Path] = ROOT / "data" / "silver" / "labels"
DEFAULT_AUDIT: Final[Path] = LABEL_DIR / "audit_ids_v1.json"
DEFAULT_SEED: Final[int] = 20261213

#: Event classes with fewer first-teacher labels than this are audited in full.
RARE_BELOW: Final[int] = 30


def labels_path(model: str, prompt_version: str = PROMPT_VERSION) -> Path:
    """Where ``model``'s silver labels under ``prompt_version`` go."""
    return LABEL_DIR / f"{model}_{prompt_version}.jsonl"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def pool_inputs(
    pool: Sequence[Mapping[str, Any]],
) -> list[tuple[GoldSnippet, FilingInfo]]:
    """Pool rows as prompt inputs: snippet and filing metadata, no label.

    Raises
    ------
    ValueError
        If any row belongs to a reserved test issuer.
    """
    leaked = reserved_in(row["ticker"] for row in pool)
    if leaked:
        raise ValueError(f"Pool includes reserved test issuers: {leaked}.")
    return prompt_inputs(pool)


def prompt_inputs(
    rows: Sequence[Mapping[str, Any]],
) -> list[tuple[GoldSnippet, FilingInfo]]:
    """Rows as prompt inputs, with no check on whose filings they are.

    Callers own the leakage check: :func:`pool_inputs` refuses reserved
    issuers; the Phase 9 test run requires them.
    """
    return [
        (
            GoldSnippet(
                id=row["id"],
                text=row["text"],
                label=None,
                proposed=None,
                ticker=row["ticker"],
                accession_number=row["accession_number"],
                section_key=row["section_key"],
                detected_type=None,
                context=row["context"],
            ),
            FilingInfo(
                form=row["form"],
                filing_date=row["filing_date"],
                report_date=row["report_date"],
            ),
        )
        for row in rows
    ]


def _relative(path: Path) -> str:
    """``path`` relative to the repository when inside it (as given on the
    command line, it may be relative to ``backend/``)."""
    resolved = path.resolve()
    return (
        str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else str(path)
    )


def predicted(records: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Passage id to the teacher's event type."""
    return {r["passage_id"]: str(r["annotation"]["event_type"]) for r in records}


def select_audit(
    labels: Mapping[str, str],
    *,
    share: float,
    rare_below: int = RARE_BELOW,
    seed: int = DEFAULT_SEED,
) -> dict[str, str]:
    """Passage id to why it is audited (``random`` or ``rare:<class>``).

    Every passage in an event class with fewer than ``rare_below`` labels is
    included; then a seeded ``share`` of all labelled passages is drawn from
    the rest. ``none`` and ``skip`` are never rare.
    """
    counts = Counter(labels.values())
    chosen: dict[str, str] = {}
    for passage, label in sorted(labels.items()):
        if label not in (NONE_LABEL, SKIP_LABEL) and counts[label] < rare_below:
            chosen[passage] = f"rare:{label}"
    rest = sorted(p for p in labels if p not in chosen)
    wanted = round(share * len(labels))
    for passage in random.Random(seed).sample(rest, min(wanted, len(rest))):
        chosen[passage] = "random"
    return dict(sorted(chosen.items()))


def agreement_summary(
    first: Mapping[str, str], second: Mapping[str, str]
) -> dict[str, Any]:
    """Agreement on the passages both teachers labelled (``skip`` included)."""
    shared = sorted(set(first) & set(second))
    agree = [p for p in shared if first[p] == second[p]]
    first_event = [p for p in shared if first[p] not in (NONE_LABEL, SKIP_LABEL)]
    second_event = [p for p in shared if second[p] not in (NONE_LABEL, SKIP_LABEL)]
    confusions = Counter(
        f"{first[p]} -> {second[p]}" for p in shared if first[p] != second[p]
    )
    return {
        "shared": len(shared),
        "agree": len(agree),
        "agreement": round(len(agree) / len(shared), 4) if shared else None,
        "first_events": len(first_event),
        "second_events": len(second_event),
        "both_events_same_class": sum(
            1 for p in first_event if p in second_event and first[p] == second[p]
        ),
        "disagreements": dict(confusions.most_common()),
    }


# --- Commands -------------------------------------------------------------------


def command_run(args: argparse.Namespace) -> None:
    if not args.confirm_cost:
        raise SystemExit("Refusing to call the API without --confirm-cost.")
    inputs = pool_inputs(read_jsonl(args.pool))
    if args.ids is not None:
        wanted = set(json.loads(args.ids.read_text(encoding="utf-8"))["ids"])
        inputs = [item for item in inputs if item[0].id in wanted]
    run_teacher(
        inputs,
        args,
        output=labels_path(args.model),
        sampling_method=f"silver:{args.pool.stem}",
        details={
            "pool": _relative(args.pool),
            "ids_file": _relative(args.ids) if args.ids else None,
            "requested_passages": len(inputs),
        },
    )


def run_teacher(
    inputs: Sequence[tuple[GoldSnippet, FilingInfo]],
    args: argparse.Namespace,
    *,
    output: Path,
    sampling_method: str,
    details: Mapping[str, Any],
) -> None:
    """Annotate ``inputs`` with ``args.model`` under the budget guard.

    ``args`` carries model, prices, budget_usd, max_tokens, workers and limit.
    Resumable: passages already in ``output`` are skipped.
    """
    from app.annotation.batch import annotate_batch
    from app.annotation.gold_eval import Prices, RunGuard, write_run_manifest
    from app.annotation.llm import LlmAnnotator, deepseek_transport

    prices = Prices(
        input=args.input_price,
        cached_input=args.cached_input_price,
        output=args.output_price,
    )
    longest = max(len(build_prompt(s, filing=f).text) for s, f in inputs)
    reserve = (longest / 3 * prices.input + args.max_tokens * prices.output) / 1e6
    output.parent.mkdir(parents=True, exist_ok=True)
    guard = RunGuard(
        budget=args.budget_usd,
        prices=prices,
        first_call_reserve=reserve,
        usage_path=output.with_suffix(".usage.jsonl"),
        concurrency=args.workers,
    )
    annotator = LlmAnnotator(
        transport=deepseek_transport(
            args.model, on_usage=guard.record, max_tokens=args.max_tokens
        )
    )
    started = datetime.now(UTC).isoformat(timespec="seconds")
    annotated, failed = annotate_batch(
        [snippet for snippet, _ in inputs],
        annotator=annotator,
        model=args.model,
        output=output,
        sampling_method=sampling_method,
        limit=args.limit,
        filings={snippet.id: filing for snippet, filing in inputs},
        before_each=guard.before_each,
        workers=args.workers,
        on_start=guard.start,
    )
    manifest_path, log = write_run_manifest(
        output,
        guard=guard,
        model=args.model,
        started=started,
        annotated=annotated,
        failed=failed,
        budget_usd=args.budget_usd,
        max_tokens=args.max_tokens,
        workers=args.workers,
        details=details,
    )
    print(
        f"annotated {annotated}, failed {failed}, calls {len(log)}, "
        f"cost ${guard.spent:.4f}"
    )
    print(f"wrote {output.name} and {manifest_path.name} in {output.parent}")


def command_select_audit(args: argparse.Namespace) -> None:
    labels = predicted(read_jsonl(labels_path(args.model)))
    chosen = select_audit(
        labels, share=args.share, rare_below=args.rare_below, seed=args.seed
    )
    reasons = Counter(
        "random" if why == "random" else "rare" for why in chosen.values()
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "first_teacher": args.model,
                "share": args.share,
                "rare_below": args.rare_below,
                "seed": args.seed,
                "ids": list(chosen),
                "reasons": chosen,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"{len(chosen)} passages to audit ({dict(reasons)}); wrote {args.output}")


def command_summary(args: argparse.Namespace) -> None:
    first = predicted(read_jsonl(labels_path(args.model)))
    print(f"{args.model}: {len(first)} labels")
    for label, count in Counter(first.values()).most_common():
        print(f"  {label:<28} {count}")
    second_path = labels_path(args.second)
    if second_path.exists():
        second = predicted(read_jsonl(second_path))
        print(json.dumps(agreement_summary(first, second), indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="annotate pool passages (calls the API)")
    run.add_argument("--model", required=True)
    run.add_argument("--confirm-cost", action="store_true")
    run.add_argument("--ids", type=Path, default=None, help="audit ids file")
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--max-tokens", type=int, default=4096)
    run.add_argument("--budget-usd", type=float, required=True)
    for name in ("--input-price", "--cached-input-price", "--output-price"):
        run.add_argument(name, type=float, required=True)
    run.set_defaults(func=command_run)

    audit = commands.add_parser("select-audit", help="choose the second opinion")
    audit.add_argument("--model", default="deepseek-flash")
    audit.add_argument("--share", type=float, default=0.1)
    audit.add_argument("--rare-below", type=int, default=RARE_BELOW)
    audit.add_argument("--seed", type=int, default=DEFAULT_SEED)
    audit.add_argument("--output", type=Path, default=DEFAULT_AUDIT)
    audit.set_defaults(func=command_select_audit)

    summary = commands.add_parser("summary", help="labels and teacher agreement")
    summary.add_argument("--model", default="deepseek-flash")
    summary.add_argument("--second", default="deepseek-v4-pro")
    summary.set_defaults(func=command_summary)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
