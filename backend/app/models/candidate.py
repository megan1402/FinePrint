"""The Phase 7 candidate for independent evaluation (Phase 9).

A candidate is one or more DistilBERT members trained on **all** eligible gold
(corrected labels) plus all usable silver, combined by mean score, decided at
0.5, followed by the historical-date rule (every date in the passage before the
filing's covered period → ``none``). ``manifest.json`` records the data hashes,
the corrections applied, the spec, the seeds and the Phase 7 cross-validated
estimate, so the checkpoint is never separated from how it was made.

Commands:

* ``train`` — fit the members (local training, no API) into
  ``models/phase7/candidate/``.
* ``predict`` — score a JSONL of passages (``text`` plus ``form``,
  ``filing_date``, ``report_date``). Paths under ``data/test/`` are refused
  without ``--phase9``, so no test passage is scored by accident before the
  Phase 9 evaluation.
* ``benchmark`` — load time, latency, throughput and peak memory for 1..n
  members on silver-pool passages (never test passages).
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import statistics
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any, Final

from app.models.compare_silver import (
    DEFAULT_AUDITOR,
    DEFAULT_POOL,
    DEFAULT_TEACHER,
    _labels,
    _read_jsonl,
    load_silver,
)
from app.models.dataset import DEFAULT_DATASET_PATH, Example
from app.models.phase7 import (
    DEFAULT_CORRECTIONS,
    DEFAULT_OUTPUT,
    PREFIX_TOKENS,
    STAGE2_EPOCHS,
    STAGE2_LEARNING_RATE,
    TEXT_TOKENS,
    Spec,
    before_period,
    prepare,
    spec_of,
    training_config,
    with_metadata,
)
from app.models.quarantine import DEFAULT_QUARANTINE
from app.models.rubric_review import DEFAULT_INDEX, FilingFacts

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_CANDIDATE: Final[Path] = ROOT / "models" / "phase7" / "candidate"
TEST_DIR: Final[Path] = ROOT / "data" / "test"
THRESHOLD: Final[float] = 0.5
RULE: Final[str] = (
    "historical_override v1: every date in the passage before the filing's "
    "covered period (10-Q: quarter, 10-K: year, ending on the period of report)"
    " -> none"
)


# --- Decision ------------------------------------------------------------------


def _date(value: Any) -> date | None:
    if not value:
        return None
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def passage_facts(passage: Mapping[str, Any]) -> FilingFacts | None:
    """Filing facts from a passage row; ``None`` when none are given."""
    if not any(passage.get(k) for k in ("form", "filing_date", "report_date")):
        return None
    return FilingFacts(
        form=passage.get("form"),
        filing_date=_date(passage.get("filing_date")),
        report_date=_date(passage.get("report_date")),
    )


def decide(
    member_scores: Sequence[float], *, rule_fires: bool, threshold: float = THRESHOLD
) -> dict[str, Any]:
    """Mean of the members' scores, decided at ``threshold``, then the rule."""
    score = sum(member_scores) / len(member_scores)
    return {
        "score": round(score, 6),
        "member_scores": [round(s, 6) for s in member_scores],
        "rule_fired": rule_fires,
        "decision": 0 if rule_fires else int(score >= threshold),
    }


# --- Training --------------------------------------------------------------------


@dataclass(frozen=True)
class Member:
    """One trained member of the candidate."""

    seed: int
    path: str


def _cv_estimate(stability: Mapping[str, Any], spec_name: str) -> Any:
    """The seed-ensemble estimate of the family whose runs include `spec_name`."""
    for family in stability.values():
        if isinstance(family, Mapping) and spec_name in family.get("seeds", {}):
            return {
                "family_f1_mean": family.get("f1_mean"),
                "family_f1_sd": family.get("f1_sd"),
                "ensemble": family.get("ensemble"),
            }
    return None


def train_candidate(args: argparse.Namespace) -> Path:
    """Fit every member on all eligible gold + silver; write the manifest."""
    from app.models.train import train

    directory = args.output / args.labels
    spec = replace(spec_of(directory, args.spec), threshold_cv=False)
    setup = prepare(args)
    pool = _read_jsonl(args.pool)
    silver = load_silver(pool, _labels(args.teacher), _labels(args.auditor))
    rows: list[Example] = [*setup.gold, *silver.examples]
    if spec.metadata:
        rows = with_metadata(rows, setup.facts, relation=spec.date_relation)
    target: Path = args.candidate
    target.mkdir(parents=True, exist_ok=True)
    members: list[Member] = []
    for seed in args.seeds:
        member_dir = target / f"seed{seed}"
        member_spec = replace(spec, seed=seed)
        config = training_config(member_spec, args)
        members.append(Member(seed=seed, path=member_dir.name))
        if (member_dir / "config.json").exists():
            print(f"--- seed {seed}: exists, kept ---", flush=True)
            continue
        print(f"--- seed {seed}: {member_spec.describe()} ---", flush=True)
        started = time.monotonic()
        if spec.sequential:
            silver_rows = [e for e in rows if e.label_source.startswith("teacher")]
            gold_rows = [e for e in rows if not e.label_source.startswith("teacher")]
            stage = target / f".stage{seed}"
            train(silver_rows, silver_rows[:1], config=config, output_dir=stage)
            stage2 = replace(
                config, epochs=STAGE2_EPOCHS, learning_rate=STAGE2_LEARNING_RATE
            )
            train(
                gold_rows,
                gold_rows[:1],
                config=stage2,
                output_dir=member_dir,
                init_from=stage,
            )
            shutil.rmtree(stage, ignore_errors=True)
        else:
            train(rows, rows[:1], config=config, output_dir=member_dir)
        print(f"  trained in {time.monotonic() - started:.0f}s", flush=True)
    cv = (
        json.loads((directory / "stability.json").read_text("utf-8"))
        if (directory / "stability.json").exists()
        else {}
    )
    manifest = {
        "name": f"phase7-{args.spec}-x{len(members)}",
        "created": date.today().isoformat(),
        "spec": asdict(spec),
        "describe": spec.describe(),
        "members": [asdict(m) for m in members],
        "aggregation": "mean of member event probabilities",
        "threshold": THRESHOLD,
        "rule": RULE,
        "max_length": TEXT_TOKENS + (PREFIX_TOKENS if spec.metadata else 0),
        "training_rows": len(rows),
        "training_events": sum(e.label for e in rows),
        "label_sources": dict(Counter(e.label_source for e in rows)),
        "provenance": setup.provenance,
        "cv_estimate": _cv_estimate(cv, args.spec),
        "test_sets_used": False,
    }
    (target / "manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n", "utf-8"
    )
    return target


# --- Inference -------------------------------------------------------------------


class Candidate:
    """Loaded members plus the decision rule."""

    def __init__(
        self, directory: Path, *, device: str = "cpu", members: int | None = None
    ) -> None:
        from app.models.train import load_for_inference

        self.manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
        chosen = self.manifest["members"][: members or None]
        self.models = [
            load_for_inference(directory / m["path"], device=device) for m in chosen
        ]
        self.device = device
        self.max_length = int(self.manifest["max_length"])
        self.spec = Spec(**self.manifest["spec"])

    def score(
        self, passages: Sequence[Mapping[str, Any]], *, batch_size: int = 16
    ) -> list[dict[str, Any]]:
        """One decision per passage, in order."""
        from app.models.train import predict

        facts = [passage_facts(p) for p in passages]
        texts = [str(p["text"]) for p in passages]
        if self.spec.metadata:
            examples = [
                Example(
                    canonical_id=str(i),
                    text=t,
                    label=0,
                    ticker=None,
                    group="",
                    section_key=p.get("section_key"),
                )
                for i, (t, p) in enumerate(zip(texts, passages, strict=True))
            ]
            texts = [
                e.text
                for e in with_metadata(
                    examples,
                    {str(i): f for i, f in enumerate(facts)},
                    relation=self.spec.date_relation,
                )
            ]
        per_member = [
            predict(
                tokenizer,
                model,
                texts,
                max_length=self.max_length,
                device=self.device,
                batch_size=batch_size,
            )
            for tokenizer, model in self.models
        ]
        return [
            decide(
                [scores[i] for scores in per_member],
                rule_fires=bool(before_period(str(passages[i]["text"]), facts[i])),
            )
            for i in range(len(passages))
        ]


def refuse_test_paths(path: Path, *, phase9: bool) -> None:
    """Raise unless ``phase9`` when ``path`` is inside ``data/test``."""
    if not phase9 and TEST_DIR in path.resolve().parents:
        raise SystemExit(
            f"{path} is a held-out test file. Score it only in the Phase 9 "
            "evaluation, with --phase9."
        )


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux kilobytes.
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3


def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Time and memory for ``--members`` members on silver-pool passages."""
    passages = [
        {"text": row["text"]} for row in _read_jsonl(args.pool)[: args.passages]
    ]
    started = time.perf_counter()
    candidate = Candidate(args.candidate, device=args.device, members=args.members)
    loaded = time.perf_counter() - started
    candidate.score(passages[:16])  # warm-up
    single: list[float] = []
    for passage in passages[: args.single]:
        t0 = time.perf_counter()
        candidate.score([passage], batch_size=1)
        single.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    candidate.score(passages, batch_size=16)
    batch_seconds = time.perf_counter() - t0
    return {
        "device": args.device,
        "members": len(candidate.models),
        "load_seconds": round(loaded, 2),
        "latency_ms_p50": round(1000 * statistics.median(single), 1),
        "latency_ms_p90": round(1000 * sorted(single)[int(0.9 * len(single)) - 1], 1),
        "throughput_per_s": round(len(passages) / batch_seconds, 1),
        "passages": len(passages),
        "peak_rss_mb": round(_peak_rss_mb(), 0),
        "weights_mb": round(
            sum(
                (args.candidate / m["path"] / "model.safetensors").stat().st_size
                for m in candidate.manifest["members"][: len(candidate.models)]
            )
            / 1e6,
            0,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("train", "predict", "benchmark"))
    parser.add_argument("--spec", default="baseline")
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261129, 1, 2])
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--labels", default="corrected")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--quarantine", type=Path, default=DEFAULT_QUARANTINE)
    parser.add_argument("--corrections", type=Path, default=DEFAULT_CORRECTIONS)
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--auditor", type=Path, default=DEFAULT_AUDITOR)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--phase9", action="store_true")
    parser.add_argument("--members", type=int, default=None)
    parser.add_argument("--passages", type=int, default=256)
    parser.add_argument("--single", type=int, default=64)
    args = parser.parse_args()

    if args.command == "train":
        print(f"wrote {train_candidate(args)}")
    elif args.command == "predict":
        if args.input is None or args.predictions is None:
            raise SystemExit("predict needs --input and --predictions.")
        refuse_test_paths(args.input, phase9=args.phase9)
        passages = _read_jsonl(args.input)
        results = Candidate(args.candidate, device=args.device).score(passages)
        with args.predictions.open("w", encoding="utf-8") as handle:
            for passage, result in zip(passages, results, strict=True):
                handle.write(json.dumps({"id": passage.get("id"), **result}) + "\n")
        print(f"wrote {args.predictions}")
    else:
        print(json.dumps(benchmark(args)))


if __name__ == "__main__":
    main()
