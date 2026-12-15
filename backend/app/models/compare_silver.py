"""Phase 6, step 4: does teacher-labelled silver data help the binary students?

Three training regimes, each scored on the **same** human-labelled rows:

* **gold** — the eligible gold rows of the other folds (the Phase 2 setup);
* **silver** — DeepSeek-flash labels on the silver pool, no gold at all;
* **combined** — both.

Protocol
--------
* Evaluation rows: the consolidated gold set without ``skip`` rows and without
  the quarantined rows (``data/consolidated/quarantine.jsonl``). They are split
  once into stratified grouped folds (groups join an issuer's rows and
  near-duplicates), and every regime uses those folds.
* For each fold, a silver row is dropped from training when it shares an
  issuer or a filing with that fold's evaluation rows, or is a near-duplicate
  of one (word-set Jaccard >= 0.6). A leakage check on the final training set
  must come back empty before anything is fitted.
* Silver rows are excluded entirely when the teacher abstained (``skip``) or
  when the second-opinion teacher (deepseek-v4-pro) audited the row and gave a
  different label.
* Gold labels are never replaced by teacher labels. Every row keeps its
  ``label_source`` (``human`` or ``teacher:<model>``).
* One operating point, threshold 0.5, fixed in advance; average precision is
  threshold-free. No nested thresholds: they would multiply the transformer
  fits by four, and the question here is the effect of the data.
* Silver vs gold is tested with a paired bootstrap over evaluation groups.

Reserved test issuers are refused at load time, gold and silver alike.

Outputs go to ``data/models/phase6/`` (fits are cached there, so a long run
resumes); final checkpoints trained on all eligible rows go to
``models/phase6/<regime>/<model>`` with ``--save-final``.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from sklearn.metrics import average_precision_score

from app.evaluation.gold import NONE_LABEL, SKIP_LABEL
from app.evaluation.reserved import reserved_in
from app.models.compare_binary import (
    MPS_LOW_WATERMARK,
    PRIMARY_THRESHOLD,
    FitCache,
    FitPredict,
    ModelRun,
    _versions,
    dataset_hash,
    folds_hash,
    load_run,
    model_metrics,
    run_trained,
    save_run,
    tfidf_fit_predict,
    transformer_fit_predict,
)
from app.models.consolidate import normalise
from app.models.crossval import (
    DEFAULT_FOLDS,
    DEFAULT_MIN_POSITIVES,
    Fold,
    choose_fold_count,
    describe_folds,
    fold_assignments,
    grouped_folds,
    leakage_report,
)
from app.models.dataset import (
    DEFAULT_DATASET_PATH,
    EVENT,
    NON_EVENT,
    Example,
    load_examples,
)
from app.models.metrics import evaluate
from app.models.quarantine import DEFAULT_QUARANTINE, load_quarantine
from app.models.train import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_LENGTH,
    DEFAULT_SEED,
    DISTILBERT,
    FINBERT,
    TrainingConfig,
)

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
SILVER_DIR: Final[Path] = ROOT / "data" / "silver"
DEFAULT_POOL: Final[Path] = SILVER_DIR / "pool_v1.jsonl"
DEFAULT_TEACHER: Final[Path] = (
    SILVER_DIR / "labels" / "deepseek-flash_2026-12-10.1.jsonl"
)
DEFAULT_AUDITOR: Final[Path] = (
    SILVER_DIR / "labels" / "deepseek-v4-pro_2026-12-10.1.jsonl"
)
DEFAULT_GOLD_TEACHER: Final[Path] = (
    ROOT / "tests" / "fixtures" / "llm_gold_deepseek-flash_2026-12-10.1.jsonl"
)
DEFAULT_OUTPUT: Final[Path] = ROOT / "data" / "models" / "phase6"
DEFAULT_CHECKPOINTS: Final[Path] = ROOT / "models" / "phase6"

REGIMES: Final[tuple[str, ...]] = ("gold", "silver", "combined")
MODELS: Final[tuple[str, ...]] = ("tfidf", "distilbert", "finbert")

#: Word-set Jaccard at or above which a silver row counts as a near-duplicate
#: of an evaluation row (the leakage report's threshold).
NEAR_DUPLICATE: Final[float] = 0.6

BOOTSTRAP_SAMPLES: Final[int] = 2000
BOOTSTRAP_SEED: Final[int] = 20261213


# --- Data ----------------------------------------------------------------------


@dataclass(frozen=True)
class Silver:
    """Silver training rows and why the others were left out."""

    examples: list[Example]
    accessions: dict[str, str]
    excluded: dict[str, int]
    audited: int
    audit_agreed: int


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _labels(path: Path) -> dict[str, str]:
    return {
        row["passage_id"]: str(row["annotation"]["event_type"])
        for row in _read_jsonl(path)
    }


def load_silver(
    pool: Sequence[Mapping[str, Any]],
    teacher: Mapping[str, str],
    auditor: Mapping[str, str],
    *,
    teacher_name: str = "deepseek-flash",
) -> Silver:
    """Pool rows with a usable teacher label, as binary examples.

    Raises
    ------
    ValueError
        If the pool holds a reserved test issuer.
    """
    leaked = reserved_in(row["ticker"] for row in pool)
    if leaked:
        raise ValueError(f"Silver pool includes reserved test issuers: {leaked}.")
    excluded: Counter[str] = Counter()
    examples: list[Example] = []
    accessions: dict[str, str] = {}
    audited = agreed = 0
    for row in pool:
        passage = row["id"]
        label = teacher.get(passage)
        if label is None:
            excluded["unlabelled"] += 1
            continue
        second = auditor.get(passage)
        if second is not None:
            audited += 1
            agreed += second == label
        if label == SKIP_LABEL:
            excluded["teacher_skip"] += 1
            continue
        if second is not None and second != label:
            excluded["teacher_disagreement"] += 1
            continue
        accessions[passage] = row["accession_number"]
        examples.append(
            Example(
                canonical_id=passage,
                text=row["text"],
                label=NON_EVENT if label == NONE_LABEL else EVENT,
                group=f"ticker:{row['ticker']}",
                ticker=row["ticker"],
                reviewed_label=label,
                original_labels=(label,) if second is None else (label, second),
                source_files=(f"silver:{row.get('stratum', '')}",),
                source_ids=(passage,),
                section_key=row.get("section_key"),
                label_source=f"teacher:{teacher_name}",
            )
        )
    return Silver(examples, accessions, dict(excluded), audited, agreed)


def eligible_gold(
    dataset: Path, quarantine: set[str]
) -> tuple[list[Example], dict[str, set[str]], int]:
    """Gold rows usable for training and evaluation, their filings, and how
    many quarantined rows were left out."""
    examples = load_examples(dataset)
    leaked = reserved_in(e.ticker for e in examples if e.ticker)
    if leaked:
        raise ValueError(f"Gold includes reserved test issuers: {leaked}.")
    kept = [e for e in examples if e.canonical_id not in quarantine]
    accessions = {
        row["canonical_id"]: {a for a in row.get("accession_numbers", []) if a}
        for row in _read_jsonl(dataset)
    }
    return kept, accessions, len(examples) - len(kept)


def _tokens(text: str) -> frozenset[str]:
    return frozenset(normalise(text).split())


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def silver_for_fold(
    silver: Sequence[Example],
    validation: Sequence[Example],
    *,
    silver_accessions: Mapping[str, str],
    gold_accessions: Mapping[str, set[str]],
    threshold: float = NEAR_DUPLICATE,
) -> tuple[list[Example], dict[str, int]]:
    """Silver rows that share no issuer, filing or near-duplicate text with
    ``validation``, and counts of those dropped (by first reason)."""
    tickers = {e.ticker for e in validation if e.ticker}
    filings = set().union(
        *(gold_accessions.get(e.canonical_id, set()) for e in validation)
    )
    texts = [_tokens(e.text) for e in validation]
    kept: list[Example] = []
    dropped: Counter[str] = Counter()
    for example in silver:
        if example.ticker in tickers:
            dropped["issuer"] += 1
        elif silver_accessions.get(example.canonical_id) in filings:
            dropped["filing"] += 1
        elif any(_jaccard(_tokens(example.text), t) >= threshold for t in texts):
            dropped["near_duplicate"] += 1
        else:
            kept.append(example)
    return kept, dict(dropped)


def regime_folds(
    regime: str,
    folds: Sequence[Fold],
    silver_by_fold: Mapping[int, Sequence[Example]],
) -> list[Fold]:
    """``folds`` with the training rows ``regime`` uses; validation unchanged."""
    if regime not in REGIMES:
        raise ValueError(f"Unknown regime {regime!r}; expected one of {REGIMES}.")
    result = []
    for fold in folds:
        silver = list(silver_by_fold[fold.index])
        train = {
            "gold": list(fold.train),
            "silver": silver,
            "combined": [*fold.train, *silver],
        }[regime]
        result.append(Fold(index=fold.index, train=train, validation=fold.validation))
    return result


def training_leakage(
    folds: Sequence[Fold],
    *,
    accessions: Mapping[str, set[str]],
) -> dict[str, list[str]]:
    """Validation rows related to their fold's training rows (should be none).

    Extends :func:`leakage_report` (groups, issuers, exact text, Jaccard
    >= 0.6) with shared filings, across gold and silver training rows.
    """
    report = leakage_report(folds, near_duplicate_threshold=NEAR_DUPLICATE)
    filing_overlap: list[str] = []
    for fold in folds:
        train_filings = set().union(
            *(accessions.get(e.canonical_id, set()) for e in fold.train)
        )
        filing_overlap.extend(
            e.canonical_id
            for e in fold.validation
            if accessions.get(e.canonical_id, set()) & train_filings
        )
    return {
        "group_overlap": list(report["group_overlap"]),  # type: ignore[call-overload]
        "ticker_overlap": list(report["ticker_overlap"]),  # type: ignore[call-overload]
        "text_overlap": list(report["text_overlap"]),  # type: ignore[call-overload]
        "near_duplicates": [
            str(pair["validation_id"])
            for pair in report["similar_pairs"]  # type: ignore[attr-defined]
        ],
        "filing_overlap": filing_overlap,
    }


# --- Statistics -------------------------------------------------------------------


def _f1(labels: np.ndarray, predicted: np.ndarray) -> float:
    tp = float(np.sum((predicted == 1) & (labels == 1)))
    fp = float(np.sum((predicted == 1) & (labels == 0)))
    fn = float(np.sum((predicted == 0) & (labels == 1)))
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def paired_bootstrap(
    labels: Sequence[int],
    groups: Sequence[str],
    baseline: tuple[Sequence[float], Sequence[int]],
    candidate: tuple[Sequence[float], Sequence[int]],
    *,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, float]]:
    """Candidate minus baseline, for F1 (at the decisions) and average
    precision (from the scores), resampling evaluation **groups** with
    replacement so that related rows move together.

    Returns the observed difference, a 95% percentile interval and the share of
    resamples in which the candidate is not better.
    """
    y = np.asarray(labels, dtype=int)
    base_s, base_p = (np.asarray(v, dtype=float) for v in baseline)
    cand_s, cand_p = (np.asarray(v, dtype=float) for v in candidate)
    members: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        members.setdefault(group, []).append(index)
    keys = sorted(members)
    rng = random.Random(seed)

    def deltas(idx: np.ndarray) -> tuple[float, float] | None:
        yy = y[idx]
        if yy.min() == yy.max():
            return None  # AP is undefined without both classes
        f1 = _f1(yy, cand_p[idx].astype(int)) - _f1(yy, base_p[idx].astype(int))
        ap = float(average_precision_score(yy, cand_s[idx])) - float(
            average_precision_score(yy, base_s[idx])
        )
        return f1, ap

    observed = deltas(np.arange(len(y)))
    assert observed is not None
    draws: list[tuple[float, float]] = []
    while len(draws) < samples:
        picked = [rng.choice(keys) for _ in keys]
        idx = np.asarray([i for key in picked for i in members[key]])
        result = deltas(idx)
        if result is not None:
            draws.append(result)
    out: dict[str, dict[str, float]] = {}
    for position, name in enumerate(("f1", "average_precision")):
        values = np.asarray([d[position] for d in draws])
        out[name] = {
            "delta": round(observed[position], 4),
            "low": round(float(np.percentile(values, 2.5)), 4),
            "high": round(float(np.percentile(values, 97.5)), 4),
            "p_not_better": round(float(np.mean(values <= 0)), 4),
        }
    return out


# --- Reports ------------------------------------------------------------------------


def teacher_reference(examples: Sequence[Example], path: Path) -> dict[str, Any] | None:
    """DeepSeek-flash's stored gold answers, scored on the same rows.

    A ``skip`` answer counts as ``none``: the student must decide every row.
    """
    if not path.exists():
        return None
    answers = _labels(path)
    rows = [e for e in examples if e.canonical_id in answers]
    if not rows:
        return None
    predicted = [
        int(answers[e.canonical_id] not in (NONE_LABEL, SKIP_LABEL)) for e in rows
    ]
    metrics = evaluate(
        [e.label for e in rows], [float(p) for p in predicted], predictions=predicted
    )
    return {"rows": len(rows), "of": len(examples), **_point(metrics)}


def _point(metrics: Any) -> dict[str, Any]:
    keep = ("precision", "recall", "f1", "pr_auc", "tp", "fp", "fn", "tn")
    return {key: getattr(metrics, key) for key in keep}


def error_analysis(
    examples: Sequence[Example], runs: Mapping[tuple[str, str], ModelRun]
) -> list[str]:
    """Per model: errors by gold label for each regime, and which rows silver
    fixes or breaks relative to gold-only."""
    lines = ["# Phase 6 — student error analysis (threshold 0.5)", ""]
    by_id = {e.canonical_id: e for e in examples}
    for model in MODELS:
        if (model, "gold") not in runs:
            continue
        lines += [f"## {model}", "", "| regime | FP | FN | FN by gold label |"]
        lines.append("|---|---|---|---|")
        wrong: dict[str, set[str]] = {}
        for regime in REGIMES:
            run = runs.get((model, regime))
            if run is None:
                continue
            wrong[regime] = {
                cid for cid, e in by_id.items() if run.primary[cid] != e.label
            }
            fp = sum(1 for cid in wrong[regime] if by_id[cid].label == 0)
            fn_labels = Counter(
                by_id[cid].reviewed_label
                for cid in wrong[regime]
                if by_id[cid].label == 1
            )
            lines.append(
                f"| {regime} | {fp} | {sum(fn_labels.values())} | "
                f"{dict(fn_labels.most_common())} |"
            )
        lines.append("")
        for regime in ("silver", "combined"):
            if regime not in wrong:
                continue
            fixed = sorted(wrong["gold"] - wrong[regime])
            broke = sorted(wrong[regime] - wrong["gold"])
            lines += [
                f"**{regime} vs gold:** fixes {len(fixed)}, breaks {len(broke)}.",
                "",
                "| change | gold label | ticker | text |",
                "|---|---|---|---|",
            ]
            for kind, ids in (("fixed", fixed), ("broke", broke)):
                for cid in ids:
                    e = by_id[cid]
                    text = e.text.replace("|", "/").replace("\n", " ")
                    text = text if len(text) <= 200 else text[:197] + "..."
                    lines.append(
                        f"| {kind} | {e.reviewed_label} | {e.ticker} | {text} |"
                    )
            lines.append("")
    return lines


def write_report(
    metrics: Mapping[tuple[str, str], Mapping[str, Any]],
    comparisons: Mapping[str, Mapping[str, Any]],
    reference: Mapping[str, Any] | None,
    config: Mapping[str, Any],
    path: Path,
) -> None:
    counts = config["counts"]
    lines = [
        "# Phase 6 — binary students: gold vs silver vs combined",
        "",
        f"Evaluation: {counts['gold_eligible']} human-labelled gold rows "
        f"({counts['gold_events']} events), {config['folds']} issuer-grouped "
        f"folds `{config['folds_hash']}`; {counts['gold_quarantined']} "
        "quarantined rows and all skips excluded. Silver: "
        f"{counts['silver_usable']} teacher rows ({counts['silver_events']} "
        f"events) after excluding {counts['silver_excluded']}. "
        "Threshold 0.5; AP is threshold-free.",
        "",
        "## Pooled out-of-fold metrics on the gold evaluation rows",
        "",
        "| model | regime | train rows (mean) | precision | recall | F1 | AP | "
        "TP | FP | FN | TN |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (model, regime), m in metrics.items():
        p = m["primary"]["pooled"]
        lines.append(
            f"| {model} | {regime} | {m['train_rows']:.0f} | {p['precision']:.3f} | "
            f"{p['recall']:.3f} | {p['f1']:.3f} | {p['pr_auc']:.3f} | "
            f"{p['tp']} | {p['fp']} | {p['fn']} | {p['tn']} |"
        )
    if reference:
        lines.append(
            f"| deepseek-flash (teacher) | — | — | {reference['precision']:.3f} | "
            f"{reference['recall']:.3f} | {reference['f1']:.3f} | — | "
            f"{reference['tp']} | {reference['fp']} | {reference['fn']} | "
            f"{reference['tn']} |"
        )
        lines += [
            "",
            f"The teacher row covers {reference['rows']} of {reference['of']} "
            "rows; its skips count as none.",
        ]
    lines += [
        "",
        "## Does silver help? Paired group bootstrap vs gold-only",
        "",
        f"{BOOTSTRAP_SAMPLES} resamples of evaluation groups; 95% intervals.",
        "",
        "| model | regime | ΔF1 [95% CI] | P(ΔF1 ≤ 0) | ΔAP [95% CI] | P(ΔAP ≤ 0) |",
        "|---|---|---|---|---|---|",
    ]
    for key, c in comparisons.items():
        model, regime = key.split("/")
        f1, ap = c["f1"], c["average_precision"]
        lines.append(
            f"| {model} | {regime} | {f1['delta']:+.3f} [{f1['low']:+.3f}, "
            f"{f1['high']:+.3f}] | {f1['p_not_better']:.3f} | {ap['delta']:+.3f} "
            f"[{ap['low']:+.3f}, {ap['high']:+.3f}] | {ap['p_not_better']:.3f} |"
        )
    lines += ["", "## Silver rows dropped per fold (leakage guard)", ""]
    for fold, dropped in config["silver_dropped_per_fold"].items():
        lines.append(f"- fold {fold}: {dropped}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- Entry point -----------------------------------------------------------------


def save_tfidf(examples: Sequence[Example], directory: Path) -> None:
    from app.models.tfidf import TfidfBaseline

    directory.mkdir(parents=True, exist_ok=True)
    model = TfidfBaseline.fit(examples)
    with (directory / "model.pkl").open("wb") as handle:
        pickle.dump(model, handle)


def main() -> None:  # noqa: C901 - a linear script
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", MPS_LOW_WATERMARK)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--quarantine", type=Path, default=DEFAULT_QUARANTINE)
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--auditor", type=Path, default=DEFAULT_AUDITOR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_CHECKPOINTS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--regimes", nargs="+", choices=REGIMES, default=list(REGIMES))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--save-final",
        action="store_true",
        help="after CV, fit each model on all eligible rows and save it",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="build folds and the leakage report, fit nothing",
    )
    args = parser.parse_args()

    gold, gold_accessions, quarantined = eligible_gold(
        args.dataset, load_quarantine(args.quarantine)
    )
    silver = load_silver(
        _read_jsonl(args.pool), _labels(args.teacher), _labels(args.auditor)
    )
    k = choose_fold_count(
        gold, max_folds=DEFAULT_FOLDS, min_positives=DEFAULT_MIN_POSITIVES
    )
    folds = grouped_folds(gold, folds=k)
    assignments = fold_assignments(folds)
    digest = folds_hash(assignments)
    print(describe_folds(folds))

    accessions: dict[str, set[str]] = {
        **gold_accessions,
        **{cid: {acc} for cid, acc in silver.accessions.items()},
    }
    silver_by_fold: dict[int, list[Example]] = {}
    dropped: dict[int, dict[str, int]] = {}
    for fold in folds:
        silver_by_fold[fold.index], dropped[fold.index] = silver_for_fold(
            silver.examples,
            fold.validation,
            silver_accessions=silver.accessions,
            gold_accessions=gold_accessions,
        )
    leakage = {
        regime: training_leakage(
            regime_folds(regime, folds, silver_by_fold), accessions=accessions
        )
        for regime in REGIMES
    }
    found = {
        f"{regime}.{check}": len(ids)
        for regime, checks in leakage.items()
        for check, ids in checks.items()
        if ids
    }
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)
    (output / "leakage.json").write_text(
        json.dumps(leakage, indent=1) + "\n", encoding="utf-8"
    )
    if found:
        raise SystemExit(f"Leakage check failed {found}; refusing to train.")
    print("leakage: none (groups, issuers, filings, exact and near-duplicate text)")

    silver_events = sum(e.label for e in silver.examples)
    config: dict[str, Any] = {
        "dataset": str(args.dataset.relative_to(ROOT)),
        "dataset_sha256": dataset_hash(args.dataset),
        "pool_sha256": dataset_hash(args.pool),
        "teacher_sha256": dataset_hash(args.teacher),
        "auditor_sha256": dataset_hash(args.auditor),
        "folds": k,
        "folds_hash": digest,
        "counts": {
            "gold_eligible": len(gold),
            "gold_events": sum(e.label for e in gold),
            "gold_quarantined": quarantined,
            "silver_usable": len(silver.examples),
            "silver_events": silver_events,
            "silver_excluded": silver.excluded,
            "silver_audited": silver.audited,
            "silver_audit_agreed": silver.audit_agreed,
        },
        "silver_dropped_per_fold": dropped,
        "silver_train_rows_per_fold": {
            fold: len(rows) for fold, rows in silver_by_fold.items()
        },
        "near_duplicate_threshold": NEAR_DUPLICATE,
        "threshold": PRIMARY_THRESHOLD,
        "transformers": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "max_length": args.max_length,
            "seed": args.seed,
            "device": args.device,
        },
        "versions": _versions(),
    }
    (output / "config.json").write_text(
        json.dumps(config, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(config["counts"]))
    (output / "folds.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "canonical_id": e.canonical_id,
                    "fold": assignments[e.canonical_id],
                    "group": e.group,
                    "ticker": e.ticker,
                    "label": e.label,
                    "reviewed_label": e.reviewed_label,
                    "label_source": e.label_source,
                }
            )
            for e in gold
        )
        + "\n",
        encoding="utf-8",
    )
    if args.prepare_only:
        return

    def fitter(model: str) -> tuple[FitPredict, str]:
        if model == "tfidf":
            return tfidf_fit_predict, "tfidf"
        training = TrainingConfig(
            model_name=FINBERT if model == "finbert" else DISTILBERT,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            max_length=args.max_length,
            seed=args.seed,
            device=args.device,
        )
        return transformer_fit_predict(training), training.to_json()

    data_salt = "|".join(
        config[key]
        for key in ("dataset_sha256", "pool_sha256", "teacher_sha256", "auditor_sha256")
    )
    runs: dict[tuple[str, str], ModelRun] = {}
    for model in MODELS:
        fit, salt = fitter(model)
        for regime in REGIMES:
            path = output / "runs" / f"{model}_{regime}.json"
            if model not in args.models or regime not in args.regimes:
                saved = load_run(path, fold_digest=digest)
                if saved is not None:
                    runs[(model, regime)] = saved
                continue
            print(f"--- {model} / {regime} ---")
            cache = FitCache(
                fit,
                output / "fits" / model / regime,
                salt=f"{salt}|{digest}|{data_salt}",
            )
            run = run_trained(
                f"{model}/{regime}",
                regime_folds(regime, folds, silver_by_fold),
                cache,
                nested=False,
            )
            print(f"  reused {cache.hits} cached fit(s)")
            save_run(run, path, fold_digest=digest)
            runs[(model, regime)] = run

    metrics: dict[tuple[str, str], dict[str, Any]] = {}
    for (model, regime), run in runs.items():
        folds_for = regime_folds(regime, folds, silver_by_fold)
        metrics[(model, regime)] = model_metrics(run, folds_for, gold) | {
            "train_rows": float(np.mean([len(f.train) for f in folds_for]))
        }
    labels = [e.label for e in gold]
    groups = [e.group for e in gold]

    def vectors(run: ModelRun) -> tuple[list[float], list[int]]:
        return (
            [run.scores[e.canonical_id] for e in gold],
            [run.primary[e.canonical_id] for e in gold],
        )

    comparisons: dict[str, dict[str, Any]] = {}
    for (model, regime), run in runs.items():
        if regime == "gold" or (model, "gold") not in runs:
            continue
        comparisons[f"{model}/{regime}"] = paired_bootstrap(
            labels, groups, vectors(runs[(model, "gold")]), vectors(run)
        )
    reference = teacher_reference(gold, DEFAULT_GOLD_TEACHER)
    (output / "metrics.json").write_text(
        json.dumps(
            {
                "models": {f"{m}/{r}": v for (m, r), v in metrics.items()},
                "bootstrap_vs_gold": comparisons,
                "teacher_reference": reference,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    with (output / "oof_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for e in gold:
            row: dict[str, Any] = {
                "canonical_id": e.canonical_id,
                "fold": assignments[e.canonical_id],
                "label": e.label,
                "reviewed_label": e.reviewed_label,
                "label_source": e.label_source,
                "ticker": e.ticker,
            }
            for (model, regime), run in runs.items():
                row[f"{model}/{regime}"] = {
                    "score": round(run.scores[e.canonical_id], 6),
                    "primary": run.primary[e.canonical_id],
                }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_report(metrics, comparisons, reference, config, output / "report.md")
    (output / "error_analysis.md").write_text(
        "\n".join(error_analysis(gold, runs)) + "\n", encoding="utf-8"
    )
    print((output / "report.md").read_text(encoding="utf-8"))

    if args.save_final:
        everything = {
            "gold": gold,
            "silver": silver.examples,
            "combined": [*gold, *silver.examples],
        }
        for model in args.models:
            for regime in args.regimes:
                target = args.checkpoints / regime / model
                if (target / "config.json").exists() or (target / "model.pkl").exists():
                    continue
                print(f"--- final {model} / {regime} -> {target} ---")
                rows = everything[regime]
                if model == "tfidf":
                    save_tfidf(rows, target)
                else:
                    from app.models.train import train

                    fit_config = json.loads(fitter(model)[1])
                    train(
                        rows,
                        rows[:1],
                        config=TrainingConfig(**fit_config),
                        output_dir=target,
                    )
                (target / "provenance.json").write_text(
                    json.dumps(
                        {
                            "regime": regime,
                            "rows": len(rows),
                            "events": sum(e.label for e in rows),
                            "label_sources": dict(
                                Counter(e.label_source for e in rows)
                            ),
                            **{k: config[k] for k in config if k.endswith("sha256")},
                        },
                        indent=1,
                    )
                    + "\n",
                    encoding="utf-8",
                )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
