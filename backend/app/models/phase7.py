"""Phase 7: DistilBERT training-method experiments on the Phase 6 protocol.

Every experiment is scored on the same 269 eligible gold rows, in the same four
issuer-grouped folds as Phase 6 (hash ``5eab9c0f78c30140``; folds are built
from the original labels and checked against that hash, so a label correction
never moves a row between folds). Silver rows are filtered per fold exactly as
in Phase 6 (issuer, filing and near-duplicate exclusion), on the raw passage
text, before any metadata is added.

Experiments (each a :class:`Spec`):

* ``baseline`` — Phase 6 ``distilbert/combined``: gold + Flash silver, text only.
* ``e71_metadata`` — the passage prefixed with the filing's form, filing date,
  period of report and section: the same facts DeepSeek's prompt receives.
* ``e72_confident_silver`` — 7.1, without silver rows Flash marked
  ``requires_review``.
* ``e73_gold_x3`` — 7.1, with every gold training row repeated three times.
* ``e74_sequential`` — 7.1, fine-tuned on silver first, then on gold.
* ``--threshold-cv`` (7.5) — choose the decision threshold by F1 in grouped CV
  inside each training fold; never on evaluation or test rows.
* ``--seed`` (7.6) — repeat a configuration with another seed.

Gold labels come from ``dataset.jsonl``; ``--labels corrected`` applies the
**approved** rows of ``gold_corrections.jsonl`` (proposals change nothing).

For metadata runs a counterfactual **temporal probe** is scored by the same
fold models: each dated evaluation row is also scored with fabricated filing
facts that put its latest date inside the covered period, and with facts that
put it three years before. A model that has learned temporal relevance scores
the in-period copy higher. The probe rows are only scored, never trained on.

Outputs: ``data/models/phase7/<labels>/<name>/`` (``run.json``, ``metrics.json``,
``oof.jsonl``, ``probe.json``, ``config.json``); ``report`` writes
``data/models/phase7/<labels>/report.md``. Fits are cached and resumable.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Final

import numpy as np

from app.jsonl import read_jsonl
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
    transformer_fit_predict,
)
from app.models.compare_silver import (
    DEFAULT_AUDITOR,
    DEFAULT_GOLD_TEACHER,
    DEFAULT_POOL,
    DEFAULT_TEACHER,
    _labels,
    eligible_gold,
    load_silver,
    paired_bootstrap,
    regime_folds,
    silver_for_fold,
    teacher_reference,
    training_leakage,
)
from app.models.crossval import (
    DEFAULT_FOLDS,
    DEFAULT_MIN_POSITIVES,
    Fold,
    choose_fold_count,
    fold_assignments,
    grouped_folds,
)
from app.models.dataset import DEFAULT_DATASET_PATH, EVENT, Example
from app.models.gold_corrections import (
    DEFAULT_CORRECTIONS,
    apply_corrections,
    approved,
    corrections_hash,
    load_corrections,
)
from app.models.metrics import evaluate
from app.models.quarantine import DEFAULT_QUARANTINE, load_quarantine
from app.models.rubric_review import (
    DEFAULT_INDEX,
    FilingFacts,
    covered_period_start,
    load_filing_facts,
    mentioned_dates,
)
from app.models.train import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_SEED,
    DISTILBERT,
    TrainingConfig,
    train,
)

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT: Final[Path] = ROOT / "data" / "models" / "phase7"
PHASE6: Final[Path] = ROOT / "data" / "models" / "phase6"
#: Phase 6's fold assignment; Phase 7 refuses to run on any other.
PHASE6_FOLDS_HASH: Final[str] = "5eab9c0f78c30140"
#: Phase 6's token budget for the passage.
TEXT_TOKENS: Final[int] = 128
#: Extra tokens for the metadata prefix (at most 25 in practice), so the
#: passage keeps its 128. A multiple of the tokenizer's padding multiple, 32.
PREFIX_TOKENS: Final[int] = 32
#: The rubric's past-event cut-off for the probe: three years before.
PROBE_PAST_DAYS: Final[int] = 3 * 365
#: Days between period end and filing in the probe's fabricated facts.
PROBE_FILING_LAG: Final[int] = 35
THRESHOLD_METRIC: Final[str] = "f1"
LABELS: Final[tuple[str, ...]] = ("original", "corrected")


@dataclass(frozen=True)
class Spec:
    """One experiment's training choices; the evaluation never changes."""

    metadata: bool = False
    date_relation: bool = False
    confident_silver: bool = False
    gold_weight: int = 1
    sequential: bool = False
    threshold_cv: bool = False
    seed: int = DEFAULT_SEED

    def describe(self) -> str:
        parts = [
            "metadata prefix" if self.metadata else "text only",
            *(["date relation"] if self.date_relation else []),
            "confident silver" if self.confident_silver else "all agreed silver",
        ]
        if self.gold_weight > 1:
            parts.append(f"gold x{self.gold_weight}")
        if self.sequential:
            parts.append("silver then gold")
        if self.threshold_cv:
            parts.append("inner-CV F1 threshold")
        parts.append(f"seed {self.seed}")
        return ", ".join(parts)


EXPERIMENTS: Final[dict[str, Spec]] = {
    "baseline": Spec(),
    "e71_metadata": Spec(metadata=True),
    "e71b_date_relation": Spec(metadata=True, date_relation=True),
}

#: 7.2-7.4, each applied alone on top of the 7.1 variant given by ``--on``, so
#: each one's contribution is measured against the same base.
MODIFIERS: Final[dict[str, dict[str, Any]]] = {
    "e72_confident_silver": {"confident_silver": True},
    "e73_gold_x3": {"gold_weight": 3},
    "e74_sequential": {"sequential": True},
}


def finished_metrics(directory: Path, name: str) -> dict[str, Any] | None:
    """A finished experiment's ``metrics.json``, or ``None``."""
    path = directory / name / "metrics.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def spec_of(directory: Path, name: str) -> Spec:
    """The spec a finished experiment ran with, else the named preset."""
    done = finished_metrics(directory, name)
    if done is not None:
        return Spec(**done["spec"])
    if name not in EXPERIMENTS:
        raise SystemExit(f"Unknown experiment {name!r} and no finished run of it.")
    return EXPERIMENTS[name]


def pooled_f1(summary: Mapping[str, Any]) -> float:
    """Pooled F1 of the deployed decision: with the historical rule when it
    has been applied, else at the experiment's own operating point."""
    if "rule" in summary:
        return float(summary["rule"]["pooled"]["f1"])
    point = "precision_first" if summary["spec"]["threshold_cv"] else "primary"
    return float(summary["metrics"][point]["pooled"]["f1"])


def best_of(directory: Path, names: Sequence[str]) -> str:
    """The finished experiment with the highest pooled F1; ties go to the
    earlier name (the simpler configuration, listed first)."""
    scored = [
        (pooled_f1(m), -i, n)
        for i, n in enumerate(names)
        if (m := finished_metrics(directory, n)) is not None
    ]
    if not scored:
        raise SystemExit(f"None of {list(names)} has finished in {directory}.")
    return max(scored)[2]


# --- Inputs --------------------------------------------------------------------


def metadata_prefix(facts: FilingFacts | None, section: str | None) -> str:
    """The filing facts DeepSeek's prompt receives, as a text prefix."""
    form = (facts.form if facts else None) or "unknown"
    filed = (facts.filing_date if facts else None) or "unknown"
    period = (facts.report_date if facts else None) or "unknown"
    return f"{form} filed {filed} period {period} {section or 'unknown'} | "


def date_relation(text: str, facts: FilingFacts | None) -> str:
    """Where the passage's dates fall against the filing's covered period.

    Computed from the text and the filing facts only (never a label), so it is
    available at inference. One of ``before period``, ``partly before``,
    ``in period``, ``no date`` or ``no filing facts``.
    """
    days = mentioned_dates(text)
    start = covered_period_start(facts) if facts else None
    if start is None:
        return "no filing facts"
    if not days:
        return "no date"
    if max(days) < start:
        return "before period"
    return "partly before" if min(days) < start else "in period"


def prefix_for(
    facts: FilingFacts | None, section: str | None, text: str, *, relation: bool
) -> str:
    """The metadata prefix, with the computed date relation if asked."""
    prefix = metadata_prefix(facts, section)
    if relation:
        prefix += f"dates {date_relation(text, facts)} | "
    return prefix


def with_metadata(
    examples: Sequence[Example],
    facts: Mapping[str, FilingFacts | None],
    *,
    relation: bool = False,
) -> list[Example]:
    """``examples`` with :func:`prefix_for` in front of the text."""
    return [
        replace(
            e,
            text=prefix_for(
                facts.get(e.canonical_id), e.section_key, e.text, relation=relation
            )
            + e.text,
        )
        for e in examples
    ]


def facts_for(
    accessions: Mapping[str, set[str] | str], index: Mapping[str, FilingFacts]
) -> dict[str, FilingFacts | None]:
    """``canonical_id -> FilingFacts`` (first indexed accession, sorted)."""
    result: dict[str, FilingFacts | None] = {}
    for cid, value in accessions.items():
        options = sorted({value} if isinstance(value, str) else value)
        result[cid] = next((index[a] for a in options if a in index), None)
    return result


def before_period(text: str, facts: FilingFacts | None) -> bool | None:
    """Whether every date in ``text`` precedes the covered period.

    ``None`` when the passage has no date or the filing facts are unknown.
    """
    days = mentioned_dates(text)
    start = covered_period_start(facts) if facts else None
    if not days or start is None:
        return None
    return max(days) < start


def probe_facts(form: str | None, latest: date) -> tuple[FilingFacts, FilingFacts]:
    """Fabricated (in-period, three-years-later) facts for a passage whose
    latest date is ``latest``. The form is kept."""
    form = form or "10-Q"
    current_end = latest if form.upper().startswith("8-K") else latest + timedelta(20)
    past_end = latest + timedelta(PROBE_PAST_DAYS)
    lag = timedelta(PROBE_FILING_LAG)
    return (
        FilingFacts(form=form, filing_date=current_end + lag, report_date=current_end),
        FilingFacts(form=form, filing_date=past_end + lag, report_date=past_end),
    )


def probe_variants(
    examples: Sequence[Example],
    facts: Mapping[str, FilingFacts | None],
    *,
    relation: bool = False,
) -> dict[str, list[Example]]:
    """For each dated row, an in-period and a past copy with fabricated facts.

    ``examples`` carry raw text; the copies carry prefixed text and ids
    ``<id>#in`` and ``<id>#past``.
    """
    variants: dict[str, list[Example]] = {}
    for e in examples:
        days = mentioned_dates(e.text)
        if not days:
            continue
        known = facts.get(e.canonical_id)
        current, past = probe_facts(known.form if known else None, max(days))
        variants[e.canonical_id] = [
            replace(
                e,
                canonical_id=f"{e.canonical_id}#{tag}",
                text=prefix_for(f, e.section_key, e.text, relation=relation) + e.text,
            )
            for tag, f in (("in", current), ("past", past))
        ]
    return variants


class ProbedFit:
    """Score the probe copies of an outer fold's evaluation rows alongside
    them, with the same fitted model. Inner (threshold) fits are untouched."""

    def __init__(
        self,
        fit: FitPredict,
        variants: Mapping[str, Sequence[Example]],
        outer: Sequence[Fold],
    ) -> None:
        self.fit = fit
        self.variants = variants
        self.outer = {frozenset(e.canonical_id for e in f.validation) for f in outer}
        self.scores: dict[str, float] = {}

    def __call__(
        self,
        train_rows: Sequence[Example],
        score_rows: Sequence[Example],
        *,
        checkpoint: Path | None = None,
    ) -> list[float]:
        extra: list[Example] = []
        if frozenset(e.canonical_id for e in score_rows) in self.outer:
            extra = [
                v for e in score_rows for v in self.variants.get(e.canonical_id, ())
            ]
        scores = self.fit(train_rows, [*score_rows, *extra], checkpoint=checkpoint)
        for variant, score in zip(extra, scores[len(score_rows) :], strict=True):
            self.scores[variant.canonical_id] = score
        return scores[: len(score_rows)]


#: Stage 2 of sequential training (gold, from the silver checkpoint): fewer
#: epochs and a lower learning rate, so gold refines rather than overwrites.
STAGE2_EPOCHS: Final[int] = 2
STAGE2_LEARNING_RATE: Final[float] = 1e-5


def sequential_fit(config: TrainingConfig, workdir: Path) -> FitPredict:
    """Fine-tune on the silver rows (``config``), then continue on the gold rows
    for :data:`STAGE2_EPOCHS` at :data:`STAGE2_LEARNING_RATE`."""
    stage2 = replace(config, epochs=STAGE2_EPOCHS, learning_rate=STAGE2_LEARNING_RATE)

    def fit_predict(
        train_rows: Sequence[Example],
        score_rows: Sequence[Example],
        *,
        checkpoint: Path | None = None,
    ) -> list[float]:
        silver = [e for e in train_rows if e.label_source.startswith("teacher")]
        gold = [e for e in train_rows if not e.label_source.startswith("teacher")]
        if not silver:
            return train(gold, score_rows, config=config).validation_probabilities
        workdir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=workdir) as stage:
            train(silver, score_rows[:1], config=config, output_dir=Path(stage))
            return train(
                gold, score_rows, config=stage2, init_from=Path(stage)
            ).validation_probabilities

    return fit_predict


def training_rows(fold: Fold, spec: Spec, unconfident: set[str]) -> list[Example]:
    """The fold's training rows under ``spec`` (validation is never touched)."""
    rows: list[Example] = []
    for e in fold.train:
        teacher = e.label_source.startswith("teacher")
        if teacher and spec.confident_silver and e.canonical_id in unconfident:
            continue
        rows.extend([e] * (1 if teacher else spec.gold_weight))
    return rows


def needs_review(path: Path) -> set[str]:
    """Passages whose teacher annotation set ``requires_review``."""
    return {
        row["passage_id"]
        for row in read_jsonl(path)
        if row["annotation"].get("requires_review")
    }


# --- Analysis ------------------------------------------------------------------


def temporal_errors(
    gold: Sequence[Example],
    decisions: Mapping[str, int],
    facts: Mapping[str, FilingFacts | None],
) -> dict[str, int]:
    """False positives and true negatives on rows whose dates all precede the
    covered period (the historical rule), plus all false positives."""
    out = {
        "fp": 0,
        "fp_before_period": 0,
        "none_before_period": 0,
        "tn_before_period": 0,
    }
    for e in gold:
        predicted = decisions[e.canonical_id]
        old = before_period(e.text, facts.get(e.canonical_id))
        if e.label != EVENT:
            out["fp"] += predicted
            if old:
                out["none_before_period"] += 1
                out["fp_before_period"] += predicted
                out["tn_before_period"] += 1 - predicted
    return out


def probe_summary(
    gold: Sequence[Example], scores: Mapping[str, float]
) -> dict[str, Any]:
    """In-period minus past score, overall and by gold label."""

    def summarise(rows: Sequence[Example]) -> dict[str, Any]:
        pairs = [
            (scores[f"{e.canonical_id}#in"], scores[f"{e.canonical_id}#past"])
            for e in rows
            if f"{e.canonical_id}#in" in scores
        ]
        if not pairs:
            return {"rows": 0}
        current = np.asarray([p[0] for p in pairs])
        past = np.asarray([p[1] for p in pairs])
        flips = (current >= PRIMARY_THRESHOLD) & (past < PRIMARY_THRESHOLD)
        return {
            "rows": len(pairs),
            "mean_in_period": round(float(current.mean()), 4),
            "mean_past": round(float(past.mean()), 4),
            "mean_difference": round(float((current - past).mean()), 4),
            "share_in_higher": round(float((current > past).mean()), 4),
            "event_in_period_none_past": int(flips.sum()),
            "event_both": int(
                ((current >= PRIMARY_THRESHOLD) & (past >= PRIMARY_THRESHOLD)).sum()
            ),
        }

    return {
        "all": summarise(gold),
        "gold_event": summarise([e for e in gold if e.label == EVENT]),
        "gold_none": summarise([e for e in gold if e.label != EVENT]),
    }


def historical_override(
    rows: Sequence[Mapping[str, Any]],
    texts: Mapping[str, str],
    facts: Mapping[str, FilingFacts | None],
) -> list[tuple[int, float]]:
    """The rubric's historical rule as a fixed post-processing step: a passage
    whose dates all precede the filing's covered period is ``none``
    (decision 0, score 0), whatever the model said. Other rows keep the
    model's decision and score. Uses text and filing facts only, never labels.
    """
    out: list[tuple[int, float]] = []
    for row in rows:
        cid = row["canonical_id"]
        if before_period(texts[cid], facts.get(cid)):
            out.append((0, 0.0))
        else:
            out.append((int(row["decision"]), float(row["score"])))
    return out


def add_rule(
    directory: Path, gold: Sequence[Example], facts: Mapping[str, FilingFacts | None]
) -> None:
    """Add the historical-rule operating point to a finished experiment's
    ``oof.jsonl`` (``decision_rule``, ``score_rule``) and ``metrics.json``
    (``rule``). Idempotent; the model's own decisions are kept."""
    rows = read_jsonl(directory / "oof.jsonl")
    texts = {e.canonical_id: e.text for e in gold}
    ruled = historical_override(rows, texts, facts)
    for row, (decision, score) in zip(rows, ruled, strict=True):
        row["decision_rule"], row["score_rule"] = decision, score
    (directory / "oof.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    labels = [r["label"] for r in rows]
    pooled = asdict(
        evaluate(labels, [s for _, s in ruled], predictions=[d for d, _ in ruled])
    )
    pooled.pop("threshold")
    summary = json.loads((directory / "metrics.json").read_text("utf-8"))
    summary["rule"] = {
        "pooled": pooled,
        "overridden": sum(
            1 for r, (d, _) in zip(rows, ruled, strict=True) if d != r["decision"]
        ),
    }
    (directory / "metrics.json").write_text(
        json.dumps(summary, indent=1) + "\n", "utf-8"
    )


# --- Running -------------------------------------------------------------------


@dataclass(frozen=True)
class Setup:
    """Everything an experiment shares: data, folds and provenance."""

    gold: list[Example]
    folds: list[Fold]
    assignments: dict[str, int]
    digest: str
    facts: dict[str, FilingFacts | None]
    unconfident: set[str]
    provenance: dict[str, Any]


def prepare(args: argparse.Namespace) -> Setup:
    """Gold (with approved corrections for ``--labels corrected``), Phase 6
    folds, per-fold silver, filing facts, and the leakage check."""
    gold, gold_accessions, quarantined = eligible_gold(
        args.dataset, load_quarantine(args.quarantine)
    )
    pool = read_jsonl(args.pool)
    silver = load_silver(pool, _labels(args.teacher), _labels(args.auditor))
    k = choose_fold_count(
        gold, max_folds=DEFAULT_FOLDS, min_positives=DEFAULT_MIN_POSITIVES
    )
    base_folds = grouped_folds(gold, folds=k)
    assignments = fold_assignments(base_folds)
    digest = folds_hash(assignments)
    if digest != PHASE6_FOLDS_HASH:
        raise SystemExit(f"Folds {digest} differ from Phase 6 {PHASE6_FOLDS_HASH}.")

    changes = (
        approved(load_corrections(args.corrections))
        if args.labels == "corrected"
        else {}
    )
    if args.labels == "corrected" and not changes:
        raise SystemExit(
            "No approved corrections; --labels corrected would equal original."
        )
    relabelled = {e.canonical_id: e for e in apply_corrections(gold, changes)}
    gold = [relabelled[e.canonical_id] for e in gold]

    silver_by_fold: dict[int, list[Example]] = {}
    folds: list[Fold] = []
    for fold in base_folds:
        validation = [relabelled[e.canonical_id] for e in fold.validation]
        silver_by_fold[fold.index], _ = silver_for_fold(
            silver.examples,
            validation,
            silver_accessions=silver.accessions,
            gold_accessions=gold_accessions,
        )
        folds.append(
            Fold(
                index=fold.index,
                train=[relabelled[e.canonical_id] for e in fold.train],
                validation=validation,
            )
        )
    folds = regime_folds("combined", folds, silver_by_fold)
    accessions = {**gold_accessions, **{c: {a} for c, a in silver.accessions.items()}}
    leaks = {
        c: ids
        for c, ids in training_leakage(folds, accessions=accessions).items()
        if ids
    }
    if leaks:
        raise SystemExit(f"Leakage check failed {leaks}; refusing to train.")

    facts = facts_for(accessions, load_filing_facts(args.index))
    provenance = {
        "dataset_sha256": dataset_hash(args.dataset),
        "pool_sha256": dataset_hash(args.pool),
        "teacher_sha256": dataset_hash(args.teacher),
        "auditor_sha256": dataset_hash(args.auditor),
        "labels": args.labels,
        "corrections_hash": corrections_hash(changes),
        "corrected_ids": sorted(changes),
        "folds_hash": digest,
        "gold_rows": len(gold),
        "gold_events": sum(e.label for e in gold),
        "gold_quarantined": quarantined,
        "gold_with_filing_facts": sum(
            facts.get(e.canonical_id) is not None for e in gold
        ),
        "silver_with_filing_facts": sum(
            facts.get(e.canonical_id) is not None for e in silver.examples
        ),
    }
    return Setup(
        gold=gold,
        folds=folds,
        assignments=assignments,
        digest=digest,
        facts=facts,
        unconfident=needs_review(args.teacher),
        provenance=provenance,
    )


def training_config(spec: Spec, args: argparse.Namespace) -> TrainingConfig:
    """The fine-tuning settings of an experiment."""
    return TrainingConfig(
        model_name=DISTILBERT,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=TEXT_TOKENS + (PREFIX_TOKENS if spec.metadata else 0),
        seed=spec.seed,
        device=args.device,
    )


def experiment_folds(spec: Spec, setup: Setup) -> list[Fold]:
    """The Phase 6 folds with ``spec``'s training rows and input format."""
    folds = [
        Fold(
            index=f.index,
            train=training_rows(f, spec, setup.unconfident),
            validation=f.validation,
        )
        for f in setup.folds
    ]
    if not spec.metadata:
        return folds
    return [
        Fold(
            index=f.index,
            train=with_metadata(f.train, setup.facts, relation=spec.date_relation),
            validation=with_metadata(
                f.validation, setup.facts, relation=spec.date_relation
            ),
        )
        for f in folds
    ]


def cache_salt(spec: Spec, setup: Setup, training: TrainingConfig) -> str:
    """The fit-cache salt. The unchanged Phase 6 baseline keeps Phase 6's exact
    key, so its fits are reused; every other run is keyed on its spec and the
    applied corrections too."""
    data_salt = "|".join(
        setup.provenance[k]
        for k in ("dataset_sha256", "pool_sha256", "teacher_sha256", "auditor_sha256")
    )
    salt = f"{training.to_json()}|{setup.digest}|{data_salt}"
    if spec != Spec() or setup.provenance["corrections_hash"] != "none":
        salt += f"|{json.dumps(asdict(spec), sort_keys=True)}"
        salt += f"|{setup.provenance['corrections_hash']}"
    return salt


def run_experiment(
    name: str, spec: Spec, setup: Setup, args: argparse.Namespace
) -> None:
    """Cross-validate one experiment and write its outputs."""
    output: Path = args.output / args.labels / name
    output.mkdir(parents=True, exist_ok=True)
    training = training_config(spec, args)
    folds = experiment_folds(spec, setup)
    fit = (
        sequential_fit(training, output / "stage")
        if spec.sequential
        else transformer_fit_predict(training)
    )
    cache_dir = output / "fits"
    phase6_fits = PHASE6 / "fits" / "distilbert" / "combined"
    if spec == Spec() and args.labels == "original" and phase6_fits.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        for path in phase6_fits.glob("*.json"):
            if not (cache_dir / path.name).exists():
                shutil.copy2(path, cache_dir / path.name)
    cache = FitCache(fit, cache_dir, salt=cache_salt(spec, setup, training))
    variants = (
        probe_variants(
            [e for f in setup.folds for e in f.validation],
            setup.facts,
            relation=spec.date_relation,
        )
        if spec.metadata
        else {}
    )
    probed = ProbedFit(cache, variants, folds)
    print(f"--- {name} ({args.labels}): {spec.describe()} ---", flush=True)
    run = run_trained(
        name, folds, probed, nested=False, log=lambda m: print(m, flush=True)
    )
    if spec.threshold_cv:
        # Phase 2's nested threshold maximised F0.5; Phase 7 maximises F1
        # (recall matters for the Phase 9 gate). Only training folds are used.
        run = _refit_threshold(run, folds, probed)
    print(f"  reused {cache.hits} cached fit(s)", flush=True)
    save_run(run, output / "run.json", fold_digest=setup.digest)

    metrics = model_metrics(run, folds, [e for f in folds for e in f.validation])
    decisions = run.nested if spec.threshold_cv else run.primary
    by_id = {e.canonical_id: e for e in setup.gold}
    gold_order = [by_id[cid] for cid in sorted(by_id)]
    summary = {
        "name": name,
        "spec": asdict(spec),
        "describe": spec.describe(),
        "operating_point": "inner_cv_f1" if spec.threshold_cv else "fixed_0.5",
        "metrics": metrics,
        "temporal": temporal_errors(gold_order, decisions, setup.facts),
        "train_rows_per_fold": {f.index: len(f.train) for f in folds},
        "probe": probe_summary(gold_order, probed.scores) if variants else None,
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=1) + "\n", "utf-8")
    (output / "probe.json").write_text(
        json.dumps(probed.scores, indent=1, sort_keys=True) + "\n", "utf-8"
    )
    with (output / "oof.jsonl").open("w", encoding="utf-8") as handle:
        for e in gold_order:
            handle.write(
                json.dumps(
                    {
                        "canonical_id": e.canonical_id,
                        "fold": setup.assignments[e.canonical_id],
                        "label": e.label,
                        "reviewed_label": e.reviewed_label,
                        "label_source": e.label_source,
                        "ticker": e.ticker,
                        "group": e.group,
                        "score": round(run.scores[e.canonical_id], 6),
                        "decision": decisions[e.canonical_id],
                    }
                )
                + "\n"
            )
    config = {
        **setup.provenance,
        "experiment": name,
        "spec": asdict(spec),
        "training": json.loads(training.to_json()),
        "threshold_metric": THRESHOLD_METRIC if spec.threshold_cv else None,
        "versions": _versions(),
    }
    (output / "config.json").write_text(json.dumps(config, indent=1) + "\n", "utf-8")
    add_rule(output, setup.gold, setup.facts)
    pooled = metrics["precision_first" if spec.threshold_cv else "primary"]["pooled"]
    print(
        f"  F1 {pooled['f1']:.3f} P {pooled['precision']:.3f} R {pooled['recall']:.3f}"
        f" AP {pooled['pr_auc']:.3f}; temporal {summary['temporal']}",
        flush=True,
    )


def _refit_threshold(run: ModelRun, folds: Sequence[Fold], fit: FitPredict) -> ModelRun:
    from app.models.compare_binary import nested_threshold

    run.nested.clear()
    for fold in folds:
        threshold, inner = nested_threshold(fold.train, fit, metric=THRESHOLD_METRIC)
        run.nested_thresholds[fold.index] = threshold
        run.inner_folds[fold.index] = inner
        for e in fold.validation:
            run.nested[e.canonical_id] = int(run.scores[e.canonical_id] >= threshold)
    return run


# --- Report --------------------------------------------------------------------


def _vectors(rows: Sequence[Mapping[str, Any]]) -> tuple[list[float], list[int]]:
    return [r["score"] for r in rows], [r["decision"] for r in rows]


def _rule_vectors(rows: Sequence[Mapping[str, Any]]) -> tuple[list[float], list[int]]:
    return [r["score_rule"] for r in rows], [r["decision_rule"] for r in rows]


def write_report(
    directory: Path, reference_teacher: Path = DEFAULT_GOLD_TEACHER
) -> Path:
    """Compare every finished experiment in ``directory`` with ``baseline``
    and with ``e71_metadata`` (paired group bootstrap, same rows)."""
    runs: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    for path in sorted(directory.glob("*/metrics.json")):
        name = path.parent.name
        oof = read_jsonl(path.parent / "oof.jsonl")
        runs[name] = (json.loads(path.read_text("utf-8")), oof)
    if not runs:
        raise SystemExit(f"No finished experiments in {directory}.")
    any_oof = next(iter(runs.values()))[1]
    labels = [r["label"] for r in any_oof]
    groups = [r["group"] for r in any_oof]
    lines = [
        f"# Phase 7 — DistilBERT experiments ({directory.name} gold labels)",
        "",
        f"Same {len(labels)} gold rows ({sum(labels)} events), Phase 6 folds "
        f"`{PHASE6_FOLDS_HASH}`. Bootstrap: 2,000 resamples of issuer groups.",
        "",
        "| experiment | setup | P | R | F1 | AP | FP | FP before period"
        " (of none rows before period) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, (summary, _) in runs.items():
        point = "precision_first" if summary["spec"]["threshold_cv"] else "primary"
        pooled = summary["metrics"][point]["pooled"]
        t = summary["temporal"]
        lines.append(
            f"| {name} | {summary['describe']} | {pooled['precision']:.3f} | "
            f"{pooled['recall']:.3f} | {pooled['f1']:.3f} | {pooled['pr_auc']:.3f} | "
            f"{t['fp']} | {t['fp_before_period']} ({t['none_before_period']}) |"
        )
    ruled = {n: v for n, v in runs.items() if "rule" in v[0]}
    if ruled:
        lines += [
            "",
            "## With the historical-date rule (dates all before the covered period"
            " → none)",
            "",
            "| experiment | P | R | F1 | AP | rows overridden | ΔF1 vs baseline+rule"
            " [95% CI] | P(Δ≤0) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name, (summary, oof) in ruled.items():
            pooled = summary["rule"]["pooled"]
            delta = "—"
            chance = "—"
            if name != "baseline" and "baseline" in ruled:
                rule_f1 = paired_bootstrap(
                    labels,
                    groups,
                    _rule_vectors(ruled["baseline"][1]),
                    _rule_vectors(oof),
                )["f1"]
                delta = (
                    f"{rule_f1['delta']:+.3f} [{rule_f1['low']:+.3f}, "
                    f"{rule_f1['high']:+.3f}]"
                )
                chance = f"{rule_f1['p_not_better']:.3f}"
            lines.append(
                f"| {name} | {pooled['precision']:.3f} | {pooled['recall']:.3f} | "
                f"{pooled['f1']:.3f} | {pooled['pr_auc']:.3f} | "
                f"{summary['rule']['overridden']} | {delta} | {chance} |"
            )
    for anchor in ("baseline", "e71_metadata", "e71b_date_relation"):
        if anchor not in runs:
            continue
        lines += [
            "",
            f"## Difference vs `{anchor}` (candidate − {anchor})",
            "",
            "| experiment | ΔF1 [95% CI] | P(Δ≤0) | ΔAP [95% CI] |",
            "|---|---|---|---|",
        ]
        base = _vectors(runs[anchor][1])
        for name, (_, oof) in runs.items():
            if name == anchor:
                continue
            result = paired_bootstrap(labels, groups, base, _vectors(oof))
            f1, ap = result["f1"], result["average_precision"]
            lines.append(
                f"| {name} | {f1['delta']:+.3f} [{f1['low']:+.3f}, {f1['high']:+.3f}]"
                f" | {f1['p_not_better']:.3f} | {ap['delta']:+.3f} "
                f"[{ap['low']:+.3f}, {ap['high']:+.3f}] |"
            )
    probes = {n: s["probe"] for n, (s, _) in runs.items() if s.get("probe")}
    if probes:
        lines += [
            "",
            "## Temporal probe (same fold models; fabricated filing facts)",
            "",
            "Each dated evaluation row is scored twice: with facts placing its latest"
            " date inside the covered period, and three years before it. A model"
            " that uses the metadata scores the in-period copy higher.",
            "",
            "| experiment | rows | mean score in-period | past | Δ | in > past |"
            " event in-period, none past |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, probe in probes.items():
            a = probe["all"]
            lines.append(
                f"| {name} | {a['rows']} | {a['mean_in_period']:.3f} | "
                f"{a['mean_past']:.3f} | {a['mean_difference']:+.3f} | "
                f"{a['share_in_higher']:.0%} | {a['event_in_period_none_past']} |"
            )
    from app.models.dataset import load_examples

    ids = {r["canonical_id"] for r in any_oof}
    rows = [e for e in load_examples(DEFAULT_DATASET_PATH) if e.canonical_id in ids]
    if directory.name == "corrected":
        rows = apply_corrections(rows, approved(load_corrections()))
    reference = teacher_reference(rows, reference_teacher)
    lines += ["", f"DeepSeek-flash on the same rows: {json.dumps(reference)}"]
    path = directory / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", MPS_LOW_WATERMARK)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "command", choices=("run", "report", "prepare", "best", "rescore")
    )
    parser.add_argument("names", nargs="*", help="experiments to run, in order")
    parser.add_argument("--labels", choices=LABELS, default="original")
    parser.add_argument("--base", help="7.5/7.6: a preset or finished experiment")
    parser.add_argument(
        "--on", default="e71_metadata", help="the 7.1 variant 7.2-7.4 modify"
    )
    parser.add_argument("--threshold-cv", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--quarantine", type=Path, default=DEFAULT_QUARANTINE)
    parser.add_argument("--corrections", type=Path, default=DEFAULT_CORRECTIONS)
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--auditor", type=Path, default=DEFAULT_AUDITOR)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    args = parser.parse_args()

    directory = args.output / args.labels
    if args.command == "report":
        print(write_report(directory).read_text("utf-8"))
        return
    if args.command == "best":
        print(best_of(directory, args.names))
        return
    setup = prepare(args)
    print(json.dumps(setup.provenance, indent=1), flush=True)
    if args.command == "prepare":
        return
    if args.command == "rescore":
        for path in sorted(directory.glob("*/oof.jsonl")):
            add_rule(path.parent, setup.gold, setup.facts)
            print(f"rule added: {path.parent.name}")
        print(write_report(directory).read_text("utf-8"))
        return
    jobs: list[tuple[str, Spec]] = [
        (n, replace(spec_of(directory, args.on), **MODIFIERS[n]))
        if n in MODIFIERS
        else (n, spec_of(directory, n))
        for n in args.names
    ]
    if args.base:
        spec = spec_of(directory, args.base)
        name = args.base
        if args.threshold_cv:
            spec, name = replace(spec, threshold_cv=True), f"{name}+thr"
        if args.seed is not None:
            spec, name = replace(spec, seed=args.seed), f"{name}@seed{args.seed}"
        jobs.append((name, spec))
    for name, spec in jobs:
        done = args.output / args.labels / name
        if (done / "metrics.json").exists() and load_run(
            done / "run.json", fold_digest=setup.digest
        ):
            print(f"--- {name}: done already, skipped ---")
            continue
        run_experiment(name, spec, setup, args)
    print(write_report(args.output / args.labels).read_text("utf-8"))


if __name__ == "__main__":
    main()
