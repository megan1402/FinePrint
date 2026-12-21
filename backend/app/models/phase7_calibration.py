"""Phase 7: seed stability and calibration, from cached predictions only.

Three questions, none of which trains a model:

* **Ranking or calibration?** For each seed of an experiment: ROC AUC and
  average precision (ranking), Brier score and expected calibration error
  (calibration), how many rows cross 0.5, and how the seeds agree.
  The best-F1 threshold is shown as an upper bound computed **with evaluation
  labels**. It is a diagnostic only and never selects anything.
* **Ensembles.** The mean score of an experiment's seeds, decided at 0.5,
  with the historical-date rule.
* **Can a single model be calibrated instead?** Only where inner-CV fits
  exist in the cache (the 7.5 run). Per outer fold, calibrators are fitted on
  the inner out-of-fold scores of that fold's **training rows** and applied
  to its evaluation rows. A cache miss raises rather than trains.

Writes ``data/models/phase7/<labels>/stability.md`` and ``stability.json``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.jsonl import read_jsonl
from app.models.compare_binary import (
    INNER_FOLDS,
    INNER_MIN_POSITIVES,
    PRIMARY_THRESHOLD,
    FitCache,
)
from app.models.compare_silver import (
    DEFAULT_AUDITOR,
    DEFAULT_GOLD_TEACHER,
    DEFAULT_POOL,
    paired_bootstrap,
    teacher_reference,
)
from app.models.crossval import Fold, choose_fold_count, grouped_folds
from app.models.dataset import DEFAULT_DATASET_PATH, Example
from app.models.phase7 import (
    DEFAULT_CORRECTIONS,
    DEFAULT_OUTPUT,
    DEFAULT_TEACHER,
    Setup,
    before_period,
    cache_salt,
    experiment_folds,
    prepare,
    spec_of,
    training_config,
)
from app.models.quarantine import DEFAULT_QUARANTINE
from app.models.rubric_review import DEFAULT_INDEX

CALIBRATION_BINS: Final[int] = 10
ORACLE_THRESHOLDS: Final[np.ndarray] = np.round(np.arange(0.05, 0.951, 0.05), 2)
EPSILON: Final[float] = 1e-6


# --- Metrics -----------------------------------------------------------------


def expected_calibration_error(
    labels: np.ndarray, scores: np.ndarray, bins: int = CALIBRATION_BINS
) -> float:
    """Mean |predicted − observed| over equal-width score bins, weighted by
    the share of rows in each bin."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        inside = (scores >= low) & ((scores < high) | (high == 1.0))
        if inside.any():
            error += inside.mean() * abs(scores[inside].mean() - labels[inside].mean())
    return float(error)


def decision_metrics(labels: np.ndarray, decisions: np.ndarray) -> dict[str, float]:
    """Precision, recall and F1 of binary decisions."""
    return {
        "precision": float(precision_score(labels, decisions, zero_division=0)),
        "recall": float(recall_score(labels, decisions, zero_division=0)),
        "f1": float(f1_score(labels, decisions, zero_division=0)),
        "flagged": int(decisions.sum()),
        "false_positives": int(((decisions == 1) & (labels == 0)).sum()),
    }


def seed_diagnostics(
    labels: np.ndarray, raw: np.ndarray, ruled: np.ndarray
) -> dict[str, Any]:
    """Ranking and calibration of one seed. ``raw`` is the model's score,
    ``ruled`` the score after the historical rule (0 where it fires)."""
    f1s = [f1_score(labels, ruled >= t, zero_division=0) for t in ORACLE_THRESHOLDS]
    best = int(np.argmax(f1s))
    return {
        "roc_auc": float(roc_auc_score(labels, ruled)),
        "average_precision": float(average_precision_score(labels, ruled)),
        "brier": float(brier_score_loss(labels, raw)),
        "ece": expected_calibration_error(labels, raw),
        "mean_score": float(raw.mean()),
        "event_rate": float(labels.mean()),
        "at_0_5": decision_metrics(labels, (ruled >= PRIMARY_THRESHOLD).astype(int)),
        "oracle_threshold": float(ORACLE_THRESHOLDS[best]),
        "oracle_f1": float(f1s[best]),
        "events_in_top_k": int(labels[np.argsort(-ruled)[: int(labels.sum())]].sum()),
    }


def agreement(
    seeds: Mapping[str, np.ndarray], labels: np.ndarray
) -> list[dict[str, Any]]:
    """Pairwise rank correlation and decision disagreements between seeds."""

    def ranks(values: np.ndarray) -> np.ndarray:
        order = np.argsort(values, kind="stable")
        result = np.empty(len(values))
        result[order] = np.arange(len(values))
        return result

    names = list(seeds)
    out: list[dict[str, Any]] = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            da = seeds[a] >= PRIMARY_THRESHOLD
            db = seeds[b] >= PRIMARY_THRESHOLD
            differ = da != db
            out.append(
                {
                    "pair": f"{a} vs {b}",
                    "spearman": float(
                        np.corrcoef(ranks(seeds[a]), ranks(seeds[b]))[0, 1]
                    ),
                    "decisions_differ": int(differ.sum()),
                    "of_which_gold_none": int((differ & (labels == 0)).sum()),
                }
            )
    return out


# --- Training-fold calibration -------------------------------------------------


class NoTraining:
    """A fit function that refuses to train: every fit must be cached."""

    def __call__(
        self,
        train_rows: Sequence[Example],
        score_rows: Sequence[Example],
        *,
        checkpoint: Path | None = None,
    ) -> list[float]:
        raise RuntimeError("Fit not in the cache; this analysis never trains.")


def inner_scores(
    fold: Fold, cache: FitCache, *, gold_only: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold scores on ``fold``'s training rows from the cached inner-CV
    fits (the same inner folds as :func:`nested_threshold`). With
    ``gold_only``, teacher-labelled rows are left out of the calibration set,
    so it targets the human rubric."""
    folds = choose_fold_count(
        fold.train, max_folds=INNER_FOLDS, min_positives=INNER_MIN_POSITIVES
    )
    labels: list[int] = []
    scores: list[float] = []
    for inner in grouped_folds(fold.train, folds=folds):
        predicted = cache(inner.train, inner.validation)
        for example, score in zip(inner.validation, predicted, strict=True):
            if gold_only and example.label_source.startswith("teacher"):
                continue
            labels.append(example.label)
            scores.append(score)
    return np.asarray(labels), np.asarray(scores)


def _logit(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(scores, EPSILON, 1 - EPSILON)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def calibrators(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Decision functions fitted on training-fold scores only.

    * ``platt``: logistic regression on the logit, decided at 0.5;
    * ``isotonic``: isotonic regression, decided at 0.5;
    * ``f1_threshold``: the F1-maximising raw threshold (7.5's rule);
    * ``prevalence``: the raw threshold that flags the training fold's event
      rate.
    """
    platt = LogisticRegression(C=1e6).fit(_logit(scores), labels)
    isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
        scores, labels
    )
    f1s = [f1_score(labels, scores >= t, zero_division=0) for t in ORACLE_THRESHOLDS]
    # Ties go to the higher threshold, as in nested_threshold.
    best = max(range(len(f1s)), key=lambda i: (f1s[i], ORACLE_THRESHOLDS[i]))
    prevalence = float(np.quantile(scores, 1 - labels.mean()))
    return {
        "platt": lambda s: platt.predict_proba(_logit(s))[:, 1] >= PRIMARY_THRESHOLD,
        "isotonic": lambda s: isotonic.predict(s) >= PRIMARY_THRESHOLD,
        "f1_threshold": lambda s: s >= ORACLE_THRESHOLDS[best],
        "prevalence": lambda s: s >= prevalence,
    }


def calibrated_decisions(
    folds: Sequence[Fold],
    cache: FitCache,
    outer_scores: Mapping[str, float],
    *,
    gold_only: bool = True,
) -> dict[str, dict[str, int]]:
    """Per method, ``canonical_id -> decision`` on every evaluation row."""
    decisions: dict[str, dict[str, int]] = {}
    for fold in folds:
        labels, scores = inner_scores(fold, cache, gold_only=gold_only)
        ids = [e.canonical_id for e in fold.validation]
        raw = np.asarray([outer_scores[c] for c in ids])
        for method, decide in calibrators(labels, scores).items():
            chosen = decide(raw)
            decisions.setdefault(method, {}).update(
                {c: int(d) for c, d in zip(ids, chosen, strict=True)}
            )
    return decisions


# --- Report --------------------------------------------------------------------


def _oof(directory: Path, name: str) -> list[dict[str, Any]]:
    return read_jsonl(directory / name / "oof.jsonl")


def analyse(
    directory: Path, families: Mapping[str, Sequence[str]], setup: Setup, args: Any
) -> dict[str, Any]:
    """Seed diagnostics, ensembles and calibration for each family of seeds."""
    reference = _oof(directory, next(iter(families.values()))[0])
    ids = [r["canonical_id"] for r in reference]
    labels = np.asarray([r["label"] for r in reference])
    groups = [r["group"] for r in reference]
    texts = {e.canonical_id: e.text for e in setup.gold}
    fires = np.asarray([bool(before_period(texts[c], setup.facts.get(c))) for c in ids])
    result: dict[str, Any] = {"rows": len(ids), "events": int(labels.sum())}
    ensembles: dict[str, tuple[list[float], list[int]]] = {}
    for family, names in families.items():
        raw = {}
        for name in names:
            rows = {r["canonical_id"]: r for r in _oof(directory, name)}
            raw[name] = np.asarray([rows[c]["score"] for c in ids])
        ruled = {n: np.where(fires, 0.0, s) for n, s in raw.items()}
        per_seed = {n: seed_diagnostics(labels, raw[n], ruled[n]) for n in names}
        f1 = [d["at_0_5"]["f1"] for d in per_seed.values()]
        mean_raw = np.mean(list(raw.values()), axis=0)
        mean_ruled = np.where(fires, 0.0, mean_raw)
        decided = (mean_ruled >= PRIMARY_THRESHOLD).astype(int)
        ensembles[family] = (list(mean_ruled), list(decided))
        result[family] = {
            "seeds": per_seed,
            "f1_mean": float(np.mean(f1)),
            "f1_sd": float(np.std(f1, ddof=1)) if len(f1) > 1 else 0.0,
            "precision_mean": float(
                np.mean([d["at_0_5"]["precision"] for d in per_seed.values()])
            ),
            "recall_mean": float(
                np.mean([d["at_0_5"]["recall"] for d in per_seed.values()])
            ),
            "ap_mean": float(
                np.mean([d["average_precision"] for d in per_seed.values()])
            ),
            "ap_sd": float(
                np.std([d["average_precision"] for d in per_seed.values()], ddof=1)
            )
            if len(names) > 1
            else 0.0,
            "agreement": agreement(ruled, labels),
            "ensemble": {
                **decision_metrics(labels, decided),
                "average_precision": float(average_precision_score(labels, mean_ruled)),
                "roc_auc": float(roc_auc_score(labels, mean_ruled)),
                "brier": float(brier_score_loss(labels, mean_raw)),
                "ece": expected_calibration_error(labels, mean_raw),
            },
        }
    names = list(ensembles)
    result["ensemble_comparisons"] = {
        f"{b} vs {a}": paired_bootstrap(
            labels.tolist(), groups, ensembles[a], ensembles[b]
        )
        for i, a in enumerate(names)
        for b in names[i + 1 :]
    }
    teacher = teacher_reference(
        [e for e in setup.gold if e.canonical_id in set(ids)], DEFAULT_GOLD_TEACHER
    )
    result["deepseek_flash"] = teacher
    result["calibration"] = calibration_section(
        directory, setup, args, labels, ids, fires
    )
    return result


def calibration_section(
    directory: Path,
    setup: Setup,
    args: Any,
    labels: np.ndarray,
    ids: Sequence[str],
    fires: np.ndarray,
) -> dict[str, Any]:
    """Single-model calibration from the cached inner-CV fits of every
    ``*+thr`` experiment (the 7.5 runs)."""
    out: dict[str, Any] = {}
    for path in sorted(directory.glob("*+thr/metrics.json")):
        name = path.parent.name
        spec = spec_of(directory, name)
        cache = FitCache(
            NoTraining(),
            path.parent / "fits",
            salt=cache_salt(spec, setup, training_config(spec, args)),
        )
        rows = {r["canonical_id"]: r for r in _oof(directory, name)}
        scores = {c: float(rows[c]["score"]) for c in ids}
        folds = experiment_folds(spec, setup)
        for gold_only in (True, False):
            methods = calibrated_decisions(folds, cache, scores, gold_only=gold_only)
            for method, decided in methods.items():
                d = np.asarray([decided[c] for c in ids])
                d = np.where(fires, 0, d)
                key = f"{name} {method} ({'gold' if gold_only else 'gold+silver'} inner rows)"
                out[key] = decision_metrics(labels, d)
    return out


def write_report(result: Mapping[str, Any], path: Path) -> None:
    """``stability.md`` from :func:`analyse`'s result."""
    lines = [
        "# Phase 7 — seed stability, ensembles and calibration",
        "",
        f"{result['rows']} gold rows ({result['events']} events), corrected labels,"
        " Phase 6 folds, historical rule applied to every decision. Computed from"
        " cached predictions only; nothing was trained.",
        "",
        "## Per seed",
        "",
        "| family | seed run | P | R | F1 @0.5 | flagged | FP | ROC AUC | AP |"
        " Brier | ECE | events in top 36 | oracle F1 @ t* (uses eval labels;"
        " diagnostic only) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    families = [k for k, v in result.items() if isinstance(v, dict) and "seeds" in v]
    for family in families:
        for name, d in result[family]["seeds"].items():
            a = d["at_0_5"]
            lines.append(
                f"| {family} | {name} | {a['precision']:.3f} | {a['recall']:.3f} | "
                f"{a['f1']:.3f} | {a['flagged']} | {a['false_positives']} | "
                f"{d['roc_auc']:.3f} | {d['average_precision']:.3f} | "
                f"{d['brier']:.3f} | {d['ece']:.3f} | {d['events_in_top_k']} | "
                f"{d['oracle_f1']:.3f} @ {d['oracle_threshold']:.2f} |"
            )
    lines += [
        "",
        "## Across seeds and the seed ensemble (mean score, 0.5, rule)",
        "",
        "| family | mean F1 ± sd | mean P | mean R | mean AP ± sd | ensemble P |"
        " ensemble R | ensemble F1 | ensemble AP | ensemble ECE |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for family in families:
        f = result[family]
        e = f["ensemble"]
        lines.append(
            f"| {family} | {f['f1_mean']:.3f} ± {f['f1_sd']:.3f} | "
            f"{f['precision_mean']:.3f} | {f['recall_mean']:.3f} | "
            f"{f['ap_mean']:.3f} ± {f['ap_sd']:.3f} | {e['precision']:.3f} | "
            f"{e['recall']:.3f} | {e['f1']:.3f} | {e['average_precision']:.3f} | "
            f"{e['ece']:.3f} |"
        )
    flash = result.get("deepseek_flash")
    if flash:
        lines.append(
            f"| DeepSeek-flash | — | — | — | — | {flash['precision']:.3f} | "
            f"{flash['recall']:.3f} | {flash['f1']:.3f} | — | — |"
        )
    lines += [
        "",
        "### Seed agreement",
        "",
        "| family | pair | Spearman | decisions differ | of which gold none |",
        "|---|---|---|---|---|",
    ]
    for family in families:
        for a in result[family]["agreement"]:
            lines.append(
                f"| {family} | {a['pair']} | {a['spearman']:.3f} | "
                f"{a['decisions_differ']} | {a['of_which_gold_none']} |"
            )
    if result["ensemble_comparisons"]:
        lines += [
            "",
            "### Ensemble vs ensemble (paired group bootstrap)",
            "",
            "| comparison | ΔF1 [95% CI] | P(Δ≤0) | ΔAP [95% CI] |",
            "|---|---|---|---|",
        ]
        for key, r in result["ensemble_comparisons"].items():
            f1, ap = r["f1"], r["average_precision"]
            lines.append(
                f"| {key} | {f1['delta']:+.3f} [{f1['low']:+.3f}, {f1['high']:+.3f}] | "
                f"{f1['p_not_better']:.3f} | {ap['delta']:+.3f} [{ap['low']:+.3f}, "
                f"{ap['high']:+.3f}] |"
            )
    if result["calibration"]:
        lines += [
            "",
            "## Single-model calibration fitted on training folds only",
            "",
            "Per outer fold: calibrators fitted on inner out-of-fold scores of that"
            " fold's training rows (cached 7.5 fits), applied to its evaluation rows.",
            "",
            "| model, method (calibration rows) | P | R | F1 | flagged |",
            "|---|---|---|---|---|",
        ]
        for key, m in result["calibration"].items():
            lines.append(
                f"| {key} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |"
                f" {m['flagged']} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--family",
        action="append",
        required=True,
        help="NAME=run1,run2,run3 (seed runs of one configuration)",
    )
    parser.add_argument("--labels", default="corrected")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--quarantine", type=Path, default=DEFAULT_QUARANTINE)
    parser.add_argument("--corrections", type=Path, default=DEFAULT_CORRECTIONS)
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--auditor", type=Path, default=DEFAULT_AUDITOR)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    args = parser.parse_args()
    families = {
        name: runs.split(",")
        for name, runs in (item.split("=", 1) for item in args.family)
    }
    setup = prepare(args)
    directory = args.output / args.labels
    result = analyse(directory, families, setup, args)
    (directory / "stability.json").write_text(
        json.dumps(result, indent=1) + "\n", encoding="utf-8"
    )
    write_report(result, directory / "stability.md")
    print((directory / "stability.md").read_text("utf-8"))


if __name__ == "__main__":
    main()
