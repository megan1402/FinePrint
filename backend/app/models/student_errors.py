"""Phase 6: student errors by event type and likely cause, and students vs
DeepSeek on the same human-labelled rows. No training, no API calls.

Reads the saved Phase 6 runs (``data/models/phase6/runs/*.json``, so it works
on a partial run), the fold file, the gold dataset, and the stored DeepSeek
answers on the gold set. For every row a model gets wrong, it assigns the
first matching cause:

False negatives (gold event, model says none):

* ``teacher_also_missed`` — DeepSeek-flash also says none/skip: the row is
  hard or the rubric is read differently (data quality, not the student);
* ``rare_class`` — the gold class has fewer than ``RARE_TRAIN`` training
  examples in the regime's training data (insufficient examples);
* ``truncated`` — the passage is longer than the model's input window
  (method: max_length);
* ``model_miss`` — none of the above.

False positives (gold none, model says event):

* ``teacher_also_flags`` — DeepSeek-flash also calls it an event (gold or
  rubric ambiguity);
* ``hedged_or_historical`` — forward-looking or historical language
  (may/could/expect/risk, or a year before the filing): the rubric excludes
  these, and a bag-of-words model cannot;
* ``event_vocabulary`` — event words without an event (acquisition,
  restructuring, appoint, settlement, guidance...);
* ``model_false_alarm`` — none of the above.

Run ``python -m app.models.student_errors``; writes
``data/models/phase6/errors.md`` and ``errors.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from app.evaluation.gold import NONE_LABEL, SKIP_LABEL

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
PHASE6: Final[Path] = ROOT / "data" / "models" / "phase6"
FIXTURES: Final[Path] = ROOT / "tests" / "fixtures"
DEFAULT_DATASET: Final[Path] = ROOT / "data" / "consolidated" / "dataset.jsonl"
TEACHERS: Final[dict[str, Path]] = {
    "deepseek-flash": FIXTURES / "llm_gold_deepseek-flash_2026-12-10.1.jsonl",
    "deepseek-v4-pro": FIXTURES / "llm_gold_deepseek-v4-pro_2026-12-10.1.jsonl",
}
DEFAULT_SILVER_TEACHER: Final[Path] = (
    ROOT / "data" / "silver" / "labels" / "deepseek-flash_2026-12-10.1.jsonl"
)

#: Fewer training examples of a class than this makes a miss ``rare_class``.
RARE_TRAIN: Final[int] = 10

#: Characters beyond which a passage is assumed truncated at 128 tokens
#: (English filing prose runs about 4 characters a token).
TRUNCATION_CHARS: Final[int] = 512

HEDGE: Final[re.Pattern[str]] = re.compile(
    r"\b(may|might|could|would|expects?|anticipat\w*|intends?|plans? to|"
    r"risks?|uncertaint\w*|if we|there can be no assurance|forward-looking|"
    r"previously|prior year|in (?:19|20)\d\d)\b",
    re.IGNORECASE,
)
EVENT_WORDS: Final[re.Pattern[str]] = re.compile(
    r"\b(acqui\w*|merger|divest\w*|dispos\w*|restructur\w*|severance|"
    r"appoint\w*|resign\w*|retire\w*|settle\w*|litigation|lawsuit|"
    r"guidance|outlook|exceed\w*|impairment)\b",
    re.IGNORECASE,
)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _is_event(label: str | None) -> bool:
    return label is not None and label not in (NONE_LABEL, SKIP_LABEL)


def cause(
    *,
    gold_label: str,
    predicted: int,
    text: str,
    teacher: str | None,
    train_counts: Mapping[str, int] | None,
) -> str | None:
    """The likely cause of an error, or ``None`` if the prediction is right.

    ``teacher`` and ``train_counts`` are ``None`` when the model is a teacher
    itself (no comparison with itself, no training data)."""
    gold_event = _is_event(gold_label)
    if int(gold_event) == predicted:
        return None
    if gold_event:
        if teacher is not None and not _is_event(teacher):
            return "teacher_also_missed"
        if train_counts is not None and train_counts.get(gold_label, 0) < RARE_TRAIN:
            return "rare_class"
        if len(text) > TRUNCATION_CHARS:
            return "truncated"
        return "model_miss"
    if teacher is not None and _is_event(teacher):
        return "teacher_also_flags"
    if HEDGE.search(text):
        return "hedged_or_historical"
    if EVENT_WORDS.search(text):
        return "event_vocabulary"
    return "model_false_alarm"


def binary(predicted: Sequence[int], labels: Sequence[int]) -> dict[str, float | int]:
    """Precision, recall, F1 and the confusion matrix."""
    tp = sum(p and y for p, y in zip(predicted, labels, strict=True))
    fp = sum(p and not y for p, y in zip(predicted, labels, strict=True))
    fn = sum(y and not p for p, y in zip(predicted, labels, strict=True))
    tn = len(labels) - tp - fp - fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def train_class_counts(
    regime: str,
    gold_rows: Sequence[Mapping[str, Any]],
    silver_labels: Mapping[str, str],
) -> Counter[str]:
    """Events per class available to ``regime`` (all folds pooled; an upper
    bound for any single fold)."""
    counts: Counter[str] = Counter()
    if regime in ("gold", "combined"):
        counts.update(str(r["reviewed_label"]) for r in gold_rows)
    if regime in ("silver", "combined"):
        counts.update(silver_labels.values())
    return counts


def analyse(
    rows: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, Mapping[str, int]],
    teacher: Mapping[str, str],
    silver_labels: Mapping[str, str],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Report lines and one record per error.

    ``rows`` are the evaluation rows (canonical_id, text, reviewed_label);
    ``predictions`` maps a model name (``model/regime`` or a teacher) to its
    0/1 decision per row.
    """
    labels = [int(_is_event(str(r["reviewed_label"]))) for r in rows]
    gold_classes = sorted(
        {str(r["reviewed_label"]) for r in rows if _is_event(str(r["reviewed_label"]))}
    )
    lines = [
        "# Phase 6 — errors by event type and likely cause",
        "",
        f"{len(rows)} human-labelled evaluation rows ({sum(labels)} events). "
        "Students: out-of-fold predictions at threshold 0.5. DeepSeek: stored "
        "answers on the same rows (skip counts as none).",
        "",
        "## Students vs DeepSeek on identical rows",
        "",
        "| model | precision | recall | F1 | TP | FP | FN | TN |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, decisions in predictions.items():
        m = binary([decisions[r["canonical_id"]] for r in rows], labels)
        lines.append(
            f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
            f"{m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} |"
        )

    lines += [
        "",
        "## Recall by gold event type",
        "",
        "| model | " + " | ".join(gold_classes) + " |",
        "|---|" + "---|" * len(gold_classes),
    ]
    support = Counter(str(r["reviewed_label"]) for r in rows)
    for name, decisions in predictions.items():
        cells = []
        for label in gold_classes:
            hit = sum(
                decisions[r["canonical_id"]]
                for r in rows
                if str(r["reviewed_label"]) == label
            )
            cells.append(f"{hit}/{support[label]}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    records: list[dict[str, Any]] = []
    table: dict[str, Counter[str]] = defaultdict(Counter)
    for name, decisions in predictions.items():
        regime = name.split("/")[1] if "/" in name else None
        counts = train_class_counts(regime, rows, silver_labels) if regime else None
        for r in rows:
            why = cause(
                gold_label=str(r["reviewed_label"]),
                predicted=decisions[r["canonical_id"]],
                text=str(r["text"]),
                # A teacher is not compared with itself.
                teacher=None if regime is None else teacher.get(r["canonical_id"]),
                train_counts=counts,
            )
            if why is None:
                continue
            table[name][why] += 1
            records.append(
                {
                    "model": name,
                    "canonical_id": r["canonical_id"],
                    "kind": "FN" if _is_event(str(r["reviewed_label"])) else "FP",
                    "gold_label": r["reviewed_label"],
                    "teacher": teacher.get(r["canonical_id"]),
                    "cause": why,
                    "ticker": r.get("ticker"),
                    "text": r["text"],
                }
            )
    causes = sorted({c for counter in table.values() for c in counter})
    lines += [
        "",
        "## Errors by likely cause",
        "",
        "Causes are heuristics, assigned in order (see module docstring). "
        "`teacher_*` errors are shared with DeepSeek-flash: the gold label or "
        "rubric is contested there, so more training data of the same kind "
        "will not fix them.",
        "",
        "| model | " + " | ".join(causes) + " |",
        "|---|" + "---|" * len(causes),
    ]
    for name in predictions:
        lines.append(
            f"| {name} | " + " | ".join(str(table[name][c]) for c in causes) + " |"
        )

    student_names = [n for n in predictions if "/" in n]
    if student_names:
        wrong = {
            n: {rec["canonical_id"] for rec in records if rec["model"] == n}
            for n in student_names
        }
        shared = set.intersection(*wrong.values())
        lines += [
            "",
            f"## Rows every student gets wrong ({len(shared)})",
            "",
            "| kind | gold label | Flash | ticker | text |",
            "|---|---|---|---|---|",
        ]
        by_id = {r["canonical_id"]: r for r in rows}
        for cid in sorted(shared):
            r = by_id[cid]
            text = str(r["text"]).replace("|", "/").replace("\n", " ")
            text = text if len(text) <= 200 else text[:197] + "..."
            kind = "FN" if _is_event(str(r["reviewed_label"])) else "FP"
            lines.append(
                f"| {kind} | {r['reviewed_label']} | {teacher.get(cid)} | "
                f"{r.get('ticker')} | {text} |"
            )
    return lines, records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--phase6", type=Path, default=PHASE6)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()

    folds = {r["canonical_id"]: r for r in _jsonl(args.phase6 / "folds.jsonl")}
    texts = {r["canonical_id"]: r for r in _jsonl(args.dataset)}
    rows = [{**fold_row, "text": texts[cid]["text"]} for cid, fold_row in folds.items()]
    predictions: dict[str, dict[str, int]] = {}
    for path in sorted((args.phase6 / "runs").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if set(payload["primary"]) >= set(folds):
            model, regime = path.stem.rsplit("_", 1)
            predictions[f"{model}/{regime}"] = {
                cid: int(payload["primary"][cid]) for cid in folds
            }
    answers: dict[str, dict[str, str]] = {}
    for name, path in TEACHERS.items():
        if path.exists():
            answers[name] = {
                r["passage_id"]: str(r["annotation"]["event_type"])
                for r in _jsonl(path)
            }
            if set(answers[name]) >= set(folds):
                predictions[name] = {
                    cid: int(_is_event(answers[name][cid])) for cid in folds
                }
    silver = {
        r["passage_id"]: str(r["annotation"]["event_type"])
        for r in _jsonl(DEFAULT_SILVER_TEACHER)
    }
    lines, records = analyse(
        rows, predictions, answers.get("deepseek-flash", {}), silver
    )
    (args.phase6 / "errors.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.phase6 / "errors.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )
    print("\n".join(lines[: lines.index("## Errors by likely cause") + 12]))
    print(f"wrote {args.phase6 / 'errors.md'}")


if __name__ == "__main__":
    main()
