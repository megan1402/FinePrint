"""Reference scorers for the binary comparison: nothing here is trained on folds.

* **Majority class** — predicts ``none`` for every row; its score is the
  training fold's event rate, a constant. Average precision equals prevalence
  and ROC AUC is 0.5: the floor any model must clear.
* **Rule baseline** — the regex extractor of :mod:`app.extraction.events` with
  its precision filters, applied to each passage on its own. The score is the
  highest confidence of any rule that survives the filters, ``0`` if none.
* **Zero-shot NLI** — :mod:`app.models.zero_shot`, collapsed to binary: the
  passage is an event when the top hypothesis is not ``none``; the score is
  one minus the ``none`` probability.
* **DeepSeek** — stored annotations from ``tests/fixtures/llm_*.jsonl``,
  mapped back to canonical rows. Hard labels only, so no ranking metrics.

The rule and NLI baselines need no training data, so their predictions on every
row are out-of-sample. DeepSeek covers only the rows it was run on; it is
compared on exactly those rows.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from app.evaluation.gold import NONE_LABEL
from app.extraction.events import extract_events
from app.extraction.sections import Section
from app.models.dataset import EVENT, NON_EVENT, Example

#: Stored DeepSeek annotation files and the source file each passage-id prefix
#: refers to.
DEEPSEEK_FILES: Final[dict[str, dict[str, str]]] = {
    "llm_annotations": {"ev": "events_precision", "pe": "passages_events"},
    "llm_holdout": {"ev": "holdout_development"},
    "llm_test": {"ev": "holdout_test"},
}

#: Any timezone-aware instant; the rule extractor only uses it for attribution.
_AS_OF: Final[datetime] = datetime(2026, 1, 1, tzinfo=UTC)


def majority_scores(train: Sequence[Example], count: int) -> list[float]:
    """The training event rate, repeated ``count`` times.

    Below 0.5 at any realistic imbalance, so at threshold 0.5 every row is
    called ``none``.
    """
    if not train:
        raise ValueError("Cannot compute a majority baseline from no rows.")
    rate = sum(1 for example in train if example.label == EVENT) / len(train)
    return [rate] * count


def _section_for(text: str, section_key: str | None) -> Section:
    """A one-section 'filing' holding ``text``, keyed like its source section."""
    part: str | None = None
    item = "unknown"
    if section_key:
        pieces = section_key.split("_")
        if len(pieces) == 4 and pieces[0] == "part" and pieces[2] == "item":
            part, item = pieces[1].upper(), pieces[3].upper()
        elif len(pieces) == 2 and pieces[0] == "item":
            item = pieces[1].upper()
    return Section(part=part, item=item, title="", start=0, end=len(text), text=text)


def rule_score(text: str, section_key: str | None = None) -> float:
    """Highest confidence of any rule that fires on ``text``, else ``0.0``.

    ``section_key`` lets the section-suppression filter behave as it did on the
    original filing. Without one, no section is suppressed.
    """
    events = extract_events([_section_for(text, section_key)], as_of=_AS_OF)
    return max((event.confidence for event in events), default=0.0)


def nli_binary(scores: Mapping[str, float]) -> tuple[int, float]:
    """``(prediction, event score)`` from zero-shot class scores.

    The prediction is the argmax over all hypotheses, ``none`` included. The
    score is ``1 - P(none)``, which ranks rows by how little the model believes
    they are ordinary.
    """
    if NONE_LABEL not in scores:
        raise ValueError("Zero-shot scores must include the none hypothesis.")
    best = min(scores.items(), key=lambda item: (-item[1], item[0]))[0]
    prediction = NON_EVENT if best == NONE_LABEL else EVENT
    return prediction, 1.0 - float(scores[NONE_LABEL])


@dataclass(frozen=True)
class DeepSeekPrediction:
    """One stored DeepSeek binary prediction, mapped to a canonical row."""

    canonical_id: str
    prediction: int
    event_type: str
    prompt_version: str
    annotation_file: str


def load_deepseek(
    fixtures: Path,
    examples: Sequence[Example],
    *,
    files: Mapping[str, Mapping[str, str]] = DEEPSEEK_FILES,
) -> list[DeepSeekPrediction]:
    """Map stored DeepSeek annotations onto ``examples`` by source id.

    Annotations whose passage is not in ``examples`` (skipped or dropped rows)
    are ignored.
    """
    index: dict[tuple[str, str], str] = {}
    for example in examples:
        for source_file, source_id in zip(
            example.source_files, example.source_ids, strict=True
        ):
            index[(source_file, source_id)] = example.canonical_id

    predictions: list[DeepSeekPrediction] = []
    for name, prefixes in files.items():
        path = fixtures / f"{name}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            passage_id = payload["passage_id"]
            prefix_file = prefixes.get(passage_id[:2])
            if prefix_file is None:
                continue
            canonical_id = index.get((prefix_file, passage_id), "")
            if not canonical_id:
                continue
            event_type = payload["annotation"]["event_type"]
            predictions.append(
                DeepSeekPrediction(
                    canonical_id=canonical_id,
                    prediction=NON_EVENT if event_type == NONE_LABEL else EVENT,
                    event_type=event_type,
                    prompt_version=payload["prompt_version"],
                    annotation_file=name,
                )
            )
    return predictions


def score_all(
    examples: Sequence[Example], scorer: Callable[[Example], float]
) -> dict[str, float]:
    """``canonical_id -> score`` for every example."""
    return {example.canonical_id: scorer(example) for example in examples}
