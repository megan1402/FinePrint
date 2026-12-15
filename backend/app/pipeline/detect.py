"""The frozen binary event detector behind a stable interface.

Wraps :class:`app.models.candidate.Candidate` unchanged: three DistilBERT
members, mean probability ≥ 0.5, then the historical-date rule. This module
adds only what the pipeline needs around it: a version string recorded with
every run, and typed results.

The detector is frozen (Phase 9, ``docs/huggingface-roadmap.md``). Anything
that would change its decisions belongs in a new candidate directory with its
own evaluation, not here.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from app.pipeline.passages import Filing, FilingPassage

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_DETECTOR: Final[Path] = ROOT / "models" / "phase7" / "candidate"


@dataclass(frozen=True)
class Detection:
    passage_id: str
    score: float
    decision: int
    rule_fired: bool


def detector_version(directory: Path = DEFAULT_DETECTOR) -> str:
    """Name plus a hash of the manifest, so a retrained model can't be mistaken
    for the frozen one."""
    raw = (directory / "manifest.json").read_bytes()
    name = json.loads(raw)["name"]
    return f"{name}@{hashlib.sha256(raw).hexdigest()[:10]}"


class Detector:
    """Loads the members once; scores passages filing by filing."""

    def __init__(
        self, directory: Path = DEFAULT_DETECTOR, *, device: str = "cpu"
    ) -> None:
        from app.models.candidate import Candidate

        self.version = detector_version(directory)
        self._candidate = Candidate(directory, device=device)

    def detect(
        self, filing: Filing, passages: Sequence[FilingPassage]
    ) -> list[Detection]:
        if not passages:
            return []
        rows = [p.detector_input(filing) for p in passages]
        return to_detections(passages, self._candidate.score(rows))


def to_detections(
    passages: Sequence[FilingPassage], results: Sequence[dict[str, Any]]
) -> list[Detection]:
    return [
        Detection(
            passage_id=p.passage_id,
            score=float(r["score"]),
            decision=int(r["decision"]),
            rule_fired=bool(r["rule_fired"]),
        )
        for p, r in zip(passages, results, strict=True)
    ]
