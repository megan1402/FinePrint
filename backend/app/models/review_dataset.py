"""Review the consolidated dataset's flagged rows, with progress persistence.

The consolidation step (:mod:`app.models.consolidate`) reports rows that need a
human: contradictory labels, labels written before the current rubric, and
unlabelled rows. This module is the tool that works through them.

It is deliberately separate from :mod:`app.evaluation.review`, which labels a
single golden-set file. That tool rewrites the file it reads. This one must not:
the source fixtures are evidence, and a review that edits them destroys the
record of what was originally claimed.

What it writes
--------------
``reviewed.jsonl`` — one row per reviewed canonical text, with the original
labels, the verdict, and the rubric version used. Append-only in spirit: a
re-review replaces the row rather than adding a second one.

``progress.json`` — the queue position and the ids already done, so Ctrl-C
loses at most one answer.

Design notes
------------
* **Accepting is one keystroke.** Most pre-rubric labels are probably right; the
  tool should make agreeing cheap and disagreeing deliberate.
* **The original label is always shown.** A reviewer who cannot see what was
  claimed cannot judge whether it was wrong.
* **The reason is always shown.** "Contradictory" and "pre-rubric" need
  different attention.
* **Nothing is auto-resolved.** A contradictory row is not pre-filled with the
  majority label; the reviewer picks.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from app.evaluation.gold import LABELS, NONE_LABEL, SKIP_LABEL
from app.extraction.events import EVENT_TYPES as EVENT_CLASSES
from app.models.consolidate import (
    CURRENT_RUBRIC_VERSION,
    DEFAULT_OUTPUT_DIR,
)

#: Where reviewed verdicts are written.
DEFAULT_REVIEWED_PATH: Final[Path] = DEFAULT_OUTPUT_DIR / "reviewed.jsonl"

#: Where the queue position is written.
DEFAULT_PROGRESS_PATH: Final[Path] = DEFAULT_OUTPUT_DIR / "progress.json"

#: Where the queue itself is read from.
DEFAULT_QUEUE_PATH: Final[Path] = DEFAULT_OUTPUT_DIR / "review_queue.jsonl"

#: Keystrokes that are not labels.
_ACCEPT: Final[str] = "accept"
_BACK: Final[str] = "back"
_QUIT: Final[str] = "quit"

_ALIASES: Final[dict[str, str]] = {
    "": _ACCEPT,
    "a": _ACCEPT,
    "accept": _ACCEPT,
    "b": _BACK,
    "back": _BACK,
    "q": _QUIT,
    "quit": _QUIT,
    "n": NONE_LABEL,
    "s": SKIP_LABEL,
}


@dataclass(frozen=True)
class QueueItem:
    """One row from ``review_queue.jsonl``.

    Attributes
    ----------
    canonical_id:
        Content hash of the text.
    text:
        The passage.
    reasons:
        Why it needs review: ``contradictory``, ``pre_rubric``, ``unlabelled``.
    labels:
        Every distinct label the sources gave, sorted.
    sources:
        The source records, for provenance.
    """

    canonical_id: str
    text: str
    reasons: tuple[str, ...]
    labels: tuple[str, ...]
    sources: tuple[dict[str, object], ...]
    #: Order within a priority (lower first); set by targeted queues.
    rank: int = 0
    #: Extra lines to show the reviewer: filing dates, model answers, context.
    details: tuple[str, ...] = ()

    @property
    def original_label(self) -> str | None:
        """The label to show as the current verdict, or ``None``.

        A contradictory row has no single original label — that is the point —
        so it returns ``None`` and the reviewer must choose.
        """
        return self.labels[0] if len(self.labels) == 1 else None

    @property
    def priority(self) -> int:
        """Lower sorts first.

        Contradictions are the most damaging to training, then outdated
        positives, then everything else.
        """
        if "contradictory" in self.reasons:
            return 0
        if "pre_rubric" in self.reasons and self.original_label not in (
            None,
            NONE_LABEL,
            SKIP_LABEL,
        ):
            return 1
        if "pre_rubric" in self.reasons:
            return 2
        return 3


@dataclass
class Verdict:
    """One reviewed row, as written to ``reviewed.jsonl``."""

    canonical_id: str
    text: str
    original_labels: list[str]
    verdict: str
    reasons: list[str]
    rubric_version: str
    reviewed_at: str
    sources: list[dict[str, object]] = field(default_factory=list)

    @classmethod
    def build(
        cls,
        item: QueueItem,
        verdict: str,
        *,
        rubric_version: str = CURRENT_RUBRIC_VERSION,
    ) -> Verdict:
        return cls(
            canonical_id=item.canonical_id,
            text=item.text,
            original_labels=list(item.labels),
            verdict=verdict,
            reasons=list(item.reasons),
            rubric_version=rubric_version,
            reviewed_at=datetime.now(UTC).isoformat(timespec="seconds"),
            sources=list(item.sources),
        )


def load_queue(path: Path = DEFAULT_QUEUE_PATH) -> list[QueueItem]:
    """Read the review queue, sorted by priority then canonical id.

    Raises
    ------
    FileNotFoundError
        If the queue has not been generated. Run ``make consolidate`` first.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Run `make consolidate` to generate it."
        )

    items: list[QueueItem] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        items.append(
            QueueItem(
                canonical_id=payload["canonical_id"],
                text=payload["text"],
                reasons=tuple(payload["reasons"]),
                labels=tuple(payload["labels"]),
                sources=tuple(payload.get("sources", [])),
                rank=int(payload.get("rank", 0)),
                details=tuple(payload.get("details", [])),
            )
        )

    items.sort(key=lambda item: (item.priority, item.rank, item.canonical_id))
    return items


def load_reviewed(path: Path = DEFAULT_REVIEWED_PATH) -> dict[str, Verdict]:
    """Read existing verdicts, keyed by canonical id."""
    if not path.exists():
        return {}

    verdicts: dict[str, Verdict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        verdicts[payload["canonical_id"]] = Verdict(**payload)
    return verdicts


def save_reviewed(
    verdicts: dict[str, Verdict], path: Path = DEFAULT_REVIEWED_PATH
) -> None:
    """Write every verdict, one JSON object per line, sorted by id."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(asdict(verdicts[key]), ensure_ascii=False)
        for key in sorted(verdicts)
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_progress(path: Path = DEFAULT_PROGRESS_PATH) -> int:
    """The queue position to resume from, or 0."""
    if not path.exists():
        return 0
    payload = json.loads(path.read_text(encoding="utf-8"))
    return int(payload.get("position", 0))


def save_progress(position: int, path: Path = DEFAULT_PROGRESS_PATH) -> None:
    """Record the queue position."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"position": position}, indent=2) + "\n", encoding="utf-8"
    )


def resolve_answer(answer: str, original: str | None) -> str | None:
    """Turn one keystroke into a verdict, or ``None`` when it is not valid.

    ``""`` or ``a`` accepts the original label; ``b`` goes back; ``q`` quits;
    a digit ``1``–``11`` selects :data:`app.evaluation.gold.LABELS`; ``n`` and
    ``s`` select ``none`` and ``skip``; any full label name is accepted.

    Accepting is only valid when there is an original label to accept.
    """
    text = answer.strip().lower()

    alias = _ALIASES.get(text)
    if alias is not None:
        if alias == _ACCEPT:
            return original
        return alias

    if text.isdigit():
        index = int(text) - 1
        return LABELS[index] if 0 <= index < len(LABELS) else None

    return text if text in LABELS else None


def pending_items(
    queue: Sequence[QueueItem],
    reviewed: dict[str, Verdict],
) -> list[QueueItem]:
    """Queue items with no verdict yet, in queue order."""
    return [item for item in queue if item.canonical_id not in reviewed]


def main() -> None:
    """Manual entry point: ``python -m app.models.review_dataset``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE_PATH)
    parser.add_argument("--reviewed", type=Path, default=DEFAULT_REVIEWED_PATH)
    parser.add_argument("--progress", type=Path, default=DEFAULT_PROGRESS_PATH)
    parser.add_argument(
        "--status",
        action="store_true",
        help="print progress and exit without prompting",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="ignore the saved position and start from the top",
    )
    args = parser.parse_args()

    queue = load_queue(args.queue)
    reviewed = load_reviewed(args.reviewed)
    remaining = pending_items(queue, reviewed)

    if args.status:
        _print_status(queue, reviewed, remaining)
        return

    if not remaining:
        print(f"Nothing to review: all {len(queue)} queued row(s) are done.")
        return

    _print_keys()
    print(f"{len(remaining)} of {len(queue)} row(s) still to review.\n")

    position = 0 if args.restart else min(load_progress(args.progress), len(remaining))
    history: list[str] = []

    while position < len(remaining):
        item = remaining[position]
        _print_item(item, position + 1, len(remaining), reviewed)

        answer = _ask(item)
        if answer is None or answer == _QUIT:
            save_reviewed(reviewed, args.reviewed)
            save_progress(position, args.progress)
            print("\nSaved. Resume with the same command.")
            return

        if answer == _BACK:
            if not history:
                print("Already at the first row of this session — nothing to undo.")
                continue
            previous = history.pop()
            reviewed.pop(previous, None)
            save_reviewed(reviewed, args.reviewed)
            position -= 1
            print(f"Cleared the verdict for {previous}; showing it again.")
            continue

        reviewed[item.canonical_id] = Verdict.build(item, answer)
        history.append(item.canonical_id)
        save_reviewed(reviewed, args.reviewed)
        save_progress(position + 1, args.progress)
        position += 1

    save_reviewed(reviewed, args.reviewed)
    save_progress(position, args.progress)
    _print_status(queue, reviewed, pending_items(queue, reviewed))


def _print_status(
    queue: Sequence[QueueItem],
    reviewed: dict[str, Verdict],
    remaining: Sequence[QueueItem],
) -> None:
    """Print how far through the queue the reviewer is."""
    total = len(queue)
    done = total - len(remaining)
    print(f"reviewed: {done}/{total}")
    if remaining:
        print(
            f"next:     {remaining[0].canonical_id} ({', '.join(remaining[0].reasons)})"
        )
    else:
        print("queue empty — regenerate the dataset with `make consolidate`.")


def _ask(item: QueueItem) -> str | None:
    """Prompt until the keystroke is understood."""
    while True:
        try:
            answer = input("verdict> ")
        except (EOFError, KeyboardInterrupt):
            return None

        verdict = resolve_answer(answer, item.original_label)
        if verdict is not None:
            return verdict

        hint = "1-11, n, s, b (back) or q to quit"
        if item.original_label:
            hint = "1-11, n, s, b (back), enter (accept) or q to quit"
        print(f"? press {hint}")


def _print_keys() -> None:
    """Print the key list."""
    print("Keys:")
    for index, label in enumerate(EVENT_CLASSES, start=1):
        print(f"  {index}. {label}")
    print(
        "  n = none (no event here)   s = skip (too ambiguous to judge)\n"
        "  enter = accept the existing label   b = back   q = save and quit\n"
    )


def _print_item(
    item: QueueItem,
    position: int,
    total: int,
    reviewed: dict[str, Verdict],
) -> None:
    """Print one queue row with everything needed to judge it."""
    text = " ".join(item.text.split())
    print(f"[{position}/{total}] {item.canonical_id}")
    print(f"  why:      {', '.join(item.reasons)}")

    ticker = _first_source_value(item, "ticker")
    accession = _first_source_value(item, "accession_number")
    section = _first_source_value(item, "section_key")
    if ticker or accession:
        print(f"  source:   {ticker or '?'} {accession or ''} {section or ''}".rstrip())

    print(f"  existing: {', '.join(item.labels) if item.labels else '(no label yet)'}")
    print(f"  {text}")
    for line in item.details:
        print(f"  {line}")

    if len(item.sources) > 1:
        print("  provenance:")
        for source in item.sources:
            print(
                f"    {source.get('source_file')}:{source.get('source_id')} "
                f"-> {source.get('label')}"
            )

    if item.canonical_id in reviewed:
        print(f"  reviewed: {reviewed[item.canonical_id].verdict}")


def _first_source_value(item: QueueItem, key: str) -> str | None:
    """The first non-empty value of ``key`` across the source records."""
    for source in item.sources:
        value = source.get(key)
        if value:
            return str(value)
    return None


if __name__ == "__main__":
    main()
