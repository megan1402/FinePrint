"""Consolidate the labelled snippet files into one auditable dataset.

The project accumulated five labelled files over several months, each written
against a slightly different rubric. Before any supervised model can be trained
they have to be merged, and the merge has to be honest about what it finds:

* the same sentence labelled differently in two files;
* the same sentence labelled twice under different ids;
* labels written before the rubric rules that now contradict them;
* ids that collide across files because each file numbered from ``ev0001``.

This module does **not** resolve any of those. It reports them and writes a
review queue. A human decides; a script that silently picks a winner would
launder an annotation error into a training label.

What it produces
----------------
* :class:`CanonicalSnippet` — one row per distinct text, with every source
  record that contributed to it.
* :func:`consolidate` — the merge, plus the audit findings.
* :func:`write_dataset` / :func:`write_review_queue` — the two output files.

The original files are never modified. Consolidation reads them and writes
elsewhere.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Final

from app.evaluation.gold import SKIP_LABEL, GoldSnippet, load_gold

#: The files that make up the labelled corpus, in the order they were written.
#: Order matters only for reporting: the first file is the oldest.
SOURCE_FILES: Final[tuple[str, ...]] = (
    "events_gold",
    "events_precision",
    "holdout_development",
    "holdout_test",
    "passages_events",
)

#: Where the consolidated outputs go. Deliberately outside ``tests/fixtures`` so
#: nothing that reads the fixtures picks them up by accident.
DEFAULT_OUTPUT_DIR: Final[Path] = (
    Path(__file__).resolve().parents[3] / "data" / "consolidated"
)

#: The rubric version stamped on new review verdicts. ``2026-11-29.1``
#: introduced the undated-event, unclosed-transaction and heading rules;
#: ``2026-12-10.1`` defines the guidance and earnings classes, tags and the
#: historical-restatement rule. See ``docs/methodology.md`` and
#: ``PROMPT_VERSION`` in :mod:`app.annotation.prompt`. Which rows count as
#: pre-rubric is decided by :data:`PRE_RUBRIC_FILES`, not by this constant.
CURRENT_RUBRIC_VERSION: Final[str] = "2026-12-10.1"

#: Files whose labels predate :data:`CURRENT_RUBRIC_VERSION`. Every label in
#: them is flagged for review, not just the ones that visibly conflict.
PRE_RUBRIC_FILES: Final[frozenset[str]] = frozenset({"events_gold", "events_precision"})

#: Whitespace runs, collapsed before hashing. Two snippets that differ only in
#: line wrapping are the same snippet.
_WHITESPACE: Final[re.Pattern[str]] = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Collapse whitespace and case-fold, for comparison only.

    The stored text is never normalised — a model should see the original
    casing. This is the key used to decide whether two rows are the same row.
    """
    return _WHITESPACE.sub(" ", text).strip().casefold()


def content_hash(text: str) -> str:
    """Short, stable hash of the normalised text.

    Twelve hex characters is enough to make a collision implausible at this
    scale (a few hundred rows) and short enough to read in a report.
    """
    return hashlib.sha256(normalise(text).encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class SourceRecord:
    """One row from one source file, kept verbatim for provenance."""

    source_file: str
    source_id: str
    label: str | None
    ticker: str | None
    accession_number: str | None
    section_key: str | None
    detected_type: str | None

    @property
    def is_scored(self) -> bool:
        """True when the label counts towards a metric."""
        return self.label is not None and self.label != SKIP_LABEL


@dataclass(frozen=True)
class CanonicalSnippet:
    """One distinct text, with every source record that produced it.

    Attributes
    ----------
    canonical_id:
        Globally unique, derived from the content hash. Stable across runs and
        independent of the source files' own numbering.
    text:
        The text as it appeared in the first source record that contributed.
    label:
        The agreed label, or ``None`` when the sources disagree or none of them
        is labelled. Never guessed.
    sources:
        Every source record, in file order.
    """

    canonical_id: str
    text: str
    label: str | None
    sources: tuple[SourceRecord, ...]

    @property
    def labels(self) -> frozenset[str]:
        """Every distinct label the sources gave, ignoring unlabelled rows."""
        return frozenset(
            record.label for record in self.sources if record.label is not None
        )

    @property
    def is_contradictory(self) -> bool:
        """True when the sources disagree on the label."""
        return len(self.labels) > 1

    @property
    def is_unlabelled(self) -> bool:
        """True when no source labelled it."""
        return not self.labels

    @property
    def is_scored(self) -> bool:
        """True when it has a single, non-skip label."""
        return self.label is not None and self.label != SKIP_LABEL

    @property
    def source_files(self) -> tuple[str, ...]:
        """Distinct source files, in first-seen order."""
        seen: list[str] = []
        for record in self.sources:
            if record.source_file not in seen:
                seen.append(record.source_file)
        return tuple(seen)

    @property
    def is_pre_rubric(self) -> bool:
        """True when any contributing label predates the current rubric."""
        return any(
            record.source_file in PRE_RUBRIC_FILES and record.label is not None
            for record in self.sources
        )


@dataclass
class Audit:
    """Everything the consolidation found, ready to be written as a report."""

    rows_read: int = 0
    distinct_texts: int = 0
    exact_duplicates: int = 0
    contradictory: list[CanonicalSnippet] = field(default_factory=list)
    pre_rubric: list[CanonicalSnippet] = field(default_factory=list)
    unlabelled: list[CanonicalSnippet] = field(default_factory=list)
    near_duplicates: list[tuple[str, str, float]] = field(default_factory=list)
    id_collisions: dict[str, list[str]] = field(default_factory=dict)
    labels_before: Counter[str] = field(default_factory=Counter)
    labels_after: Counter[str] = field(default_factory=Counter)
    scored_before: int = 0
    scored_after: int = 0

    def summary(self) -> str:
        """A short human-readable report."""
        lines = [
            f"rows read:            {self.rows_read}",
            f"distinct texts:       {self.distinct_texts}",
            f"exact duplicates:     {self.exact_duplicates}",
            f"contradictory labels: {len(self.contradictory)}",
            f"pre-rubric labels:    {len(self.pre_rubric)}",
            f"unlabelled:           {len(self.unlabelled)}",
            f"near-duplicate pairs: {len(self.near_duplicates)}",
            f"colliding ids:        {len(self.id_collisions)}",
            "",
            f"scored rows before:   {self.scored_before}",
            f"scored rows after:    {self.scored_after}",
        ]
        return "\n".join(lines)


def _record(source_file: str, snippet: GoldSnippet) -> SourceRecord:
    return SourceRecord(
        source_file=source_file,
        source_id=snippet.id,
        label=snippet.label,
        ticker=snippet.ticker,
        accession_number=snippet.accession_number,
        section_key=snippet.section_key,
        detected_type=snippet.detected_type,
    )


def _resolve_label(records: Sequence[SourceRecord]) -> str | None:
    """The label for a group of records, or ``None`` when they disagree.

    A single distinct label wins. Two or more distinct labels produce ``None``:
    the row is contradictory and must be reviewed, not averaged. ``skip`` is a
    label like any other here — a row labelled ``skip`` in one file and
    ``acquisition`` in another is a contradiction worth seeing.
    """
    labels = {record.label for record in records if record.label is not None}
    if len(labels) == 1:
        return next(iter(labels))
    return None


def consolidate(
    sources: Sequence[tuple[str, Sequence[GoldSnippet]]],
    *,
    near_duplicate_threshold: float = 0.9,
) -> tuple[list[CanonicalSnippet], Audit]:
    """Merge ``sources`` into canonical snippets and audit the result.

    Parameters
    ----------
    sources:
        ``(source_file, snippets)`` pairs. The file name is recorded on every
        source record and drives the pre-rubric flag.
    near_duplicate_threshold:
        Jaccard similarity above which two distinct texts are reported as
        near-duplicates. Reporting only — nothing is merged on this basis.

    Returns
    -------
    tuple[list[CanonicalSnippet], Audit]
        The canonical snippets in first-seen order, and the audit.
    """
    audit = Audit()
    groups: dict[str, list[tuple[str, GoldSnippet]]] = {}
    order: list[str] = []
    ids_seen: dict[str, list[str]] = {}

    for source_file, snippets in sources:
        for snippet in snippets:
            audit.rows_read += 1
            if snippet.label is not None:
                audit.labels_before[snippet.label] += 1
                if snippet.label != SKIP_LABEL:
                    audit.scored_before += 1

            ids_seen.setdefault(snippet.id, []).append(source_file)

            key = content_hash(snippet.text)
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append((source_file, snippet))

    canonical: list[CanonicalSnippet] = []
    for key in order:
        members = groups[key]
        records = tuple(_record(name, item) for name, item in members)
        label = _resolve_label(records)
        merged = CanonicalSnippet(
            canonical_id=key,
            text=members[0][1].text,
            label=label,
            sources=records,
        )
        canonical.append(merged)

        audit.exact_duplicates += len(members) - 1
        if merged.is_contradictory:
            audit.contradictory.append(merged)
        if merged.is_unlabelled:
            audit.unlabelled.append(merged)
        if merged.is_pre_rubric:
            audit.pre_rubric.append(merged)
        if merged.is_scored and merged.label is not None:
            audit.labels_after[merged.label] += 1
            audit.scored_after += 1

    audit.distinct_texts = len(canonical)
    audit.id_collisions = {
        snippet_id: files
        for snippet_id, files in ids_seen.items()
        if len(set(files)) > 1
    }
    audit.near_duplicates = find_near_duplicates(
        canonical, threshold=near_duplicate_threshold
    )
    return canonical, audit


def _tokens(text: str) -> frozenset[str]:
    """Word set for Jaccard similarity."""
    return frozenset(re.findall(r"[a-z0-9]+", normalise(text)))


def find_near_duplicates(
    snippets: Sequence[CanonicalSnippet],
    *,
    threshold: float = 0.9,
) -> list[tuple[str, str, float]]:
    """Pairs of distinct texts whose word sets overlap above ``threshold``.

    Quadratic in the number of snippets, which is fine at a few hundred rows
    and would not be at a few hundred thousand. The point is to surface
    sentences that differ by a clause — the kind that leak across a split.

    Returns
    -------
    list[tuple[str, str, float]]
        ``(canonical_id_a, canonical_id_b, jaccard)``, sorted by similarity
        descending.
    """
    token_sets = [(snippet.canonical_id, _tokens(snippet.text)) for snippet in snippets]
    pairs: list[tuple[str, str, float]] = []

    for index, (id_a, tokens_a) in enumerate(token_sets):
        if not tokens_a:
            continue
        for id_b, tokens_b in token_sets[index + 1 :]:
            if not tokens_b:
                continue
            union = tokens_a | tokens_b
            if not union:
                continue
            similarity = len(tokens_a & tokens_b) / len(union)
            if similarity >= threshold:
                pairs.append((id_a, id_b, similarity))

    pairs.sort(key=lambda item: item[2], reverse=True)
    return pairs


def load_sources(
    fixtures_dir: Path,
    *,
    files: Sequence[str] = SOURCE_FILES,
) -> list[tuple[str, list[GoldSnippet]]]:
    """Read every source file, skipping any that is absent.

    A missing file is not an error: the corpus is assembled over time and a
    partial checkout should still consolidate what it has.
    """
    sources: list[tuple[str, list[GoldSnippet]]] = []
    for name in files:
        path = fixtures_dir / f"{name}.jsonl"
        if not path.exists():
            continue
        sources.append((name, load_gold(path)))
    return sources


def apply_verdicts(
    snippets: Sequence[CanonicalSnippet],
    verdicts: Mapping[str, str],
) -> list[CanonicalSnippet]:
    """Return ``snippets`` with reviewed verdicts applied.

    A verdict overrides the label the sources agreed on. That is the point of
    the review: a human looked at the text and the rubric and decided.

    Rows with no verdict keep their existing label. A row whose sources
    disagreed and which has no verdict stays unlabelled and is excluded from
    training — an unresolved contradiction must not become a training label by
    default.

    Parameters
    ----------
    snippets:
        The consolidated rows.
    verdicts:
        ``canonical_id -> label``, from ``reviewed.jsonl``.
    """
    return [
        replace(snippet, label=verdicts[snippet.canonical_id])
        if snippet.canonical_id in verdicts
        else snippet
        for snippet in snippets
    ]


def write_dataset(snippets: Sequence[CanonicalSnippet], path: Path) -> None:
    """Write the canonical dataset as JSON Lines.

    Only scored rows are written. Contradictory and unlabelled rows go to the
    review queue instead — a training file should not contain a row whose label
    is unknown.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "canonical_id": snippet.canonical_id,
                "text": snippet.text,
                "label": snippet.label,
                "source_files": [record.source_file for record in snippet.sources],
                "source_ids": [record.source_id for record in snippet.sources],
                # Per-source labels as originally written, before any review
                # verdict. ``label`` above is the reviewed one.
                "original_labels": [record.label for record in snippet.sources],
                "accession_numbers": [
                    record.accession_number for record in snippet.sources
                ],
                "section_keys": [record.section_key for record in snippet.sources],
                "ticker": _first_ticker(snippet),
            },
            ensure_ascii=False,
        )
        for snippet in snippets
        if snippet.is_scored
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _first_ticker(snippet: CanonicalSnippet) -> str | None:
    """The ticker of the first source record that has one."""
    for record in snippet.sources:
        if record.ticker:
            return record.ticker
    return None


def write_review_queue(snippets: Sequence[CanonicalSnippet], path: Path) -> None:
    """Write the rows a human must look at, with the reason attached.

    A row appears once per reason, so a contradictory pre-rubric row is listed
    twice. That is deliberate: the two problems need different decisions.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    for snippet in snippets:
        reasons: list[str] = []
        if snippet.is_contradictory:
            reasons.append("contradictory")
        if snippet.is_pre_rubric:
            reasons.append("pre_rubric")
        if snippet.is_unlabelled:
            reasons.append("unlabelled")
        if not reasons:
            continue

        lines.append(
            json.dumps(
                {
                    "canonical_id": snippet.canonical_id,
                    "text": snippet.text,
                    "reasons": reasons,
                    "labels": sorted(snippet.labels),
                    "sources": [asdict(record) for record in snippet.sources],
                },
                ensure_ascii=False,
            )
        )

    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_report(audit: Audit, path: Path) -> None:
    """Write the audit as Markdown, for reading rather than parsing."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def table(counter: Counter[str]) -> list[str]:
        rows = ["| label | count |", "|---|---|"]
        for label in sorted(counter):
            rows.append(f"| {label} | {counter[label]} |")
        return rows

    lines = [
        "# Dataset consolidation report",
        "",
        "Generated by `python -m app.models.consolidate`. The original fixture",
        "files were not modified.",
        "",
        "## Totals",
        "",
        "```",
        audit.summary(),
        "```",
        "",
        "## Class distribution before consolidation",
        "",
        *table(audit.labels_before),
        "",
        "## Class distribution after consolidation",
        "",
        "Only rows with a single agreed label are counted. Contradictory and",
        "unlabelled rows are excluded until a human resolves them.",
        "",
        *table(audit.labels_after),
        "",
        "## Contradictory labels",
        "",
    ]

    if audit.contradictory:
        lines += ["| canonical id | labels | sources | text |", "|---|---|---|---|"]
        for snippet in audit.contradictory:
            labels = ", ".join(sorted(snippet.labels))
            sources = ", ".join(
                f"{record.source_file}:{record.source_id}" for record in snippet.sources
            )
            text = " ".join(snippet.text.split())[:120]
            lines.append(
                f"| `{snippet.canonical_id}` | {labels} | {sources} | {text} |"
            )
    else:
        lines.append("None.")

    lines += ["", "## Near-duplicate pairs", ""]
    if audit.near_duplicates:
        lines += ["| a | b | jaccard |", "|---|---|---|"]
        for id_a, id_b, similarity in audit.near_duplicates:
            lines.append(f"| `{id_a}` | `{id_b}` | {similarity:.3f} |")
    else:
        lines.append("None above the threshold.")

    lines += ["", "## Colliding source ids", ""]
    if audit.id_collisions:
        lines += ["| source id | files |", "|---|---|"]
        for snippet_id, files in sorted(audit.id_collisions.items()):
            lines.append(f"| `{snippet_id}` | {', '.join(sorted(set(files)))} |")
    else:
        lines.append("None.")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_verdicts(path: Path) -> dict[str, str]:
    """Read ``canonical_id -> verdict`` from a reviewed file, or ``{}``."""
    if not path.exists():
        return {}
    verdicts: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        verdicts[payload["canonical_id"]] = payload["verdict"]
    return verdicts


#: Verdict files applied in order; a later file overrides an earlier one, so a
#: rubric re-review (rubric ``2026-12-10.1``) supersedes the first review.
DEFAULT_VERDICT_FILES: tuple[str, ...] = ("reviewed.jsonl", "rubric_reviewed.jsonl")


def load_verdict_files(paths: Sequence[Path]) -> dict[str, str]:
    """Merge verdict files in order; later files override earlier ones.

    Missing files are skipped.
    """
    merged: dict[str, str] = {}
    for path in paths:
        merged.update(_load_verdicts(path))
    return merged


def _recount(snippets: Sequence[CanonicalSnippet], audit: Audit) -> Audit:
    """Recompute the post-consolidation counts after verdicts are applied."""
    after: Counter[str] = Counter()
    scored = 0
    for snippet in snippets:
        if snippet.is_scored and snippet.label is not None:
            after[snippet.label] += 1
            scored += 1
    audit.labels_after = after
    audit.scored_after = scored
    return audit


def main() -> None:
    """Manual entry point: ``python -m app.models.consolidate``."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixtures",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "tests" / "fixtures",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.9)
    parser.add_argument(
        "--reviewed",
        type=Path,
        nargs="+",
        default=None,
        help="verdict files to apply in order, later overriding earlier "
        "(default: <output>/reviewed.jsonl then <output>/rubric_reviewed.jsonl)",
    )
    args = parser.parse_args()

    sources = load_sources(args.fixtures)
    if not sources:
        raise SystemExit(f"No source files found in {args.fixtures}.")

    snippets, audit = consolidate(
        sources, near_duplicate_threshold=args.near_duplicate_threshold
    )

    verdict_paths = args.reviewed or [
        args.output / name for name in DEFAULT_VERDICT_FILES
    ]
    verdicts = load_verdict_files(verdict_paths)
    if verdicts:
        snippets = apply_verdicts(snippets, verdicts)
        audit = _recount(snippets, audit)
        names = ", ".join(path.name for path in verdict_paths if path.exists())
        print(f"applied {len(verdicts)} reviewed verdict(s) from {names}")

    write_dataset(snippets, args.output / "dataset.jsonl")
    write_review_queue(snippets, args.output / "review_queue.jsonl")
    write_report(audit, args.output / "report.md")

    print(audit.summary())
    print(f"\nwrote {args.output / 'dataset.jsonl'}")
    print(f"wrote {args.output / 'review_queue.jsonl'}")
    print(f"wrote {args.output / 'report.md'}")


if __name__ == "__main__":
    main()
