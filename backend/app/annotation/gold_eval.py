"""Phase 5: run the teacher (DeepSeek) on every gold row, and score it.

Three steps, each a sub-command:

``estimate``
    Renders the prompt for every gold row and measures it. **No API call.**
    Prints the token and cost estimate, and saves a prompt snapshot for
    reproducibility.
``run``
    Annotates every gold row with DeepSeek under the current prompt version.
    Appends to ``tests/fixtures/llm_gold_<prompt version>.jsonl``, records the
    API's token usage per call, and writes a manifest beside it. Resumable:
    passages already annotated are skipped. Refuses to start without
    ``--confirm-cost``.
``score``
    Per-class precision, recall, F1 and counts for DeepSeek against the gold
    labels, and the binary comparison with the Phase 2 HF models **on exactly the
    rows DeepSeek answered** (out-of-fold scores, threshold 0.5).

Gold rows are the consolidated dataset. Each is rebuilt from its source fixture
(for the stored context) and given its filing's form, filing date and period of
report from the index. The passage id is the row's ``canonical_id``, unique
across source files.

Run: ``cd backend && ../.venv/bin/python -m app.annotation.gold_eval estimate``
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from app.annotation.prompt import (
    PROMPT_VERSION,
    FilingInfo,
    Prompt,
    build_prompt,
    rubric_text,
    rubric_version,
)
from app.evaluation.gold import NONE_LABEL, SKIP_LABEL, GoldSnippet, load_gold
from app.evaluation.reserved import reserved_in
from app.models.rubric_review import (
    DEFAULT_DATASET,
    DEFAULT_INDEX,
    FilingFacts,
    GoldRow,
    load_filing_facts,
    load_rows,
)

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
FIXTURES: Final[Path] = ROOT / "tests" / "fixtures"
DEFAULT_OOF: Final[Path] = ROOT / "data" / "models" / "phase2" / "oof_predictions.jsonl"
DEFAULT_REPORT_DIR: Final[Path] = ROOT / "data" / "models" / "phase5"

#: Where the prompt snapshot for each version is kept (tracked).
PROMPT_SNAPSHOTS: Final[Path] = FIXTURES / "prompts"

#: Characters per token: English prose tokenises at roughly 3-4 characters per
#: token. Estimates are reported at both ends.
CHARS_PER_TOKEN_RANGE: Final[tuple[float, float]] = (4.0, 3.0)

#: The HF models compared on identical rows.
HF_MODELS: Final[tuple[str, ...]] = ("tfidf", "distilbert", "finbert")


def annotation_path(model: str, prompt_version: str = PROMPT_VERSION) -> Path:
    """Where the gold annotations of ``model`` under ``prompt_version`` go.

    One file per model and prompt version, so runs never mix.
    """
    return FIXTURES / f"llm_gold_{model}_{prompt_version}.jsonl"


# --- Building the gold prompts ------------------------------------------------


@dataclass(frozen=True)
class GoldPrompt:
    """One gold row, ready to send."""

    row: GoldRow
    snippet: GoldSnippet
    filing: FilingInfo
    prompt: Prompt


def source_snippets(fixtures: Path = FIXTURES) -> dict[tuple[str, str], GoldSnippet]:
    """``(source file, source id) -> snippet`` over every labelled fixture."""
    found: dict[tuple[str, str], GoldSnippet] = {}
    for path in sorted(fixtures.glob("*.jsonl")):
        if path.name.startswith("llm_"):
            continue
        try:
            snippets = load_gold(path)
        except (ValueError, KeyError, TypeError):
            continue  # not a snippet file
        for snippet in snippets:
            found[(path.stem, snippet.id)] = snippet
    return found


def gold_snippet(
    row: GoldRow, sources: Mapping[tuple[str, str], GoldSnippet]
) -> GoldSnippet:
    """The row as a prompt input: its text, the first stored context, no label.

    The label is never copied, so it cannot reach the prompt.
    """
    originals = [
        sources[key]
        for key in zip(row.source_files, row.source_ids, strict=True)
        if key in sources
    ]
    context = next((s.context for s in originals if s.context), None)
    section = next((s for s in row.section_keys if s), None)
    return GoldSnippet(
        id=row.canonical_id,
        text=row.text,
        ticker=row.ticker,
        accession_number=row.accession,
        section_key=section,
        context=context,
    )


def filing_info(facts: FilingFacts | None) -> FilingInfo:
    """Index facts as prompt metadata."""
    if facts is None:
        return FilingInfo()
    return FilingInfo(
        form=facts.form,
        filing_date=facts.filing_date.isoformat() if facts.filing_date else None,
        report_date=facts.report_date.isoformat() if facts.report_date else None,
    )


def build_gold_prompts(
    rows: Sequence[GoldRow],
    sources: Mapping[tuple[str, str], GoldSnippet],
    facts: Mapping[str, FilingFacts],
) -> list[GoldPrompt]:
    """One prompt per gold row.

    Raises
    ------
    ValueError
        If any row belongs to a reserved test issuer.
    """
    leaked = reserved_in(row.ticker for row in rows)
    if leaked:
        raise ValueError(f"Gold rows include reserved test issuers: {leaked}.")

    prompts: list[GoldPrompt] = []
    for row in rows:
        snippet = gold_snippet(row, sources)
        filing = filing_info(facts.get(row.accession or ""))
        prompts.append(
            GoldPrompt(
                row=row,
                snippet=snippet,
                filing=filing,
                prompt=build_prompt(snippet, filing=filing),
            )
        )
    return prompts


# --- Cost estimate --------------------------------------------------------------


def shared_prefix_chars(prompts: Sequence[GoldPrompt]) -> int:
    """Length of the text every prompt starts with (cacheable by the API)."""
    if not prompts:
        return 0
    first = prompts[0].prompt.text
    length = len(first)
    for item in prompts[1:]:
        text = item.prompt.text
        limit = min(length, len(text))
        index = 0
        while index < limit and first[index] == text[index]:
            index += 1
        length = index
    return length


def output_chars_per_call(fixtures: Path = FIXTURES) -> float:
    """Mean length of the stored DeepSeek answers (the JSON object)."""
    lengths = [
        len(json.dumps(json.loads(line)["annotation"]))
        for path in fixtures.glob("llm_*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return sum(lengths) / len(lengths) if lengths else 600.0


def estimate(
    prompts: Sequence[GoldPrompt],
    *,
    output_chars: float,
    input_price: float | None = None,
    cached_input_price: float | None = None,
    output_price: float | None = None,
) -> dict[str, Any]:
    """Token and cost estimate for one call per prompt.

    Prices are USD per million tokens. ``cached_input_price`` applies to the
    shared prefix after the first call; omit it to assume no caching.
    """
    calls = len(prompts)
    input_chars = sum(len(item.prompt.text) for item in prompts)
    prefix = shared_prefix_chars(prompts)
    cached_chars = prefix * max(calls - 1, 0)
    total_output_chars = output_chars * calls

    result: dict[str, Any] = {
        "calls": calls,
        "input_chars": input_chars,
        "input_chars_per_call": round(input_chars / calls) if calls else 0,
        "shared_prefix_chars": prefix,
        "output_chars_per_call": round(output_chars),
        "estimates": [],
    }
    for chars_per_token in CHARS_PER_TOKEN_RANGE:
        input_tokens = input_chars / chars_per_token
        cached_tokens = cached_chars / chars_per_token
        output_tokens = total_output_chars / chars_per_token
        entry: dict[str, Any] = {
            "chars_per_token": chars_per_token,
            "input_tokens": round(input_tokens),
            "cacheable_input_tokens": round(cached_tokens),
            "output_tokens": round(output_tokens),
        }
        if input_price is not None and output_price is not None:
            no_cache = (input_tokens * input_price + output_tokens * output_price) / 1e6
            entry["usd_no_cache"] = round(no_cache, 4)
            if cached_input_price is not None:
                saving = cached_tokens * (input_price - cached_input_price) / 1e6
                entry["usd_with_cache"] = round(no_cache - saving, 4)
        result["estimates"].append(entry)
    return result


def write_prompt_snapshot(prompts: Sequence[GoldPrompt], directory: Path) -> Path:
    """Save the rubric and one rendered example prompt for this version."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{PROMPT_VERSION}.md"
    example = prompts[0].prompt.text if prompts else ""
    path.write_text(
        f"# Prompt {PROMPT_VERSION} (rubric {rubric_version()})\n\n"
        "Saved for reproducibility. The rubric is section 1 of "
        "`docs/methodology.md` at this version.\n\n"
        "## Example rendered prompt (first gold row)\n\n"
        f"````text\n{example}\n````\n\n"
        "## Embedded rubric\n\n"
        f"````markdown\n{rubric_text()}\n````\n",
        encoding="utf-8",
    )
    return path


# --- Budget and price window ---------------------------------------------------


@dataclass(frozen=True)
class Prices:
    """USD per million tokens."""

    input: float
    cached_input: float
    output: float


def call_cost(usage: Mapping[str, Any], prices: Prices) -> float:
    """USD for one call, from the API's usage object.

    Cache-hit tokens are billed at the cached price, cache-miss tokens at the
    input price. If the API reports no split, every prompt token is a miss.
    """
    prompt = int(usage.get("prompt_tokens", 0))
    hit = int(usage.get("prompt_cache_hit_tokens", 0))
    miss = int(usage.get("prompt_cache_miss_tokens", prompt - hit))
    output = int(usage.get("completion_tokens", 0))
    return (
        hit * prices.cached_input + miss * prices.input + output * prices.output
    ) / 1e6


#: Peak-price hours (UTC, Monday to Friday), from DeepSeek's pricing page,
#: December 2026: 01:00-04:00 and 06:00-10:00. Chinese public holidays are
#: off-peak there; they are treated as peak here, which only errs cautious.
PEAK_HOURS_UTC: Final[tuple[range, ...]] = (range(1, 4), range(6, 10))


def is_peak(moment: datetime) -> bool:
    """Whether ``moment`` (timezone-aware) is in a peak-price window."""
    utc = moment.astimezone(UTC)
    return utc.weekday() < 5 and any(utc.hour in hours for hours in PEAK_HOURS_UTC)


@dataclass
class RunGuard:
    """Stops a run before it overspends or enters peak pricing.

    ``before_each`` is the batch hook; ``record`` is the transport's usage hook.
    A call is started only if the budget still covers the most expensive call
    seen so far (or ``first_call_reserve`` before any call) for every one of
    ``concurrency`` calls that may be in flight, so the budget is never crossed
    by more than the estimation error of those calls.

    Thread-safe: with concurrent workers, ``start`` (called on the worker
    thread) binds the passage that thread's usage is recorded against.
    """

    budget: float
    prices: Prices
    first_call_reserve: float
    now: Any = None
    spent: float = 0.0
    passage: str | None = None
    log: list[dict[str, Any]] | None = None
    #: When set, every call's usage is appended here immediately, so a crash
    #: never loses the record of calls already paid for.
    usage_path: Path | None = None
    concurrency: int = 1
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _local: threading.local = field(default_factory=threading.local, repr=False)

    def __post_init__(self) -> None:
        if self.now is None:
            self.now = lambda: datetime.now(UTC)
        if self.log is None:
            self.log = []

    def reserve(self) -> float:
        with self._lock:
            costs = [float(entry["usd"]) for entry in self.log or []]
        return max(costs) if costs else self.first_call_reserve

    def before_each(self, passage_id: str) -> str | None:
        if is_peak(self.now()):
            return "peak-price window (UTC); re-run off-peak to resume"
        needed = self.reserve() * self.concurrency
        if self.spent + needed > self.budget:
            return (
                f"budget: spent ${self.spent:.4f} of ${self.budget:.4f}, "
                f"next {self.concurrency} call(s) may cost ${needed:.4f}"
            )
        self.passage = passage_id
        return None

    def start(self, passage_id: str) -> None:
        """Attribute this thread's next calls to ``passage_id``."""
        self._local.passage = passage_id

    def record(self, usage: Mapping[str, Any]) -> None:
        cost = call_cost(usage, self.prices)
        passage = getattr(self._local, "passage", None) or self.passage
        entry = {"passage_id": passage, **usage, "usd": round(cost, 8)}
        with self._lock:
            self.spent += cost
            assert self.log is not None
            self.log.append(entry)
            if self.usage_path is not None:
                with self.usage_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry) + "\n")


# --- Scoring ------------------------------------------------------------------


def _f1(precision: float, recall: float) -> float:
    total = precision + recall
    return 2 * precision * recall / total if total else 0.0


def per_class_metrics(
    gold: Sequence[str], predicted: Sequence[str]
) -> dict[str, dict[str, float | int]]:
    """Precision, recall, F1, support and predicted count for every class.

    A predicted ``skip`` (abstention) counts as ``none``: it reports no event.
    Classes seen in neither sequence are omitted.
    """
    if len(gold) != len(predicted):
        raise ValueError("gold and predicted differ in length.")
    answers = [NONE_LABEL if p == SKIP_LABEL else p for p in predicted]
    classes = sorted(set(gold) | set(answers))
    table: dict[str, dict[str, float | int]] = {}
    for name in classes:
        tp = sum(g == name and p == name for g, p in zip(gold, answers, strict=True))
        support = sum(g == name for g in gold)
        called = sum(p == name for p in answers)
        precision = tp / called if called else 0.0
        recall = tp / support if support else 0.0
        table[name] = {
            "precision": precision,
            "recall": recall,
            "f1": _f1(precision, recall),
            "support": support,
            "predicted": called,
            "tp": tp,
        }
    return table


def macro_f1(table: Mapping[str, Mapping[str, float | int]]) -> float:
    """Mean F1 over event classes with gold support (``none`` excluded)."""
    scores = [
        float(row["f1"])
        for name, row in table.items()
        if name != NONE_LABEL and int(row["support"]) > 0
    ]
    return sum(scores) / len(scores) if scores else 0.0


def binary_metrics(
    gold: Sequence[int], predicted: Sequence[int]
) -> dict[str, float | int]:
    """Event-vs-none metrics."""
    tp = sum(g and p for g, p in zip(gold, predicted, strict=True))
    fp = sum((not g) and p for g, p in zip(gold, predicted, strict=True))
    fn = sum(g and (not p) for g, p in zip(gold, predicted, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "rows": len(gold),
    }


def detection_recall_by_class(
    gold: Sequence[str], detected: Sequence[int]
) -> dict[str, dict[str, int]]:
    """For a binary model: how many gold events of each class it flagged."""
    table: dict[str, dict[str, int]] = {}
    for name, hit in zip(gold, detected, strict=True):
        if name == NONE_LABEL:
            continue
        row = table.setdefault(name, {"support": 0, "detected": 0})
        row["support"] += 1
        row["detected"] += int(hit)
    return table


def error_type(gold: str, predicted: str) -> str:
    """Classify one answer against gold: correct, false_positive,
    false_negative or wrong_class. A predicted ``skip`` is ``none``."""
    answer = NONE_LABEL if predicted == SKIP_LABEL else predicted
    if answer == gold:
        return "correct"
    if gold == NONE_LABEL:
        return "false_positive"
    if answer == NONE_LABEL:
        return "false_negative"
    return "wrong_class"


def agreement(first: Sequence[str], second: Sequence[str]) -> dict[str, float]:
    """Raw agreement and Cohen's kappa between two annotators' labels."""
    if len(first) != len(second) or not first:
        raise ValueError("Need two equal-length, non-empty label sequences.")
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    counts_a, counts_b = Counter(first), Counter(second)
    expected = sum(counts_a[c] * counts_b[c] for c in counts_a) / (n * n)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    return {"observed": observed, "kappa": kappa}


def load_answers(path: Path) -> dict[str, dict[str, Any]]:
    """``passage id -> annotation`` from a gold annotation file (first wins)."""
    answers: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            payload = json.loads(line)
            answers.setdefault(payload["passage_id"], payload["annotation"])
    return answers


# --- Commands -------------------------------------------------------------------


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _prompts(args: argparse.Namespace) -> list[GoldPrompt]:
    return build_gold_prompts(
        load_rows(args.dataset), source_snippets(), load_filing_facts(args.index)
    )


def command_estimate(args: argparse.Namespace) -> None:
    prompts = _prompts(args)
    result = estimate(
        prompts,
        output_chars=output_chars_per_call(),
        input_price=args.input_price,
        cached_input_price=args.cached_input_price,
        output_price=args.output_price,
    )
    snapshot = write_prompt_snapshot(prompts, PROMPT_SNAPSHOTS)
    with_dates = sum(1 for item in prompts if item.filing.filing_date)
    with_context = sum(1 for item in prompts if item.snippet.context)
    print(f"prompt {PROMPT_VERSION}, rubric {rubric_version()}")
    print(
        f"{result['calls']} gold rows; {with_dates} with filing dates, "
        f"{with_context} with stored context"
    )
    print(json.dumps(result, indent=1))
    print(f"wrote {snapshot}")


def write_run_manifest(
    output: Path,
    *,
    guard: RunGuard,
    model: str,
    started: str,
    annotated: int,
    failed: int,
    budget_usd: float,
    max_tokens: int,
    details: Mapping[str, Any],
    workers: int = 1,
) -> tuple[Path, list[dict[str, Any]]]:
    """Append this run to ``output``'s manifest (created if missing).

    ``details`` are the dataset-specific fields (what was annotated). Returns
    the manifest path and this run's usage log.
    """
    prices = guard.prices
    usage_path = output.with_suffix(".usage.jsonl")
    log = guard.log or []
    totals: Counter[str] = Counter()
    for entry in log:
        for key, value in entry.items():
            if isinstance(value, int) and not isinstance(value, bool):
                totals[key] += value
    manifest_path = output.with_suffix(".manifest.json")
    previous = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    runs = [
        # Runs recorded before the cap was configurable used 1024.
        *({"max_tokens": 1024, **run} for run in previous.get("runs", [])),
        {
            "started": started,
            "finished": datetime.now(UTC).isoformat(timespec="seconds"),
            "annotated": annotated,
            "failed": failed,
            "api_calls": len(log),
            "usage_totals": dict(totals),
            "usd": round(guard.spent, 6),
            "budget_usd": budget_usd,
            "max_tokens": max_tokens,
            "workers": workers,
            "served_models": sorted({str(e.get("model")) for e in log}),
            "system_fingerprints": sorted(
                {str(e.get("system_fingerprint")) for e in log}
            ),
        },
    ]
    manifest = {
        "requested_model": model,
        "prompt_version": PROMPT_VERSION,
        "rubric_version": rubric_version(),
        "temperature": 0.0,
        "prices_usd_per_million": {
            "input_cache_miss": prices.input,
            "input_cache_hit": prices.cached_input,
            "output": prices.output,
            "source": "https://api-docs.deepseek.com/quick_start/pricing/ "
            "(off-peak, read 2026-12-10)",
        },
        "git_commit": _git_commit(),
        **details,
        "annotations_file": output.name,
        "usage_file": usage_path.name,
        "total_usd": round(sum(run["usd"] for run in runs), 6),
        "runs": runs,
    }
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest_path, log


def command_run(args: argparse.Namespace) -> None:
    if not args.confirm_cost:
        raise SystemExit(
            "Refusing to call the API without --confirm-cost. Run `estimate` first."
        )
    from app.annotation.batch import annotate_batch
    from app.annotation.llm import LlmAnnotator, deepseek_transport

    prompts = _prompts(args)
    model = args.model
    prices = Prices(
        input=args.input_price,
        cached_input=args.cached_input_price,
        output=args.output_price,
    )
    # Before the first call, reserve an uncached call at 3 characters a token.
    longest = max(len(item.prompt.text) for item in prompts)
    reserve = (longest / 3 * prices.input + args.max_tokens * prices.output) / 1e6
    output = annotation_path(model)
    usage_path = output.with_suffix(".usage.jsonl")
    guard = RunGuard(
        budget=args.budget_usd,
        prices=prices,
        first_call_reserve=reserve,
        usage_path=usage_path,
        concurrency=args.workers,
    )
    annotator = LlmAnnotator(
        transport=deepseek_transport(
            model, on_usage=guard.record, max_tokens=args.max_tokens
        )
    )
    started = datetime.now(UTC).isoformat(timespec="seconds")
    annotated, failed = annotate_batch(
        [item.snippet for item in prompts],
        annotator=annotator,
        model=model,
        output=output,
        sampling_method="gold_evaluation",
        limit=args.limit,
        filings={item.snippet.id: item.filing for item in prompts},
        before_each=guard.before_each,
        workers=args.workers,
        on_start=guard.start,
    )

    write_prompt_snapshot(prompts, PROMPT_SNAPSHOTS)
    manifest_path, log = write_run_manifest(
        output,
        guard=guard,
        model=model,
        started=started,
        annotated=annotated,
        failed=failed,
        budget_usd=args.budget_usd,
        max_tokens=args.max_tokens,
        workers=args.workers,
        details={
            "dataset": str(args.dataset.relative_to(ROOT)),
            "gold_rows": len(prompts),
            "prompt_snapshot": f"prompts/{PROMPT_VERSION}.md",
        },
    )
    runs = json.loads(manifest_path.read_text(encoding="utf-8"))["runs"]
    print(
        f"annotated {annotated}, failed {failed}, calls {len(log)}, "
        f"cost ${guard.spent:.4f}; served {runs[-1]['served_models']}"
    )
    print(f"wrote {output.name}, {usage_path.name}, {manifest_path.name}")


def _table(table: Mapping[str, Mapping[str, float | int]]) -> list[str]:
    lines = [
        "| class | support | predicted | precision | recall | F1 |",
        "|---|---|---|---|---|---|",
    ]
    for name, row in table.items():
        lines.append(
            f"| {name} | {row['support']} | {row['predicted']} | "
            f"{float(row['precision']):.3f} | {float(row['recall']):.3f} | "
            f"{float(row['f1']):.3f} |"
        )
    return lines


def scored_rows(args: argparse.Namespace) -> dict[str, GoldRow]:
    """Gold rows to score: quarantined rows are left out unless asked for."""
    from app.models.quarantine import load_quarantine

    rows = {row.canonical_id: row for row in load_rows(args.dataset)}
    if args.include_quarantined:
        return rows
    held = load_quarantine(args.quarantine)
    print(f"{len(held & set(rows))} quarantined gold rows left out of scoring")
    return {cid: row for cid, row in rows.items() if cid not in held}


def command_score(args: argparse.Namespace) -> None:
    from app.models.hybrid import load_oof_scores

    rows = scored_rows(args)
    answers = load_answers(args.annotations)
    ids = [cid for cid in rows if cid in answers]
    missing = len(rows) - len(ids)
    gold = [rows[cid].label for cid in ids]
    predicted = [str(answers[cid]["event_type"]) for cid in ids]
    table = per_class_metrics(gold, predicted)

    gold_binary = [int(label != NONE_LABEL) for label in gold]
    deepseek_binary = [int(p not in (NONE_LABEL, SKIP_LABEL)) for p in predicted]
    binary = {"deepseek": binary_metrics(gold_binary, deepseek_binary)}
    detection: dict[str, dict[str, dict[str, int]]] = {
        "deepseek": detection_recall_by_class(gold, deepseek_binary)
    }
    for model in HF_MODELS:
        scores = load_oof_scores(args.oof, model)
        decided = [int(scores[cid] >= 0.5) for cid in ids]
        binary[model] = binary_metrics(gold_binary, decided)
        detection[model] = detection_recall_by_class(gold, decided)

    tags: Counter[str] = Counter(
        tag for cid in ids for tag in answers[cid].get("tags", [])
    )
    payload = {
        "annotations": args.annotations.name,
        "rows_scored": len(ids),
        "rows_missing": missing,
        "per_class": table,
        "macro_f1_event_classes": macro_f1(table),
        "binary_identical_rows": binary,
        "detection_by_class": detection,
        "tags": dict(tags),
    }
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "gold_eval.json").write_text(
        json.dumps(payload, indent=1) + "\n", encoding="utf-8"
    )

    lines = [
        f"# Phase 5 — DeepSeek on the gold set ({args.annotations.name})",
        "",
        f"{len(ids)} gold rows scored; {missing} without an answer (excluded from "
        "every row below, for every model).",
        "",
        "## DeepSeek, per class",
        "",
        *_table(table),
        "",
        f"Macro-F1 over event classes with support: {macro_f1(table):.3f}",
        "",
        "## Event vs none, identical rows",
        "",
        "HF models: Phase 2 out-of-fold scores at threshold 0.5.",
        "",
        "| model | rows | precision | recall | F1 | TP | FP | FN |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for model, row in binary.items():
        lines.append(
            f"| {model} | {row['rows']} | {float(row['precision']):.3f} | "
            f"{float(row['recall']):.3f} | {float(row['f1']):.3f} | "
            f"{row['tp']} | {row['fp']} | {row['fn']} |"
        )
    lines += [
        "",
        "## Events detected, by gold class",
        "",
        "| class | support | " + " | ".join(detection) + " |",
        "|---|---|" + "---|" * len(detection),
    ]
    for name, counts in sorted(detection["deepseek"].items()):
        cells = [str(detection[m].get(name, {}).get("detected", 0)) for m in detection]
        lines.append(f"| {name} | {counts['support']} | " + " | ".join(cells) + " |")
    lines += ["", f"Tags emitted: {dict(tags) or 'none'}", ""]
    (args.report_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def command_compare(args: argparse.Namespace) -> None:
    """Two teachers side by side on the rows both answered."""
    rows = scored_rows(args)
    named = {
        path.stem.removeprefix("llm_gold_"): load_answers(path) for path in args.files
    }
    names = list(named)
    ids = [cid for cid in rows if all(cid in answers for answers in named.values())]
    gold = [rows[cid].label for cid in ids]
    preds = {
        name: [
            NONE_LABEL
            if str(named[name][cid]["event_type"]) == SKIP_LABEL
            else str(named[name][cid]["event_type"])
            for cid in ids
        ]
        for name in names
    }
    tables = {name: per_class_metrics(gold, preds[name]) for name in names}
    gold_binary = [int(g != NONE_LABEL) for g in gold]
    binary = {
        name: binary_metrics(gold_binary, [int(p != NONE_LABEL) for p in preds[name]])
        for name in names
    }
    errors = {
        name: Counter(error_type(g, p) for g, p in zip(gold, preds[name], strict=True))
        for name in names
    }
    first, second = names[0], names[1]
    pair = agreement(preds[first], preds[second])

    buckets: dict[str, list[str]] = {
        "both_right": [],
        "both_wrong_same": [],
        "both_wrong_different": [],
        f"only_{first}_right": [],
        f"only_{second}_right": [],
    }
    for cid, g, a, b in zip(ids, gold, preds[first], preds[second], strict=True):
        if a == g and b == g:
            buckets["both_right"].append(cid)
        elif a == g:
            buckets[f"only_{first}_right"].append(cid)
        elif b == g:
            buckets[f"only_{second}_right"].append(cid)
        elif a == b:
            buckets["both_wrong_same"].append(cid)
        else:
            buckets["both_wrong_different"].append(cid)

    error_by_class: dict[str, Counter[str]] = {name: Counter() for name in names}
    for name in names:
        for g, p in zip(gold, preds[name], strict=True):
            kind = error_type(g, p)
            if kind != "correct":
                error_by_class[name][
                    f"{kind}:{p if kind == 'false_positive' else g}"
                ] += 1

    tags = {
        name: Counter(t for cid in ids for t in named[name][cid].get("tags", []))
        for name in names
    }
    flagged = set()
    if args.review_queue.exists():
        flagged = {
            json.loads(line)["canonical_id"]
            for line in args.review_queue.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    lines = [
        "# Phase 5 — teacher comparison (provisional)",
        "",
        f"{len(ids)} gold rows answered by every model"
        + ("." if args.include_quarantined else " (quarantined rows left out).")
        + f" {len(flagged & set(ids))} scored rows are flagged by the rubric "
        "queue; known gold inconsistencies remain (see roadmap Phase 5).",
        "",
        "## Event vs none",
        "",
        "| model | precision | recall | F1 | TP | FP | FN |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in names:
        row = binary[name]
        lines.append(
            f"| {name} | {float(row['precision']):.3f} | {float(row['recall']):.3f} | "
            f"{float(row['f1']):.3f} | {row['tp']} | {row['fp']} | {row['fn']} |"
        )
    lines += [
        "",
        "## Per class (typed)",
        "",
        "| class | support | "
        + " | ".join(f"{n} P / R / F1 (pred)" for n in names)
        + " |",
        "|---|---|" + "---|" * len(names),
    ]
    classes = sorted(set().union(*(tables[n] for n in names)))
    for name in classes:
        support = next(
            int(tables[n][name]["support"]) for n in names if name in tables[n]
        )
        cells = []
        for n in names:
            r = tables[n].get(name)
            cells.append(
                "—"
                if r is None
                else f"{float(r['precision']):.2f} / {float(r['recall']):.2f} / "
                f"{float(r['f1']):.2f} ({r['predicted']})"
            )
        lines.append(f"| {name} | {support} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Macro-F1 over event classes with support: "
        + ", ".join(f"{n} {macro_f1(tables[n]):.3f}" for n in names),
        "",
        "## Error types",
        "",
        "| model | "
        + " | ".join(["correct", "false_positive", "false_negative", "wrong_class"])
        + " |",
        "|---|---|---|---|---|",
    ]
    for name in names:
        e = errors[name]
        lines.append(
            f"| {name} | {e['correct']} | {e['false_positive']} | "
            f"{e['false_negative']} | {e['wrong_class']} |"
        )
    lines += [
        "",
        "Errors by class (false positives by predicted class, others by gold class):",
        "",
    ]
    for name in names:
        lines.append(f"- **{name}:** {dict(error_by_class[name].most_common())}")
    lines += [
        "",
        "## Agreement between the two",
        "",
        f"Raw agreement {pair['observed']:.3f}, Cohen's kappa {pair['kappa']:.3f}.",
        "",
        "| bucket | rows | of which flagged for re-review |",
        "|---|---|---|",
    ]
    for bucket, members in buckets.items():
        lines.append(f"| {bucket} | {len(members)} | {len(flagged & set(members))} |")
    lines += ["", "## Disagreements and shared errors", ""]
    for bucket in (
        "both_wrong_same",
        "both_wrong_different",
        f"only_{first}_right",
        f"only_{second}_right",
    ):
        if not buckets[bucket]:
            continue
        lines += [
            f"### {bucket}",
            "",
            "| gold | " + " | ".join(names) + " | flagged | text |",
            "|---|" + "---|" * (len(names) + 2),
        ]
        for cid in buckets[bucket]:
            index = ids.index(cid)
            text = rows[cid].text.replace("|", "/")[:160]
            answered = " | ".join(preds[n][index] for n in names)
            mark = "yes" if cid in flagged else ""
            lines.append(f"| {gold[index]} | {answered} | {mark} | {text} |")
        lines.append("")
    lines += ["## Tags emitted", ""]
    for name in names:
        lines.append(f"- **{name}:** {dict(tags[name].most_common()) or 'none'}")
    lines.append("")

    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "teacher_comparison.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    (args.report_dir / "teacher_comparison.json").write_text(
        json.dumps(
            {
                "rows": len(ids),
                "binary": binary,
                "per_class": tables,
                "macro_f1": {n: macro_f1(tables[n]) for n in names},
                "errors": {n: dict(errors[n]) for n in names},
                "agreement": pair,
                "buckets": {k: len(v) for k, v in buckets.items()},
                "tags": {n: dict(tags[n]) for n in names},
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\n".join(lines[:40]))
    print(f"wrote {args.report_dir / 'teacher_comparison.md'}")


def main() -> None:
    """Manual entry point: ``python -m app.annotation.gold_eval <command>``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument(
        "--quarantine",
        type=Path,
        default=ROOT / "data" / "consolidated" / "quarantine.jsonl",
    )
    parser.add_argument(
        "--include-quarantined",
        action="store_true",
        help="score every gold row, quarantined ones included",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    estimate_parser = commands.add_parser("estimate", help="measure; no API call")
    for name in ("input-price", "cached-input-price", "output-price"):
        estimate_parser.add_argument(
            f"--{name}", type=float, default=None, help="USD per million tokens"
        )

    run_parser = commands.add_parser("run", help="annotate with DeepSeek")
    run_parser.add_argument("--confirm-cost", action="store_true")
    run_parser.add_argument(
        "--model", required=True, help="DeepSeek model name, e.g. deepseek-flash"
    )
    run_parser.add_argument("--limit", type=int, default=None)
    run_parser.add_argument(
        "--workers", type=int, default=1, help="concurrent API calls (default 1)"
    )
    run_parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="output cap per call; reasoning counts against it",
    )
    run_parser.add_argument(
        "--budget-usd", type=float, required=True, help="stop before exceeding"
    )
    for name in ("input-price", "cached-input-price", "output-price"):
        run_parser.add_argument(
            f"--{name}", type=float, required=True, help="USD per million tokens"
        )

    score_parser = commands.add_parser("score", help="score stored answers")
    score_parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="a tests/fixtures/llm_gold_<model>_<prompt version>.jsonl file",
    )
    score_parser.add_argument("--oof", type=Path, default=DEFAULT_OOF)
    score_parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)

    compare_parser = commands.add_parser("compare", help="two teachers side by side")
    compare_parser.add_argument("files", type=Path, nargs=2)
    compare_parser.add_argument(
        "--review-queue",
        type=Path,
        default=ROOT / "data" / "consolidated" / "rubric_review_queue.jsonl",
    )
    compare_parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)

    args = parser.parse_args()
    {
        "estimate": command_estimate,
        "run": command_run,
        "score": command_score,
        "compare": command_compare,
    }[args.command](args)


if __name__ == "__main__":
    main()
