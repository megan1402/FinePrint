"""Build the candidate pool of passages for teacher (silver) labelling.

Run ``python -m app.evaluation.silver_pool``. No API calls; it reads only the
local corpus.

The pool mixes two kinds of passage so that rare events are seen often enough
without losing the natural share of non-events:

* **random** (``--random-share``, default 40%): passages drawn uniformly from
  documents, the way the gold sample was, so the student learns what ordinary
  filing prose looks like;
* **targeted**: passages from 8-K item sections whose item code points to an
  event (2.01 acquisitions and disposals, 2.05 exit costs, 5.02 officer
  changes, 1.01 material agreements, 2.02 results, 7.01/8.01 other news), plus
  keyword-matched passages for legal, restructuring and guidance language.

The item codes and keywords only decide what is **sampled**. They never set a
label; the teacher labels every passage blind to its stratum.

Within each stratum issuers are drawn round-robin in a seeded order, so no
single issuer dominates. The pool never contains:

* a reserved test issuer (``app.evaluation.reserved``);
* any passage from a filing that supplied a gold row, nor any passage whose
  text matches a gold row, so gold stays a clean development set;
* the same passage twice.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Final

from app.evaluation.passages import split_passages

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT: Final[Path] = ROOT / "data" / "silver" / "pool_v1.jsonl"
DEFAULT_DATASET: Final[Path] = ROOT / "data" / "consolidated" / "dataset.jsonl"
DEFAULT_SEED: Final[int] = 20261211
CONTEXT_CHARS: Final[int] = 600
#: Random passages kept per document, so a long 10-K is no likelier to be
#: drawn than a short 8-K (the gold sample was stratified the same way).
RANDOM_PER_DOCUMENT: Final[int] = 3

#: 8-K item -> stratum. Only items whose text describes an event are targeted.
ITEM_STRATA: Final[dict[str, str]] = {
    "1.01": "8k_material_agreement",
    "2.01": "8k_acquisition_or_disposal",
    "2.02": "8k_results",
    "2.05": "8k_exit_costs",
    "5.02": "8k_officer_change",
    "7.01": "8k_other_news",
    "8.01": "8k_other_news",
}

#: Keyword strata: (name, pattern, forms searched).
KEYWORD_STRATA: Final[tuple[tuple[str, re.Pattern[str], frozenset[str]], ...]] = (
    (
        "kw_legal",
        re.compile(
            r"\b(settle(?:d|ment)|lawsuit|litigation|consent decree|"
            r"investigation|subpoena|class action|indictment|fine[sd]?)\b",
            re.IGNORECASE,
        ),
        frozenset({"10-K", "10-Q", "8-K"}),
    ),
    (
        "kw_restructuring",
        re.compile(
            r"\b(restructuring|workforce reduction|reduction in force|layoffs?|"
            r"exit (?:costs|activities)|plant closure|severance)\b",
            re.IGNORECASE,
        ),
        frozenset({"10-K", "10-Q", "8-K"}),
    ),
    (
        "kw_guidance",
        re.compile(
            r"\b(rais(?:es|ed|ing)|lower(?:s|ed|ing)|reaffirm(?:s|ed)|"
            r"updat(?:es|ed)|withdr(?:aws|ew))\b[^.]{0,80}\b(outlook|guidance|"
            r"forecast)\b",
            re.IGNORECASE,
        ),
        frozenset({"8-K"}),
    ),
)

#: Share of the targeted quota each targeted stratum gets.
TARGET_WEIGHTS: Final[dict[str, float]] = {
    "8k_acquisition_or_disposal": 0.14,
    "8k_officer_change": 0.12,
    "8k_exit_costs": 0.08,
    "8k_material_agreement": 0.08,
    "8k_results": 0.10,
    "8k_other_news": 0.08,
    "kw_legal": 0.16,
    "kw_restructuring": 0.12,
    "kw_guidance": 0.12,
}


@dataclass(frozen=True)
class Document:
    """One stored document of one filing, as plain text."""

    ticker: str
    accession_number: str
    form: str
    filing_date: str
    report_date: str | None
    items: str | None
    name: str
    text: str


@dataclass(frozen=True)
class PoolPassage:
    """One candidate passage for the teacher."""

    id: str
    text: str
    context: str | None
    ticker: str
    sector: str | None
    accession_number: str
    form: str
    filing_date: str
    report_date: str | None
    items: str | None
    section_key: str
    stratum: str


def item_codes(items: str | None) -> list[str]:
    """``"2.01,9.01"`` -> ``["2.01", "9.01"]``."""
    if not items:
        return []
    return [code.strip() for code in items.split(",") if code.strip()]


def _neighbours(passages: Sequence[str], index: int) -> str | None:
    before = passages[index - 1][-CONTEXT_CHARS:] if index > 0 else ""
    after = passages[index + 1][:CONTEXT_CHARS] if index + 1 < len(passages) else ""
    joined = " ".join(part for part in (before, passages[index], after) if part)
    return joined if (before or after) else None


def candidates(
    document: Document,
    *,
    content_hash: Callable[[str], str],
    sections: Callable[[str], Sequence[tuple[str, str]]],
    keyword_strata: Sequence[
        tuple[str, re.Pattern[str], frozenset[str]]
    ] = KEYWORD_STRATA,
) -> dict[str, list[tuple[str, str, str | None, str]]]:
    """``stratum -> [(id, text, context, section key)]`` for one document."""
    from_sections: list[tuple[str, list[str]]] = [
        (key, split_passages(text)) for key, text in sections(document.text)
    ]
    found: dict[str, list[tuple[str, str, str | None, str]]] = defaultdict(list)

    targeted_items = {
        f"item_{code}": ITEM_STRATA[code]
        for code in item_codes(document.items)
        if code in ITEM_STRATA
    }
    is_exhibit = document.name != "primary"
    for key, passages in from_sections:
        for index, text in enumerate(passages):
            row = (content_hash(text), text, _neighbours(passages, index), key)
            found["random"].append(row)
            stratum = targeted_items.get(key)
            # An 8-K's press release has no item headings; it belongs to the
            # results stratum when the filing reports item 2.02.
            if stratum is None and is_exhibit and "2.02" in item_codes(document.items):
                stratum = "8k_results"
            if stratum is not None:
                found[stratum].append(row)
            for name, pattern, forms in keyword_strata:
                if document.form in forms and pattern.search(text):
                    found[name].append(row)
    # Keep a stable pseudo-random few per document: the lowest content hashes.
    found["random"] = sorted(found["random"])[:RANDOM_PER_DOCUMENT]
    return found


def draw(
    by_issuer: Mapping[str, Sequence[tuple[str, str, str | None, str, Document]]],
    quota: int,
    rng: random.Random,
    taken: set[str],
) -> list[tuple[str, str, str | None, str, Document]]:
    """Round-robin across issuers in seeded order until ``quota`` is met."""
    queues = {
        issuer: rng.sample(list(rows), len(rows)) for issuer, rows in by_issuer.items()
    }
    order = sorted(queues)
    rng.shuffle(order)
    chosen: list[tuple[str, str, str | None, str, Document]] = []
    while len(chosen) < quota and any(queues.values()):
        for issuer in order:
            queue = queues[issuer]
            while queue:
                row = queue.pop()
                if row[0] not in taken:
                    taken.add(row[0])
                    chosen.append(row)
                    break
            if len(chosen) >= quota:
                break
    return chosen


def quotas(
    total: int,
    random_share: float,
    weights: Mapping[str, float] = TARGET_WEIGHTS,
) -> dict[str, int]:
    """Passages per stratum for a pool of ``total``."""
    random_quota = round(total * random_share)
    targeted = total - random_quota
    plan = {name: int(targeted * weight) for name, weight in weights.items()}
    plan["random"] = total - sum(plan.values())
    return plan


def build_pool(
    documents: Iterable[Document],
    *,
    total: int,
    random_share: float,
    seed: int,
    excluded_ids: set[str],
    sectors: Mapping[str, str],
    content_hash: Callable[[str], str],
    sections: Callable[[str], Sequence[tuple[str, str]]],
) -> tuple[list[PoolPassage], dict[str, int]]:
    """Sample the pool; returns the passages and the available count per stratum."""
    return pool_from_candidates(
        (
            (
                replace(d, text=""),
                candidates(d, content_hash=content_hash, sections=sections),
            )
            for d in documents
        ),
        total=total,
        random_share=random_share,
        seed=seed,
        excluded_ids=excluded_ids,
        sectors=sectors,
    )


Candidates = dict[str, list[tuple[str, str, str | None, str]]]


def pool_from_candidates(
    candidate_sets: Iterable[tuple[Document, Candidates]],
    *,
    total: int,
    random_share: float,
    seed: int,
    excluded_ids: set[str],
    sectors: Mapping[str, str],
    weights: Mapping[str, float] = TARGET_WEIGHTS,
) -> tuple[list[PoolPassage], dict[str, int]]:
    """Sample from per-document candidates. Documents carry metadata only (their
    text may be empty), so a large corpus is never held in memory at once."""
    pools: dict[str, dict[str, list[tuple[str, str, str | None, str, Document]]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    for document, found in candidate_sets:
        for stratum, rows in found.items():
            for passage_id, text, context, key in rows:
                if passage_id not in excluded_ids:
                    pools[stratum][document.ticker].append(
                        (passage_id, text, context, key, document)
                    )

    available = {
        stratum: len({row[0] for rows in by_issuer.values() for row in rows})
        for stratum, by_issuer in pools.items()
    }
    rng = random.Random(seed)
    taken: set[str] = set()
    chosen: list[PoolPassage] = []
    plan = quotas(total, random_share, weights)
    # Rare strata first, so the random draw cannot use up their passages.
    for stratum in sorted(plan, key=lambda name: (name == "random", name)):
        for passage_id, text, context, key, doc in draw(
            pools.get(stratum, {}), plan[stratum], rng, taken
        ):
            chosen.append(
                PoolPassage(
                    id=passage_id,
                    text=text,
                    context=context,
                    ticker=doc.ticker,
                    sector=sectors.get(doc.ticker),
                    accession_number=doc.accession_number,
                    form=doc.form,
                    filing_date=doc.filing_date,
                    report_date=doc.report_date,
                    items=doc.items,
                    section_key=key,
                    stratum=stratum,
                )
            )
    return chosen, available


def summarise(
    pool: Sequence[PoolPassage], available: Mapping[str, int], total: int
) -> dict[str, object]:
    """Counts by stratum, sector, form and year, and the largest issuer share."""
    by_issuer = Counter(p.ticker for p in pool)
    return {
        "total": len(pool),
        "requested": total,
        "by_stratum": dict(Counter(p.stratum for p in pool).most_common()),
        "available_by_stratum": dict(sorted(available.items())),
        "by_sector": dict(Counter(p.sector or "unknown" for p in pool).most_common()),
        "by_form": dict(Counter(p.form for p in pool).most_common()),
        "by_year": dict(sorted(Counter(p.filing_date[:4] for p in pool).items())),
        "issuers": len(by_issuer),
        "largest_issuer_share": round(max(by_issuer.values()) / len(pool), 3)
        if pool
        else 0.0,
    }


# --- Corpus access (not unit-tested: reads the local index) ---------------------


def document_refs(
    excluded_accessions: set[str], *, reserved_only: bool = False
) -> list[tuple[Document, str]]:
    """``(metadata, path)`` for every stored document outside the reserved
    issuers and gold filings. Text is read later, in a worker.

    With ``reserved_only``, the opposite: **only** the reserved test issuers'
    documents, for the blind test set and nothing else."""
    from app.evaluation.reserved import drop_reserved, is_reserved
    from app.ingestion import store

    connection = store.connect()
    try:
        filings = store.get_filings(connection)
        companies = store.get_companies(connection)
    finally:
        connection.close()
    if reserved_only:
        keep = {
            str(cik)
            for cik, ticker in zip(companies["cik"], companies["ticker"], strict=True)
            if is_reserved(ticker)
        }
        filings = filings[filings["cik"].astype(str).isin(keep)]
    else:
        filings = drop_reserved(filings, companies)
    tickers = dict(zip(companies["cik"], companies["ticker"], strict=True))

    refs: list[tuple[Document, str]] = []
    for row in filings.itertuples(index=False):
        if str(row.accession_number) in excluded_accessions:
            continue
        for position, path in enumerate(store.filing_documents(row.local_path)):
            refs.append(
                (
                    Document(
                        ticker=tickers.get(str(row.cik), str(row.cik)),
                        accession_number=str(row.accession_number),
                        form=str(row.form),
                        filing_date=str(row.filing_date),
                        report_date=_text_or_none(row.report_date),
                        items=_text_or_none(row.items),
                        name="primary" if position == 0 else path.name,
                        text="",
                    ),
                    str(path),
                )
            )
    return refs


def _text_or_none(value: object) -> str | None:
    if value is None or (isinstance(value, float) and value != value):
        return None
    text = str(value).strip()
    return text or None


def read_candidates(
    ref: tuple[Document, str],
    keyword_strata: Sequence[
        tuple[str, re.Pattern[str], frozenset[str]]
    ] = KEYWORD_STRATA,
) -> tuple[Document, Candidates]:
    """Worker: read one document and return its candidates (metadata only)."""
    from app.extraction.html import html_to_text
    from app.models.consolidate import content_hash

    meta, path = ref
    text = html_to_text(Path(path).read_text(encoding="utf-8", errors="replace"))
    found = candidates(
        replace(meta, text=text),
        content_hash=content_hash,
        sections=split_sections,
        keyword_strata=keyword_strata,
    )
    return meta, found


def split_sections(text: str) -> list[tuple[str, str]]:
    """Item sections when headings are found, else the whole document."""
    from app.extraction.sections import as_sections

    return [(section.key, section.text) for section in as_sections(text)]


def gold_exclusions(dataset: Path) -> tuple[set[str], set[str]]:
    """``(canonical ids, accessions)`` of every gold row."""
    ids: set[str] = set()
    accessions: set[str] = set()
    for line in dataset.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        ids.add(payload["canonical_id"])
        accessions.update(
            str(accession)
            for accession in payload.get("accession_numbers", [])
            if accession
        )
    return ids, accessions


def main() -> None:
    """Manual entry point: ``python -m app.evaluation.silver_pool``."""
    import os
    from concurrent.futures import ProcessPoolExecutor

    from app.evaluation.expansion import ALL_SECTORS

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--total", type=int, default=1000)
    parser.add_argument("--random-share", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1)
    )
    args = parser.parse_args()

    gold_ids, gold_accessions = gold_exclusions(args.dataset)
    refs = document_refs(gold_accessions)
    print(f"{len(refs)} documents to read with {args.workers} workers")
    with ProcessPoolExecutor(max_workers=args.workers) as pool_executor:
        pool, available = pool_from_candidates(
            pool_executor.map(read_candidates, refs, chunksize=8),
            total=args.total,
            random_share=args.random_share,
            seed=args.seed,
            excluded_ids=gold_ids,
            sectors=ALL_SECTORS,
        )
    summary_documents = len(refs)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(asdict(p), ensure_ascii=False) + "\n" for p in pool),
        encoding="utf-8",
    )
    summary = summarise(pool, available, args.total)
    summary["seed"] = args.seed
    summary["random_share"] = args.random_share
    summary["excluded_gold_filings"] = len(gold_accessions)
    summary["documents_read"] = summary_documents
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
