"""Process stored filings into events: resumable, incremental, offline.

Run ``python -m app.pipeline.run process --tickers AAPL MSFT --since 2025-01-01``.

* Reads filings already downloaded by ``make collect`` (the index and
  ``data/raw``); never calls EDGAR itself, except once per new company for its
  display name.
* Skips filings already in ``processed_filings``; ``--reprocess`` redoes them.
  Each filing is committed on its own, so stopping at any moment loses at most
  the filing in progress. Adding companies or new filings never requires
  reprocessing old ones.
* After processing, links 10-Q/10-K events to the 8-K events they may repeat
  (cheap; recomputed over all events every run).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import subprocess
import time
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from app.pipeline import classify, dedup
from app.pipeline import store as events_store
from app.pipeline.detect import DEFAULT_DETECTOR, Detection, detector_version
from app.pipeline.passages import Filing, FilingPassage, filing_passages, parse_day

DEFAULT_FORMS = ("8-K", "10-Q", "10-K")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=events_store.ROOT,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def event_id(accession_number: str, event_type: str, passage_id: str) -> str:
    key = f"{accession_number}|{event_type}|{passage_id}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def build_events(
    filing: Filing,
    passages: Sequence[FilingPassage],
    detections: Sequence[Detection],
    issuer_words: Sequence[str] = (),
) -> list[events_store.EventRow]:
    """Type and group the flagged passages of one filing into events."""
    by_id = {p.passage_id: p for p in passages}
    items = filing.item_codes()
    flagged: list[dedup.Flagged] = []
    typed: dict[str, classify.TypeResult] = {}
    for d in detections:
        if d.decision != 1:
            continue
        passage = by_id[d.passage_id]
        result = classify.classify(
            passage.text, item_codes=items, section_key=passage.section_key
        )
        typed[d.passage_id] = result
        flagged.append(
            dedup.Flagged(
                passage_id=d.passage_id,
                event_type=result.event_type,
                score=d.score,
                text=passage.text,
                identity=dedup.identity(passage.text, issuer_words),
                document=passage.document,
            )
        )
    events: list[events_store.EventRow] = []
    for members in dedup.group(flagged):
        lead = members[0]
        result = typed[lead.passage_id]
        kind = dedup.group_type(members)
        events.append(
            events_store.EventRow(
                event_id=event_id(filing.accession_number, kind, lead.passage_id),
                accession_number=filing.accession_number,
                ticker=filing.ticker,
                form=filing.form,
                disclosed_at=filing.acceptance_datetime,
                filing_date=filing.filing_date,
                event_type=kind,
                type_confidence=result.confidence,
                type_method=result.method,
                type_hints=result.hints,
                score=lead.score,
                evidence_passage_id=lead.passage_id,
                passage_ids=[m.passage_id for m in members],
                identity=sorted(frozenset().union(*(m.identity for m in members))),
            )
        )
    return events


def _day(value: str) -> date:
    day = parse_day(value)
    if day is None:
        raise ValueError("an event without a disclosure date")
    return day


def link_repeats(conn: sqlite3.Connection) -> int:
    """Mark periodic-report events that may repeat an earlier 8-K event."""
    rows = conn.execute(
        "SELECT event_id, ticker, form, event_type, disclosed_at, identity "
        "FROM events ORDER BY disclosed_at"
    ).fetchall()
    priors: dict[str, list[dedup.Prior]] = {}
    for r in rows:
        if r["form"].upper().startswith("8-K"):
            priors.setdefault(r["ticker"], []).append(
                dedup.Prior(
                    event_id=r["event_id"],
                    event_type=r["event_type"],
                    disclosed_on=_day(r["disclosed_at"]),
                    identity=frozenset(json.loads(r["identity"])),
                )
            )
    updates: list[tuple[str, str | None, str]] = []
    for r in rows:
        day = _day(r["disclosed_at"])
        related = dedup.possible_repeat(
            r["form"],
            r["event_type"],
            day,
            frozenset(json.loads(r["identity"])),
            priors.get(r["ticker"], []),
        )
        updates.append(
            ("possible_repeat" if related else "event", related, r["event_id"])
        )
    with conn:
        conn.executemany(
            "UPDATE events SET status = ?, related_event_id = ? WHERE event_id = ?",
            updates,
        )
    return sum(1 for status, _, _ in updates if status == "possible_repeat")


def company_names(tickers: Sequence[str]) -> dict[str, str]:
    """EDGAR's registered names (one request); tickers on any failure."""
    try:
        from app.ingestion.sec import TICKER_MAP_URL, _fetch_json

        payload = _fetch_json(TICKER_MAP_URL)
        names = {
            str(e["ticker"]).upper(): str(e["title"])
            for e in payload.values()
            if isinstance(e, dict) and "ticker" in e and "title" in e
        }
    except Exception:  # network or missing SEC_USER_AGENT: names are cosmetic
        names = {}
    return {t: names.get(t, t) for t in tickers}


def issuer_words(name: str, ticker: str) -> list[str]:
    return [ticker.lower(), *(w.strip(".,").lower() for w in name.split())]


def pending_filings(
    index: sqlite3.Connection,
    events: sqlite3.Connection,
    tickers: Sequence[str],
    *,
    since: str,
    forms: Sequence[str],
    reprocess: bool,
) -> list[Filing]:
    from app.ingestion import store as index_store

    done = set() if reprocess else events_store.processed(events)
    companies = {
        str(r["ticker"]).upper(): str(r["cik"])
        for r in index_store.get_companies(index).to_dict("records")
    }
    wanted = {f.upper() for f in forms}
    found: list[Filing] = []
    for ticker in tickers:
        cik = companies.get(ticker)
        if cik is None:
            print(f"{ticker}: not in the filing index; run `make collect` first")
            continue
        frame = index_store.get_filings(index, cik=cik)
        for record in frame.to_dict("records"):
            row = {str(key): value for key, value in record.items()}
            if (
                str(row["form"]).upper() in wanted
                and str(row["filing_date"]) >= since
                and row.get("local_path")
                and row["accession_number"] not in done
            ):
                found.append(Filing.from_row(row, ticker))
    found.sort(key=lambda f: f.acceptance_datetime)
    return found


def command_process(args: argparse.Namespace) -> None:
    from app.ingestion import store as index_store
    from app.pipeline.detect import Detector

    tickers = [t.upper() for t in args.tickers]
    index = index_store.connect()
    conn = events_store.connect(args.db)
    todo = pending_filings(
        index,
        conn,
        tickers,
        since=args.since,
        forms=args.forms,
        reprocess=args.reprocess,
    )
    if args.limit is not None:
        todo = todo[: args.limit]
    names = company_names(tickers)
    ciks = {
        str(r["ticker"]).upper(): str(r["cik"])
        for r in index_store.get_companies(index).to_dict("records")
    }
    for ticker in tickers:
        if ticker in ciks:
            events_store.upsert_company(conn, ticker, ciks[ticker], names[ticker])
    print(f"{len(todo)} filing(s) to process")
    if todo:
        detector = Detector(args.detector, device=args.device)
        run_id = f"{_now()}-{hashlib.sha256(str(time.time()).encode()).hexdigest()[:6]}"
        events_store.start_run(
            conn,
            run_id,
            _now(),
            detector=detector.version,
            classifier=classify.VERSION,
            params={
                "tickers": tickers,
                "since": args.since,
                "forms": list(args.forms),
                "device": args.device,
                "git_commit": _git_commit(),
            },
        )
        started = time.monotonic()
        total_passages = 0
        for number, filing in enumerate(todo, start=1):
            passages = filing_passages(filing)
            detections = detector.detect(filing, passages)
            events = build_events(
                filing,
                passages,
                detections,
                issuer_words(names[filing.ticker], filing.ticker),
            )
            by_id = {p.passage_id: p for p in passages}
            events_store.save_filing(
                conn,
                filing=_filing_row(filing),
                run_id=run_id,
                detections=[
                    events_store.DetectionRow(
                        passage_id=d.passage_id,
                        document=by_id[d.passage_id].document,
                        section_key=by_id[d.passage_id].section_key,
                        position=by_id[d.passage_id].position,
                        score=d.score,
                        decision=d.decision,
                        rule_fired=d.rule_fired,
                        text=by_id[d.passage_id].text,
                        context=by_id[d.passage_id].context,
                    )
                    for d in detections
                ],
                events=events,
                finished_at=_now(),
            )
            total_passages += len(passages)
            rate = total_passages / max(time.monotonic() - started, 1e-9)
            print(
                f"[{number}/{len(todo)}] {filing.ticker} {filing.form} "
                f"{filing.filing_date} {filing.accession_number}: "
                f"{len(passages)} passages, {len(events)} event(s) "
                f"({rate:.1f} passages/s)",
                flush=True,
            )
        events_store.finish_run(conn, run_id, _now())
    repeats = link_repeats(conn)
    print(f"linked {repeats} possible repeat(s)")
    print_status(conn)


def _filing_row(filing: Filing) -> dict[str, Any]:
    return {
        "accession_number": filing.accession_number,
        "ticker": filing.ticker,
        "cik": filing.cik,
        "form": filing.form,
        "filing_date": filing.filing_date,
        "report_date": filing.report_date,
        "acceptance_datetime": filing.acceptance_datetime,
        "items": filing.items,
        "url": filing.url,
    }


def print_status(conn: sqlite3.Connection) -> None:
    filings = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(passages), 0) FROM processed_filings"
    ).fetchone()
    print(f"processed filings: {filings[0]}, passages: {filings[1]}")
    for row in conn.execute(
        "SELECT ticker, COUNT(*) AS n FROM events WHERE status = 'event' "
        "GROUP BY ticker ORDER BY ticker"
    ):
        print(f"  {row['ticker']:6} {row['n']} event(s)")
    for row in conn.execute(
        "SELECT event_type, COUNT(*) AS n FROM events GROUP BY event_type ORDER BY n DESC"
    ):
        print(f"  {row['event_type']:22} {row['n']}")


def command_reactions(args: argparse.Namespace) -> None:
    """Price moves after every stored event (adjusted closes, minus SPY)."""
    from app.quant import reactions

    conn = events_store.connect(args.db)
    tickers = [
        r[0] for r in conn.execute("SELECT DISTINCT ticker FROM events ORDER BY ticker")
    ]
    if not tickers:
        print("no events yet")
        return
    first = conn.execute("SELECT MIN(disclosed_at) FROM events").fetchone()[0]
    start = (date.fromisoformat(first[:10]) - timedelta(days=14)).isoformat()
    benchmark, fetched = reactions.fetch(reactions.BENCHMARK, start)
    total = 0
    for ticker in tickers:
        try:
            stock, _ = reactions.fetch(ticker, start)
        except Exception as exc:  # one missing ticker must not stop the rest
            print(f"{ticker}: no prices ({exc})")
            continue
        last = stock.index.max().date().isoformat()
        rows = [
            row
            for event in conn.execute(
                "SELECT event_id, disclosed_at FROM events WHERE ticker = ?", (ticker,)
            )
            for row in reactions.reaction_rows(
                event["event_id"], event["disclosed_at"], stock, benchmark, last
            )
        ]
        events_store.save_reactions(conn, rows)
        total += len(rows)
        print(
            f"{ticker}: {len(rows) // len(reactions.HORIZONS)} event(s), prices to {last}"
        )
    print(f"{total} reaction row(s); prices fetched {fetched}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--db", type=Path, default=events_store.DEFAULT_EVENTS_DB)
    commands = parser.add_subparsers(dest="command", required=True)
    process = commands.add_parser("process", help="detect, type and store events")
    process.add_argument("--tickers", nargs="+", required=True)
    process.add_argument("--since", default="2025-01-01")
    process.add_argument("--forms", nargs="+", default=list(DEFAULT_FORMS))
    process.add_argument("--limit", type=int, default=None, help="max filings")
    process.add_argument("--reprocess", action="store_true")
    process.add_argument("--device", default="cpu")
    process.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR)
    commands.add_parser("reactions", help="price moves after each event")
    commands.add_parser("status", help="counts so far")
    commands.add_parser("version", help="the frozen detector's version string")
    args = parser.parse_args()
    if args.command == "process":
        command_process(args)
    elif args.command == "reactions":
        command_reactions(args)
    elif args.command == "status":
        print_status(events_store.connect(args.db))
    else:
        print(detector_version())


if __name__ == "__main__":
    main()
