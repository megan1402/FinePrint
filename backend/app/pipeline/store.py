"""``data/events/events.db``: filings processed, detections, events, reactions.

A second SQLite file beside the filing index (``data/index/filings.db``), so
the index stays rebuildable from EDGAR on its own. One file, no server.

**Resumability.** Everything a filing produces is written in one transaction
together with its row in ``processed_filings``. A run that stops mid-filing
leaves no trace of that filing, and the next run starts it again; a finished
filing is skipped. Reprocessing a filing replaces its rows.

Only passages the detector scored at or above 0.5 keep their text (events and
historically overridden ones); every passage keeps its score, so coverage and
the score distribution can be audited without storing every page of every
10-K.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_EVENTS_DB: Final[Path] = ROOT / "data" / "events" / "events.db"
#: Passages scoring at least this keep their text.
KEEP_TEXT_SCORE: Final[float] = 0.5

#: ``events.status`` of events kept in the store but left off the site.
HIDDEN: Final[str] = "hidden"

SCHEMA: Final[str] = """
CREATE TABLE IF NOT EXISTS companies (
    ticker TEXT PRIMARY KEY, cik TEXT NOT NULL, name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, finished_at TEXT,
    detector TEXT NOT NULL, classifier TEXT NOT NULL, params TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS filings (
    accession_number TEXT PRIMARY KEY, ticker TEXT NOT NULL, cik TEXT NOT NULL,
    form TEXT NOT NULL, filing_date TEXT NOT NULL, report_date TEXT,
    acceptance_datetime TEXT NOT NULL, items TEXT, url TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS processed_filings (
    accession_number TEXT PRIMARY KEY REFERENCES filings,
    run_id TEXT NOT NULL REFERENCES runs, passages INTEGER NOT NULL,
    flagged INTEGER NOT NULL, events INTEGER NOT NULL, finished_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS detections (
    passage_id TEXT PRIMARY KEY, accession_number TEXT NOT NULL,
    document TEXT NOT NULL, section_key TEXT NOT NULL, position INTEGER NOT NULL,
    score REAL NOT NULL, decision INTEGER NOT NULL, rule_fired INTEGER NOT NULL,
    text TEXT, context TEXT
);
CREATE INDEX IF NOT EXISTS ix_detections_filing ON detections (accession_number);
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY, accession_number TEXT NOT NULL REFERENCES filings,
    ticker TEXT NOT NULL, form TEXT NOT NULL, disclosed_at TEXT NOT NULL,
    filing_date TEXT NOT NULL, event_type TEXT NOT NULL,
    type_confidence TEXT NOT NULL, type_method TEXT NOT NULL, type_hints TEXT NOT NULL,
    score REAL NOT NULL, evidence_passage_id TEXT NOT NULL,
    passage_ids TEXT NOT NULL, identity TEXT NOT NULL,
    status TEXT NOT NULL, related_event_id TEXT
);
CREATE INDEX IF NOT EXISTS ix_events_ticker ON events (ticker, disclosed_at);
CREATE TABLE IF NOT EXISTS reactions (
    event_id TEXT NOT NULL REFERENCES events, horizon INTEGER NOT NULL,
    anchor_date TEXT, end_date TEXT, stock_return REAL, benchmark_return REAL,
    excess_return REAL, benchmark TEXT NOT NULL, source TEXT NOT NULL,
    prices_through TEXT, PRIMARY KEY (event_id, horizon)
);
"""


def connect(path: Path = DEFAULT_EVENTS_DB) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    with conn:
        conn.executescript(SCHEMA)
    return conn


@dataclass(frozen=True)
class EventRow:
    event_id: str
    accession_number: str
    ticker: str
    form: str
    disclosed_at: str
    filing_date: str
    event_type: str
    type_confidence: str
    type_method: str
    type_hints: Sequence[str]
    score: float
    evidence_passage_id: str
    passage_ids: Sequence[str]
    identity: Sequence[str]
    status: str = "event"
    related_event_id: str | None = None


@dataclass(frozen=True)
class DetectionRow:
    passage_id: str
    document: str
    section_key: str
    position: int
    score: float
    decision: int
    rule_fired: bool
    text: str
    context: str | None


def upsert_company(conn: sqlite3.Connection, ticker: str, cik: str, name: str) -> None:
    """Insert or update a company. A bare-ticker fallback name never replaces
    a real one already stored."""
    with conn:
        conn.execute(
            "INSERT INTO companies VALUES (?, ?, ?) ON CONFLICT(ticker) DO UPDATE "
            "SET cik = excluded.cik, name = CASE WHEN excluded.name = "
            "excluded.ticker THEN companies.name ELSE excluded.name END",
            (ticker, cik, name),
        )


def start_run(
    conn: sqlite3.Connection,
    run_id: str,
    started_at: str,
    *,
    detector: str,
    classifier: str,
    params: dict[str, Any],
) -> None:
    with conn:
        conn.execute(
            "INSERT INTO runs VALUES (?, ?, NULL, ?, ?, ?)",
            (run_id, started_at, detector, classifier, json.dumps(params)),
        )


def finish_run(conn: sqlite3.Connection, run_id: str, finished_at: str) -> None:
    with conn:
        conn.execute(
            "UPDATE runs SET finished_at = ? WHERE run_id = ?", (finished_at, run_id)
        )


def processed(conn: sqlite3.Connection) -> set[str]:
    return {
        r[0] for r in conn.execute("SELECT accession_number FROM processed_filings")
    }


def _insert_events(conn: sqlite3.Connection, events: Iterable[EventRow]) -> None:
    conn.executemany(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                e.event_id,
                e.accession_number,
                e.ticker,
                e.form,
                e.disclosed_at,
                e.filing_date,
                e.event_type,
                e.type_confidence,
                e.type_method,
                json.dumps(list(e.type_hints)),
                e.score,
                e.evidence_passage_id,
                json.dumps(list(e.passage_ids)),
                json.dumps(sorted(e.identity)),
                e.status,
                e.related_event_id,
            )
            for e in events
        ],
    )


def save_filing(
    conn: sqlite3.Connection,
    *,
    filing: dict[str, Any],
    run_id: str,
    detections: Iterable[DetectionRow],
    events: Iterable[EventRow],
    finished_at: str,
) -> None:
    """Replace everything stored for one filing, atomically."""
    accession = filing["accession_number"]
    detections = list(detections)
    events = list(events)
    with conn:
        for table in ("events", "detections", "processed_filings"):
            if table == "events":
                conn.execute(
                    "DELETE FROM reactions WHERE event_id IN "
                    "(SELECT event_id FROM events WHERE accession_number = ?)",
                    (accession,),
                )
            conn.execute(
                f"DELETE FROM {table} WHERE accession_number = ?", (accession,)
            )
        conn.execute(
            "INSERT OR REPLACE INTO filings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            tuple(
                filing[k]
                for k in (
                    "accession_number",
                    "ticker",
                    "cik",
                    "form",
                    "filing_date",
                    "report_date",
                    "acceptance_datetime",
                    "items",
                    "url",
                )
            ),
        )
        conn.executemany(
            "INSERT OR REPLACE INTO detections VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    d.passage_id,
                    accession,
                    d.document,
                    d.section_key,
                    d.position,
                    d.score,
                    d.decision,
                    int(d.rule_fired),
                    d.text if d.score >= KEEP_TEXT_SCORE else None,
                    d.context if d.score >= KEEP_TEXT_SCORE else None,
                )
                for d in detections
            ],
        )
        _insert_events(conn, events)
        conn.execute(
            "INSERT INTO processed_filings VALUES (?, ?, ?, ?, ?, ?)",
            (
                accession,
                run_id,
                len(detections),
                sum(d.decision for d in detections),
                len(events),
                finished_at,
            ),
        )


def replace_events(
    conn: sqlite3.Connection, accession: str, events: Sequence[EventRow]
) -> None:
    """Swap one filing's events, keeping its detections, atomically.

    Price moves depend only on the ticker and the disclosure time, which every
    event of a filing shares, so they carry over to the new events.
    """
    with conn:
        moves = conn.execute(
            "SELECT * FROM reactions WHERE event_id = (SELECT r.event_id FROM "
            "reactions r JOIN events e USING (event_id) "
            "WHERE e.accession_number = ? LIMIT 1)",
            (accession,),
        ).fetchall()
        conn.execute(
            "DELETE FROM reactions WHERE event_id IN "
            "(SELECT event_id FROM events WHERE accession_number = ?)",
            (accession,),
        )
        conn.execute("DELETE FROM events WHERE accession_number = ?", (accession,))
        _insert_events(conn, events)
        conn.executemany(
            "INSERT INTO reactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(e.event_id, *tuple(m)[1:]) for e in events for m in moves],
        )
        conn.execute(
            "UPDATE processed_filings SET events = ? WHERE accession_number = ?",
            (len(events), accession),
        )


def save_reactions(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> None:
    with conn:
        conn.executemany(
            "INSERT OR REPLACE INTO reactions VALUES (:event_id, :horizon, "
            ":anchor_date, :end_date, :stock_return, :benchmark_return, "
            ":excess_return, :benchmark, :source, :prices_through)",
            list(rows),
        )
