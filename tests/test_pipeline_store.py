import json

from app.pipeline import store
from app.pipeline.dedup import is_earnings_commentary
from app.pipeline.detect import Detection
from app.pipeline.passages import Filing, FilingPassage
from app.pipeline.run import build_events, link_repeats, retype


def filing(accession, form="8-K", day="2025-03-03", items="2.01,9.01"):
    return Filing(
        accession_number=accession,
        cik="0000320193",
        ticker="AAPL",
        form=form,
        filing_date=day,
        report_date=day,
        acceptance_datetime=f"{day}T21:00:00+00:00",
        items=items,
        url=f"https://www.sec.gov/Archives/edgar/data/320193/{accession}/doc.htm",
        local_path=None,
    )


def passage(pid, text, accession, position=0, section="item_2.01"):
    return FilingPassage(pid, accession, "doc.htm", section, position, text, None)


def row(f):
    return {
        k: getattr(f, k)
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
    }


def save(conn, f, passages, detections, run_id="r1"):
    events = build_events(f, passages, detections, ["apple", "aapl"])
    store.save_filing(
        conn,
        filing=row(f),
        run_id=run_id,
        detections=[
            store.DetectionRow(
                p.passage_id,
                p.document,
                p.section_key,
                p.position,
                d.score,
                d.decision,
                d.rule_fired,
                p.text,
                p.context,
            )
            for p, d in zip(passages, detections, strict=True)
        ],
        events=events,
        finished_at="2025-03-04T00:00:00+00:00",
    )
    return events


def setup(tmp_path):
    conn = store.connect(tmp_path / "events.db")
    store.start_run(conn, "r1", "now", detector="d", classifier="c", params={})
    return conn


def test_build_events_types_groups_and_skips_unflagged():
    f = filing("A1")
    passages = [
        passage("p1", "Apple completed its acquisition of Acme Robotics.", "A1", 0),
        passage("p2", "Apple closed the purchase of Acme Robotics today.", "A1", 1),
        passage("p3", "Forward-looking statements involve risks.", "A1", 2),
    ]
    detections = [
        Detection("p1", 0.8, 1, False),
        Detection("p2", 0.9, 1, False),
        Detection("p3", 0.2, 0, False),
    ]
    events = build_events(f, passages, detections, ["apple"])
    assert len(events) == 1
    event = events[0]
    assert event.event_type == "acquisition"
    assert event.evidence_passage_id == "p2"
    assert set(event.passage_ids) == {"p1", "p2"}
    assert "acme" in event.identity


def test_save_is_atomic_per_filing_and_reprocessing_replaces(tmp_path):
    conn = setup(tmp_path)
    f = filing("A1")
    passages = [
        passage("p1", "Apple completed its acquisition of Acme Robotics.", "A1")
    ]
    save(conn, f, passages, [Detection("p1", 0.8, 1, False)])
    save(conn, f, passages, [Detection("p1", 0.8, 1, False)])
    assert store.processed(conn) == {"A1"}
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0] == 1


def test_only_high_scoring_passages_keep_text(tmp_path):
    conn = setup(tmp_path)
    f = filing("A1")
    passages = [
        passage("p1", "Apple completed its acquisition of Acme Robotics.", "A1", 0),
        passage("p2", "Boilerplate.", "A1", 1),
    ]
    save(
        conn,
        f,
        passages,
        [Detection("p1", 0.8, 1, False), Detection("p2", 0.1, 0, False)],
    )
    texts = dict(conn.execute("SELECT passage_id, text FROM detections").fetchall())
    assert texts["p1"] and texts["p2"] is None


def test_link_repeats_marks_periodic_events_that_echo_an_8k(tmp_path):
    conn = setup(tmp_path)
    eight_k = filing("A1")
    save(
        conn,
        eight_k,
        [passage("p1", "Apple completed its acquisition of Acme Robotics.", "A1")],
        [Detection("p1", 0.8, 1, False)],
    )
    ten_q = filing("Q1", form="10-Q", day="2025-05-01", items=None)
    save(
        conn,
        ten_q,
        [
            passage(
                "q1",
                "During the quarter we completed the acquisition of Acme Robotics.",
                "Q1",
                section="part_i_item_2",
            )
        ],
        [Detection("q1", 0.7, 1, False)],
    )
    assert link_repeats(conn) == 1
    status = dict(
        conn.execute("SELECT accession_number, status FROM events").fetchall()
    )
    assert status == {"A1": "event", "Q1": "possible_repeat"}
    related = conn.execute(
        "SELECT related_event_id FROM events WHERE accession_number = 'Q1'"
    ).fetchone()[0]
    assert (
        related
        == conn.execute(
            "SELECT event_id FROM events WHERE accession_number = 'A1'"
        ).fetchone()[0]
    )
    assert json.loads(
        conn.execute(
            "SELECT identity FROM events WHERE accession_number='A1'"
        ).fetchone()[0]
    )


def test_ticker_fallback_never_replaces_a_real_company_name(tmp_path):
    conn = setup(tmp_path)
    store.upsert_company(conn, "AAPL", "0000320193", "Apple Inc.")
    store.upsert_company(conn, "AAPL", "0000320193", "AAPL")
    assert conn.execute("SELECT name FROM companies").fetchone()[0] == "Apple Inc."
    store.upsert_company(conn, "AAPL", "0000320193", "Apple Inc. (new)")
    assert (
        conn.execute("SELECT name FROM companies").fetchone()[0] == "Apple Inc. (new)"
    )


QUOTE = "“We delivered a strong quarter,” said the chief executive."


def test_only_untyped_events_of_a_plain_earnings_release_are_commentary():
    assert is_earnings_commentary("8-K", "2.02,9.01", "unclassified")
    assert not is_earnings_commentary("8-K", "2.02,9.01", "guidance_raise")
    assert not is_earnings_commentary("8-K", "2.02,5.02", "unclassified")
    assert not is_earnings_commentary("8-K", "8.01", "unclassified")
    assert not is_earnings_commentary("10-Q", None, "unclassified")


def test_earnings_commentary_is_hidden_but_kept(tmp_path):
    conn = setup(tmp_path)
    f = filing("E1", items="2.02,9.01")
    save(conn, f, [passage("p1", QUOTE, "E1")], [Detection("p1", 0.8, 1, False)])
    link_repeats(conn)
    rows = conn.execute("SELECT status FROM events").fetchall()
    assert [r[0] for r in rows] == [store.HIDDEN]


def test_retype_applies_current_rules_and_keeps_price_moves(tmp_path):
    conn = setup(tmp_path)
    store.upsert_company(conn, "AAPL", "0000320193", "Apple Inc.")
    f = filing("A1")
    text = "Apple completed its acquisition of Acme Robotics."
    (event,) = save(
        conn, f, [passage("p1", text, "A1")], [Detection("p1", 0.8, 1, False)]
    )
    move = {
        "event_id": event.event_id,
        "horizon": 1,
        "anchor_date": "2025-03-03",
        "end_date": "2025-03-04",
        "stock_return": 0.02,
        "benchmark_return": 0.01,
        "excess_return": 0.01,
        "benchmark": "SPY",
        "source": "test",
        "prices_through": "2025-03-04",
    }
    store.save_reactions(conn, [move])
    assert retype(conn) == 0
    with conn:  # as an older rule set would have left it
        conn.execute("PRAGMA defer_foreign_keys = ON")
        conn.execute("UPDATE events SET event_id='old', event_type='unclassified'")
        conn.execute("UPDATE reactions SET event_id='old'")
    assert retype(conn) == 1
    row = conn.execute("SELECT event_id, event_type FROM events").fetchone()
    assert tuple(row) == (event.event_id, "acquisition")
    stored = conn.execute("SELECT event_id, excess_return FROM reactions").fetchall()
    assert [tuple(r) for r in stored] == [(event.event_id, 0.01)]
    assert conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0] == 1
