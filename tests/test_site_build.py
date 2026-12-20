from app.pipeline import store
from app.site.build import build, day_label, ny_time, pct, summary


def seed(tmp_path):
    conn = store.connect(tmp_path / "events.db")
    store.start_run(
        conn, "r1", "now", detector="det@1", classifier="rules-1", params={}
    )
    store.finish_run(conn, "r1", "2025-03-05T00:00:00+00:00")
    store.upsert_company(conn, "ACME", "0000000001", "Acme <Corp>")
    filing = {
        "accession_number": "A1",
        "ticker": "ACME",
        "cik": "0000000001",
        "form": "8-K",
        "filing_date": "2025-03-03",
        "report_date": "2025-03-03",
        "acceptance_datetime": "2025-03-03T21:30:00+00:00",
        "items": "5.02,9.01",
        "url": "https://www.sec.gov/Archives/edgar/data/1/A1/doc.htm",
    }
    store.save_filing(
        conn,
        filing=filing,
        run_id="r1",
        detections=[
            store.DetectionRow(
                "p1",
                "doc.htm",
                "item_5.02",
                0,
                0.91,
                1,
                False,
                "The Board appointed Jane <Doe> as Chief Financial Officer.",
                "Item 5.02. The Board appointed Jane <Doe> as Chief Financial Officer. Exhibit.",
            )
        ],
        events=[
            store.EventRow(
                event_id="e1",
                accession_number="A1",
                ticker="ACME",
                form="8-K",
                disclosed_at="2025-03-03T21:30:00+00:00",
                filing_date="2025-03-03",
                event_type="management_change",
                type_confidence="high",
                type_method="cues+hint",
                type_hints=["management_change"],
                score=0.91,
                evidence_passage_id="p1",
                passage_ids=["p1"],
                identity=["jane", "doe"],
            )
        ],
        finished_at="now",
    )
    store.save_reactions(
        conn,
        [
            {
                "event_id": "e1",
                "horizon": h,
                "anchor_date": "2025-03-03",
                "end_date": "2025-03-04" if h == 1 else None,
                "stock_return": 0.021 if h == 1 else None,
                "benchmark_return": 0.005 if h == 1 else None,
                "excess_return": 0.016 if h == 1 else None,
                "benchmark": "SPY",
                "source": "test",
                "prices_through": "2025-03-04",
            }
            for h in (1, 3, 5, 20)
        ],
    )
    return conn


def test_build_writes_every_page_and_escapes_text(tmp_path):
    conn = seed(tmp_path)
    out = tmp_path / "site"
    stats = build(conn, out, show_reactions=True)
    assert stats == {"companies": 1, "events": 1, "files": 7}
    company = (out / "company" / "ACME.html").read_text()
    event = (out / "event" / "e1.html").read_text()
    assert "Acme &lt;Corp&gt;" in company and "<Corp>" not in company
    assert "Jane &lt;Doe&gt;" in event
    assert "<mark>The Board appointed Jane &lt;Doe&gt;" in event
    assert "Management change" in event
    assert "+1.6%" in event and "+2.1%" in event
    assert "n/a" in event  # unfinished windows
    assert "not a statistically estimated abnormal return" in event
    assert "4:30 pm ET" in event  # 21:30 UTC in March (EST)


def test_reactions_are_hidden_unless_enabled(tmp_path):
    conn = seed(tmp_path)
    out = tmp_path / "site"
    build(conn, out, show_reactions=False)
    event = (out / "event" / "e1.html").read_text()
    company = (out / "company" / "ACME.html").read_text()
    about = (out / "about.html").read_text()
    assert "Market reaction" not in event and "+1.6%" not in event
    assert "vs SPY" not in company
    assert "not shown on this" in about


def test_about_page_covers_model_results_taxonomy_and_sources(tmp_path):
    conn = seed(tmp_path)
    out = tmp_path / "site"
    build(conn, out, show_reactions=True)
    about = (out / "about.html").read_text()
    for needle in (
        "DistilBERT",
        "0.88",
        "Results above guidance",
        "Other event",
        "benchmark-adjusted",
        "EDGAR",
        "det@1",
        "Not advice",
    ):
        assert needle in about


def test_formatters():
    assert "+1.6%" in pct(0.016) and 'class="up"' in pct(0.016)
    assert "-2.0%" in pct(-0.02)
    assert "n/a" in pct(None)
    assert day_label("2025-03-03T21:30:00+00:00") == "3 Mar 2025"
    assert ny_time("2025-07-02T20:30:00+00:00") == "2 Jul 2025, 4:30 pm ET"
    assert summary("word " * 100, 20).endswith("…")


def test_display_names_are_curated_or_title_cased():
    from app.site.build import display_name

    assert display_name("MSFT", "MICROSOFT CORP") == "Microsoft Corporation"
    assert display_name("ZZZ", "ACME WIDGETS & CO") == "Acme Widgets & Co"
    assert display_name("ZZZ", "Acme Widgets Inc.") == "Acme Widgets Inc."


def test_consecutive_passages_merge_into_one_excerpt():
    from app.site.build import excerpt_blocks, marked_block

    a = {"document": "d", "position": 1, "text": "B", "context": "A … B … C"}
    b = {"document": "d", "position": 2, "text": "C", "context": "B … C … D"}
    c = {"document": "d", "position": 7, "text": "X", "context": None}
    blocks = excerpt_blocks([c, b, a])
    assert [[p["position"] for p in blk] for blk in blocks] == [[1, 2], [7]]
    html = marked_block(blocks[0])
    assert html.count("<mark>") == 2
    assert html.startswith('<blockquote class="passage">A … <mark>B')
    assert html.endswith("</mark> … D</blockquote>")


def test_home_feed_shows_only_the_last_30_days(tmp_path):
    from datetime import date

    conn = seed(tmp_path)  # one event filed 2025-03-03
    out = tmp_path / "site"
    build(conn, out, show_reactions=False, today=date(2025, 3, 20))
    home = (out / "index.html").read_text()
    assert 'href="event/e1.html"' in home and 'id="feed"' in home
    build(conn, out, show_reactions=False, today=date(2025, 5, 1))
    home = (out / "index.html").read_text()
    assert 'href="event/e1.html"' not in home
    assert "No events in the last 30 days" in home


def test_sp500_companies_get_index_names_sectors_and_coverage_notes(tmp_path):
    conn = seed(tmp_path)
    store.upsert_company(conn, "MMM", "0000066740", "3M CO")
    store.upsert_company(conn, "AAPL", "0000320193", "Apple Inc.")
    out = tmp_path / "site"
    build(conn, out, show_reactions=False)
    mmm = (out / "company" / "MMM.html").read_text()
    aapl = (out / "company" / "AAPL.html").read_text()
    home = (out / "index.html").read_text()
    assert "<h1>3M " in mmm and "Industrials." in mmm and "8-K current reports" in mmm
    assert "10-Q and 10-K filings since January 2025" in aapl
    featured = home.split('id="featured"')[1].split('id="sectors"')[0]
    sectors = home.split('id="sectors"')[1]
    assert 'href="company/AAPL.html"' in featured and "MMM" not in featured
    assert "<summary>Industrials" in sectors and 'href="company/MMM.html"' in sectors


def test_summary_drops_the_edgar_exhibit_header():
    raw = (
        "EX-99.1 2 a121426pressreleasev112.htm EX-99.1 (PRESS RELEASE) "
        "a121426pressreleasev112 Globe Life Inc. Announces CEO Transition"
    )
    assert summary(raw) == "Globe Life Inc. Announces CEO Transition"
    wiz = (
        "EX-99.1 2 googexhibit99131825.htm EX-99.1 Document Exhibit 99.1 "
        "Google Announces Agreement to Acquire Wiz"
    )
    assert summary(wiz) == "Google Announces Agreement to Acquire Wiz"
    assert summary("Plain text stays.") == "Plain text stays."


def test_hidden_events_are_left_off_the_site(tmp_path):
    conn = seed(tmp_path)
    with conn:
        conn.execute("UPDATE events SET status = ?", (store.HIDDEN,))
    out = tmp_path / "site"
    assert build(conn, out, show_reactions=False)["events"] == 0
    assert not (out / "event" / "e1.html").exists()
