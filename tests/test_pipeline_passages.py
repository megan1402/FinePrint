from app.pipeline.detect import to_detections
from app.pipeline.passages import (
    Filing,
    document_passages,
    parse_day,
    passage_id,
    split_sections,
)

FILING = Filing(
    accession_number="0000000000-25-000001",
    cik="0000320193",
    ticker="AAPL",
    form="8-K",
    filing_date="2025-01-30",
    report_date="2025-01-30",
    acceptance_datetime="2025-01-30T21:30:05+00:00",
    items="2.02,9.01",
    url="https://www.sec.gov/Archives/edgar/data/320193/000000000025000001/a8k.htm",
    local_path=None,
)

TEXT = (
    "Item 5.02 Departure of Directors or Certain Officers.\n"
    + "On January 28, 2025, the Board appointed Jane Doe as Chief Financial "
    "Officer of the Company, effective February 1, 2025, succeeding John Roe. "
    * 2
    + "\nItem 9.01 Financial Statements and Exhibits.\n"
    + "Exhibit 99.1 Press release issued by the Company on January 30, 2025, "
    "announcing the appointment described above in further detail. " * 2
)


def test_filing_items_and_exhibit_urls():
    assert FILING.item_codes() == ["2.02", "9.01"]
    assert FILING.document_url("ex99-1.htm").endswith("000000000025000001/ex99-1.htm")


def test_filing_from_index_row_treats_nan_as_missing():
    row = {
        "accession_number": "a",
        "cik": "1",
        "form": "10-Q",
        "filing_date": "2025-05-01",
        "report_date": float("nan"),
        "acceptance_datetime": "2025-05-01T20:00:00+00:00",
        "items": None,
        "url": "u",
        "local_path": " ",
    }
    filing = Filing.from_row(row, "MSFT")
    assert (filing.report_date, filing.items, filing.local_path) == (None, None, None)


def test_passages_are_numbered_with_stable_ids_and_sections():
    passages = document_passages(
        FILING.accession_number, "a8k.htm", TEXT, split_sections
    )
    assert passages, "expected at least one passage"
    assert [p.position for p in passages] == list(range(len(passages)))
    assert len({p.passage_id for p in passages}) == len(passages)
    first = passages[0]
    assert first.passage_id == passage_id(
        FILING.accession_number, "a8k.htm", 0, first.text
    )
    again = document_passages(FILING.accession_number, "a8k.htm", TEXT, split_sections)
    assert [p.passage_id for p in again] == [p.passage_id for p in passages]


def test_detector_input_carries_filing_facts_for_the_date_rule():
    passage = document_passages(
        FILING.accession_number, "a8k.htm", TEXT, split_sections
    )[0]
    row = passage.detector_input(FILING)
    assert row == {
        "text": passage.text,
        "form": "8-K",
        "filing_date": "2025-01-30",
        "report_date": "2025-01-30",
    }


def test_to_detections_pairs_results_with_passages():
    passages = document_passages(
        FILING.accession_number, "a8k.htm", TEXT, split_sections
    )
    results = [
        {"score": 0.9, "decision": 1, "rule_fired": False, "member_scores": []}
    ] + [{"score": 0.1, "decision": 0, "rule_fired": True}] * (len(passages) - 1)
    found = to_detections(passages, results)
    assert found[0].decision == 1 and found[0].passage_id == passages[0].passage_id
    assert all(d.rule_fired for d in found[1:])


def test_parse_day_takes_the_date_part():
    assert str(parse_day("2025-01-30T21:30:05+00:00")) == "2025-01-30"
    assert parse_day(None) is None
