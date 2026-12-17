from app.ingestion import universe


def test_snapshot_has_about_500_companies_with_ciks_and_sectors():
    companies = universe.sp500()
    assert 495 <= len(companies) <= 510
    assert all(len(c.cik) == 10 and c.cik.isdigit() for c in companies)
    assert all(c.sector for c in companies)
    assert len({c.ticker for c in companies}) == len(companies)


def test_tickers_use_edgar_spelling():
    tickers = {c.ticker for c in universe.sp500()}
    assert "BRK-B" in tickers and "BRK.B" not in tickers


def test_core_is_in_the_index_and_excluded_from_the_broad_tier():
    lookup = universe.by_ticker()
    assert all(t in lookup for t in universe.CORE)
    broad = universe.broad_tickers()
    assert not set(broad) & set(universe.CORE)
    assert len(broad) + len(universe.CORE) == len(lookup)
