"""Tests for the fact table. The last test runs only when the real data is present."""
import json
from pathlib import Path

import duckdb
import pytest

from src.facts import DB, FactStore, build, make_rows, member_name, printed_form

REV = "us-gaap:Rev"
VOCAB = {"revenue": {"label": "Net sales", "concept": REV}}
FILINGS = {"A24": {"ticker": "AAPL", "doc_id": "d24", "fiscal_year": 2024},
           "A25": {"ticker": "AAPL", "doc_id": "d25", "fiscal_year": 2025}}


def raw(stem, value, start, end, dims=None, decimals="-6", concept=REV, unit="usd"):
    return {"stem": stem, "concept": concept, "value": str(value), "unit": unit, "decimals": decimals,
            "start": start, "end": end, "dims": json.dumps(dims or {})}


Y24, Y25 = ("2023-10-01", "2024-09-28"), ("2024-09-29", "2025-09-27")
EUROPE = {"us-gaap:StatementBusinessSegmentsAxis": "aapl:EuropeSegmentMember"}
ROWS = [raw("A24", 100e6, *Y24), raw("A25", 90e6, *Y24), raw("A25", 23.2e9, *Y25, decimals="-8"),
        raw("A25", 23242e6, *Y25), raw("A25", 5e6, "2025-06-29", "2025-09-27"),
        raw("A24", 40e6, *Y24, EUROPE), raw("A25", 40e6, *Y24, {"srt:ConsolidationItemsAxis": "us-gaap:OperatingSegmentsMember", **EUROPE})]


@pytest.fixture
def store(tmp_path):
    db = str(tmp_path / "f.duckdb")
    build(make_rows(ROWS, FILINGS, VOCAB, {"A25": {7: "net sales 23,242 and", 8: "123,242"}}), db)
    return FactStore(db, VOCAB)


def test_uses_the_years_own_filing_and_reports_a_later_change(store):
    f = store.lookup("revenue", "AAPL", 2024)
    assert f["value"] == 100e6 and f["filing_year"] == 2024
    assert f["restated"]["value"] == 90e6 and f["restated"]["filing_year"] == 2025


def test_prefers_the_exact_value_and_ignores_quarters(store):
    f = store.lookup("revenue", "AAPL", 2025)
    assert f["value"] == 23242e6 and f["restated"] is None
    assert f["citation"]["kind"] == "pdf_page" and f["citation"]["pages"] == [7]


def test_segments_match_across_filings_and_are_separate_from_the_total(store):
    f = store.lookup("revenue", "AAPL", 2024, "europe")
    assert f["value"] == 40e6 and f["restated"] is None
    assert store.members("revenue", "AAPL", 2024) == ["Europe"]


def test_missing_is_none_and_unknown_metric_is_an_error(store):
    assert store.lookup("revenue", "AAPL", 2030) is None
    assert store.lookup("revenue", "MSFT", 2025) is None
    with pytest.raises(KeyError):
        store.lookup("ebitda", "AAPL", 2025)


def test_the_store_cannot_be_changed(store):
    with pytest.raises(duckdb.Error):
        store.con.execute("DELETE FROM facts")


def test_conflicting_values_stop_the_build():
    with pytest.raises(ValueError, match="two values"):
        make_rows([raw("A24", 1e6, *Y24), raw("A24", 2e6, *Y24)], FILINGS, VOCAB, {})


def test_per_share_numbers_are_found_with_or_without_the_dollar_sign():
    row = raw("A25", 7.46, *Y25, decimals="2", unit="usdPerShare")
    pages = {"A25": {32: "Diluted $ 7.46 $ 6.08", 33: "7.461", 39: "Diluted | 7.46, up"}}
    assert json.loads(make_rows([row], FILINGS, VOCAB, pages)[0][-1])["pages"] == [32, 39]


def test_printed_forms():
    assert printed_form(416161e6, "usd", -6) == "$416,161 million"
    assert printed_form(89.3e9, "usd", -8) == "$89.3 billion"
    assert printed_form(-321e6, "usd", -6) == "-$321 million"
    assert printed_form(7.46, "usdPerShare", 2) == "$7.46"
    assert printed_form(0.156, "number", 3, True) == "15.6%"
    assert printed_form(402e6, "shares", -6) == "402 million"
    assert member_name({"a": "aapl:RestOfAsiaPacificSegmentMember"}) == "Rest of Asia Pacific"


# Values read from the PDF pages for the test questions, not from XBRL.
FROM_PDF = [("stock_repurchased_value", 2025, None, 89.3e9), ("stock_repurchased_shares", 2025, None, 402e6),
            ("commercial_paper_rate", 2025, None, 0.0419), ("notes_principal", 2025, None, 91281e6),
            ("effective_tax_rate", 2025, None, 0.156), ("unrecognized_tax_benefits", 2025, None, 23242e6),
            ("rsu_unrecognized_cost", 2025, None, 21.8e9), ("foreign_pretax_income", 2025, None, 82.0e9),
            ("cash_and_securities", 2025, None, 132420e6), ("revenue", 2025, "Europe", 111032e6),
            ("revenue", 2025, "iPad", 28023e6), ("rd_expense", 2025, None, 34550e6), ("eps_diluted", 2025, None, 7.46),
            ("inventories", 2025, None, 5718e6), ("operating_cash_flow", 2025, None, 111482e6),
            ("capital_expenditure", 2025, None, 12715e6), ("operating_income", 2025, "Japan", 13955e6),
            ("long_lived_assets", 2025, "United States", 40274e6), ("tax_valuation_allowance", 2025, None, 10966e6),
            ("shareholders_equity", 2025, None, 73733e6), ("revenue", 2024, "iPhone", 201183e6),
            ("deferred_revenue", 2024, None, 12.8e9), ("stock_repurchased_value", 2024, None, 95.0e9),
            ("net_income", 2024, None, 93736e6), ("rsu_unrecognized_cost", 2024, None, 19.4e9)]


@pytest.mark.skipif(not Path(DB).exists(), reason="run python -m src.facts first")
@pytest.mark.parametrize("metric,year,member,expected", FROM_PDF)
def test_real_facts_match_the_pdf(metric, year, member, expected):
    fact = FactStore().lookup(metric, "AAPL", year, member)
    assert fact and fact["value"] == pytest.approx(expected)


@pytest.mark.skipif(not Path(DB).exists(), reason="run python -m src.facts first")
def test_every_real_fact_has_a_tier_and_a_citation():
    con = duckdb.connect(DB, read_only=True)
    assert con.execute("SELECT count(*) FROM facts WHERE tier <> 1 OR citation IS NULL").fetchone()[0] == 0
