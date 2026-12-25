"""Tests for src/qa/lint.py (no API key, no data download needed)."""

from pathlib import Path

import pytest

from src.facts import build, make_rows, printed_form
from src.qa.lint import check_claim, check_facts, check_quote, evaluate_cases, lint, numbers_in


# Lab 18's own table must still hold.
@pytest.mark.parametrize("text,want", [
    ("$52.3 million", [52.3e6]), ("($1,200)", [-1200.0]), ("14.2x", [14.2]), ("24.6%", [24.6]),
    ("$1.2bn", [1.2e9]), ("FY2025", []), ("FY24", []), ("Q2", []), ("10-K", []), ("8-K", []),
    ("Item 7", []), ("Note 12", []), ("in 2019", []),
    ("on page 41", []), ("March 31, 2026", []),                   # Exercise 18's traps, now fixed
])
def test_lab18_table(text, want):
    assert list(numbers_in(text)) == pytest.approx(want)


@pytest.mark.parametrize("value,unit,decimals,percent", [
    (416161e6, "usd", -6, False), (89.3e9, "usd", -8, False), (-321e6, "usd", -6, False),
    (7.46, "usdPerShare", 2, False), (0.26, "usdPerShare", 2, False), (0.156, "pure", 3, True),
    (0.0419, "pure", 4, True), (402e6, "shares", -6, False), (166000, "number", 0, False),
    (14840390000, "shares", 0, False),
])
def test_every_printed_form_of_the_fact_table_is_read_back(value, unit, decimals, percent):
    """The answer writes numbers the way facts.py prints them, so the linter must read that form."""
    text = f"The value was {printed_form(value, unit, decimals, percent)} in fiscal 2025."
    allowed = [value, value * 100] if percent else [value]
    assert lint(text, allowed) == [], text


def test_labelled_cases_meet_the_measured_baseline():
    """Measured 52/53 precision and 52/52 recall; fail if a change drops below 0.95."""
    r = evaluate_cases()
    assert r["labelled"] >= 50
    assert r["precision"] >= 0.95 and r["recall"] >= 0.95, r["wrong"]


TABLE = {"chunk_id": "AAPL_10K_FY2025_c0101", "chunk_type": "table", "fiscal_year": 2025, "pages": [50],
         "text": "Net sales by reportable segment\n(dollar amounts in millions unless noted)\n | 2025 | 2024\n"
                 "Americas | 178,353 | 167,045\nEurope | 111,032 | 101,328"}
PROSE = {"chunk_id": "AAPL_10K_FY2025_c0007", "chunk_type": "text", "fiscal_year": 2025, "pages": [7],
         "text": "As of September 27, 2025, the Company\u2019s full-time equivalent employees were "
                 "approximately 166,000."}


def test_table_row_quote_uses_the_tables_scale():
    assert check_quote(111032e6, "Europe | 111,032 | 101,328", TABLE, [2025]) == []
    assert check_quote(101328e6, "Europe | 111,032 | 101,328", TABLE, [2025]) == []


def test_quote_must_be_in_the_chunk_and_contain_the_number():
    assert "not in chunk" in check_quote(111032e6, "Europe | 111,032 | 99,999", TABLE, [2025])[0]
    assert "does not contain" in check_quote(178353e6, "Europe | 111,032 | 101,328", TABLE, [2025])[0]
    assert "needs the exact row" in check_quote(111032e6, "", TABLE, [2025])[0]
    assert "at most" in check_quote(111032e6, "x" * 500, TABLE, [2025], max_chars=400)[0]


def test_quote_must_come_from_a_requested_year():
    assert "fiscal 2025" in check_quote(111032e6, "Europe | 111,032 | 101,328", TABLE, [2024])[0]


def test_quote_ignores_curly_apostrophes_and_line_breaks():
    quote = "the Company's full-time equivalent employees were\napproximately 166,000"
    assert check_quote(166000, quote, PROSE, [2025]) == []


EPS = {"chunk_id": "AAPL_10K_FY2025_c0090", "chunk_type": "table", "fiscal_year": 2025, "pages": [32],
       "text": "CONSOLIDATED STATEMENTS OF OPERATIONS\n(In millions, except number of shares, which are reflected in "
               "thousands, and per-share amounts)\n | 2025 | 2024\nNet income | $ 112,010 | $ 93,736\n"
               "Earnings per share:\nDiluted | $ 7.46 | $ 6.08\nShares used in computing earnings per share:\n"
               "Diluted | 15,004,697 | 15,408,095\nEffective tax rate | 15.6 % | 24.1 %"}
FACTS = {"f_rev": {"value": 416161e6, "percent": False}, "f_etr": {"value": 0.156, "percent": True},
         "f_iphone24": {"value": 201183e6, "percent": False}, "f_div": {"value": 0.26, "percent": False}}
CHUNKS = {TABLE["chunk_id"]: TABLE, PROSE["chunk_id"]: PROSE, EPS["chunk_id"]: EPS}


def claim(text, *numbers):
    return {"text": text, "numbers": list(numbers)}


def test_good_claims_pass():
    assert check_claim(claim("Net sales were $416,161 million.", {"value": 416161e6, "fact_id": "f_rev"}),
                       FACTS, CHUNKS, [2025]) == []
    assert check_claim(claim("The effective tax rate was 15.6%.", {"value": 0.156, "fact_id": "f_etr"}),
                       FACTS, CHUNKS, [2025]) == []
    assert check_claim(claim("Apple had about 166,000 employees.",
                             {"value": 166000, "chunk_id": PROSE["chunk_id"], "quote": "approximately 166,000"}),
                       FACTS, CHUNKS, [2025]) == []
    assert check_claim(claim("Apple designs smartphones."), FACTS, CHUNKS, [2025]) == []


def test_a_number_with_no_source_fails():
    """Lab 18's case: the text states a number that the referenced fact does not hold."""
    p = check_claim(claim("Net sales were $420 billion.", {"value": 416161e6, "fact_id": "f_rev"}),
                    FACTS, CHUNKS, [2025])
    assert any("matches no source" in x for x in p), p
    assert check_claim(claim("Net sales were $416,161 million."), FACTS, CHUNKS, [2025])


@pytest.mark.parametrize("number,why", [
    ({"value": 416161e6, "fact_id": "f_x"}, "not given"),
    ({"value": 400e9, "fact_id": "f_rev"}, "not written in the claim's text"),
    ({"value": 416161e6, "fact_id": "f_rev", "chunk_id": "c"}, "exactly one source"),
    ({"value": 416161e6}, "exactly one source"),
    ({"value": 416161e6, "chunk_id": "c_x", "quote": "416,161"}, "did not return"),
])
def test_bad_sources_fail(number, why):
    p = check_claim(claim("Net sales were $416,161 million.", number), FACTS, CHUNKS, [2025])
    assert any(why in x for x in p), p


def test_a_written_value_that_is_not_the_fact_fails():
    p = check_claim(claim("Net sales were $400 billion.", {"value": 400e9, "fact_id": "f_rev"}), FACTS, CHUNKS, [2025])
    assert any("does not match fact" in x for x in p), p


def test_cross_year_claim_needs_a_source_for_each_number():
    two = claim("Europe net sales were $111,032 million in 2025 and $101,328 million in 2024.",
                {"value": 111032e6, "chunk_id": TABLE["chunk_id"], "quote": "Europe | 111,032 | 101,328"})
    assert check_claim(two, FACTS, CHUNKS, [2024, 2025]) == ["the number 1.01328e+11 in the text matches no source in this claim"]
    two["numbers"].append({"value": 101328e6, "chunk_id": TABLE["chunk_id"], "quote": "Europe | 111,032 | 101,328"})
    assert check_claim(two, FACTS, CHUNKS, [2024, 2025]) == []


def test_check_facts_reads_a_small_fact_table(tmp_path):
    raw = [{"stem": "A25", "concept": c, "value": str(v), "unit": u, "decimals": d, "start": "2024-09-29",
            "end": "2025-09-27", "dims": "{}"}
           for c, v, u, d in [("us-gaap:Rev", 416161e6, "usd", "-6"), ("us-gaap:Buy", 89.3e9, "usd", "-8"),
                              ("us-gaap:Eps", 7.46, "usdPerShare", "2"), ("us-gaap:Etr", 0.156, "pure", "3")]]
    vocab = {"effective_tax_rate": {"label": "Effective tax rate", "concept": "us-gaap:Etr", "percent": True}}
    db = str(tmp_path / "f.duckdb")
    build(make_rows(raw, {"A25": {"ticker": "AAPL", "doc_id": "d", "fiscal_year": 2025}}, vocab, {}), db)
    assert check_facts(db) == []


# ---- Second review: wrong claims that must fail ----------------------------------------------
def fact_num(value, fid):
    return {"value": value, "fact_id": fid}


def text_num(value, chunk, quote):
    return {"value": value, "chunk_id": chunk["chunk_id"], "quote": quote}


WRONG = {
    "1 the 2023 number for 2024": (claim("iPhone net sales were $200,583 million in 2024.",
                                         fact_num(200583e6, "f_iphone24")), [2024]),
    "1b right value, wrong text": (claim("iPhone net sales were $200,583 million in 2024.",
                                         fact_num(201183e6, "f_iphone24")), [2024]),
    "2 $418 billion for 416,161": (claim("Net sales were $418 billion.", fact_num(418e9, "f_rev")), [2025]),
    "2b right value, wrong text": (claim("Net sales were $418 billion.", fact_num(416161e6, "f_rev")), [2025]),
    "3 scale missing": (claim("Europe net sales were $111,032.",
                              text_num(111032, TABLE, "Europe | 111,032 | 101,328")), [2025]),
    "4 x100 on a count": (claim("Apple had 16,600,000 employees.",
                                text_num(166000, PROSE, "approximately 166,000")), [2025]),
    "5 166,700 for 166,000": (claim("Apple had 166,700 employees.",
                                    text_num(166700, PROSE, "approximately 166,000")), [2025]),
    "5b right value, wrong text": (claim("Apple had 166,700 employees.",
                                         text_num(166000, PROSE, "approximately 166,000")), [2025]),
    "x100 on a per-share fact": (claim("The dividend was $26 per share.", fact_num(26, "f_div")), [2025]),
}


@pytest.mark.parametrize("name", list(WRONG))
def test_wrong_claims_fail(name):
    c, years = WRONG[name]
    assert check_claim(c, FACTS, CHUNKS, years), f"{name} passed but is wrong"


@pytest.mark.parametrize("text,value", [("Net sales were $416 billion.", 416e9),
                                        ("Net sales were $416.2 billion.", 416.2e9),
                                        ("Net sales were $416,161 million.", 416161e6)])
def test_correct_roundings_pass(text, value):
    assert check_claim(claim(text, fact_num(value, "f_rev")), FACTS, CHUNKS, [2025]) == []


def test_rounding_from_a_table_row_passes():
    c = claim("Europe net sales were $111.0 billion.", text_num(111.0e9, TABLE, "Europe | 111,032 | 101,328"))
    assert check_claim(c, FACTS, CHUNKS, [2025]) == []


@pytest.mark.parametrize("text,number", [
    ("Diluted earnings per share were $7.46.", (7.46, "Diluted | $ 7.46 | $ 6.08")),
    ("Net income was $112,010 million.", (112010e6, "Net income | $ 112,010 | $ 93,736")),
    ("The effective tax rate was 15.6%.", (0.156, "Effective tax rate | 15.6 % | 24.1 %")),
    ("The effective tax rate was 15.6%.", (15.6, "Effective tax rate | 15.6 % | 24.1 %")),
    ("About 15.0 billion diluted shares were used.",
     (15.0e9, "Shares used in computing earnings per share: Diluted | 15,004,697 | 15,408,095")),
])
def test_one_table_can_mix_money_per_share_percent_and_shares(text, number):
    value, quote = number
    assert check_claim(claim(text, text_num(value, EPS, quote)), FACTS, CHUNKS, [2025]) == []


@pytest.mark.parametrize("text,number", [
    ("Net income was $112,010.", (112010, "Net income | $ 112,010 | $ 93,736")),             # scale dropped
    ("Diluted EPS was $746.", (746, "Diluted | $ 7.46 | $ 6.08")),                           # x100 on money
    ("15,004,697 diluted shares were used.", (15004697, "Diluted | 15,004,697 | 15,408,095")),
])
def test_wrong_readings_of_the_mixed_table_fail(text, number):
    """The last one is a safe failure: the row alone does not say "shares", so it is read as money."""
    value, quote = number
    assert check_claim(claim(text, text_num(value, EPS, quote)), FACTS, CHUNKS, [2025])


def test_printed_forms_of_many_values_read_back():
    """The --check-facts logic on 3,000 generated values, every unit and precision facts.py prints."""
    import random
    rng = random.Random(7)
    forms = [("usd", -6), ("usd", -8), ("usd", 0), ("usdPerShare", 2), ("shares", -6), ("shares", -3),
             ("shares", 0), ("number", 0)]
    for _ in range(3000):
        unit, dec = rng.choice(forms + [("pure", None)])
        sign = -1 if unit == "usd" and rng.random() < 0.2 else 1
        if unit == "pure":
            v, percent = round(rng.uniform(0.001, 0.6), 4), True
        elif unit == "usdPerShare":
            v, percent = round(rng.uniform(0.01, 30), 2), False
        else:
            v, percent = sign * round(rng.uniform(1, 9e11), -abs(dec or 0)), False
        p = printed_form(v, unit, dec, percent)
        allowed = [v, v * 100] if percent else [v]
        assert list(numbers_in(p)) and lint(p, allowed) == [], (p, v)


# ---- Third review: where a scale note applies ----------------------------------------------
ABOVE = {"chunk_id": "c_above", "chunk_type": "text", "fiscal_year": 2025, "pages": [22],
         "text": "Holders\nAs of October 17, 2025, there were 22,429 shareholders of record.\n"
                 "Purchases of Equity Securities\nShare repurchase activity was as follows (in millions, "
                 "except number of shares):\nAugust 2025 | 64,069 $"}
SPLIT = {"chunk_id": "c_split", "chunk_type": "text", "fiscal_year": 2024, "pages": [40],
         "text": "The notional amounts were as follows (in\nmillions):\n2024\nForeign exchange contracts\n64,069 $"}
RSU = {"chunk_id": "c_rsu", "chunk_type": "table", "fiscal_year": 2024, "pages": [45],
       "text": "Restricted Stock Units\n(dollar amounts in thousands unless noted)\n"
               "Number of RSUs (in thousands) | Grant-Date Fair Value | Aggregate Fair Value (in millions)\n"
               "Balance as of September 25, 2021 | 240,427 | $ 75.16 |"}
SBC = {"chunk_id": "c_sbc", "chunk_type": "table", "fiscal_year": 2025, "pages": [31],
       "text": "Apple Inc.\n(dollar amounts in millions unless noted)\n | 2025 | 2024\n"
               "Share-based compensation expense | 12,863 | 11,688"}
MORE = {c["chunk_id"]: c for c in (ABOVE, SPLIT, RSU, SBC)}
SENTENCE = "As of October 17, 2025, there were 22,429 shareholders of record"
RSU_ROW = "Balance as of September 25, 2021 | 240,427 | $ 75.16 |"
SBC_ROW = "Share-based compensation expense | 12,863 | 11,688"


@pytest.mark.parametrize("chunk,text,value,quote,ok", [
    (ABOVE, "There were 22,429 shareholders of record.", 22429, SENTENCE, True),     # above the note
    (ABOVE, "There were 22,429 million shareholders of record.", 22429e6, SENTENCE, False),
    (ABOVE, "Repurchases were $64,069 million.", 64069e6, "August 2025 | 64,069 $", True),   # below it
    (ABOVE, "Repurchases were $64,069.", 64069, "August 2025 | 64,069 $", False),
    (SPLIT, "Notional amounts were $64,069 million.", 64069e6, "64,069 $", True),   # note split by a line break
    (SPLIT, "Notional amounts were $64,069.", 64069, "64,069 $", False),
    (RSU, "There were 240,427 thousand RSUs.", 240427e3, RSU_ROW, True),            # table: the first note
    (RSU, "There were 240,427 million RSUs.", 240427e6, RSU_ROW, False),
    (SBC, "Share-based compensation was $12,863 million.", 12863e6, SBC_ROW, True), # "Share-based" is money
    (SBC, "Share-based compensation was $12,863.", 12863, SBC_ROW, False),
])
def test_scale_notes_by_position(chunk, text, value, quote, ok):
    p = check_claim(claim(text, text_num(value, chunk, quote)), FACTS, MORE, [chunk["fiscal_year"]])
    assert (p == []) == ok, p


# ---- Real data: runs only when the block chunks are on this machine ---------------------------
REAL = Path("data/chunks/block")


def real_chunk(year, needle):
    import json
    stem = {2024: "AAPL_10K_20240928", 2025: "AAPL_10K_20250927"}[year]
    with open(REAL / f"{stem}.jsonl", encoding="utf-8") as fh:
        return next(c for c in map(json.loads, fh) if needle in c["text"])


@pytest.mark.skipif(not REAL.exists(), reason="needs data/chunks/block")
@pytest.mark.parametrize("year,count", [(2024, "23,301"), (2025, "22,429")])
def test_real_shareholders_of_record_pass(year, count):
    c = real_chunk(year, f"there were {count} shareholders of record")
    quote = next(line for line in c["text"].split("\n") if count in line)
    n = float(count.replace(",", ""))
    good = claim(f"There were {count} shareholders of record.", text_num(n, c, quote))
    bad = claim(f"There were {count} million shareholders of record.", text_num(n * 1e6, c, quote))
    assert check_claim(good, {}, {c["chunk_id"]: c}, [year]) == []
    assert check_claim(bad, {}, {c["chunk_id"]: c}, [year])


@pytest.mark.skipif(not REAL.exists(), reason="needs data/chunks/block")
def test_real_share_based_compensation_row_passes():
    c = real_chunk(2025, SBC_ROW)
    quote = next(line for line in c["text"].split("\n") if line.startswith(SBC_ROW))
    good = claim("Share-based compensation was $12,863 million.", text_num(12863e6, c, quote))
    assert check_claim(good, {}, {c["chunk_id"]: c}, [2025]) == []
