"""Tests for the answer loop (src/qa/answer.py). A scripted model stands in for Gemini."""
import json

import pytest

from src.qa.answer import Answerer, UnknownScope, pages_text, render
from src.qa.schemas import Answer, Number


def fact(fid, metric, year, value, printed, member=None, restated=None):
    return {"fact_id": fid, "metric": metric, "label": metric, "member": member, "fiscal_year": year, "value": value,
            "printed": printed, "period_end": f"{year}-09-27", "filing_year": year, "restated": restated,
            "citation": {"pages": [32]}}


REV25, REV24 = fact("f25", "revenue", 2025, 416161e6, "$416,161 million"), fact("f24", "revenue", 2024, 391035e6, "$391,035 million")
TAX = fact("ftax", "effective_tax_rate", 2025, 0.156, "15.6%")
PEOPLE = {"chunk_id": "c_people", "chunk_type": "text", "ticker": "AAPL", "fiscal_year": 2025, "section": "Business",
          "pages": [7], "text": "As of September 27, 2025, the Company had approximately 166,000 employees."}
TABLE = {"chunk_id": "c_table", "chunk_type": "table", "ticker": "AAPL", "fiscal_year": 2025, "section": "MD&A",
         "pages": [25, 26], "text": "Net sales\n(dollar amounts in millions unless noted)\n | 2025 | 2024\n"
                                    "iPhone | 209,586 | 201,183\nTotal net sales | 416,161 | 391,035"}
OLD = {**PEOPLE, "chunk_id": "c_old", "fiscal_year": 2024, "text": "The Company had approximately 164,000 employees."}


class Store:
    vocab = {"revenue": {"label": "Net sales"}, "effective_tax_rate": {"label": "Tax rate", "percent": True}}


class Picker:
    store = Store()

    def __init__(self, facts):
        self.facts = facts

    def pick(self, question, ticker, years):
        return [f for f in self.facts if f["fiscal_year"] in years]


class Search:
    chunks = [PEOPLE, TABLE, OLD]

    def search(self, question, ticker, years, k):
        return [c for c in self.chunks if c["fiscal_year"] in years][:k]


def run(*replies, facts=(REV25, REV24), years=(2025,), question="What were net sales?"):
    """Ask with a scripted model. Returns the result and the messages of every call."""
    calls, script = [], list(replies)

    def generate(messages):
        calls.append(messages)
        return Answer.model_validate(script.pop(0))
    return Answerer(Picker(list(facts)), Search(), generate).ask(question, "AAPL", list(years)), calls


def claims(*items):
    return {"claims": [{"text": t, "numbers": n, "chunk_ids": c} for t, n, c in items]}


GOOD = ("Net sales were $416,161 million in fiscal 2025.", [{"value": 416161e6, "fact_id": "f25"}], [])
WRONG = ("Net sales were $418 billion in fiscal 2025.", [{"value": 418e9, "fact_id": "f25"}], [])
STAFF = ("Apple had about 166,000 employees.",
         [{"value": 166000, "chunk_id": "c_people", "quote": "approximately 166,000 employees"}], ["c_people"])


def test_a_good_answer_takes_one_call():
    r, calls = run(claims(GOOD))
    assert r["status"] == "answered" and len(calls) == 1 and not r["log"]["regenerated"]
    assert render(r) == "Net sales were $416,161 million in fiscal 2025. [from XBRL: FY2025 10-K, p. 32]"


def test_the_model_sees_the_facts_the_evidence_and_the_scope():
    _, calls = run(claims(GOOD))
    sent = json.loads(calls[0][1]["content"])
    assert sent["fiscal_years"] == [2025] and [f["fact_id"] for f in sent["facts"]] == ["f25"]
    assert [c["chunk_id"] for c in sent["evidence"]] == ["c_people", "c_table"]        # nothing from 2024


def test_a_text_number_is_labelled_with_its_page():
    r, _ = run(claims(STAFF), facts=())
    assert render(r) == "Apple had about 166,000 employees. [from filing text: FY2025 10-K, p. 7]"
    assert r["log"]["text_numbers"] == 1 and r["log"]["text_numbers_from_tables"] == 0


def test_a_bad_number_is_sent_back_once_and_fixed():
    r, calls = run(claims(WRONG), claims(GOOD))
    assert r["status"] == "answered" and r["log"]["regenerated"] and len(calls) == 2
    assert calls[1][:2] == calls[0] and calls[1][2]["role"] == "assistant"
    assert "418" in calls[1][3]["content"] and "does not match fact f25" in calls[1][3]["content"]


def test_a_claim_that_still_fails_is_dropped():
    r, calls = run(claims(STAFF, WRONG), claims(STAFF, WRONG))
    assert r["status"] == "partially abstained" and len(calls) == 2
    assert "418" not in render(r) and "166,000" in render(r) and len(r["log"]["dropped"]) == 1


def test_nothing_left_means_not_disclosed():
    r, _ = run(claims(WRONG), claims(WRONG))
    assert r["status"] == "not disclosed" and r["claims"] == []
    assert render(r).startswith("Not disclosed.") and "418" not in render(r)


def test_a_worse_second_try_keeps_the_claims_that_had_passed():
    r, _ = run(claims(GOOD, WRONG), claims())
    assert r["status"] == "partially abstained" and "$416,161 million" in render(r)


def test_abstaining_takes_one_call_and_keeps_the_reason():
    r, calls = run({"abstained": True, "abstain_reason": "Not disclosed: the filing gives no forecast."})
    assert len(calls) == 1 and render(r) == "Not disclosed: the filing gives no forecast."


def test_an_unchecked_number_cannot_hide_in_the_reason():
    r, _ = run({"abstained": True, "abstain_reason": "Not disclosed, but it is likely $430 billion."})
    assert "430" not in render(r) and render(r).startswith("Not disclosed.")


def test_abstained_wins_over_claims():
    r, _ = run({"abstained": True, "abstain_reason": "Not disclosed.", **claims(GOOD)})
    assert r["status"] == "not disclosed"


def test_two_years_need_two_sources():
    both = ("Net sales were $391,035 million in fiscal 2024 and $416,161 million in fiscal 2025.",
            [{"value": 391035e6, "fact_id": "f24"}, {"value": 416161e6, "fact_id": "f25"}], [])
    r, _ = run(claims(both), years=(2024, 2025))
    assert r["claims"][0]["sources"] == ["from XBRL: FY2024 10-K, p. 32", "from XBRL: FY2025 10-K, p. 32"]
    one = (both[0], both[1][:1], [])
    assert run(claims(one), claims(one), years=(2024, 2025))[0]["status"] == "not disclosed"


def test_a_calculated_number_is_rejected():
    change = ("Net sales grew 6.4% in fiscal 2025.", [{"value": 6.4, "fact_id": "f25"}], [])
    assert run(claims(change), claims(change))[0]["status"] == "not disclosed"


def test_a_fact_from_another_year_is_rejected():
    c = ("Net sales were $391,035 million in fiscal 2025.", [{"value": 391035e6, "fact_id": "f24"}], [])
    r, calls = run(claims(c), claims(c), years=(2024, 2025))
    assert r["status"] == "not disclosed" and "is for fiscal 2024" in calls[1][3]["content"]


def test_percent_fact_written_as_a_percent():
    c = ("The effective tax rate was 15.6% in 2025.", [{"value": 15.6, "fact_id": "ftax"}], [])
    assert run(claims(c), facts=(TAX,))[0]["status"] == "answered"


ROW = "Total net sales | 416,161 | 391,035"
TAGS = {"metric": "revenue", "fiscal_year": 2025}


def test_same_item_and_value_is_shown_as_xbrl():
    c = (GOOD[0], [{"value": 416161e6, "chunk_id": "c_table", "quote": ROW, **TAGS}], ["c_table"])
    r, _ = run(claims(c))
    assert r["claims"][0]["numbers"][0]["fact_id"] == "f25" and r["log"]["text_numbers"] == 0


def test_same_item_with_another_value_goes_back_to_the_model():
    c = ("Net sales were $391,035 million.", [{"value": 391035e6, "chunk_id": "c_table", "quote": ROW, **TAGS}], [])
    r, calls = run(claims(c), claims(GOOD))
    assert "tagged as the same item as fact f25" in calls[1][3]["content"]
    assert r["claims"][0]["numbers"][0]["fact_id"] == "f25"


def test_another_member_is_not_the_same_item():
    """iPhone and total net sales are both `revenue` 2025: the iPhone number must stay as it is."""
    c = ("iPhone net sales were $209,586 million in 2025.",
         [{"value": 209586e6, "chunk_id": "c_table", "quote": "iPhone | 209,586 | 201,183", "member": "iPhone", **TAGS}], [])
    r, calls = run(claims(c))
    assert r["status"] == "answered" and len(calls) == 1
    assert r["claims"][0]["sources"] == ["from filing text: FY2025 10-K, pp. 25-26"]
    assert r["log"]["text_numbers_from_tables"] == 1 and r["log"]["cannot_tell"] == []


def test_an_untagged_text_number_is_only_logged():
    r, _ = run(claims(STAFF))
    assert r["status"] == "answered" and r["log"]["cannot_tell"] == [166000]


def test_a_claim_without_numbers_needs_a_returned_chunk():
    ok = ("Apple employs people.", [], ["c_people"])
    assert run(claims(ok))[0]["claims"][0]["sources"] == ["FY2025 10-K, p. 7"]
    for ids in ([], ["c_old"]):                                                        # c_old is 2024: out of scope
        bad = ("Apple employs people.", [], ids)
        assert run(claims(bad), claims(bad))[0]["status"] == "not disclosed"


def test_a_restated_fact_is_noted():
    f = fact("f25", "revenue", 2025, 416161e6, "$416,161 million",
             restated={"filing_year": 2026, "printed": "$416,000 million"})
    r, _ = run(claims(GOOD), facts=(f,))
    assert "the fiscal 2026 10-K shows $416,000 million" in render(r)


def test_scope_has_no_default():
    a = Answerer(Picker([]), Search(), lambda m: pytest.fail("the model must not be called"))
    for ticker, years in (("", [2025]), ("AAPL", []), ("AAPL", [2019]), ("MSFT", [2025]), ("AAPL", [2025, 2019])):
        with pytest.raises(UnknownScope):
            a.ask("What were net sales?", ticker, years)


def test_blank_ids_count_as_missing():
    n = Number(value=1, fact_id="", chunk_id="null", quote=" ")
    assert (n.fact_id, n.chunk_id, n.quote) == (None, None, None)


def test_page_lists_are_not_shown_as_ranges():
    assert [pages_text(p) for p in ([], [7], [25, 26], [25, 50], [50, 25, 26])] == \
        ["", ", p. 7", ", pp. 25-26", ", pp. 25, 50", ", pp. 25-26, 50"]
