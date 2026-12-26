"""Tests for src/qa/pick_facts.py. Most use a small fake fact store, so no data is needed."""
from pathlib import Path

import pytest

from src.qa.pick_facts import FactPicker, stem, words

VOCAB = {"revenue": {"label": "Net sales"}, "net_income": {"label": "Net income"},
         "operating_income": {"label": "Operating income"}, "inventories": {"label": "Inventories"},
         "commercial_paper": {"label": "Commercial paper"}, "rd_expense": {"label": "Research and development expense"},
         "eps_diluted": {"label": "Diluted earnings per share"}, "eps_basic": {"label": "Basic earnings per share"}}
MEMBERS = {"revenue": ["China", "Greater China", "Europe", "iPad", "Wearables, Home and Accessories"],
           "commercial_paper": ["Commercial Paper"]}


class FakeStore:
    vocab = VOCAB

    def members(self, metric, ticker, year):
        return MEMBERS.get(metric, [])

    def lookup(self, metric, ticker, year, member=None):
        return {"fact_id": f"{metric}-{year}-{member}", "metric": metric, "fiscal_year": year, "member": member}


def keys(facts):
    return [(f["metric"], f["fiscal_year"], f["member"]) for f in facts]


@pytest.mark.parametrize("a,b", [("sales", "sale"), ("inventories", "inventory"), ("repurchased", "repurchase"),
                                 ("earnings", "earning"), ("expenses", "expense"), ("liabilities", "liability")])
def test_stem_joins_end_forms(a, b):
    assert stem(a) == stem(b)


def test_words_drop_common_words_and_numbers():
    assert words("What were Apple's net sales in fiscal 2025?") == {"net", "sal"}


def test_scope_is_required():
    p = FactPicker(FakeStore(), min_score=0, max_metrics=1)
    with pytest.raises(ValueError):
        p.pick("Net sales?", "", [2025])
    with pytest.raises(ValueError):
        p.pick("Net sales?", "AAPL", [])


def test_nothing_above_min_score_returns_no_facts():
    p = FactPicker(FakeStore(), min_score=1e9, max_metrics=1)
    assert p.pick("What were net sales in Europe?", "AAPL", [2025]) == []
    assert FactPicker(FakeStore(), min_score=0).pick("Who audits Apple?", "AAPL", [2025]) == []


def test_best_metric_with_the_named_member():
    p = FactPicker(FakeStore(), min_score=0, max_metrics=1)
    assert keys(p.pick("What were net sales in Europe in fiscal 2025?", "AAPL", [2025])) == [("revenue", 2025, "Europe")]
    assert keys(p.pick("What were iPad net sales?", "AAPL", [2025])) == [("revenue", 2025, "iPad")]
    assert keys(p.pick("Net sales of Wearables, Home and Accessories?", "AAPL", [2025])) == \
        [("revenue", 2025, "Wearables, Home and Accessories")]


def test_longest_member_name_wins():
    p = FactPicker(FakeStore(), min_score=0, max_metrics=1)
    assert keys(p.pick("What were net sales in Greater China?", "AAPL", [2025])) == [("revenue", 2025, "Greater China")]


def test_member_that_repeats_the_metric_name_is_ignored():
    p = FactPicker(FakeStore(), min_score=0, max_metrics=1)
    assert keys(p.pick("How much commercial paper was outstanding?", "AAPL", [2025])) == [("commercial_paper", 2025, None)]


def test_one_metric_over_every_year_in_scope():
    p = FactPicker(FakeStore(), min_score=0, max_metrics=1)
    assert keys(p.pick("How did net income change?", "AAPL", [2024, 2025])) == \
        [("net_income", 2024, None), ("net_income", 2025, None)]


def test_max_metrics_limits_the_metrics():
    q = "What were diluted earnings per share?"
    assert [k[0] for k in keys(FactPicker(FakeStore(), min_score=0, max_metrics=1).pick(q, "AAPL", [2025]))] == ["eps_diluted"]
    assert len(FactPicker(FakeStore(), min_score=0, max_metrics=2).pick(q, "AAPL", [2025])) == 2


def test_rare_words_count_more():
    p = FactPicker(FakeStore(), min_score=0)
    s = dict((m, v) for v, m in p.scores("net income and net sales"))
    assert s["net_income"] > 0 and s["revenue"] > 0
    assert p.idf["inventory"] > p.idf["net"]


@pytest.mark.skipif(not Path("data/facts/facts.duckdb").exists() or not Path("data/eval/fact_labels.csv").exists(),
                    reason="needs the fact table and the labels")
def test_real_picker_keeps_its_measured_results():
    """Measured in reports/fact_picker.md: tune 11/13 with 5 wrong picks, test 13/16 with 0."""
    from src.facts import FactStore
    from src.qa.evaluate_picker import load, score
    p = FactPicker(FactStore(), min_score=6.8099, max_metrics=1)
    rows = load()
    tune, test = (score([r for r in rows if r["half"] == h], p) for h in ("tune", "test"))
    assert (tune["hit"], tune["wrong"]) == (11, 5)
    assert (test["hit"], test["wrong"]) == (13, 0)
