"""Tests for the scoring rules, with values worked out by hand."""
import pytest

from src.evaluate_retrieval import covers, score


def hit(text, page=25, year=2025):
    return {"text": text, "pages": [page], "fiscal_year": year}


def place(words, page=25, year=2025, grade=2):
    return {"fiscal_year": year, "page": page, "must_contain": words, "grade": grade}


def test_needs_the_year_the_page_and_every_word():
    p = place(["Europe", "111,032"])
    assert covers(hit("Europe | 111,032"), p)
    assert not covers(hit("Europe | 101,328"), p)
    assert not covers(hit("Europe | 111,032", page=26), p)
    assert not covers(hit("Europe | 111,032", year=2024), p)


def test_curly_apostrophes_and_line_breaks_do_not_matter():
    assert covers(hit("the Company\u2019s\nnet sales"), place(["company's net sales"]))


def test_scores_by_hand():
    s = score([hit("x"), hit("a"), hit("b", 26)], [place(["a"]), place(["b"], 26)])
    assert s["answered@1"] == 0 and s["answered@5"] == 1
    assert s["recall@5"] == 1 and s["MRR"] == 0.5
    assert s["nDCG@10"] == pytest.approx((2 / 1.58496 + 2 / 2) / (2 + 2 / 1.58496), abs=1e-4)


def test_two_year_question_needs_both_years():
    places = [place(["a"], year=2024), place(["b"], year=2025)]
    assert score([hit("a", year=2024)], places)["answered@5"] == 0
    assert score([hit("a", year=2024), hit("b")], places)["answered@5"] == 1


def test_partial_answer_is_not_an_answer():
    s = score([hit("a")], [place(["a"], grade=1), place(["b"])])
    assert s["answered@5"] == 0 and s["MRR"] == 0 and s["recall@5"] == 0.5


def test_no_results():
    assert set(score([], [place(["a"])]).values()) == {0.0}
