"""Tests for the full run (src/qa/run_questions.py) with a stand-in for the answer loop."""
import json

import pytest

from src.qa import run_questions as rq

QS = [{"qid": f"q{i}", "category": c, "question": f"Q{i} a|b?", "answer": "exp", "ticker": "AAPL", "years": [2025]}
      for i, c in enumerate(["numeric_lookup", "table_lookup", "not_in_filing", "numeric_lookup", "definition", "definition"])]


def record(status="answered", numbers=(), regenerated=False, dropped=0, tables=0):
    claims = [] if status == "not disclosed" else [{"text": "T.", "numbers": list(numbers), "chunk_ids": [], "sources": ["s"]}]
    return {"question": "Q", "ticker": "AAPL", "years": [2025], "status": status, "claims": claims, "reason": "Not disclosed.",
            "notes": [], "log": {"regenerated": regenerated, "dropped": [1] * dropped, "text_numbers_from_tables": tables,
                                 "cannot_tell": []}}


class Fake:
    """Answers from a list; every real call adds one ledger row, a second ask of the same question is saved."""
    def __init__(self, plan):
        self.plan, self.saved = plan, {}

    def ask(self, question, ticker, years):
        r = self.plan[question]
        if isinstance(r, Exception):
            raise r
        if question not in self.saved:
            with open(rq.llm.LEDGER, "a") as fh:
                fh.write(json.dumps({"in": 100, "out": 10, "usd": 0.01}) + "\n")
        return self.saved.setdefault(question, {**r, "question": question})


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(rq.llm, "LEDGER", str(tmp_path / "ledger.jsonl"))
    return str(tmp_path / "run.jsonl")


XBRL, TEXT = {"fact_id": "f"}, {"chunk_id": "c", "table": True}


def plan(**change):
    p = {q["question"]: record() for q in QS}
    p[QS[0]["question"]] = record(numbers=[XBRL, XBRL], regenerated=True)
    p[QS[1]["question"]] = record("partially abstained", numbers=[TEXT], regenerated=True, dropped=2, tables=1)
    p[QS[2]["question"]] = p[QS[3]["question"]] = record("not disclosed")
    return {**p, **{QS[int(k[1:])]["question"]: v for k, v in change.items()}}


def test_counts(out, tmp_path):
    records, finished = rq.run(QS, Fake(plan()), out)
    s = rq.summary(records)
    assert finished and s["status"] == {"answered": 3, "partially abstained": 1, "not disclosed": 2}
    assert s["outside_abstained"] == ["q2"] and s["inside_abstained"] == ["q3"] and s["inside"] == 5
    assert s["regenerated"] == ["q0", "q1"] and s["fixed"] == ["q0"] and s["dropped_claims"] == 2
    assert (s["from_xbrl"], s["from_text"], s["table_answers"]) == (2, 1, ["q1"])
    assert s["calls"] == 6 and s["usd"] == pytest.approx(0.06)
    rq.write_report(records, 71, str(tmp_path / "r.md"))
    text = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "6 of 71 questions" in text and "Q0 a\\|b?" in text


def test_a_second_run_reuses_replies_and_keeps_the_cost(out):
    fake = Fake(plan())
    rq.run(QS, fake, out)
    records, _ = rq.run(QS, fake, out)
    assert rq.summary(records)["calls"] == 6 and len(rq.read_jsonl(rq.llm.LEDGER)) == 6


def test_a_failed_question_is_saved_and_asked_again(out):
    fake = Fake(plan(q1=RuntimeError("503")))
    records, finished = rq.run(QS, fake, out)
    assert not finished and len(records) == 6 and records[1]["status"] == "failed"
    fake.plan = plan()
    records, finished = rq.run(QS, fake, out)
    assert finished and rq.summary(records)["calls"] == 6


def test_stops_after_three_failures_and_keeps_earlier_records(out):
    fake = Fake(plan())
    rq.run(QS, fake, out)
    fake.plan = {q["question"]: RuntimeError("429 limit") for q in QS}
    records, finished = rq.run(QS, fake, out)
    assert not finished and len(records) == 3
    assert len(rq.read_jsonl(out)) == 6                      # nothing lost from the file


def test_a_new_setup_starts_the_cost_again(out, monkeypatch):
    rq.run(QS, Fake(plan()), out)
    monkeypatch.setattr(rq.prompts, "ANSWER_RULES", "new rules")
    records, _ = rq.run(QS, Fake(plan()), out)
    assert rq.summary(records)["calls"] == 6
