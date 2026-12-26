"""Tests for the service (app/qa/main.py). A scripted model and a small fact table; no key needed."""
import threading
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app.qa import main as service  # noqa: E402
from src.facts import FactStore, build, make_rows  # noqa: E402
from src.qa.answer import Answerer  # noqa: E402
from src.qa.pick_facts import FactPicker  # noqa: E402
from src.qa.schemas import Answer  # noqa: E402

VOCAB = {"revenue": {"label": "Net sales", "concept": "us-gaap:Rev"}}
CHUNK = {"chunk_id": "c1", "chunk_type": "text", "ticker": "AAPL", "fiscal_year": 2025, "section": "s", "pages": [7],
         "text": "Apple sells phones."}
ASK = {"question": "What were net sales in fiscal 2025?", "ticker": "AAPL", "years": [2025]}


class Search:
    chunks = [CHUNK]

    def search(self, question, ticker, years, k):
        return [CHUNK]


@pytest.fixture
def api(tmp_path, monkeypatch):
    raw = [{"stem": "A25", "concept": "us-gaap:Rev", "value": "416161000000", "unit": "usd", "decimals": "-6",
            "start": "2024-09-29", "end": "2025-09-27", "dims": "{}"}]
    db = str(tmp_path / "f.duckdb")
    build(make_rows(raw, {"A25": {"ticker": "AAPL", "doc_id": "d", "fiscal_year": 2025}}, VOCAB, {}), db)
    store = FactStore(db, VOCAB)
    fid = store.lookup("revenue", "AAPL", 2025)["fact_id"]

    def generate(messages):
        return Answer.model_validate({"claims": [{"text": "Net sales were $416,161 million in fiscal 2025.",
                                                  "numbers": [{"value": 416161e6, "fact_id": fid}]}]})
    answerer = Answerer(FactPicker(store, min_score=0, max_metrics=1), Search(), generate)
    monkeypatch.setattr(service.app.state, "answerer", answerer, raising=False)
    with TestClient(service.app, raise_server_exceptions=False) as client:
        client.answerer, client.fact_id = answerer, fid
        yield client


def test_answer_has_the_text_the_status_and_the_sources(api):
    r = api.post("/answer", json=ASK)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "answered" and body["answer"].startswith("Net sales were $416,161 million")
    assert body["claims"][0]["numbers"][0]["source"] == "from XBRL"


def test_the_fact_behind_a_number_can_be_opened(api):
    fid = api.post("/answer", json=ASK).json()["claims"][0]["numbers"][0]["fact_id"]
    f = api.get(f"/facts/{fid}").json()
    assert (f["fact_id"], f["value"], f["period_end"]) == (api.fact_id, 416161e6, "2025-09-27")
    assert f["citation"]["concept"] == "us-gaap:Rev"
    assert api.get("/facts/nope").status_code == 404


@pytest.mark.parametrize("change,code", [
    ({"ticker": None}, 422), ({"years": None}, 422), ({"question": None}, 422),      # missing: no defaults
    ({"years": []}, 422), ({"question": ""}, 422), ({"question": "x" * 501}, 422), ({"question": "     "}, 400),
    ({"ticker": "MSFT"}, 400), ({"years": [2019]}, 400), ({"years": [2025, 2019]}, 400)])
def test_a_missing_or_unknown_scope_is_rejected(api, change, code):
    body = {k: v for k, v in {**ASK, **change}.items() if v is not None}
    assert api.post("/answer", json=body).status_code == code


def test_ticker_case_does_not_matter(api):
    assert api.post("/answer", json={**ASK, "ticker": "aapl"}).status_code == 200


def test_health_shows_the_mode_and_the_filings(api):
    h = api.get("/health").json()
    assert h["ok"] and h["llm_mode"] in ("replay", "record", "live")
    assert h["filings"] == [{"ticker": "AAPL", "fiscal_year": 2025}]


def test_model_problems_are_503_without_details(api, monkeypatch):
    def boom(messages):
        raise RuntimeError("secret detail")
    monkeypatch.setattr(api.answerer, "generate", boom)
    r = api.post("/answer", json=ASK)
    assert r.status_code == 503 and "secret" not in r.text


def test_replay_says_when_there_is_no_saved_answer(api, monkeypatch):
    def miss(messages):
        raise RuntimeError("cache miss abc")
    monkeypatch.setattr(api.answerer, "generate", miss)
    monkeypatch.setattr(service.llm, "MODE", "replay")
    r = api.post("/answer", json=ASK)
    assert r.status_code == 503 and "no saved answer" in r.json()["detail"]


def test_questions_are_answered_one_at_a_time(api, monkeypatch):
    inside, most, original = [], [], api.answerer.generate

    def slow(messages):
        inside.append(1)
        most.append(len(inside))
        time.sleep(0.05)
        inside.pop()
        return original(messages)
    monkeypatch.setattr(api.answerer, "generate", slow)
    codes = []
    threads = [threading.Thread(target=lambda: codes.append(api.post("/answer", json=ASK).status_code)) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert codes == [200] * 4 and max(most) == 1
