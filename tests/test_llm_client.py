"""Tests for the Gemini branch of src/llm/client.py.

The real instructor and google-genai libraries talk to a fake Gemini server on this machine, so no
key, no network and no cost.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import pytest
from pydantic import BaseModel

pytest.importorskip("instructor")
pytest.importorskip("google.genai")

from src.llm import client as llm  # noqa: E402

MODEL = "gemini-3.6-flash"
MSG = [{"role": "system", "content": "Be exact."}, {"role": "user", "content": "Net sales?"}]


class Out(BaseModel):
    text: str
    value: Optional[float] = None


@pytest.fixture
def gemini(monkeypatch, tmp_path):
    """A fake server. Put status codes in .plan to make it fail; .seen holds the requests."""
    class Handler(BaseHTTPRequestHandler):
        release = threading.Event()
        plan, seen, reply = [], [], {"text": "Net sales \u2014 it\u2019s \u2212$5", "value": 5.0}

        def log_message(self, *a):
            pass

        def do_POST(self):
            Handler.seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            code = Handler.plan.pop(0) if Handler.plan else 200
            if code == "hang":                              # never answer within the time limit
                Handler.release.wait(5)
                return
            body = {"error": {"code": code, "message": "no", "status": "X"}} if code != 200 else {
                "candidates": [{"content": {"role": "model", "parts": [{"text": json.dumps(Handler.reply)}]},
                                "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 20, "thoughtsTokenCount": 80}}
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    sleeps = []
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("GOOGLE_API_KEY", "fake")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(llm, "PROVIDER", "google")
    monkeypatch.setattr(llm, "MODE", "record")
    monkeypatch.setattr(llm, "CACHE", tmp_path)
    monkeypatch.setattr(llm, "LEDGER", str(tmp_path / "logs" / "ledger.jsonl"))
    monkeypatch.setattr(llm, "PRICES", {MODEL: [1.5, 7.5]})
    monkeypatch.setitem(llm.P["llm"], "min_seconds_between_calls", 7)
    monkeypatch.setitem(llm.P["llm"], "busy_wait_seconds", [30, 60])
    monkeypatch.setitem(llm.P["llm"], "max_tokens", 8192)
    monkeypatch.setitem(llm.P["llm"], "request_timeout_seconds", 10)
    monkeypatch.setitem(llm.P["llm"], "thinking_level", "low")
    monkeypatch.setattr(llm, "INSTR", llm._LazyInstructor())
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    Handler.server_obj, Handler.sleeps = server, sleeps
    yield Handler
    Handler.release.set()
    server.shutdown()
    server.server_close()


def rows():
    with open(llm.LEDGER) as fh:
        return [json.loads(line) for line in fh]


def test_call_is_parsed_and_thinking_tokens_are_billed_as_output(gemini):
    out = llm.structured(Out, MSG, MODEL, stage="t")
    assert out.value == 5.0
    assert rows() == [{"model": MODEL, "in": 1000, "out": 100, "usd": 0.00225, "stage": "t"}]
    path, body = gemini.seen[0]
    assert MODEL in path
    assert body["generationConfig"]["maxOutputTokens"] == 8192
    assert body["generationConfig"]["responseMimeType"] == "application/json"


def test_second_call_and_replay_use_the_cache(gemini, monkeypatch):
    first = llm.structured(Out, MSG, MODEL).model_dump()     # the live object also carries the raw reply
    assert llm.structured(Out, MSG, MODEL).model_dump() == first     # special characters survive the file
    monkeypatch.setattr(llm, "MODE", "replay")
    monkeypatch.delenv("GOOGLE_API_KEY")
    gemini.server_obj.shutdown()
    assert llm.structured(Out, MSG, MODEL).model_dump() == first
    assert len(gemini.seen) == 1 and len(rows()) == 1
    with pytest.raises(RuntimeError, match="cache miss"):
        llm.structured(Out, MSG + [{"role": "user", "content": "new"}], MODEL)


def test_thinking_level_is_sent_and_changes_the_cache_key(gemini, monkeypatch):
    llm.structured(Out, MSG, MODEL)
    monkeypatch.setitem(llm.P["llm"], "thinking_level", "high")
    llm.structured(Out, MSG, MODEL)
    sent = [body["generationConfig"]["thinkingConfig"]["thinking_level"].lower() for _, body in gemini.seen]
    assert sent == ["low", "high"]


def test_calls_are_paced(gemini):
    llm.structured(Out, MSG, MODEL)
    assert gemini.sleeps == []
    llm.structured(Out, MSG + [{"role": "user", "content": "two"}], MODEL)
    assert len(gemini.sleeps) == 1 and 5 < gemini.sleeps[0] <= 7


@pytest.mark.parametrize("code", [429, 503, 504])
def test_busy_server_is_retried_after_a_wait(gemini, code):
    gemini.plan[:] = [code]
    assert llm.structured(Out, MSG, MODEL).value == 5.0
    assert 30 in gemini.sleeps and 60 not in gemini.sleeps
    assert len(gemini.seen) == 2 and len(rows()) == 1


def test_no_reply_times_out_and_is_retried(gemini, monkeypatch):
    monkeypatch.setitem(llm.P["llm"], "request_timeout_seconds", 1)
    gemini.plan[:] = ["hang"]
    assert llm.structured(Out, MSG, MODEL).value == 5.0
    assert 30 in gemini.sleeps and len(gemini.seen) == 2 and len(rows()) == 1


def test_no_reply_at_all_gives_up(gemini, monkeypatch):
    monkeypatch.setitem(llm.P["llm"], "request_timeout_seconds", 1)
    gemini.plan[:] = ["hang"] * 10
    with pytest.raises(Exception) as err:
        llm.structured(Out, MSG, MODEL)
    assert llm._busy(err.value) == "timeout" and len(gemini.seen) == 3


def test_gives_up_after_the_waits(gemini):
    gemini.plan[:] = [429] * 10
    with pytest.raises(Exception):
        llm.structured(Out, MSG, MODEL)
    assert len(gemini.seen) == 3 and not list(llm.CACHE.glob("*.json"))


def test_other_errors_are_not_retried(gemini):
    gemini.plan[:] = [400] * 3
    with pytest.raises(Exception):
        llm.structured(Out, MSG, MODEL)
    assert len(gemini.seen) == 1


def test_missing_key_says_what_to_do(gemini, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY")
    with pytest.raises(RuntimeError, match="set GOOGLE_API_KEY"):
        llm.structured(Out, MSG, MODEL)


def test_budget_cap_stops_the_call(gemini, monkeypatch):
    monkeypatch.setattr(llm, "CAP", 0.001)
    with pytest.raises(llm.BudgetExceeded):
        llm.structured(Out, MSG, MODEL)
    assert gemini.seen == []


def test_the_answer_schema_and_a_regeneration_reach_gemini(gemini, monkeypatch):
    """The real schema and the two-turn regenerate message go through the real libraries."""
    from src.qa import prompts
    from src.qa.schemas import Answer
    good = {"claims": [{"text": "Net sales were $5 million.", "chunk_ids": [],
                        "numbers": [{"value": 5e6, "fact_id": "f1", "chunk_id": None}]}], "abstained": False}
    monkeypatch.setattr(gemini, "reply", good)
    first = prompts.answer_messages("Net sales?", "AAPL", [2025], [], [])
    out = llm.structured(Answer, prompts.regenerate_messages(first, "{}", [{"text": "x", "problems": ["y"]}]), MODEL)
    assert out.claims[0].numbers[0].fact_id == "f1"
    body = gemini.seen[0][1]
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert "10-K" in json.dumps(body["systemInstruction"])
    assert "anyOf" not in json.dumps(body["generationConfig"]["responseSchema"])     # Gemini has no unions
