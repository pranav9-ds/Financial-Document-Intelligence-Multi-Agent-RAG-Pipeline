"""
RAG step 6d - The question-answering service (Lab 18).

    uvicorn app.qa.main:app --port 8001        then open http://localhost:8001/docs

    POST /answer            question, ticker and years, all required
    GET  /facts/{fact_id}   the record behind a number "from XBRL"
    GET  /health            mode, model and which filings can be asked about

From the professor (services/qa/app.py): these routes, a scope with no default, 400 for an unknown
scope, 404 for an unknown fact, and the mode in /health.
Changed: the scope is a ticker plus fiscal years; /answer runs the real pipeline (src/qa/answer.py);
questions are answered one at a time, because the fact table connection, the Gemini pacing and the
budget check are shared; model problems give 503 instead of a crash. No /calc: nothing is calculated.
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.llm import client as llm
from src.qa.answer import Answerer, UnknownScope, load, render

log = logging.getLogger("lantern.qa")
lock = threading.Lock()


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["What were net sales in Europe in fiscal 2025?"])
    ticker: str = Field(examples=["AAPL"])                       # required, no default
    years: list[int] = Field(min_length=1, max_length=5, examples=[[2025]])


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "answerer", None) is None:
        app.state.answerer = load()                              # facts, index and search model, once
    yield


app = FastAPI(title="Filing Q&A", description="Answers from 10-K filings; every number is checked.", lifespan=lifespan)


@app.post("/answer")
def answer(req: Ask) -> dict:
    answerer: Answerer = app.state.answerer
    try:
        with lock:
            r = answerer.ask(req.question, req.ticker.strip().upper(), req.years)
    except UnknownScope as e:
        raise HTTPException(400, str(e))
    except llm.BudgetExceeded as e:
        raise HTTPException(503, f"budget reached: {e}")
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        log.exception("answer failed")
        if llm.MODE == "replay" and "cache miss" in str(e):
            raise HTTPException(503, "this question has no saved answer, and replay mode cannot ask the model")
        raise HTTPException(503, "the model did not give an answer; try again later")
    return {"answer": render(r), **r}


@app.get("/facts/{fact_id}")
def fact(fact_id: str) -> dict:
    with lock:
        f = app.state.answerer.picker.store.get(fact_id)
    if f is None:
        raise HTTPException(404, "unknown fact")
    return f


@app.get("/health")
def health() -> dict:
    scopes = sorted(app.state.answerer.scopes)
    return {"ok": True, "llm_mode": llm.MODE, "model": llm.P["llm"]["models"]["large"],
            "filings": [{"ticker": t, "fiscal_year": y} for t, y in scopes]}
