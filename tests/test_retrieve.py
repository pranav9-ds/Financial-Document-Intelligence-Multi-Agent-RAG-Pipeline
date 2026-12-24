"""Tests for hybrid search on a tiny index with made-up vectors (no model download needed)."""
import numpy as np
import pytest

pytest.importorskip("chromadb")
pytest.importorskip("rank_bm25")

from src import retrieve
from src.index import build
from src.retrieve import Retriever, rrf, tokenize


def chunk(i, text, year=2025, ticker="AAPL"):
    return {"chunk_id": f"c{i}", "ticker": ticker, "fiscal_year": year, "form": "10-K", "doc_id": f"d{year}",
            "section": None, "page": i, "pages": [i], "chunk_type": "text", "text": text, "embed_text": text}


CHUNKS = [chunk(1, "Greater China net sales decreased"), chunk(2, "The Company had many employees"),
          chunk(3, "Greater China net sales decreased", year=2024),
          chunk(4, "Greater China net sales decreased", ticker="MSFT"),
          chunk(5, "Legal proceedings and claims"), chunk(6, "Research and development expense")]
VECTORS = np.eye(6, 8, dtype=np.float32)


@pytest.fixture
def r(tmp_path, monkeypatch):
    build(CHUNKS, VECTORS, "block", str(tmp_path))
    monkeypatch.setattr(retrieve, "embed_query", lambda q: np.ones(8, dtype=np.float32) / 8 ** 0.5)
    return Retriever("block", CHUNKS, str(tmp_path))


@pytest.mark.parametrize("mode", ["hybrid", "dense", "bm25"])
def test_never_returns_another_year_or_company(r, mode):
    hits = r.search("Greater China net sales", "AAPL", [2025], mode, k=10)
    assert hits and all(h["ticker"] == "AAPL" and h["fiscal_year"] == 2025 for h in hits)


def test_two_years_can_be_searched_together(r):
    ids = [h["chunk_id"] for h in r.search("Greater China net sales", "AAPL", [2024, 2025], "bm25")]
    assert set(ids) == {"c1", "c3"}


def test_company_and_year_are_required(r):
    with pytest.raises(ValueError):
        r.search("net sales", "", [2025])
    with pytest.raises(ValueError):
        r.search("net sales", "AAPL", [])


def test_rrf_matches_the_handout_example():
    assert rrf(["a", "b", "c"], ["c", "a", "d"]) == ["a", "c", "b", "d"]


def test_tokenizer_keeps_numbers_whole():
    assert tokenize("Total revenue? $416,161") == ["total", "revenue", "416,161"]
