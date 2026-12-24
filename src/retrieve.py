"""
RAG step 3 - Hybrid search: meaning (Chroma) + keywords (BM25), merged with RRF (Lab 16).

Usage (repo root):
    python -m src.retrieve "How many people does Apple employ?" --ticker AAPL --year 2025
    python -m src.retrieve "..." --ticker AAPL --year 2024 2025 --mode dense

Every search must name a company and at least one fiscal year. The filter is applied on both
sides before the two lists are merged, so another year or company can never slip in.
"""

from __future__ import annotations

import argparse
import re
import sys

import chromadb
from rank_bm25 import BM25Okapi

from src.embed import embed_query, load_chunks
from src.index import INDEX_DIR, collection_name
from src.llm import client as llm

SETTINGS = {"k": 10, "candidates": 50, "rrf_k": 60, **(llm.P.get("retrieval") or {})}
TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[a-z]+")


def tokenize(text: str) -> list[str]:
    """Lowercase words and whole numbers. Punctuation is dropped, so 'revenue?' matches 'revenue'."""
    return TOKEN.findall(text.lower())


def rrf(*rankings: list[str], k: int = 60) -> list[str]:
    """Reciprocal rank fusion: a chunk ranked high in both lists rises to the top."""
    score: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            score[cid] = score.get(cid, 0.0) + 1 / (k + rank)
    return sorted(score, key=score.get, reverse=True)


class Retriever:
    def __init__(self, strategy: str = "block", chunks: list[dict] | None = None, path: str = INDEX_DIR):
        self.chunks = chunks if chunks is not None else load_chunks(strategy)
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.col = chromadb.PersistentClient(path=path).get_collection(collection_name(strategy))
        if self.col.count() != len(self.chunks):
            raise RuntimeError(f"index is out of date; run: python -m src.index --strategy {strategy}")
        tokens = [tokenize(c["embed_text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokens)
        self.words = [set(t) for t in tokens]

    def dense(self, question: str, ticker: str, years: list[int], n: int) -> list[str]:
        where = {"$and": [{"ticker": ticker}, {"fiscal_year": {"$in": years}}]}
        res = self.col.query(query_embeddings=[[float(x) for x in embed_query(question)]],
                             n_results=n, where=where)
        return res["ids"][0]

    def lexical(self, question: str, ticker: str, years: list[int], n: int) -> list[str]:
        q = tokenize(question)
        # Keep chunks that share a word with the question. "score > 0" would be wrong here: BM25
        # gives a word found in half of all chunks a score of exactly 0.
        hits = [(s, c["chunk_id"]) for s, c, w in zip(self.bm25.get_scores(q), self.chunks, self.words)
                if w.intersection(q) and c["ticker"] == ticker and c["fiscal_year"] in years]
        return [cid for _, cid in sorted(hits, key=lambda h: -h[0])[:n]]

    def search(self, question: str, ticker: str, years: list[int], mode: str = "hybrid",
               k: int | None = None) -> list[dict]:
        if not ticker or not years:
            raise ValueError("a search needs a ticker and at least one fiscal year")
        k = k or SETTINGS["k"]
        n = max(k, SETTINGS["candidates"])
        if mode == "dense":
            ids = self.dense(question, ticker, years, n)
        elif mode == "bm25":
            ids = self.lexical(question, ticker, years, n)
        elif mode == "hybrid":
            ids = rrf(self.dense(question, ticker, years, n),
                      self.lexical(question, ticker, years, n), k=SETTINGS["rrf_k"])
        else:
            raise ValueError(f"unknown mode {mode!r}")
        return [self.by_id[i] for i in ids[:k]]


def main() -> None:
    ap = argparse.ArgumentParser(description="Search the filings")
    ap.add_argument("question")
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--year", type=int, nargs="+", required=True)
    ap.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    ap.add_argument("--strategy", choices=["block", "recursive"], default="block")
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    for i, c in enumerate(Retriever(a.strategy).search(a.question, a.ticker, a.year, a.mode, a.k), 1):
        print(f"\n{i}. {c['chunk_id']} | {c['chunk_type']} | {c['section']} | pages {c['pages']}")
        print("   " + " ".join(c["text"].split())[:300])


if __name__ == "__main__":
    main()
