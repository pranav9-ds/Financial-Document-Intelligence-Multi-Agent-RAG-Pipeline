"""
RAG step 2 - Embeddings with the open model, saved in a cache (Lab 15).

Usage (repo root):
    python -m src.embed                          # our block-aware chunks
    python -m src.embed --strategy recursive     # the baseline chunks

Input:   data/chunks/{strategy}/*.jsonl
Output:  data/embed_cache/*.npy              one vector per text, keyed by model + text
         reports/embed_{strategy}.json       chunks, dimensions, token check, time

A text is embedded once. Running this again only embeds chunks whose text changed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.llm import client as llm

OPEN_MODEL = llm.P["llm"]["embed"]["open"]
# The model's authors recommend this prefix for short questions (never for the chunks).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_model = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(OPEN_MODEL)
    return _model


def encode(texts: list[str]) -> np.ndarray:
    """Unit-length vectors, so a dot product is the cosine similarity."""
    return get_model().encode(texts, normalize_embeddings=True, batch_size=32)


def embed_texts(texts: list[str]) -> np.ndarray:
    return llm.embed(texts, OPEN_MODEL, compute=encode)


def embed_query(question: str) -> np.ndarray:
    return embed_texts([QUERY_PREFIX + question])[0]


def load_chunks(strategy: str, root: str = "data/chunks") -> list[dict]:
    files = sorted((Path(root) / strategy).glob("*.jsonl"))
    if not files:
        raise SystemExit(f"[ERROR] no chunks; run: python -m src.chunk --strategy {strategy}")
    return [json.loads(l) for f in files for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Embed chunks through the cache")
    ap.add_argument("--strategy", choices=["block", "recursive"], default="block")
    a = ap.parse_args()

    chunks = load_chunks(a.strategy)
    texts = [c["embed_text"] for c in chunks]
    t0 = time.perf_counter()
    vecs = embed_texts(texts)
    seconds = time.perf_counter() - t0
    report = {"model": OPEN_MODEL, "strategy": a.strategy, "chunks": len(chunks),
              "dimensions": int(vecs.shape[1]), "seconds_this_run": round(seconds, 1)}

    if llm.MODE != "replay":                    # real token counts, to be sure nothing is cut off
        m = get_model()
        lens = [len(ids) for ids in m.tokenizer(texts, truncation=False)["input_ids"]]
        too_long = [c["chunk_id"] for c, n in zip(chunks, lens) if n > m.max_seq_length]
        report.update(model_limit=m.max_seq_length, max_tokens=max(lens), too_long=too_long)

    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/embed_{a.strategy}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
