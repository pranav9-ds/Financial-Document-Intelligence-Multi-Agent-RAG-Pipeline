"""
RAG step 3 - Put the chunks and their embeddings into a Chroma vector store (Lab 16).

Usage (repo root):
    python -m src.index                          # our block-aware chunks
    python -m src.index --strategy recursive     # the baseline chunks

Input:   data/chunks/{strategy}/*.jsonl and the embedding cache
Output:  data/index/      one Chroma collection per strategy

Safe to rerun: the old collection is dropped through the client, never by deleting the folder.
"""

from __future__ import annotations

import argparse

import chromadb

from src.embed import embed_texts, load_chunks

INDEX_DIR = "data/index"


def collection_name(strategy: str) -> str:
    return f"chunks_{strategy}"


def build(chunks: list[dict], vectors, strategy: str, path: str = INDEX_DIR):
    client = chromadb.PersistentClient(path=path)
    name = collection_name(strategy)
    try:
        client.delete_collection(name)
    except Exception:
        pass                                    # first run: nothing to delete
    col = client.create_collection(name, configuration={"hnsw": {"space": "cosine"}})
    for i in range(0, len(chunks), 500):
        part = chunks[i:i + 500]
        col.add(
            ids=[c["chunk_id"] for c in part],
            embeddings=[list(map(float, v)) for v in vectors[i:i + 500]],
            documents=[c["text"] for c in part],
            metadatas=[{"ticker": c["ticker"], "fiscal_year": c["fiscal_year"], "form": c["form"],
                        "doc_id": c["doc_id"], "section": c["section"] or "", "page": c["page"],
                        "chunk_type": c["chunk_type"]} for c in part],
        )
    return col


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the vector index")
    ap.add_argument("--strategy", choices=["block", "recursive"], default="block")
    a = ap.parse_args()
    chunks = load_chunks(a.strategy)
    col = build(chunks, embed_texts([c["embed_text"] for c in chunks]), a.strategy)
    print(f"[INFO] {a.strategy}: {col.count()} chunks indexed in {INDEX_DIR}")


if __name__ == "__main__":
    main()
