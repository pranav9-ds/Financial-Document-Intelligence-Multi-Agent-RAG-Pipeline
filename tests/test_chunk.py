"""Tests for src/chunk.py on small hand-made records (no data download needed)."""
import re

import pytest

from src.chunk import chunk_records, est_tokens, recursive_chunks

CFG = {"max_tokens": 60, "min_tokens": 10}


def rec(i, text, kind="Text", section="Item 7", page=25, table=None):
    return {"doc_id": "d1", "company": "Apple Inc.", "ticker": "AAPL", "form": "10-K",
            "fiscal_year": 2025, "fiscal_period": "FY", "page": page, "section": section,
            "block_id": f"p{page:04d}_b{i:03d}", "block_type": kind, "bbox": [0, i, 10, i + 1],
            "text": text, "table": table, "source_path": "x.pdf"}


def sales_table(n_rows):
    rows = [["", "2025", "2024"]] + [[f"Region {i}", f"{i}11,032", f"{i}01,328"] for i in range(n_rows)]
    return {"raw_cells": rows, "row_kinds": ["header"] + ["money"] * n_rows, "scale": {"money": 1e6}}


def test_table_is_never_mixed_with_text():
    chunks = chunk_records([rec(1, "Before."), rec(2, "junk", "Table", table=sales_table(2)), rec(3, "After.")], CFG)
    assert [c["chunk_type"] for c in chunks] == ["text", "table", "text"]


def test_split_table_repeats_header_and_keeps_every_row():
    chunks = chunk_records([rec(1, "Net sales", "Title"), rec(2, "", "Table", table=sales_table(9))], CFG)
    parts = [c for c in chunks if c["chunk_type"] == "table"]
    assert len(parts) > 1
    assert all("2025 | 2024" in c["text"] and "Net sales" in c["text"] and "millions" in c["text"] for c in parts)
    joined = "\n".join(c["text"] for c in parts)
    assert all(joined.count(f"Region {i} |") == 1 for i in range(9))


def test_sections_are_not_mixed_and_bad_names_are_cleaned():
    chunks = chunk_records([rec(1, "Cover text", section="Non-accelerated filer"),
                            rec(2, "Risk text", section="Item 1A"), rec(3, "Sales text")], CFG)
    assert [c["section"] for c in chunks] == ["Cover", "Item 1A", "Item 7"]


def test_table_without_data_is_kept_as_text():
    chunks = chunk_records([rec(1, "Indicate by check mark", "Table")], CFG)
    assert chunks[0]["chunk_type"] == "text"


def test_long_block_is_split_without_losing_words():
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    chunks = chunk_records([rec(1, text)], CFG)
    assert len(chunks) > 1 and " ".join(c["text"] for c in chunks).split() == text.split()
    assert all(est_tokens(c["text"]) <= CFG["max_tokens"] for c in chunks)


def test_sources_footer_and_unique_ids():
    chunks = chunk_records([rec(1, "First."), rec(2, "Apple Inc. | 2025 Form 10-K | 25"), rec(3, "Second.", page=26)],
                           CFG, footer=re.compile(r"Form 10-K \| \d+$"))
    assert len(chunks) == 1 and chunks[0]["pages"] == [25, 26]
    assert [s["block_id"] for s in chunks[0]["sources"]] == ["p0025_b001", "p0026_b003"]
    assert "Form 10-K |" not in chunks[0]["text"]
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)


def test_recursive_baseline_keeps_the_page():
    pytest.importorskip("langchain_text_splitters")
    cfg = {"recursive_chars": 100, "recursive_overlap": 10}
    chunks = recursive_chunks(rec(1, "x"), [(1, "word " * 60), (2, "Net sales rose.")], cfg)
    assert len(chunks) > 2 and chunks[-1]["page"] == 2 and chunks[-1]["text"] == "Net sales rose."
    assert all(len(c["text"]) <= 100 for c in chunks)
