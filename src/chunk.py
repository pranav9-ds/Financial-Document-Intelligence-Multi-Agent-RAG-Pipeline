"""
RAG step 2 - Chunking, two strategies from Lab 15 (CS2 brief, Part 2).

Usage (repo root):
    python -m src.chunk                          # (a) block-aware, our main strategy
    python -m src.chunk --strategy recursive     # (c) recursive characters on raw page text, the baseline

Input:   data/export/{stem}.jsonl           one record per layout block (page, bbox, section, block_type)
         data/parsed/{stem}_p{NNNN}.txt     raw text of each PDF page (baseline only)
Output:  data/chunks/{strategy}/{stem}.jsonl

Block-aware rules (Lab 15's block_chunks, extended for real 10-K tables):
    1. Text blocks of the same section are merged, in reading order, up to a token budget.
    2. A table is never mixed with text. A table over the budget is split by rows, and every
       part repeats the header rows, so no number loses its column.
    3. Every chunk keeps the page, block_id and bbox of each block it was built from (citations).
    4. `text` is what the reader and the LLM see. `embed_text` adds company, year and section on
       top, so a chunk still says what it is about when it is searched on its own.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml

DEFAULTS = {"max_tokens": 350, "min_tokens": 80, "recursive_chars": 1200, "recursive_overlap": 150}
ITEM_SECTION = re.compile(r"^Item \d{1,2}[A-C]?$")
SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")
WORD_OR_NUMBER = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]")
NEVER = re.compile(r"(?!)")
SCALE_NAMES = {1e3: "thousands", 1e6: "millions", 1e9: "billions"}


def est_tokens(text: str) -> int:
    """Rough token count without loading a tokenizer. Digits and punctuation cost more than
    chars/4 suggests, which matters for financial tables."""
    n = 0
    for t in WORD_OR_NUMBER.findall(text):
        if t.isdigit():
            n += (len(t) + 2) // 3
        elif t.isalpha():
            n += 1 + (len(t) - 1) // 8
        else:
            n += 1
    return n


def clean_section(section: str | None, seen_item: bool) -> str:
    """Keep real 10-K sections ('Item 7'); anything else is the cover page or 'Other'."""
    if section and ITEM_SECTION.match(section):
        return section
    return "Other" if seen_item else "Cover"


def split_long(text: str, budget: int) -> list[str]:
    """Split one oversized block at sentence ends (or between words if a sentence is too long)."""
    pieces = []
    for s in SENTENCE_END.split(text):
        if est_tokens(s) <= budget:
            pieces.append(s)
            continue
        cur: list[str] = []
        for w in s.split():
            if cur and est_tokens(" ".join(cur + [w])) > budget:
                pieces.append(" ".join(cur))
                cur = []
            cur.append(w)
        if cur:
            pieces.append(" ".join(cur))
    out, cur_text = [], ""
    for p in pieces:
        joined = f"{cur_text} {p}".strip()
        if cur_text and est_tokens(joined) > budget:
            out.append(cur_text)
            cur_text = p
        else:
            cur_text = joined
    return out + ([cur_text] if cur_text else [])


def row_text(row: list) -> str:
    return " | ".join(" ".join(str(c or "").split()) for c in row)


def table_parts(table: dict, caption: str, budget: int) -> list[str]:
    """Render a table as text; split by rows, repeating caption and header rows in every part."""
    rows = table["raw_cells"]
    kinds = table.get("row_kinds") or []
    n_head = 0
    while n_head < len(rows) - 1 and n_head < len(kinds) and kinds[n_head] == "header":
        n_head += 1
    n_head = n_head or 1
    unit = SCALE_NAMES.get((table.get("scale") or {}).get("money"))
    head = [caption] if caption else []
    if unit:
        head.append(f"(dollar amounts in {unit} unless noted)")
    head += [row_text(r) for r in rows[:n_head]]
    parts, body = [], []
    for r in rows[n_head:]:
        line = row_text(r)
        if body and est_tokens("\n".join(head + body + [line])) > budget:
            parts.append("\n".join(head + body))
            body = []
        body.append(line)
    if body or not parts:
        parts.append("\n".join(head + body))
    return parts


def chunk_records(records: list[dict], cfg: dict, footer: re.Pattern = NEVER,
                  footer_line: re.Pattern = NEVER) -> list[dict]:
    max_t, min_t = cfg["max_tokens"], cfg["min_tokens"]
    chunks: list[dict] = []
    buf: list[tuple[dict, str]] = []
    section, seen_item, caption = "Cover", False, ""

    def emit(kind: str, text: str, blocks: list[dict], part: int = 1, parts: int = 1) -> None:
        r = blocks[0]
        pages = sorted({b["page"] for b in blocks})
        where = f"page {pages[0]}" if len(pages) == 1 else f"pages {pages[0]}-{pages[-1]}"
        title = f"{r['company']} {r['form']} fiscal year {r['fiscal_year']}, {section}, {where}"
        chunks.append({
            "chunk_id": f"{r['ticker']}_{r['form'].replace('-', '')}_FY{r['fiscal_year']}_c{len(chunks) + 1:04d}",
            "chunk_type": kind,
            "doc_id": r["doc_id"], "company": r["company"], "ticker": r["ticker"],
            "form": r["form"], "fiscal_year": r["fiscal_year"], "fiscal_period": r["fiscal_period"],
            "section": section, "page": pages[0], "pages": pages,
            "part": part, "parts": parts,
            "sources": [{"page": b["page"], "block_id": b["block_id"], "bbox": b["bbox"]} for b in blocks],
            "source_path": r["source_path"],
            "tokens_est": est_tokens(f"{title}\n{text}"),
            "text": text, "embed_text": f"{title}\n{text}",
        })

    def flush() -> None:
        if buf:
            emit("text", "\n".join(t for _, t in buf), [b for b, _ in buf])
            buf.clear()

    for r in records:
        raw = (r["text"] or "").strip()
        if r["table"] is None and raw and "\n" not in raw and len(raw) <= 80 and footer.search(raw):
            continue                                        # page footer
        if r["section"] and ITEM_SECTION.match(r["section"]):
            seen_item = True
        sec = clean_section(r["section"], seen_item)
        if sec != section:
            flush()
            section, caption = sec, ""

        if r["table"] and r["table"].get("raw_cells"):
            flush()
            parts = table_parts(r["table"], caption, max_t)
            for i, p in enumerate(parts, 1):
                emit("table", p, [r], i, len(parts))
            continue

        text = "\n".join(l for l in raw.splitlines() if not footer_line.search(l.strip())).strip()
        if not text:
            continue
        size = est_tokens("\n".join(t for _, t in buf)) if buf else 0
        if r["block_type"] == "Title":
            caption = " ".join(text.split())[:200]
            if size >= min_t:                               # a heading starts a new chunk
                flush()
                size = 0
        n = est_tokens(text)
        if n > max_t:
            flush()
            pieces = split_long(text, max_t)
            for i, p in enumerate(pieces, 1):
                emit("text", p, [r], i, len(pieces))
            continue
        if size + n > max_t:
            flush()
        buf.append((r, text))
    flush()
    return chunks


def recursive_chunks(first: dict, pages: list[tuple[int, str]], cfg: dict) -> list[dict]:
    """Baseline: cut raw page text every N characters. No sections, no table handling, no bbox."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=cfg["recursive_chars"],
                                              chunk_overlap=cfg["recursive_overlap"])
    keep = ("doc_id", "company", "ticker", "form", "fiscal_year", "fiscal_period", "source_path")
    out = []
    for page, text in pages:
        for t in splitter.split_text(text):
            out.append({
                "chunk_id": f"{first['ticker']}_{first['form'].replace('-', '')}_FY{first['fiscal_year']}_r{len(out) + 1:04d}",
                "chunk_type": "text", **{k: first[k] for k in keep},
                "section": None, "page": page, "pages": [page], "part": 1, "parts": 1,
                "sources": [{"page": page, "block_id": None, "bbox": None}],
                "tokens_est": est_tokens(t), "text": t, "embed_text": t,
            })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Chunks for retrieval")
    ap.add_argument("--strategy", choices=["block", "recursive"], default="block")
    ap.add_argument("--input", default="data/export")
    ap.add_argument("--parsed", default="data/parsed")
    ap.add_argument("--output", default="data/chunks")
    ap.add_argument("--params", default="params.yaml")
    a = ap.parse_args()

    params = yaml.safe_load(Path(a.params).read_text(encoding="utf-8")) or {}
    cfg = {**DEFAULTS, **(params.get("chunk") or {})}
    ep = params.get("export") or {}
    footer = re.compile(ep["footer_pattern"]) if ep.get("footer_pattern") else NEVER
    footer_line = re.compile(ep["footer_line_pattern"]) if ep.get("footer_line_pattern") else NEVER

    files = sorted(Path(a.input).glob("*.jsonl"))
    if not files:
        raise SystemExit(f"[ERROR] no .jsonl files in {a.input}; run: python -m dvc pull")
    out = Path(a.output) / a.strategy
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        records = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        if a.strategy == "block":
            chunks = chunk_records(records, cfg, footer, footer_line)
        else:
            page_files = sorted(Path(a.parsed).glob(f"{f.stem}_p[0-9][0-9][0-9][0-9].txt"))
            if not page_files:
                raise SystemExit(f"[ERROR] no page text for {f.stem} in {a.parsed}")
            pages = [(int(p.stem[-4:]), p.read_text(encoding="utf-8")) for p in page_files]
            chunks = recursive_chunks(records[0], pages, cfg)
        with open(out / f.name, "w", encoding="utf-8", newline="\n") as fh:
            for c in chunks:
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
        toks = sorted(c["tokens_est"] for c in chunks)
        n_tab = sum(c["chunk_type"] == "table" for c in chunks)
        print(f"[INFO] {a.strategy} {f.name}: {len(records)} records -> {len(chunks)} chunks "
              f"({len(chunks) - n_tab} text, {n_tab} table) | tokens median {toks[len(toks) // 2]}, max {toks[-1]}")


if __name__ == "__main__":
    main()
