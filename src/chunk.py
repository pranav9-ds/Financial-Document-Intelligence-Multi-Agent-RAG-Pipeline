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
from collections import Counter
from pathlib import Path

import yaml

DEFAULTS = {"max_tokens": 350, "min_tokens": 80, "recursive_chars": 1200, "recursive_overlap": 150}
ITEM_SECTION = re.compile(r"^Item \d{1,2}[A-C]?$")
SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")
WORD_OR_NUMBER = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]")
NEVER = re.compile(r"(?!)")
YEAR_OR_DATE = re.compile(r"\b(19|20)\d{2}\b|\b(January|February|March|April|May|June|July|August|September|October|November|December)\b")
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


def is_header_row(row: list) -> bool:
    """A row with no label that holds years, dates or only words: a column header, not data."""
    cells = [" ".join(str(c or "").split()) for c in row]
    if cells[0] or not any(cells):
        return False
    return all(not re.search(r"\d", c) or YEAR_OR_DATE.search(c) for c in cells if c)


def table_parts(table: dict, caption: str, budget: int, footer: re.Pattern = NEVER) -> list[str]:
    """Render a table as text; split by rows, repeating caption and header rows in every part.

    Some tables stack one block per year, each with its own header. A part always repeats the
    header its rows belong to, otherwise 2024 numbers would sit under a 2025 heading.
    """
    rows = [r for r in table["raw_cells"] if not footer.search(row_text(r))]
    if not rows:
        return []
    kinds = table.get("row_kinds") or []
    n_head = 0
    while n_head < len(rows) - 1 and n_head < len(kinds) and kinds[n_head] == "header":
        n_head += 1
    n_head = n_head or 1
    unit = SCALE_NAMES.get((table.get("scale") or {}).get("money"))
    top = [caption] if caption else []
    if unit:
        top.append(f"(dollar amounts in {unit} unless noted)")
    labelled = [bool(str(r[0] or "").strip()) for r in rows[:n_head]]
    first = labelled.index(False) if False in labelled else n_head
    lines = [row_text(r) for r in rows[:n_head]]
    top += lines[:first]                    # a title inside the table; repeated in every part
    header = [t for t, has_label in zip(lines, labelled) if not has_label]

    parts: list[str] = []
    # Lines of the current part, below its header. "Current assets:" is a row label, not a header.
    body = [t for t, has_label in zip(lines[first:], labelled[first:]) if has_label]
    part_header, waiting = header, []       # waiting: a new header whose first row has not come yet

    def close() -> None:
        if body:
            parts.append("\n".join(top + part_header + body))
            body.clear()

    for r in rows[n_head:]:
        line = row_text(r)
        if is_header_row(r):
            waiting.append(line)
            continue
        if waiting:
            header = waiting
        if body and est_tokens("\n".join(top + part_header + body + waiting + [line])) > budget:
            close()
        if not body:
            part_header = header
        else:
            body.extend(waiting)
        waiting = []
        body.append(line)
    close()
    return parts or ["\n".join(top + header + waiting)]


def duplicate_tables(records: list[dict]) -> set[str]:
    """The parser sometimes extracts one table twice. Return the block ids of the worse copies:
    the copy with more numbers that have no heading above them is dropped."""
    def info(r: dict) -> tuple[Counter, float]:
        numbers, under, total, heads = Counter(), 0, 0, set()
        fresh = True
        for row in r["table"]["raw_cells"]:
            if is_header_row(row):
                if fresh:
                    heads = set()
                fresh = False
                heads |= {i for i, c in enumerate(row) if str(c or "").strip()}
                continue
            fresh = True
            for i, c in enumerate(row[1:], 1):
                if re.search(r"\d", str(c or "")):
                    numbers[re.sub(r"[^\d.]", "", str(c))] += 1
                    total += 1
                    under += i in heads
        return numbers, under / total if total else 0.0

    tables = [(r, *info(r)) for r in records if r["table"] and r["table"].get("raw_cells")]
    drop: set[str] = set()
    for i, (a, na, qa) in enumerate(tables):
        for b, nb, qb in tables[i + 1:]:
            small = min(sum(na.values()), sum(nb.values()))
            if a["page"] == b["page"] and small >= 6 and sum((na & nb).values()) >= 0.9 * small:
                drop.add(a["block_id"] if qb > qa else b["block_id"])
    return drop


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

    copies = duplicate_tables(records)
    for r in records:
        if r["block_id"] in copies:
            continue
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
            parts = table_parts(r["table"], caption, max_t, footer)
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
