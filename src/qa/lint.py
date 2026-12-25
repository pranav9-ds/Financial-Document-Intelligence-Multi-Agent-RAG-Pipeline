"""
RAG step 6a - The number checker (linter) for answers (Lab 18).

Every number written in an answer must be backed by a source given in the same claim:
    fact_id    a fact from the XBRL fact table (step 5)               -> "from XBRL"
    chunk_id   a chunk returned by search, plus the exact row or      -> "from filing text"
               sentence (quote) the number was read from

Usage (repo root):
    python -m src.qa.lint --cases          # precision and recall on tests/fixtures/lint_cases.csv
    python -m src.qa.lint --check-facts    # can the linter read every printed fact in data/facts?

From the professor (Lab 18): the number pattern, skipping years, form names (10-K), period labels
(Q2, FY24) and Item/Note numbers, reading "(1,200)" as negative, percent facts matching both
0.246 and 24.6, and lint() returning [] when the text passes.

Changed:
    - Units: billion, trillion, thousand, percent, percentage points, x, × and times.
    - Negatives: "-$321 million", "−$1,045 million", "$(321) million". "(46.9%)" is not negative.
    - Not checked: page numbers, days in dates (Lab 18 Exercise 18), ISO dates, Part/Section/Rule
      numbers, codes such as 10b5-1, and footnote markers such as "(1)".
    - Checks for text numbers: the quote must be in the chunk, be short, and contain the number.
    - Rounding rule instead of Lab 18's 0.5% tolerance: a written number passes only if it is the
      source value rounded to the digits written. For 416,161 million: "$416 billion",
      "$416.2 billion" and "$416,161 million" pass; "$418 billion" fails.
    - x100 only for a percent fact, or a quote number printed with "%".
    - Table scale: after a note such as "(in millions" or "(dollar amounts in millions", a whole
      number must be read in millions. Kept unscaled: percents, small decimals (per-share
      amounts), and share counts in a quote that says "shares" (scaled by the chunk's share note).
    - Where a note applies: in a text chunk, only to numbers that come after it, so a sentence above
      a table keeps its own units. A table chunk starts with chunk.py's "(dollar amounts in ...
      unless noted)" line, and that first note covers the whole table, as before.

Known limits (logged, not fixed; measured on the AAPL FY2024 and FY2025 chunks):
    1. A quoted table row holds several years, so the 2024 number can be stated as 2025 and still
       pass. In 6c the fact table is preferred; in 6e we count answers that use a table number
       from filing text.
    2. A scale note in another chunk: a bare table number in a text chunk with no note above it
       is read as written. 65 such money-like lines exist in the two filings.
    3. Outflows printed in parentheses, "Payments for dividends | (15,421)", are read as negative,
       so a positive "$15,421 million" quoted from that row is rejected (safe, lowers coverage).
    4. A model number in a product name, "iPhone 16", is read as a value.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from decimal import Decimal
from typing import NamedTuple

NUM = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
YEAR = re.compile(r"^(19|20)\d{2}$")
UNIT = re.compile(r"\s*(%|percent\b|percentage points?\b|x\b|×|times\b|trillion\b|tn\b|billion\b|bn\b"
                  r"|million\b|mm\b|m\b|thousand\b|k\b)", re.I)
SCALE = {"trillion": 1e12, "tn": 1e12, "billion": 1e9, "bn": 1e9, "million": 1e6, "mm": 1e6, "m": 1e6,
         "thousand": 1e3, "k": 1e3}
# Words that make the next number a reference, not a value: "Item 7", "Note 12", "pages 25 and 50".
REFERENCE = re.compile(r"\b(?:items?|notes?|parts?|sections?|rules?|pages?|pp?\.|exhibits?|forms?)\s*"
                       r"(?:\d+[A-Za-z]?\s*(?:,|and|or|to|through|-|–)\s*)*$", re.I)
MONTH = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
         r"|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")
DAY_AFTER_MONTH = re.compile(MONTH + r"\.?\s*$")                 # "September 27", "Sept. 28"
DAY_BEFORE_MONTH = re.compile(r"^(?:st|nd|rd|th)?\s+" + MONTH + r"\b")   # "27 September"
MINUS = re.compile(r"(?:^|[\s(])[-−]\s*\$?\s*$")                # "-$321", "−$1,045", "- 5"
OPEN_PAREN = re.compile(r"\(\s*\$?\s*$|\$\s*\(\s*$")             # "($1,200", "$(321"
FACTOR = {"thousands": 1e3, "millions": 1e6, "billions": 1e9}
MONEY_NOTE = re.compile(r"\([^()\n]{0,40}?\bin (thousands|millions|billions)\b", re.I)
SHARES_NOTE = re.compile(r"\bshares\b[^()\n]{0,60}?\bin (thousands|millions)\b", re.I)


class Reading(NamedTuple):
    value: float        # what the text says, with its unit word applied ("$89.3 billion" -> 89.3e9)
    step: float         # the last digit written, in the same unit ("$89.3 billion" -> 1e8)
    percent: bool       # written with %, percent or percentage points
    scaled: bool        # has a unit word: million, billion, ...
    dollar: bool        # has a $ in front
    decimal: bool       # written with a decimal point
    start: int = 0      # where the number starts in the text


def readings(text: str):
    """Yield a Reading for every number that states a value."""
    for m in NUM.finditer(text):
        raw, a, b = m.group(), m.start(), m.end()
        left, right = text[max(0, a - 60):a], text[b:]
        before = text[a - 1:a]
        if before.isalpha() or before and before in "._":                        # Q2, FY24, 10b5, v1.2
            continue
        if re.search(r"[A-Za-z0-9]-$", left):                          # 10b5-1, 2025-09-27
            continue
        if re.match(r"-[A-Z]", right) or re.match(r"[A-Za-z]", right) and not UNIT.match(right):
            continue                                                    # 10-K, 1st, 16th
        if REFERENCE.search(left) or DAY_AFTER_MONTH.search(left):
            continue
        if int(float(raw.replace(",", ""))) <= 31 and "." not in raw and DAY_BEFORE_MONTH.match(right):
            continue
        closes = re.match(r"\s*\)", right)
        opens = OPEN_PAREN.search(left)
        if opens and closes and "$" not in opens.group() and re.fullmatch(r"\d", raw) \
                and not UNIT.match(right[closes.end():]):
            continue                                                    # footnote marker "(1)"
        if YEAR.match(raw) and not left.rstrip().endswith("$") and not UNIT.match(right):
            continue                                                    # a bare year: "in 2025"
        negative = bool(opens and closes) or bool(MINUS.search(left))
        unit_at = right[closes.end():] if (opens and closes) else right
        u = UNIT.match(unit_at)
        word = u.group(1).lower() if u else ""
        scale = SCALE.get(word, 1)
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        value = float(raw.replace(",", "")) * scale
        yield Reading(-value if negative else value, 10.0 ** -decimals * scale,
                      word in ("%", "percent") or word.startswith("percentage"), word in SCALE,
                      "$" in left[-4:], "." in raw, a)


def numbers_in(text: str):
    """The values a reader would take from the text, as floats (same name as Lab 18)."""
    for r in readings(text):
        yield r.value


def rounds_to(source: float, written: float, step: float) -> bool:
    """True if `written` is `source` rounded to `step` (the last digit written)."""
    return abs(written - source) <= step / 2 + 1e-9 * max(abs(source), abs(written), step)


def value_step(value: float) -> float:
    """The last non-zero digit of a value field: 416.2e9 -> 1e8, 0.156 -> 0.001."""
    if value == 0:
        return 1.0
    return 10.0 ** Decimal(repr(float(value))).normalize().as_tuple().exponent


def written_step(value: float, text: str) -> float | None:
    """Precision of a value field, taken from where the claim's text writes it.

    The value must appear in the text, exactly or as the rounding the text shows ("$416.2 billion"
    for 416,161e6). Its step is the finer of the two, so trailing zeros (400e9) never make a value
    looser than what was written. None if the text does not show the value at all.
    """
    steps = []
    for r in readings(text):
        for shown, step in [(r.value, r.step)] + ([(r.value / 100, r.step / 100)] if r.percent else []):
            if rounds_to(value, shown, step):
                steps.append(min(step, value_step(value)))
    return min(steps) if steps else None


def lint(text: str, allowed: list[float]) -> list[float]:
    """Numbers in the text that are not a rounding of any allowed value. [] means it passes."""
    return [r.value for r in readings(text) if not any(rounds_to(a, r.value, r.step) for a in allowed)]


def fact_values(value: float, percent: bool) -> list[float]:
    """A percent fact is stored as 0.156 but written as 15.6% (Lab 18's allowed_for)."""
    return [value, value * 100] if percent else [value]


def _clean(text: str) -> str:
    """Straight quotes, a plain minus, single spaces. Keeps capitals (10-K and month rules need them)."""
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", text.replace("\u2212", "-")).strip()


def _norm(text: str) -> str:
    return _clean(text).lower()


def _scale_before(notes: list[tuple[int, float]], at: int) -> float:
    """The last note that ends before position `at`, or 1 if there is none."""
    scale = 1.0
    for end, factor in notes:
        if end <= at:
            scale = factor
    return scale


def quote_sources(quote: str, chunk: dict) -> list[tuple[float, bool]]:
    """(value, is_percent) for every number in the quote, read in the scale of the notes above it."""
    text, q = _clean(chunk["text"]), _clean(quote)
    at = text.lower().find(q.lower())                   # where the quote sits in the chunk
    if at < 0:
        at = 0                                          # not in the chunk: check_quote rejects it anyway
    if chunk.get("chunk_type") == "table":              # the first note covers the whole table
        first = [MONEY_NOTE.search(chunk["text"]), SHARES_NOTE.search(chunk["text"])]
        money_notes, share_notes = ([(0, FACTOR[m.group(1).lower()])] if m else [] for m in first)
    else:
        money_notes = [(m.end(), FACTOR[m.group(1).lower()]) for m in MONEY_NOTE.finditer(text)]
        share_notes = [(m.end(), FACTOR[m.group(1).lower()]) for m in SHARES_NOTE.finditer(text)]
    says_shares = re.search(r"\bshares\b(?!-)", q, re.I)   # "number of shares", not "Share-based"
    out = []
    for r in readings(q):
        money = _scale_before(money_notes, at + r.start)
        shares = _scale_before(share_notes, at + r.start)
        if r.percent or r.scaled or money == 1.0:
            out.append((r.value, r.percent))                 # printed with its own unit, or no note
        elif r.decimal and abs(r.value) < 1000:
            out.append((r.value, False))                     # per-share amount or ratio: never scaled
        elif says_shares and not r.dollar:
            out.append((r.value * shares, False))            # a share count
        else:
            out.append((r.value * money, False))             # money: the table's scale is required
    return out


def _alternatives(source: float, percent: bool, from_quote: bool) -> list[float]:
    if not percent:
        return [source]
    return [source, source / 100] if from_quote else [source, source * 100]


def check_quote(value: float, quote: str, chunk: dict, years: list[int], max_chars: int = 400,
                step: float | None = None) -> list[str]:
    """Problems with one number taken from filing text. [] means it is backed by the chunk."""
    if chunk["fiscal_year"] not in years:
        return [f"the cited chunk is from fiscal {chunk['fiscal_year']}, not from {years}"]
    if not quote or not quote.strip():
        return ["a number from filing text needs the exact row or sentence it came from"]
    if len(quote) > max_chars:
        return [f"the quote is {len(quote)} characters; give only the row or sentence (at most {max_chars})"]
    if _norm(quote) not in _norm(chunk["text"]):
        return [f"the quote is not in chunk {chunk.get('chunk_id', '?')}: {quote[:80]!r}"]
    if not _matching_sources(value, quote, chunk, step):
        return [f"the quote does not contain {value:g} (in the table's scale, if it has one): {quote[:80]!r}"]
    return []


def _matching_sources(value: float, quote: str, chunk: dict, step: float | None = None) -> list[tuple[float, bool]]:
    """(source, is_percent) in the quote that `value` is a rounding of, at `step`."""
    step = step or value_step(value)
    return [(s, pct) for s, pct in quote_sources(quote, chunk)
            if any(rounds_to(a, value, step) for a in _alternatives(s, pct, True))]


def check_claim(claim: dict, facts: dict, chunks: dict, years: list[int], max_chars: int = 400) -> list[str]:
    """Problems with one claim. [] means every number in it is backed.

    claim:  {"text": ..., "numbers": [{"value": ..., "fact_id" or "chunk_id": ..., "quote": ...}]}
    facts:  fact_id -> {"value": ..., "percent": bool}   only the facts given to the model
    chunks: chunk_id -> chunk                             only the chunks search returned
    """
    problems, allowed = [], []
    for n in claim.get("numbers", []):
        fid, cid, v = n.get("fact_id"), n.get("chunk_id"), n["value"]
        step = written_step(v, claim["text"])
        if (fid is None) == (cid is None):
            problems.append(f"{v:g} needs exactly one source: a fact_id or a chunk_id")
        elif step is None:
            problems.append(f"the value {v:g} is not written in the claim's text")
        elif fid is not None:
            if fid not in facts:
                problems.append(f"{v:g} cites fact {fid}, which was not given for this question")
            else:
                ok = fact_values(facts[fid]["value"], facts[fid].get("percent", False))
                if any(rounds_to(a, v, step) for a in ok):
                    allowed += ok
                else:
                    problems.append(f"{v:g} does not match fact {fid} ({facts[fid]['value']:g})")
        elif cid not in chunks:
            problems.append(f"{v:g} cites chunk {cid}, which search did not return")
        else:
            bad = check_quote(v, n.get("quote", ""), chunks[cid], years, max_chars, step)
            problems += [f"{v:g}: {b}" for b in bad]
            if not bad:
                found = _matching_sources(v, n["quote"], chunks[cid], step)
                allowed += [a for s, p in found for a in _alternatives(s, p, True)]
    for v in lint(claim["text"], allowed):
        problems.append(f"the number {v:g} in the text matches no source in this claim")
    return problems


def evaluate_cases(path: str = "tests/fixtures/lint_cases.csv") -> dict:
    """Precision and recall of numbers_in on hand-labelled sentences."""
    tp = got_n = want_n = 0
    wrong = []
    with open(path, encoding="utf-8") as fh:
        for c in csv.DictReader(fh):
            want = [float(x) for x in c["expected"].split(";") if x]
            got = list(numbers_in(c["text"]))
            left = list(want)
            for g in got:
                hit = next((w for w in left if math.isclose(g, w, rel_tol=1e-9)), None)
                if hit is not None:
                    left.remove(hit)
                    tp += 1
            got_n, want_n = got_n + len(got), want_n + len(want)
            if sorted(got) != sorted(want):
                wrong.append({"text": c["text"], "kind": c["kind"], "want": want, "got": got})
    return {"precision": tp / got_n if got_n else 1.0,
            "recall": tp / want_n if want_n else 1.0, "tp": tp, "extracted": got_n, "labelled": want_n,
            "wrong": wrong}


def check_facts(db: str = "data/facts/facts.duckdb") -> list[dict]:
    """Read every fact's printed form back with the linter; return the facts it cannot read."""
    import duckdb
    con = duckdb.connect(db, read_only=True)
    rows = con.execute("SELECT fact_id, metric, value, printed FROM facts").fetchall()
    failed = [{"fact_id": f, "metric": m, "value": v, "printed": p} for f, m, v, p in rows
              if not list(numbers_in(p)) or lint(p, fact_values(v, p.endswith("%")))]
    print(f"[INFO] {len(rows) - len(failed)} of {len(rows)} printed facts read back correctly")
    for f in failed[:15]:
        print(f"  [FAIL] {f['metric']}: printed {f['printed']!r}, value {f['value']:g}, read {list(numbers_in(f['printed']))}")
    return failed


def main() -> None:
    ap = argparse.ArgumentParser(description="The number checker")
    ap.add_argument("--cases", action="store_true")
    ap.add_argument("--check-facts", action="store_true")
    a = ap.parse_args()
    if a.cases:
        r = evaluate_cases()
        print(f"[INFO] precision {r['tp']}/{r['extracted']} = {r['precision']:.3f} | "
              f"recall {r['tp']}/{r['labelled']} = {r['recall']:.3f} | sentences wrong: {len(r['wrong'])}")
        for w in r["wrong"]:
            print(f"  [WRONG] {w['kind']}: {w['text']} | want {w['want']} got {w['got']}")
    if a.check_facts:
        check_facts()
    if not (a.cases or a.check_facts):
        ap.print_help()


if __name__ == "__main__":
    main()
