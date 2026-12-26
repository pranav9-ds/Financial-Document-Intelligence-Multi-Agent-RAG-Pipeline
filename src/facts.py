"""
RAG step 5 - The fact table: official XBRL numbers with a source for each one (Lab 13).

Usage (repo root):
    python -m src.facts                                             # build data/facts/facts.duckdb
    python -m src.facts --metric revenue --year 2025                # look one up
    python -m src.facts --metric revenue --year 2025 --member Europe

Input:   data/xbrl/facts.csv, config/metrics_vocab.yaml, data/export (filing ids), data/parsed (page text)
Output:  data/facts/facts.duckdb

Search finds the paragraph; this table supplies the number. An answer may only state a number that
is in here, so a misread table or a mixed-up year in the text can never become an answer.

Every fact is tier 1 (filed XBRL) and has a citation: the filing, the XBRL concept and period, and
the PDF pages where the number is printed, when it can be found there.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path

import duckdb
import yaml

DB = "data/facts/facts.duckdb"
VOCAB = "config/metrics_vocab.yaml"
DDL = """
CREATE TABLE facts (
  fact_id      VARCHAR PRIMARY KEY,   -- hash of filing, concept, period, member, precision
  ticker       VARCHAR NOT NULL,
  fiscal_year  INTEGER,               -- NULL when the period is not a full year or a year end
  metric       VARCHAR NOT NULL,      -- plain name from the vocabulary, else the concept name
  member       VARCHAR,               -- Europe, iPhone, and so on, or NULL for the whole company
  concept      VARCHAR NOT NULL,
  value        DOUBLE  NOT NULL,
  unit         VARCHAR NOT NULL,
  decimals     INTEGER,               -- -6 means exact to the million, NULL means exact
  period_start DATE,
  period_end   DATE NOT NULL,
  tier         TINYINT NOT NULL CHECK (tier = 1),
  doc_id       VARCHAR NOT NULL,
  filing_year  INTEGER NOT NULL,      -- fiscal year of the filing the number was read from
  printed      VARCHAR NOT NULL,      -- the number as a person would write it
  citation     JSON NOT NULL
);
CREATE INDEX f_lookup ON facts(ticker, metric, fiscal_year);
"""
MEMBER_NAMES = {"IPhone": "iPhone", "IPad": "iPad", "Product": "Products", "Service": "Services",
                "WearablesHomeandAccessories": "Wearables, Home and Accessories", "US": "United States",
                "CN": "China", "RestOfAsiaPacific": "Rest of Asia Pacific", "RestrictedStockUnitsRSU": "RSUs",
                "CorporateNonSegment": "Corporate"}
HIDDEN_MEMBERS = {"OperatingSegments"}          # says only "this is a segment"; one filing has it, one not


def member_name(dims: dict) -> str | None:
    names = []
    for m in dims.values():
        if m.startswith("Model Object"):        # a label the Part 11 export could not read
            m = "Unlabelled"
        m = re.sub(r"(Segment)?Member$", "", m.split(":")[-1])
        if m not in HIDDEN_MEMBERS:
            names.append(MEMBER_NAMES.get(m) or re.sub(r"(?<=[a-z])(?=[A-Z])", " ", m))
    return " / ".join(names) or None


def printed_form(value: float, unit: str, decimals: int | None, percent: bool = False) -> str:
    sign, v = ("-" if value < 0 else ""), abs(value)
    if percent:
        return f"{sign}{round(v * 100, 2):g}%"
    if unit in ("usd", "eur"):
        cur = "$" if unit == "usd" else "€"
        if decimals is not None and decimals <= -8:
            return f"{sign}{cur}{v / 1e9:,.{max(0, 9 + decimals)}f} billion"
        return f"{sign}{cur}{v / 1e6:,.0f} million" if v >= 1e6 else f"{sign}{cur}{v:,.0f}"
    if unit == "usdPerShare":
        return f"{sign}${v:,.2f}" if v >= 0.01 else f"{sign}${v:.5f}"
    if unit == "shares" and decimals is not None and decimals <= -6:
        return f"{sign}{v / 1e6:,.0f} million"
    return f"{sign}{v:,.0f}" if v == int(v) else f"{sign}{v:g}"


def page_pattern(value: float, unit: str, decimals: int | None, percent: bool) -> re.Pattern | None:
    """How the number looks on the page. None if it is too short to be found reliably."""
    text = printed_form(abs(value), unit, decimals, percent)
    if text.endswith(" million") and unit in ("usd", "eur"):
        text = text[1:-len(" million")]                      # tables print 416,161 under "in millions"
    elif unit == "shares" and not text.endswith(" million") and decimals == -3:
        text = f"{abs(value) / 1e3:,.0f}"                    # tables print shares in thousands
    elif unit == "usdPerShare":
        text = text[1:]                                      # printed as "$ 7.46" or without the sign
    if len(re.sub(r"\D", "", text)) < 3:
        return None
    return re.compile(r"(?<![\d,.])" + re.escape(text).replace("%", r"\s?%") + r"(?!\d|,\d|\.\d|%)")


def load_vocab(path: str = VOCAB) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def make_rows(raw: list[dict], filings: dict, vocab: dict, pages: dict) -> list[tuple]:
    """filings: stem -> {ticker, doc_id, fiscal_year}; pages: stem -> {page number: text}"""
    by_concept = {v["concept"]: (k, v) for k, v in vocab.items()}
    year_ends = {(r["stem"], r["end"]) for r in raw
                 if r["start"] and (date.fromisoformat(r["end"]) - date.fromisoformat(r["start"])).days >= 350}
    rows, seen = [], {}
    for r in raw:
        f, dims = filings[r["stem"]], json.loads(r["dims"])
        name, spec = by_concept.get(r["concept"], (r["concept"].split(":")[-1], {}))
        percent = bool(spec.get("percent"))
        decimals = None if r["decimals"] in ("INF", "") else int(r["decimals"])
        value = float(r["value"])
        key = "|".join([f["doc_id"], r["concept"], r["start"], r["end"], json.dumps(dims, sort_keys=True),
                        r["unit"], str(decimals)])
        if key in seen:
            if seen[key] != value:
                raise ValueError(f"two values for one fact: {key}: {seen[key]} and {value}")
            continue
        seen[key] = value
        full_year = not r["start"] or (date.fromisoformat(r["end"]) - date.fromisoformat(r["start"])).days >= 350
        year = int(r["end"][:4]) if full_year and (r["stem"], r["end"]) in year_ends else None
        pat = page_pattern(value, r["unit"], decimals, percent)
        found = [p for p, text in sorted(pages.get(r["stem"], {}).items()) if pat and pat.search(text)]
        citation = {"kind": "pdf_page" if found else "ixbrl_context", "doc_id": f["doc_id"], "pages": found,
                    "concept": r["concept"], "period": [r["start"] or None, r["end"]], "dims": dims}
        rows.append((hashlib.sha1(key.encode()).hexdigest()[:16], f["ticker"], year, name, member_name(dims),
                     r["concept"], value, r["unit"], decimals, r["start"] or None, r["end"], 1, f["doc_id"],
                     f["fiscal_year"], printed_form(value, r["unit"], decimals, percent), json.dumps(citation)))
    return rows


def build(rows: list[tuple], db: str = DB) -> None:
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    Path(db).unlink(missing_ok=True)
    with duckdb.connect(db) as con:
        for stmt in DDL.split(";"):
            if stmt.strip():
                con.execute(stmt)
        con.executemany("INSERT INTO facts VALUES (" + ",".join("?" * 16) + ")", rows)


class FactStore:
    """Read-only lookups. The caller names a metric; it never writes SQL."""

    def __init__(self, db: str = DB, vocab: dict | None = None):
        if not Path(db).exists():
            raise FileNotFoundError(f"{db} not found; run: python -m src.facts")
        self.con = duckdb.connect(db, read_only=True)
        self.vocab = vocab if vocab is not None else load_vocab()

    def members(self, metric: str, ticker: str, year: int) -> list[str]:
        q = "SELECT DISTINCT member FROM facts WHERE metric=? AND ticker=? AND fiscal_year=? AND member IS NOT NULL ORDER BY 1"
        return [r[0] for r in self.con.execute(q, [metric, ticker, year]).fetchall()]

    def get(self, fact_id: str) -> dict | None:
        """One fact by its id, with its citation: the record behind a number in an answer."""
        cur = self.con.execute(
            "SELECT * EXCLUDE (period_start, period_end), period_start::VARCHAR AS period_start, "
            "period_end::VARCHAR AS period_end FROM facts WHERE fact_id = ?", [fact_id])
        row = cur.fetchone()
        if row is None:
            return None
        f = dict(zip([d[0] for d in cur.description], row))
        return {**f, "citation": json.loads(f["citation"])}

    def lookup(self, metric: str, ticker: str, year: int, member: str | None = None) -> dict | None:
        """The value from that year's own filing if there is one, in its most exact form.
        `restated` is set when a later filing reports a different number for the same year."""
        if metric not in self.vocab:
            raise KeyError(f"unknown metric {metric!r}; see {VOCAB}")
        member = member or self.vocab[metric].get("member")
        rows = self.con.execute(
            "SELECT fact_id, value, unit, decimals, printed, doc_id, filing_year, citation, period_end::VARCHAR, member "
            "FROM facts WHERE metric=? AND ticker=? AND fiscal_year=? AND lower(coalesce(member,''))=lower(?) "
            "ORDER BY filing_year = fiscal_year DESC, filing_year DESC, coalesce(decimals, 99) DESC",
            [metric, ticker, year, member or ""]).fetchall()
        if not rows:
            return None
        keys = ["fact_id", "value", "unit", "decimals", "printed", "doc_id", "filing_year", "citation", "period_end", "member"]
        best = dict(zip(keys, rows[0]))
        best.update(metric=metric, label=self.vocab[metric]["label"], ticker=ticker, fiscal_year=year,
                    citation=json.loads(best["citation"]), restated=None)
        for row in rows[1:]:
            other = dict(zip(keys, row))
            step = max(10.0 ** -(d if d is not None else 99) for d in (best["decimals"], other["decimals"]))
            if other["filing_year"] > best["filing_year"] and abs(other["value"] - best["value"]) > step:
                best["restated"] = {k: other[k] for k in ("fact_id", "value", "printed", "doc_id", "filing_year")}
                break
        return best


def load_inputs() -> tuple[list[dict], dict, dict]:
    with open("data/xbrl/facts.csv", encoding="utf-8") as fh:
        raw = list(csv.DictReader(fh))
    filings, pages = {}, {}
    for stem in sorted({r["stem"] for r in raw}):
        with open(f"data/export/{stem}.jsonl", encoding="utf-8") as fh:
            first = json.loads(fh.readline())
        filings[stem] = {k: first[k] for k in ("ticker", "doc_id", "fiscal_year")}
        pages[stem] = {int(p.stem[-4:]): p.read_text(encoding="utf-8")
                       for p in Path("data/parsed").glob(f"{stem}_p[0-9][0-9][0-9][0-9].txt")}
    return raw, filings, pages


def main() -> None:
    ap = argparse.ArgumentParser(description="Build or query the fact table")
    ap.add_argument("--metric")
    ap.add_argument("--ticker", default="AAPL")
    ap.add_argument("--year", type=int)
    ap.add_argument("--member")
    a = ap.parse_args()
    if a.metric:
        if not a.year:
            ap.error("--metric needs --year")
        store = FactStore()
        fact = store.lookup(a.metric, a.ticker, a.year, a.member)
        print(json.dumps(fact, indent=2, ensure_ascii=False) if fact else "Not found.")
        print("members:", store.members(a.metric, a.ticker, a.year))
        return

    raw, filings, pages = load_inputs()
    vocab = load_vocab()
    rows = make_rows(raw, filings, vocab, pages)
    build(rows)
    paged = sum('"pdf_page"' in r[-1] for r in rows)
    print(f"[INFO] {len(raw)} XBRL rows -> {len(rows)} facts in {DB}")
    print(f"[INFO] by filing: {dict(Counter(r[13] for r in rows))} | printed page found for {paged} ({paged / len(rows):.0%})")
    store = FactStore()
    ticker = rows[0][1]
    for year in sorted({f["fiscal_year"] for f in filings.values()}):
        missing = [m for m in vocab if store.lookup(m, ticker, year) is None]
        print(f"[INFO] FY{year}: {len(vocab) - len(missing)} of {len(vocab)} metrics found" + (f"; missing: {missing}" if missing else ""))
        for m in vocab:
            fact = store.lookup(m, ticker, year)
            if fact and fact["restated"]:
                print(f"[NOTE] {fact['label']} FY{year}: {fact['printed']} in its own filing, "
                      f"{fact['restated']['printed']} in the FY{fact['restated']['filing_year']} filing")


if __name__ == "__main__":
    main()
