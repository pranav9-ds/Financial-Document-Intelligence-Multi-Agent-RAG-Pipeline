"""
RAG step 4 - Score the search on the test questions (Lab 17).

Usage (repo root):
    python -m src.evaluate_retrieval --check     # are the listed pages right? (no search is run)
    python -m src.evaluate_retrieval             # score every version

Input:   data/eval/questions.jsonl      question, years, and where the answer is (page + words)
Output:  reports/retrieval_eval.md      summary tables
         reports/retrieval_eval.csv     one line per question and version

A result counts as correct when it comes from the right filing and page AND contains the words of
the answer. The same rule is used for our chunks and for the baseline, which has no block ids.

    answered@k   the answer is in the top k (for two-year questions: the answer of each year)
    recall@k     share of all listed places holding the answer that are in the top k
    MRR          1 / position of the first correct result, averaged
    nDCG@10      rewards correct results near the top; a place counts once
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from pathlib import Path
from statistics import mean, median

QUESTIONS = "data/eval/questions.jsonl"
VERSIONS = [("baseline: recursive + dense", "recursive", "dense"),
            ("recursive + hybrid", "recursive", "hybrid"),
            ("block + bm25", "block", "bm25"),
            ("block + dense", "block", "dense"),
            ("block + hybrid", "block", "hybrid")]
METRICS = ["answered@1", "answered@5", "answered@10", "recall@5", "recall@10", "MRR", "nDCG@10"]


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u2019", "'").replace("\u2011", "-")).lower()


def covers(chunk: dict, place: dict) -> bool:
    text = norm(chunk["text"])
    return (chunk["fiscal_year"] == place["fiscal_year"] and place["page"] in chunk["pages"]
            and all(norm(w) in text for w in place["must_contain"]))


def score(hits: list[dict], places: list[dict]) -> dict:
    found: list[set[int]] = [{i for i, p in enumerate(places) if covers(h, p)} for h in hits]
    full = {i for i, p in enumerate(places) if p["grade"] == 2}
    years = {p["fiscal_year"] for p in places}

    def seen(k: int) -> set[int]:
        return set().union(*found[:k]) if found[:k] else set()

    def answered(k: int) -> float:
        return float(years == {places[i]["fiscal_year"] for i in seen(k) & full})

    first = next((r for r, f in enumerate(found, 1) if f & full), None)
    dcg, counted = 0.0, set()
    for rank, f in enumerate(found[:10], 1):
        new = f - counted
        counted |= new
        if new:
            dcg += max(places[i]["grade"] for i in new) / math.log2(rank + 1)
    ideal = sum(g / math.log2(r + 1) for r, g in
                enumerate(sorted((p["grade"] for p in places), reverse=True)[:10], 1))
    return {"answered@1": answered(1), "answered@5": answered(5), "answered@10": answered(10),
            "recall@5": len(seen(5)) / len(places), "recall@10": len(seen(10)) / len(places),
            "MRR": 1 / first if first else 0.0, "nDCG@10": dcg / ideal}


def load_questions(path: str = QUESTIONS) -> list[dict]:
    qs = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return [q for q in qs if q["relevant"]]             # "not in filing" questions test answers, not search


def check_pages(questions: list[dict], parsed: str = "data/parsed", export: str = "data/export") -> int:
    """Compare every listed page with the raw text of that PDF page."""
    stems = {}
    for f in Path(export).glob("*.jsonl"):
        with open(f, encoding="utf-8") as fh:
            stems[json.loads(fh.readline())["fiscal_year"]] = f.stem
    problems = 0
    for q in questions:
        for p in q["relevant"]:
            def has(page: int) -> bool:
                file = Path(parsed) / f"{stems[p['fiscal_year']]}_p{page:04d}.txt"
                return file.exists() and all(norm(w) in norm(file.read_text(encoding="utf-8")) for w in p["must_contain"])
            if not has(p["page"]):
                near = [n for n in (p["page"] - 1, p["page"] + 1) if has(n)]
                problems += 1
                print(f"[CHECK] {q['qid']} FY{p['fiscal_year']} p{p['page']} {p['must_contain']} not on page; found on {near or 'no page next to it'}")
    print(f"[INFO] {sum(len(q['relevant']) for q in questions)} places checked, {problems} problems")
    return problems


def table(rows: list[tuple[str, dict]], columns: list[str], first: str) -> str:
    out = [f"| {first} | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    return "\n".join(out + [f"| {n} | " + " | ".join(f"{v[c]:.3f}" for c in columns) + " |" for n, v in rows])


def main() -> None:
    ap = argparse.ArgumentParser(description="Score retrieval")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    questions = load_questions()
    if a.check:
        check_pages(questions)
        return

    from src.retrieve import Retriever
    engines = {s: Retriever(s) for s in ("block", "recursive")}
    for q in questions:                                 # load the model and cache questions before timing
        engines["block"].search(q["question"], q["ticker"], q["years"], "dense")
    results, lines = {}, []
    for name, strategy, mode in VERSIONS:
        scores, ms = [], []
        for q in questions:
            t0 = time.perf_counter()
            hits = engines[strategy].search(q["question"], q["ticker"], q["years"], mode, k=10)
            ms.append((time.perf_counter() - t0) * 1000)
            s = score(hits, q["relevant"])
            scores.append((q, s))
            lines.append({"version": name, "qid": q["qid"], "category": q["category"], "question": q["question"],
                          **{m: round(s[m], 3) for m in METRICS}, "top_3": " ".join(h["chunk_id"] for h in hits[:3])})
        results[name] = (scores, median(ms))

    def avg(scores: list) -> dict:
        return {m: mean(s[m] for _, s in scores) for m in METRICS}

    cats = sorted({q["category"] for q in questions})
    n = {c: sum(q["category"] == c for q in questions) for c in cats}
    by_cat = [(name, {f"{c} ({n[c]})": mean(s["answered@5"] for q, s in sc if q["category"] == c) for c in cats})
              for name, (sc, _) in results.items()]
    report = "\n\n".join([
        f"# Retrieval evaluation\n\n{len(questions)} questions with a known answer, Apple 10-K FY2024 and FY2025.",
        "## All questions\n\n" + table([(k, avg(sc)) for k, (sc, _) in results.items()], METRICS, "version"),
        "## answered@5 by question type\n\n" + table(by_cat, [f"{c} ({n[c]})" for c in cats], "version"),
        "## Median search time (ms, questions already embedded)\n\n" + "\n".join(f"- {k}: {t:.1f}" for k, (_, t) in results.items()),
    ])
    Path("reports").mkdir(exist_ok=True)
    Path("reports/retrieval_eval.md").write_text(report + "\n", encoding="utf-8", newline="\n")
    with open("reports/retrieval_eval.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(lines[0]))
        w.writeheader()
        w.writerows(lines)
    print(report)
    missed = [q for q, s in results["block + hybrid"][0] if not s["answered@5"]]
    print(f"\nblock + hybrid, answer not in the top 5: {len(missed)}")
    for q in missed:
        print(f"  {q['qid']} [{q['category']}] {q['question']}")


if __name__ == "__main__":
    main()
