"""
RAG step 6e - Ask every test question once and count what happened.

    python -m src.qa.run_questions              # safe to stop and run again: saved replies are reused
    python -m src.qa.run_questions --limit 5    # a short try

Writes reports/qa_run.jsonl (one full record per question) and reports/qa_run.md (the counts).
It counts, it does not grade: whether the answers are right is measured in step 8.

Stops after 3 failed questions in a row, which usually means the daily free-tier limit is reached.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter

from src.llm import client as llm
from src.qa import prompts
from src.qa.answer import SETTINGS, load, render

QUESTIONS, OUT, REPORT = "data/eval/questions.jsonl", "reports/qa_run.jsonl", "reports/qa_run.md"
STATUSES = ("answered", "partially abstained", "not disclosed", "failed")
MAX_FAILED = 3


def read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def setup_key() -> str:
    """Changes when the prompt, model or settings change, so old costs are not added to new ones."""
    parts = [prompts.ANSWER_RULES, llm.P["llm"]["models"]["large"], llm.P["llm"].get("thinking_level"), SETTINGS]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]


def run(questions: list[dict], answerer, out: str = OUT) -> tuple[list[dict], bool]:
    """(records, finished). Saves after every question."""
    old, key = {r["qid"]: r for r in read_jsonl(out)}, setup_key()
    records, failed = [], 0
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    for i, q in enumerate(questions, 1):
        before, start = len(read_jsonl(llm.LEDGER)), time.monotonic()
        base = {"qid": q["qid"], "category": q["category"], "setup": key, "expected": q["answer"]}
        try:
            r = {**base, **answerer.ask(q["question"], q["ticker"], q["years"])}
            r["answer"], failed = render(r), 0
        except Exception as e:
            r = {**base, "question": q["question"], "status": "failed", "error": f"{type(e).__name__}: {str(e)[:300]}"}
            failed += 1
        new = read_jsonl(llm.LEDGER)[before:]
        past = old.get(q["qid"], {})
        past = past.get("usage", {}) if past.get("setup") == key else {}
        r["usage"] = {"calls": past.get("calls", 0) + len(new)}       # what it cost when it was really asked
        for k in ("in", "out", "usd"):
            r["usage"][k] = round(past.get(k, 0) + sum(x[k] for x in new), 6)
        records.append(r)
        print(f"[{i:2}/{len(questions)}] {q['qid']} {r['status']:20} {time.monotonic() - start:5.1f}s  "
              f"{'asked Gemini' if new else 'no reply' if r['status'] == 'failed' else 'saved reply'}", flush=True)
        keep = {x["qid"]: x for x in [*old.values(), *records]}
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            fh.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in keep.values())
        if failed >= MAX_FAILED:
            return records, False
    return records, not any(r["status"] == "failed" for r in records)


def summary(records: list[dict]) -> dict:
    done = [r for r in records if r["status"] != "failed"]
    numbers = [n for r in done for c in r["claims"] for n in c["numbers"]]
    inside = [r for r in done if r["category"] != "not_in_filing"]
    outside = [r for r in done if r["category"] == "not_in_filing"]
    return {
        "asked": len(records), "status": Counter(r["status"] for r in records),
        "outside": len(outside), "outside_abstained": [r["qid"] for r in outside if r["status"] == "not disclosed"],
        "inside": len(inside), "inside_abstained": [r["qid"] for r in inside if r["status"] == "not disclosed"],
        "regenerated": [r["qid"] for r in done if r["log"]["regenerated"]],
        "fixed": [r["qid"] for r in done if r["log"]["regenerated"] and r["status"] == "answered"],
        "dropped_claims": sum(len(r["log"]["dropped"]) for r in done),
        "numbers": len(numbers), "from_xbrl": sum("fact_id" in n for n in numbers),
        "from_text": sum("chunk_id" in n for n in numbers),
        "table_answers": [r["qid"] for r in done if r["log"]["text_numbers_from_tables"]],
        "cannot_tell": sum(len(r["log"]["cannot_tell"]) for r in done),
        "calls": sum(r["usage"]["calls"] for r in records), "tokens_in": sum(r["usage"]["in"] for r in records),
        "tokens_out": sum(r["usage"]["out"] for r in records), "usd": sum(r["usage"]["usd"] for r in records)}


def write_report(records: list[dict], total: int, path: str = REPORT) -> None:
    s = summary(records)
    ids = lambda x: ", ".join(x) or "none"
    cell = lambda t: " ".join(str(t).split()).replace("|", "\\|")
    lines = [
        "# All test questions, asked once (step 6e)", "",
        f"{s['asked']} of {total} questions, model {llm.P['llm']['models']['large']}. This page counts what happened; it does "
        "not grade the answers. Accuracy, citations and abstentions are measured in step 8.", "",
        "| What | Count |", "|---|---|",
        *[f"| {x.capitalize()} | {s['status'][x]} |" for x in STATUSES],
        f"| Not in the filing, and it said so | {len(s['outside_abstained'])} of {s['outside']} |",
        f"| In the filing, but it said not disclosed | {len(s['inside_abstained'])} of {s['inside']} ({ids(s['inside_abstained'])}) |",
        f"| Sent back once by the checker | {len(s['regenerated'])} ({ids(s['regenerated'])}) |",
        f"| ... and fully answered after that | {len(s['fixed'])} |",
        f"| Claims dropped | {s['dropped_claims']} |",
        f"| Numbers in the answers | {s['numbers']}: {s['from_xbrl']} from XBRL, {s['from_text']} from filing text |",
        f"| Answers with a number from a table row in filing text | {len(s['table_answers'])} ({ids(s['table_answers'])}) |",
        f"| Text numbers not tagged while a fact was given (cannot tell) | {s['cannot_tell']} |",
        f"| Model calls | {s['calls']} ({s['tokens_in']:,} tokens in, {s['tokens_out']:,} out) |",
        f"| Cost at the paid price | ${s['usd']:.4f}, ${s['usd'] / max(1, s['asked']):.5f} per question (free tier: $0 charged) |", "",
        "Table-row answers matter because the checker confirms the number is in the row, not that it is in the right "
        "year's column.", "", "## By category", "", "| Category | " + " | ".join(x.capitalize() for x in STATUSES) + " |",
        "|---|" + "---|" * len(STATUSES)]
    for cat in dict.fromkeys(r["category"] for r in records):
        n = Counter(r["status"] for r in records if r["category"] == cat)
        lines.append(f"| {cat} | " + " | ".join(str(n[x]) for x in STATUSES) + " |")
    lines += ["", "## Every answer", "", "| qid | Question | Expected | Answer |", "|---|---|---|---|"]
    lines += [f"| {r['qid']} | {cell(r['question'])} | {cell(r['expected'])} | {cell(r.get('answer') or 'FAILED: ' + r['error'])} |"
              for r in records]
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask every test question once")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    questions = read_jsonl(QUESTIONS)
    todo = questions[: a.limit]
    records, finished = run(todo, load())
    write_report(records, len(questions))
    s = summary(records)
    print("[INFO] " + " | ".join(f"{x}: {s['status'][x]}" for x in STATUSES))
    print(f"[INFO] not in the filing and said so: {len(s['outside_abstained'])}/{s['outside']} | in the filing but not "
          f"disclosed: {len(s['inside_abstained'])}/{s['inside']} | sent back once: {len(s['regenerated'])} | "
          f"dropped claims: {s['dropped_claims']}")
    print(f"[INFO] numbers: {s['from_xbrl']} from XBRL, {s['from_text']} from filing text | answers using a table row: "
          f"{len(s['table_answers'])} | calls: {s['calls']} | cost at the paid price: ${s['usd']:.4f}")
    print(f"[INFO] wrote {OUT} and {REPORT}")
    if not finished:
        last = next(r["error"] for r in reversed(records) if r["status"] == "failed")
        print(f"[WARN] not finished ({len(records)} of {len(todo)} tried). Last error: {last}\n"
              "[WARN] Run the same command again later; finished questions cost nothing.")


if __name__ == "__main__":
    main()
