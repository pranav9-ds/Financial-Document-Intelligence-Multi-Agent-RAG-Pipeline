"""
RAG step 6b - Measure the fact picker against data/eval/fact_labels.csv.

    python -m src.qa.evaluate_picker                  # choose min_score on tune, report tune and test
    python -m src.qa.evaluate_picker --min-score 3.5  # score one fixed value on both halves

Fact recall:  needed facts picked / needed facts.
Wrong picks:  picks that are neither needed nor an allowed extra (ok_extra).
Choice rule: the (max_metrics, min_score) with the highest (recall - wrong picks per question) on
the TUNE half; max_metrics is tried at 1, 2 and 3, min_score at every score seen on tune; ties go
to fewer metrics, then the higher min_score (fewer picks). The test half is only scored.
"""

from __future__ import annotations

import argparse
import csv
import json
import os

from src.facts import FactStore
from src.qa.pick_facts import FactPicker

LABELS = "data/eval/fact_labels.csv"
QUESTIONS = "data/eval/questions.jsonl"
REPORT = "reports/fact_picker.md"


def parse(cell: str) -> set[tuple[str, int, str]]:
    out = set()
    for part in filter(None, (p.strip() for p in cell.split(";"))):
        if part != "none":
            m, y, member = part.split("|")
            out.add((m, int(y), member))
    return out


def load(path: str = LABELS, questions: str = QUESTIONS) -> list[dict]:
    with open(questions, encoding="utf-8") as fh:
        q = {x["qid"]: x for x in map(json.loads, fh)}
    with open(path, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    return [{"qid": r["qid"], "half": r["half"], "category": r["category"], "question": q[r["qid"]]["question"],
             "ticker": q[r["qid"]]["ticker"], "years": q[r["qid"]]["years"],
             "needed": parse(r["needed_facts"]), "ok": parse(r["ok_extra"])} for r in rows]


def picked_keys(facts: list[dict], vocab: dict) -> set[tuple[str, int, str]]:
    """(metric, year, member) with the vocab's default member written as '' (as in the labels)."""
    return {(f["metric"], f["fiscal_year"],
             "" if f["member"] in (None, vocab[f["metric"]].get("member")) else f["member"]) for f in facts}


def score(rows: list[dict], picker: FactPicker) -> dict:
    need = hit = wrong = 0
    detail = []
    for r in rows:
        got = picked_keys(picker.pick(r["question"], r["ticker"], r["years"]), picker.store.vocab)
        need, hit = need + len(r["needed"]), hit + len(r["needed"] & got)
        bad = got - r["needed"] - r["ok"]
        wrong += len(bad)
        detail.append({**r, "got": got, "missed": r["needed"] - got, "bad": bad})
    n = len(rows)
    return {"questions": n, "needed": need, "hit": hit, "recall": hit / need if need else 1.0,
            "wrong": wrong, "wrong_per_q": wrong / n, "objective": (hit / need if need else 1.0) - wrong / n,
            "none_q_clean": sum(1 for d in detail if not d["needed"] and not d["bad"]),
            "none_q": sum(1 for d in detail if not d["needed"]), "detail": detail}


def choose(rows: list[dict], store: FactStore) -> tuple[int, float, list[tuple[int, float, dict]]]:
    """Try max_metrics 1-3 and every score seen on the tune half; return the best pair and the sweep."""
    probe = FactPicker(store, min_score=0.0)
    cands = sorted({s for r in rows for s, _ in probe.scores(r["question"])} | {0.0, 1e9})
    sweep = [(k, t, score(rows, FactPicker(store, min_score=t, max_metrics=k))) for k in (1, 2, 3) for t in cands]
    k, t, _ = max(sweep, key=lambda x: (round(x[2]["objective"], 9), -x[0], x[1]))
    return k, t, sweep


def cross_validate(rows: list[dict], store: FactStore) -> list[tuple[str, int, float, dict]]:
    """Choose on one half, score the other, both ways: a held-out number for each half."""
    out = []
    for a, b in (("tune", "test"), ("test", "tune")):
        k, t, _ = choose([r for r in rows if r["half"] == a], store)
        out.append((a, k, t, score([r for r in rows if r["half"] == b], FactPicker(store, min_score=t, max_metrics=k))))
    return out


def line(name: str, r: dict) -> str:
    return (f"| {name} | {r['questions']} | {r['hit']}/{r['needed']} = {r['recall']:.3f} | {r['wrong']} "
            f"({r['wrong_per_q']:.2f} per question) | {r['none_q_clean']}/{r['none_q']} |")


def fmt(keys) -> str:
    return "; ".join(f"{m}|{y}|{mem}" for m, y, mem in sorted(keys)) or "-"


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate the fact picker")
    ap.add_argument("--min-score", type=float, default=None)
    ap.add_argument("--max-metrics", type=int, default=1)
    a = ap.parse_args()
    store, rows = FactStore(), load()
    tune = [r for r in rows if r["half"] == "tune"]
    test = [r for r in rows if r["half"] == "test"]
    if a.min_score is None:
        k, t, sweep = choose(tune, store)
        for m in (1, 2, 3):
            km, tm, rm = max([x for x in sweep if x[0] == m], key=lambda x: (round(x[2]["objective"], 9), x[1]))
            print(f"[INFO] tune, max_metrics={m}: best min_score {tm:g} | recall {rm['recall']:.3f} | "
                  f"wrong picks per question {rm['wrong_per_q']:.2f} | objective {rm['objective']:.3f}")
    else:
        k, t = a.max_metrics, a.min_score
    picker = FactPicker(store, min_score=t, max_metrics=k)
    rt, rs = score(tune, picker), score(test, picker)
    print(f"[INFO] min_score = {t:g}, max_metrics = {picker.max_metrics}")
    print(f"[INFO] tune: recall {rt['hit']}/{rt['needed']} = {rt['recall']:.3f} | wrong picks {rt['wrong']} | "
          f"no-fact questions with no wrong pick {rt['none_q_clean']}/{rt['none_q']}")
    print(f"[INFO] test: recall {rs['hit']}/{rs['needed']} = {rs['recall']:.3f} | wrong picks {rs['wrong']} | "
          f"no-fact questions with no wrong pick {rs['none_q_clean']}/{rs['none_q']}")
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write("# Fact picker (step 6b)\n\n")
        fh.write(f"min_score = {t:g} (chosen on the tune half only), max_metrics = {picker.max_metrics}.\n\n")
        fh.write("| Half | Questions | Fact recall | Wrong picks | No-fact questions with no wrong pick |\n")
        fh.write("|---|---|---|---|---|\n")
        fh.write(line("tune", rt) + "\n" + line("test", rs) + "\n\n")
        for name, r in (("tune", rt), ("test", rs)):
            fh.write(f"## {name}: questions with a miss or a wrong pick\n\n| qid | question | missed | wrong picks |\n|---|---|---|---|\n")
            for d in r["detail"]:
                if d["missed"] or d["bad"]:
                    fh.write(f"| {d['qid']} | {d['question']} | {fmt(d['missed'])} | {fmt(d['bad'])} |\n")
            fh.write("\n")
    cv = cross_validate(rows, store)
    hit, need, wrong = (sum(r[x] for *_, r in cv) for x in ("hit", "needed", "wrong"))
    print(f"[INFO] two-fold cross-validation: held-out recall {hit}/{need} = {hit / need:.3f} | "
          f"held-out wrong picks {wrong} | thresholds chosen: " + ", ".join(f"{t:g} on {a}" for a, _, t, _ in cv))
    with open(REPORT, "a", encoding="utf-8") as fh:
        fh.write("## Two-fold cross-validation\n\nChoose on one half, score the other half, both ways.\n\n")
        fh.write("| Chosen on | max_metrics | min_score | Scored on | Fact recall | Wrong picks |\n|---|---|---|---|---|---|\n")
        for a, k, t, r in cv:
            fh.write(f"| {a} | {k} | {t:g} | {'test' if a == 'tune' else 'tune'} | {r['hit']}/{r['needed']} | {r['wrong']} |\n")
        fh.write(f"| both | | | both | {hit}/{need} = {hit / need:.3f} | {wrong} |\n\n")
        fh.write("The test half was looked at while designing (see src/qa/pick_facts.py), so a clean held-out\n"
                 "number needs new questions; that is planned for step 8.\n")
    print(f"[INFO] wrote {REPORT}")


if __name__ == "__main__":
    main()
