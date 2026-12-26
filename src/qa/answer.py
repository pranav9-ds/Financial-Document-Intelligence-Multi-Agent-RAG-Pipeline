"""
RAG step 6c - Answer one question from the filings, with every number checked (Lab 18).

    python -m src.qa.answer "What were net sales in Europe in fiscal 2025?" --ticker AAPL --year 2025

    pick facts -> search chunks -> model writes claims -> check every claim
      -> problems? regenerate once with the list -> drop the claims that still fail
      -> the answer with its sources, or "Not disclosed."

From the professor (Lab 18): this loop, one regeneration, dropping what still fails ("partially
abstained"), and no default scope.

Changed:
    - Facts come from the picker (6b), evidence from hybrid search (step 3).
    - A number is "from XBRL" or "from filing text", with the filing and page.
    - Text number and fact are the same item only if metric, member and fiscal year all match.
      Same value: it is shown as XBRL. Different value: it goes back to the model once; if it still
      disagrees, the claim is dropped. Code never rewrites a sentence. Not tagged: only logged.
    - A fact's fiscal year must be one the sentence names, if it names any.
    - A claim without numbers must cite a chunk that search returned.
"""

from __future__ import annotations

import argparse
import json
import re
import sys

from src.llm import client as llm
from src.qa import prompts
from src.qa.lint import check_claim, fact_values, lint, rounds_to, written_step
from src.qa.schemas import Answer

NOT_FOUND = "The filings searched do not answer this question."
SETTINGS = {"k": 10, "max_quote_chars": 400, **((llm.P.get("qa") or {}).get("answer") or {})}


class UnknownScope(ValueError):
    """The ticker or a year is missing or not in the index."""


def pages_text(pages: list[int]) -> str:
    """[7] -> ", p. 7"; [25, 26] -> ", pp. 25-26"; [25, 50] -> ", pp. 25, 50" (not a range)."""
    runs: list[list[int]] = []
    for p in sorted(set(pages)):
        if runs and p == runs[-1][1] + 1:
            runs[-1][1] = p
        else:
            runs.append([p, p])
    if not runs:
        return ""
    text = ", ".join(str(x) if x == y else f"{x}-{y}" for x, y in runs)
    return f", {'p.' if text.isdigit() else 'pp.'} {text}"


class Answerer:
    def __init__(self, picker, retriever, generate=None, model: str | None = None):
        self.picker, self.retriever = picker, retriever
        self.generate = generate or (lambda messages: llm.structured(
            Answer, messages, model or llm.P["llm"]["models"]["large"], stage="answer"))
        self.scopes = {(c["ticker"], c["fiscal_year"]) for c in retriever.chunks}

    def ask(self, question: str, ticker: str, years: list[int]) -> dict:
        years = sorted(set(years or []))
        if not question.strip():
            raise ValueError("the question is empty")
        if not ticker or not years or any((ticker, y) not in self.scopes for y in years):
            raise UnknownScope(f"unknown scope {ticker!r} {years}; available: {sorted(self.scopes)}")
        vocab = self.picker.store.vocab
        facts = {f["fact_id"]: {**f, "percent": bool(vocab[f["metric"]].get("percent"))}
                 for f in self.picker.pick(question, ticker, years)}
        chunks = {c["chunk_id"]: c for c in self.retriever.search(question, ticker, years, k=SETTINGS["k"])}
        log = {"picked_facts": list(facts), "chunks": list(chunks), "regenerated": False,
               "draft_problems": [], "dropped": []}

        messages = prompts.answer_messages(question, ticker, years, list(facts.values()), list(chunks.values()))
        answer = self.generate(messages)
        good, bad = self.review(answer, facts, chunks, years)
        if bad:
            log.update(regenerated=True, draft_problems=bad)
            first = good
            answer = self.generate(prompts.regenerate_messages(messages, answer.model_dump_json(), bad))
            good, bad = self.review(answer, facts, chunks, years)
            log["dropped"] = bad
            if not good and not answer.abstained:
                good = first                       # the second try lost claims that had passed
                log["dropped"] = bad or log["draft_problems"]
        return self.result(question, ticker, years, answer, good, facts, chunks, log)

    def review(self, answer: Answer, facts: dict, chunks: dict, years: list[int]) -> tuple[list[dict], list[dict]]:
        """(claims that pass, claims with problems). An abstained answer has neither."""
        good, bad = [], []
        for c in [] if answer.abstained else answer.claims:
            claim = c.model_dump()
            for n in claim["numbers"]:
                if n["fact_id"]:                   # facts first: a second, text source is not needed
                    n.update(chunk_id=None, quote=None)
                else:
                    self.prefer_fact(n, claim["text"], facts)
            problems = check_claim(claim, facts, chunks, years, SETTINGS["max_quote_chars"])
            problems += [p for n in claim["numbers"] for p in self.disagreement(n, facts)]
            problems += self.year_problems(claim, facts)
            unknown = [i for i in claim["chunk_ids"] if i not in chunks]
            claim["chunk_ids"] = [i for i in dict.fromkeys(claim["chunk_ids"]) if i in chunks]
            if not claim["numbers"] and not claim["chunk_ids"]:
                problems.append(f"cites chunks that search did not return: {unknown}" if unknown
                                else "a claim without numbers needs a chunk_id that supports it")
            if problems:
                bad.append({"text": claim["text"], "problems": problems})
            else:
                good.append(claim)
        return good, bad

    @staticmethod
    def same_item(n: dict, facts: dict) -> dict | None:
        """The fact with the same metric, member and fiscal year as a tagged text number."""
        if not n.get("metric") or not n.get("fiscal_year"):
            return None
        key = (n["metric"], (n["member"] or "").lower(), n["fiscal_year"])
        return next((f for f in facts.values()
                     if (f["metric"], (f["member"] or "").lower(), f["fiscal_year"]) == key), None)

    def prefer_fact(self, n: dict, text: str, facts: dict) -> None:
        """A text number that is the same item as a fact, with the same value, is shown as XBRL."""
        f, step = self.same_item(n, facts), written_step(n["value"], text)
        if f and step and any(rounds_to(v, n["value"], step) for v in fact_values(f["value"], f["percent"])):
            n.update(fact_id=f["fact_id"], chunk_id=None, quote=None)

    def disagreement(self, n: dict, facts: dict) -> list[str]:
        f = None if n["fact_id"] else self.same_item(n, facts)
        if not f:
            return []
        return [f"{n['value']:g} is tagged as the same item as fact {f['fact_id']} ({f['printed']}) but differs from "
                "it; use the fact and say that the filing text shows another number, or clear metric, member and "
                "fiscal_year if it is a different item"]

    @staticmethod
    def year_problems(claim: dict, facts: dict) -> list[str]:
        named = {int(y) for y in re.findall(r"(?<![\d,.$])(20\d\d)(?![\d,]\d|\.\d)", claim["text"])}
        used = [facts[n["fact_id"]] for n in claim["numbers"] if n["fact_id"] in facts]
        return [f"fact {f['fact_id']} is for fiscal {f['fiscal_year']}, but the sentence names {sorted(named)}"
                for f in used if named and f["fiscal_year"] not in named]

    def result(self, question, ticker, years, answer, good, facts, chunks, log) -> dict:
        claims, notes = [], []
        for c in good:
            numbers = []
            for n in c["numbers"]:
                if n["fact_id"]:
                    f = facts[n["fact_id"]]
                    numbers.append({"value": n["value"], "source": "from XBRL", "fact_id": f["fact_id"],
                                    "printed": f["printed"], "filing": f["filing_year"],
                                    "pages": f["citation"].get("pages") or []})
                    if f.get("restated"):
                        r = f["restated"]
                        notes.append(f"{f['label']} for fiscal {f['fiscal_year']}: this is the number from that year's "
                                     f"own 10-K; the fiscal {r['filing_year']} 10-K shows {r['printed']}.")
                else:
                    k = chunks[n["chunk_id"]]
                    numbers.append({"value": n["value"], "source": "from filing text", "chunk_id": k["chunk_id"],
                                    "quote": n["quote"], "filing": k["fiscal_year"], "pages": k["pages"],
                                    "table": k["chunk_type"] == "table"})
            sources = [f"{n['source']}: FY{n['filing']} 10-K{pages_text(n['pages'])}" for n in numbers]
            if not numbers:
                sources = [f"FY{chunks[i]['fiscal_year']} 10-K{pages_text(chunks[i]['pages'])}" for i in c["chunk_ids"]]
            claims.append({"text": c["text"], "numbers": numbers, "chunk_ids": c["chunk_ids"],
                           "sources": list(dict.fromkeys(sources))})
        text_numbers = [n for c in claims for n in c["numbers"] if "chunk_id" in n]
        log["text_numbers"] = len(text_numbers)
        log["text_numbers_from_tables"] = sum(n["table"] for n in text_numbers)
        # Text numbers the model did not tag while facts were on hand: we cannot tell, so only log them.
        log["cannot_tell"] = [n["value"] for c in good for n in c["numbers"]
                              if facts and not n["fact_id"] and not (n["metric"] and n["fiscal_year"])]
        reason = None
        if not claims:
            reason = (answer.abstain_reason or "").strip()
            if not answer.abstained or not reason or lint(reason, []):
                reason = NOT_FOUND                 # no unchecked numbers in the reason either
            if not reason.lower().startswith("not disclosed"):
                reason = f"Not disclosed. {reason}"
        status = "not disclosed" if not claims else "partially abstained" if log["dropped"] else "answered"
        return {"question": question, "ticker": ticker, "years": years, "status": status, "claims": claims,
                "reason": reason, "notes": list(dict.fromkeys(notes)), "log": log}


def render(r: dict) -> str:
    if r["status"] == "not disclosed":
        return r["reason"]
    lines = [f"{c['text']} [{'; '.join(c['sources'])}]" for c in r["claims"]]
    if r["status"] == "partially abstained":
        lines.append("(Part of the answer was left out because it could not be checked.)")
    return "\n".join(lines + [f"Note: {n}" for n in r["notes"]])


def load() -> Answerer:
    from src.facts import FactStore
    from src.qa.pick_facts import FactPicker
    from src.retrieve import Retriever
    return Answerer(FactPicker(FactStore()), Retriever("block"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Answer one question from the filings")
    ap.add_argument("question")
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--year", type=int, nargs="+", required=True)
    ap.add_argument("--json", action="store_true", help="print the full record")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        r = load().ask(a.question, a.ticker, a.year)
    except UnknownScope as e:
        raise SystemExit(f"[ERROR] {e}")
    if a.json:
        print(json.dumps(r, indent=2, ensure_ascii=False))
        return
    print(f"Q: {r['question']}\n{render(r)}\n")
    g = r["log"]
    print(f"[INFO] {r['status']} | facts given: {len(g['picked_facts'])} | chunks given: {len(g['chunks'])} | "
          f"regenerated: {g['regenerated']} | dropped claims: {len(g['dropped'])} | "
          f"numbers from filing text: {g['text_numbers']} ({g['text_numbers_from_tables']} from table rows)")
    for p in g["draft_problems"]:
        print(f"[INFO] first draft: {p['text']!r}: {'; '.join(p['problems'])}")


if __name__ == "__main__":
    main()
