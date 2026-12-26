"""
RAG step 6b - Pick the few facts a question needs from the XBRL fact table.

Lab 18 says: "Look up facts for the metrics and periods the question implies, scoped by deal, and
pass them with their fact_ids." The professor's notebook passes all 17 seller facts; we have
1,750, so we pick. No LLM and no SQL: the question is matched against the 47 vocab entries.

    1. Words: lowercase, drop common words, strip end-forms ("sales" -> "sal", "inventories" -> "inventory").
    2. Score each metric by the words its name and label share with the question; rare words count more
       (IDF over the 47 metrics).
    3. Keep up to max_metrics metrics scoring at least min_score. None above it -> no facts.
    4. Member: if the question names one of the metric's members ("Europe", "iPad"), look that up;
       otherwise the total. A member that only repeats the metric's own name ("Commercial Paper"
       for commercial_paper, "Cash" for cash) is not a choice of segment and is ignored.
    5. Look up each kept metric for every year in the question's scope.

min_score and max_metrics are chosen on the tune half of data/eval/fact_labels.csv only
(src/qa/evaluate_picker.py), which also reports two-fold cross-validation.

Designs tried (two-fold cross-validation, held-out recall / wrong picks over 71 questions):
    sum of matched weights (this file, without the member fix)   23/29 = 0.793 / 6
    share of the metric's words matched                          19/29 = 0.655 / 10
    sum, plus "all label words in the question" always passes   19/29 = 0.655 / 3
    sum, plus that rule only for metrics that cannot reach the
        threshold (unstable: the set changes with the threshold) 18/29 = 0.621 / 5
    sum + member fix (this file)                                 24/29 = 0.828 / 5

Known limits:
    1. Four metrics have short labels that cannot add up to min_score even when every word matches:
       inventories, net_income, total_assets, total_liabilities. They are never picked.
    2. Word gaps: "buying back its own stock" or "earn before tax outside the U.S." share no words
       with the matching labels. No synonyms were added, so these are missed.
    3. Chosen on 37 questions; a clean number needs new questions (planned for step 8).
"""

from __future__ import annotations

import math
import re

import yaml

STOP = set("""a an and are as at be been by can could did do does for from had has have how in into is it its
of on or our over than that the their them then there these this those to was were what when where which who
whom why will with would apple apple's company company's fiscal year years end ended during much many
""".split())


def stem(word: str) -> str:
    """A tiny, general stemmer: one end-form, then a trailing 'e'."""
    w = word
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    else:
        for suffix in ("ings", "ing", "ed", "es", "s"):
            if w.endswith(suffix) and len(w) - len(suffix) >= 3 and not w.endswith("ss"):
                w = w[: -len(suffix)]
                break
    return w[:-1] if w.endswith("e") and len(w) > 3 else w


def words(text: str) -> set[str]:
    """Content words of a text, stemmed. Numbers and common words are dropped."""
    text = text.lower().replace("_", " ").replace("’", "'")
    return {stem(w) for w in re.findall(r"[a-z][a-z&'.-]*[a-z]|[a-z]", text)
            if w not in STOP and w.rstrip("'s") not in STOP}


class FactPicker:
    def __init__(self, store, min_score: float | None = None, max_metrics: int | None = None):
        self.store = store
        p = _params()
        self.min_score = p.get("min_score", 6.8099) if min_score is None else min_score
        self.max_metrics = p.get("max_metrics", 1) if max_metrics is None else max_metrics
        self.metric_words = {m: words(m) | words(v["label"]) for m, v in store.vocab.items()}
        n = len(self.metric_words)
        df: dict[str, int] = {}
        for ws in self.metric_words.values():
            for w in ws:
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log(n / c) + 1.0 for w, c in df.items()}   # +1 keeps every match above 0

    def scores(self, question: str) -> list[tuple[float, str]]:
        """(score, metric) for every metric sharing a word with the question, highest first."""
        q = words(question)
        out = [(round(sum(self.idf[w] for w in ws & q), 4), m) for m, ws in self.metric_words.items() if ws & q]
        return sorted(out, key=lambda x: (-x[0], x[1]))

    def member_for(self, metric: str, ticker: str, years: list[int], question: str) -> str | None:
        """The member the question names, preferring the longest name ("Greater China" over "China")."""
        q = words(question)
        names = {name for y in years for name in self.store.members(metric, ticker, y)}
        own = self.metric_words[metric]
        hits = [name for name in names if words(name) and words(name) <= q and not words(name) <= own]
        return max(hits, key=lambda name: (len(words(name)), name)) if hits else None

    def pick(self, question: str, ticker: str, years: list[int]) -> list[dict]:
        """Facts for the question, each with the score that selected its metric."""
        if not ticker or not years:
            raise ValueError("pick() needs a ticker and at least one year")
        facts = []
        for score, metric in [s for s in self.scores(question) if s[0] >= self.min_score][: self.max_metrics]:
            member = self.member_for(metric, ticker, years, question)
            for y in years:
                f = self.store.lookup(metric, ticker, y, member)
                if f:
                    facts.append({**f, "score": score})
        return facts


def _params() -> dict:
    try:
        with open("params.yaml", encoding="utf-8") as fh:
            return ((yaml.safe_load(fh) or {}).get("qa") or {}).get("picker") or {}
    except FileNotFoundError:
        return {}
