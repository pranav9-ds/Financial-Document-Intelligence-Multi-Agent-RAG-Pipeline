"""
RAG step 6c-1 - One tiny structured call, to check that the provider, cache and ledger work.

    python -m src.llm.check        # record mode: calls Gemini once, then the cache answers
    $env:LANTERN_LLM_MODE = "replay"; python -m src.llm.check     # cache only: no key, no network
"""
import json
import os
import time
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from src.llm import client as llm


class Check(BaseModel):
    metric: str
    value: float
    fiscal_year: int
    note: Optional[str] = None


MESSAGES = [{"role": "system", "content": "Copy the figure from the sentence. Give value in full US dollars."},
            {"role": "user", "content": "Example Corp's net sales were $1,250 million in fiscal 2025."}]


def find_model(model: str) -> None:
    """A quick look-up (no text generated): is the key accepted and does the model exist?"""
    from google import genai
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("[ERROR] GOOGLE_API_KEY is not set in this window")
    start = time.monotonic()
    google = genai.Client(api_key=key, http_options={"timeout": 20000})   # keep it: an unused client closes itself
    try:
        found = google.models.get(model=model)
        print(f"[INFO] key accepted, model found: {found.name} ({time.monotonic() - start:.1f}s)", flush=True)
    except Exception as e:
        raise SystemExit(f"[ERROR] model look-up failed after {time.monotonic() - start:.1f}s: "
                         f"{type(e).__name__}: {str(e)[:300]}")


def main() -> None:
    model, ledger = llm.P["llm"]["models"]["large"], Path(llm.LEDGER)
    count = lambda: len(ledger.read_text().splitlines()) if ledger.exists() else 0
    before = count()
    if llm.PROVIDER == "google" and llm.MODE != "replay":
        find_model(model)
        print(f"[INFO] asking {model} (time limit {llm.P['llm'].get('request_timeout_seconds', 90)}s per try)", flush=True)
    start = time.monotonic()
    try:
        out = llm.structured(Check, MESSAGES, model, stage="check")
    except Exception as e:
        raise SystemExit(f"[ERROR] {type(e).__name__} after {time.monotonic() - start:.0f}s: {str(e)[:500]}")
    print(f"[INFO] reply after {time.monotonic() - start:.1f}s")
    print(f"[INFO] mode {llm.MODE} | {llm.PROVIDER} | {model}")
    print(f"[INFO] answer: {out.model_dump()}")
    print(f"[INFO] figures correct: {out.value == 1250e6 and out.fiscal_year == 2025}")
    if count() > before:
        print(f"[INFO] called the API; ledger row: {json.loads(ledger.read_text().splitlines()[-1])}")
    else:
        print("[INFO] answered from the cache, no API call")


if __name__ == "__main__":
    main()
