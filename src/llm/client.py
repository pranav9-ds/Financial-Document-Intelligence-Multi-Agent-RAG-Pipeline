"""LANTERN course LLM client (Tool Tutorial Part 2, orientation slides, parts 1-4).

Every model and embedding call in your pipeline goes through this module.
Modes: replay (cache only, offline), record (call, then cache), live (call only).
LANTERN_LLM_MODE overrides llm.mode in params.yaml. The code below is the slides' code,
assembled in dependency order (part 1, part 3, part 2, part 4), plus a small adapter at the end.

Changed for this project: embeddings are computed in batches; a Gemini branch in the adapter
(provider: google); the output limit comes from llm.max_tokens; cache files are always UTF-8.
"""
import hashlib, json, os, yaml
from pathlib import Path
P = yaml.safe_load(open("params.yaml", encoding="utf-8"))
PROVIDER = P["llm"]["provider"]
CACHE = Path("data/llm_cache")
CACHE.mkdir(parents=True, exist_ok=True)
MODE = os.environ.get("LANTERN_LLM_MODE", P["llm"]["mode"])

def cache_key(provider, model, messages,
              temperature=0, max_tokens=1024, schema=None):
    payload = {"provider": provider, "model": model,
               "temperature": temperature,
               "max_tokens": max_tokens,
               "messages": messages, "schema": schema}
    canon = json.dumps(payload, sort_keys=True,
                       separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()


LEDGER = "logs/cost_ledger.jsonl"
PRICES = P["llm"]["prices"]   # USD per 1M tokens: [in, out]
CAP = P["budget"]["usd_cap_total"]
class BudgetExceeded(RuntimeError): pass

def usd(model, tin, tout):
    p_in, p_out = PRICES[model]
    return (tin * p_in + tout * p_out) / 1e6

def spent():
    if not os.path.exists(LEDGER): return 0.0
    return sum(json.loads(l)["usd"] for l in open(LEDGER))

def budget_check(model, tin, tout=1024):  # before a live call
    if spent() + usd(model, tin, tout) > CAP:
        raise BudgetExceeded(f"{CAP} USD cap reached")

def ledger(model, tin, tout, stage):      # after a live call
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    row = {"model": model, "in": tin, "out": tout,
           "usd": round(usd(model, tin, tout), 6),
           "stage": stage}
    with open(LEDGER, "a") as fh:
        fh.write(json.dumps(row) + "\n")


# INSTR: your instructor-wrapped provider client
def structured(response_model, messages, model,
               stage="build", **kw):
    schema = response_model.model_json_schema()
    kw.setdefault("max_tokens", P["llm"].get("max_tokens", 1024))   # part of the cache key
    level = P["llm"].get("thinking_level") if PROVIDER == "google" else None
    key = cache_key(PROVIDER, f"{model}@{level}" if level else model, messages,   # new level, new answer
                    schema=schema, **kw)
    f = CACHE / f"{key}.json"
    if f.exists():                          # hit
        return response_model.model_validate_json(
            f.read_text(encoding="utf-8"))
    if MODE == "replay":
        raise RuntimeError(f"cache miss {key}")
    # budget_check and ledger are defined in part 3
    budget_check(model, len(json.dumps(messages)) // 4, kw["max_tokens"])
    out, raw = INSTR.create_with_completion(
        response_model=response_model, model=model,
        messages=messages, **kw)
    if MODE == "record":          # cache before ledger,
        f.write_text(out.model_dump_json(), encoding="utf-8")  # so no re-pay
    u = raw.usage                 # names vary by provider
    ledger(model, u.prompt_tokens,
           u.completion_tokens, stage)
    return out


import numpy as np
EMB = Path("data/embed_cache")
EMB.mkdir(parents=True, exist_ok=True)

def embed(texts, model, compute, batch=64):
    # compute(texts) -> vectors; runs only on a miss, and never in replay.
    # Changed from the kit: misses are computed in batches, not one text at a time.
    files = [EMB / f"{hashlib.sha256(f'{model}|{t}'.encode()).hexdigest()}.npy" for t in texts]
    vecs = {f: np.load(f) for f in set(files) if f.exists()}
    todo = list({f: t for f, t in zip(files, texts) if f not in vecs}.items())
    if todo and MODE == "replay":
        raise RuntimeError(f"embedding cache miss {todo[0][0].name}")
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        for (f, _), v in zip(part, compute([t for _, t in part])):
            vecs[f] = np.asarray(v, dtype=np.float32)
            if MODE == "record":
                np.save(f, vecs[f])
    return np.vstack([vecs[f] for f in files])


# ---------------------------------------------------------------------------
# Adapter (not on the slides): connects to a provider only when a live call is made,
# and normalizes token-usage field names so the code above stays provider-agnostic.
# Live and record modes need: pip install instructor openai   (or anthropic)
# plus OPENAI_API_KEY / ANTHROPIC_API_KEY in your environment. Replay needs neither.
# Gemini (added): pip install "instructor[google-genai]" and set GOOGLE_API_KEY.
import time
from types import SimpleNamespace as _NS

BUSY = (429, 503, 504)                            # rate limit, overloaded, gave up on the reply

def _http_code(e):
    """The HTTP status behind an error, also when instructor has wrapped it."""
    while e is not None:
        if isinstance(getattr(e, "code", None), int):
            return e.code
        e = e.__cause__ or e.__context__
    return None

def _busy(e):
    """The status code, or 'timeout', if waiting and trying again can help, else None."""
    if _http_code(e) in BUSY:
        return str(_http_code(e))
    while e is not None:
        if "Timeout" in type(e).__name__:
            return "timeout"
        e = e.__cause__ or e.__context__
    return None

def _tokens(raw):
    """(input, output) tokens. Gemini reports thinking tokens separately but bills them as output."""
    g = getattr(raw, "usage_metadata", None)
    if g is not None:
        return g.prompt_token_count or 0, (g.candidates_token_count or 0) + (g.thoughts_token_count or 0)
    u = getattr(raw, "usage", None)
    return (getattr(u, "prompt_tokens", None) or getattr(u, "input_tokens", 0) or 0,
            getattr(u, "completion_tokens", None) or getattr(u, "output_tokens", 0) or 0)

class _LazyInstructor:
    _client = None
    _last = None                                  # when the last call started
    def _connect(self):
        if self._client is None:
            import instructor
            if PROVIDER == "openai":
                from openai import OpenAI
                self._client = instructor.from_openai(OpenAI())
            elif PROVIDER == "anthropic":
                from anthropic import Anthropic
                self._client = instructor.from_anthropic(Anthropic())
            elif PROVIDER == "google":
                from google import genai
                key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
                if not key:
                    raise RuntimeError("set GOOGLE_API_KEY (record and live modes need it; replay does not)")
                self._client = instructor.from_genai(genai.Client(
                    api_key=key, http_options={"timeout": 1000 * P["llm"].get("request_timeout_seconds", 90)}),
                    mode=instructor.Mode.JSON)
            else:
                raise ValueError(f"unsupported provider {PROVIDER!r}")
        return self._client
    def _pace(self):
        """Leave llm.min_seconds_between_calls between calls (free-tier rate limits)."""
        gap = P["llm"].get("min_seconds_between_calls", 0)
        if self._last is not None:
            time.sleep(max(0.0, self._last + gap - time.monotonic()))
        self._last = time.monotonic()
    def create_with_completion(self, **kw):
        kw.setdefault("max_tokens", 1024)          # Anthropic requires it
        if PROVIDER == "google":
            kw.setdefault("max_retries", 1)        # one paid call per ledger row, no hidden retries
            kw["messages"] = [{**m, "role": "model"} if m["role"] == "assistant" else m for m in kw["messages"]]
            if P["llm"].get("thinking_level"):
                from google.genai import types
                kw["thinking_config"] = types.ThinkingConfig(thinking_level=P["llm"]["thinking_level"])
        client, waits = self._connect(), list(P["llm"].get("busy_wait_seconds", []))
        while True:
            self._pace()
            try:
                out, raw = client.create_with_completion(**kw)
                break
            except Exception as e:
                if not _busy(e) or not waits:
                    raise
                wait = waits.pop(0)
                print(f"[WARN] {_busy(e)} from {PROVIDER}; waiting {wait}s, then trying again", flush=True)
                time.sleep(wait)
        tin, tout = _tokens(raw)
        return out, _NS(usage=_NS(prompt_tokens=tin, completion_tokens=tout))

INSTR = _LazyInstructor()

def PROVIDER_EMBED(texts, model=None):
    """Hosted embeddings (OpenAI). Called only on a cache miss in record or live mode."""
    from openai import OpenAI
    resp = OpenAI().embeddings.create(model=model or P["llm"]["embed"]["hosted"], input=list(texts))
    return [d.embedding for d in resp.data]
