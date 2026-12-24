"""Tests for the embedding cache in src/llm/client.py (no model download needed)."""
import numpy as np
import pytest

from src.llm import client as llm


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "EMB", tmp_path)
    monkeypatch.setattr(llm, "MODE", "record")
    calls = []

    def compute(texts):
        calls.extend(texts)
        return [[len(t), 1.0] for t in texts]
    return calls, compute


def test_each_text_is_embedded_once_and_order_is_kept(cache):
    calls, compute = cache
    first = llm.embed(["aaa", "b", "aaa"], "m", compute, batch=1)
    again = llm.embed(["b", "aaa", "cc"], "m", compute)
    assert first[:, 0].tolist() == [3, 1, 3] and again[:, 0].tolist() == [1, 3, 2]
    assert calls == ["aaa", "b", "cc"]


def test_replay_never_computes(cache, monkeypatch):
    calls, compute = cache
    llm.embed(["a"], "m", compute)
    monkeypatch.setattr(llm, "MODE", "replay")
    assert np.allclose(llm.embed(["a"], "m", compute), [[1, 1]])
    with pytest.raises(RuntimeError, match="cache miss"):
        llm.embed(["new text"], "m", compute)
    assert calls == ["a"]
