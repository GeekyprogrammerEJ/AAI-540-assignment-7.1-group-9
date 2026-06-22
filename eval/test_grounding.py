"""Tests for the grounding metrics. Pure-Python path runs with no models;
the embedding path is exercised with a tiny deterministic fake embedder
(numpy only), so it needs no torch / sentence-transformers / network.
"""

import numpy as np
import pytest

from grounding import embedding_grounding, lexical_grounding
from text_utils import tokenize


def approx(x):
    return pytest.approx(x, abs=1e-4)


def test_lexical_partial():
    # tokens: alpha, beta, gamma ; context has alpha, beta -> 2/3
    assert lexical_grounding("alpha beta gamma", ["alpha beta"]) == approx(2 / 3)


def test_lexical_full():
    assert lexical_grounding("alpha beta", ["alpha beta gamma"]) == approx(1.0)


def test_lexical_none_supported():
    assert lexical_grounding("zeta", ["alpha beta"]) == approx(0.0)


def test_lexical_no_content_tokens_returns_none():
    # everything is a stopword -> undefined
    assert lexical_grounding("the and of", ["alpha"]) is None


def test_lexical_empty_context():
    assert lexical_grounding("alpha", []) == approx(0.0)


class _FakeEmbedder:
    """Deterministic bag-of-tokens vectors, normalised. numpy only."""

    dim = 16

    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True):
        vecs = []
        for t in texts:
            v = np.zeros(self.dim)
            for tok in tokenize(t):
                v[sum(ord(c) for c in tok) % self.dim] += 1.0
            n = np.linalg.norm(v)
            if normalize_embeddings and n > 0:
                v = v / n
            vecs.append(v)
        return np.array(vecs)


def test_embedding_identical_is_one():
    emb = _FakeEmbedder()
    assert embedding_grounding("alpha beta", ["alpha beta"], emb) == approx(1.0)


def test_embedding_max_ge_mean():
    emb = _FakeEmbedder()
    contexts = ["alpha beta", "totally different words here"]
    mx = embedding_grounding("alpha beta", contexts, emb, reduce="max")
    mn = embedding_grounding("alpha beta", contexts, emb, reduce="mean")
    assert mx >= mn


def test_embedding_empty_contexts_none():
    assert embedding_grounding("alpha", [], _FakeEmbedder()) is None
