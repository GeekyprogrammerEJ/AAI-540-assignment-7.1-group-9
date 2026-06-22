"""Grounding / faithfulness: is the generated answer supported by the
retrieved context, or is the model hallucinating?

Two estimators:

* ``lexical_grounding`` -- pure-Python. Fraction of the answer's content tokens
  that also appear in the retrieved context. Cheap, no deps, no LLM; a useful
  smoke-test and the only option when models aren't installed.
* ``embedding_grounding`` -- cosine similarity between the answer embedding and
  the retrieved-context embedding(s) using the same BAAI/bge model the system
  retrieves with. Closer to true semantic faithfulness. Needs the embedder.

Neither replaces human evaluation of correctness -- they flag answers that
drift away from the sources, which is exactly the "hallucination rate" signal
the design document asks for.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from text_utils import tokenize


def lexical_grounding(answer: str, contexts: Sequence[str]) -> Optional[float]:
    """Share of the answer's content tokens that are present in the context.

    1.0 -> every content word is traceable to a retrieved verse.
    Near 0 -> the answer introduces vocabulary absent from the sources.
    Returns ``None`` if the answer has no content tokens.
    """
    ans = tokenize(answer)
    if not ans:
        return None
    ctx_vocab = set()
    for c in contexts:
        ctx_vocab.update(tokenize(c))
    supported = sum(1 for t in ans if t in ctx_vocab)
    return supported / len(ans)


def embedding_grounding(
    answer: str,
    contexts: Sequence[str],
    embedder,
    reduce: str = "max",
) -> Optional[float]:
    """Cosine similarity between the answer and the retrieved context.

    ``embedder`` is a SentenceTransformer-like object with ``.encode``.
    ``reduce`` = "max" (best supporting passage) or "mean" (overall support).
    """
    import numpy as np  # local import: only needed on the full run

    if not contexts:
        return None
    vecs = embedder.encode(
        [answer, *contexts], normalize_embeddings=True, convert_to_numpy=True
    )
    a, ctx = vecs[0], vecs[1:]
    sims = ctx @ a  # normalised -> dot product is cosine
    if reduce == "mean":
        return float(np.mean(sims))
    return float(np.max(sims))


def grounding_report(
    answer: str, contexts: List[str], embedder=None
) -> dict:
    out = {"lexical_grounding": lexical_grounding(answer, contexts)}
    if embedder is not None:
        out["embedding_grounding_max"] = embedding_grounding(
            answer, contexts, embedder, reduce="max"
        )
        out["embedding_grounding_mean"] = embedding_grounding(
            answer, contexts, embedder, reduce="mean"
        )
    return out
