"""Information-retrieval metrics for RAG evaluation.

Pure-Python, stdlib-only, deterministic -> unit-testable without any model
weights, faiss, or network access.

Conventions
-----------
* ``ranked``   : list of *result keys*, best-first. Keys must be hashable
                 (we use tuples like ``("2", "47")`` for BG verses or
                 ``("canto7", "5")`` for SB chapters). The list MAY contain
                 duplicate keys -- e.g. several Srimad Bhagavatam chunks that
                 belong to the same ``(canto, chapter)``.
* ``relevant`` : a ``set`` of relevant keys (the ground truth for one query).

Design choices (documented so graders can reproduce the numbers)
----------------------------------------------------------------
* **precision@k** counts every retrieved *slot* in the top-k that hits a
  relevant key, divided by ``min(k, len(ranked))``. A duplicate relevant key
  still occupies a slot the user sees, so it counts each time.
* **recall@k / MRR / AP@k / nDCG@k** are *set-oriented*: a relevant key is
  credited only the first time it appears (later duplicates add nothing),
  because the ground truth is a set of distinct relevant units.
* When ``relevant`` is empty the recall-style metrics are undefined and return
  ``None``; aggregation skips ``None`` so a BG-only question does not drag down
  the SB averages.
"""

from __future__ import annotations

import math
from typing import Hashable, Iterable, Optional, Sequence


Key = Hashable


def _topk(ranked: Sequence[Key], k: int) -> Sequence[Key]:
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    return ranked[:k]


def precision_at_k(ranked: Sequence[Key], relevant: Iterable[Key], k: int) -> float:
    """Fraction of the top-k retrieved slots that are relevant."""
    relevant = set(relevant)
    topk = _topk(ranked, k)
    if not topk:
        return 0.0
    hits = sum(1 for key in topk if key in relevant)
    return hits / min(k, len(topk))


def recall_at_k(
    ranked: Sequence[Key], relevant: Iterable[Key], k: int
) -> Optional[float]:
    """Fraction of the distinct relevant keys found within the top-k.

    Returns ``None`` when there are no relevant items (undefined recall).
    """
    relevant = set(relevant)
    if not relevant:
        return None
    found = set(_topk(ranked, k)) & relevant
    return len(found) / len(relevant)


def f1_at_k(
    ranked: Sequence[Key], relevant: Iterable[Key], k: int
) -> Optional[float]:
    relevant = set(relevant)
    p = precision_at_k(ranked, relevant, k)
    r = recall_at_k(ranked, relevant, k)
    if r is None:
        return None
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def hit_at_k(ranked: Sequence[Key], relevant: Iterable[Key], k: int) -> float:
    """1.0 if any relevant key appears in the top-k, else 0.0 (a.k.a. Hit@k)."""
    relevant = set(relevant)
    return 1.0 if (set(_topk(ranked, k)) & relevant) else 0.0


def reciprocal_rank(ranked: Sequence[Key], relevant: Iterable[Key]) -> Optional[float]:
    """1 / (rank of the first relevant key). 0.0 if none retrieved.

    Returns ``None`` when there are no relevant items.
    """
    relevant = set(relevant)
    if not relevant:
        return None
    for i, key in enumerate(ranked, start=1):
        if key in relevant:
            return 1.0 / i
    return 0.0


def average_precision_at_k(
    ranked: Sequence[Key], relevant: Iterable[Key], k: int
) -> Optional[float]:
    """Average Precision at k (the per-query term that MAP averages).

    Each distinct relevant key is credited once, at the rank of its first
    appearance, with the running precision at that rank. Normalised by the
    number of relevant keys that could be found within k.
    """
    relevant = set(relevant)
    if not relevant:
        return None
    topk = _topk(ranked, k)
    seen: set = set()
    hit_count = 0
    precision_sum = 0.0
    for i, key in enumerate(topk, start=1):
        if key in relevant and key not in seen:
            seen.add(key)
            hit_count += 1
            precision_sum += hit_count / i
    denom = min(len(relevant), k)
    return precision_sum / denom if denom else None


def ndcg_at_k(
    ranked: Sequence[Key], relevant: Iterable[Key], k: int
) -> Optional[float]:
    """Normalised DCG at k with binary relevance (first occurrence credited)."""
    relevant = set(relevant)
    if not relevant:
        return None
    topk = _topk(ranked, k)
    seen: set = set()
    dcg = 0.0
    for i, key in enumerate(topk, start=1):
        if key in relevant and key not in seen:
            seen.add(key)
            dcg += 1.0 / math.log2(i + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else None


# --- the standard bundle computed for one query at one k --------------------

def evaluate_query(
    ranked: Sequence[Key], relevant: Iterable[Key], k: int
) -> dict:
    """All metrics for a single (query, k). Values may be ``None``."""
    relevant = set(relevant)
    return {
        f"precision@{k}": precision_at_k(ranked, relevant, k),
        f"recall@{k}": recall_at_k(ranked, relevant, k),
        f"f1@{k}": f1_at_k(ranked, relevant, k),
        f"hit@{k}": hit_at_k(ranked, relevant, k),
        f"mrr@{k}": reciprocal_rank(ranked[:k], relevant),
        f"map@{k}": average_precision_at_k(ranked, relevant, k),
        f"ndcg@{k}": ndcg_at_k(ranked, relevant, k),
    }


def aggregate(per_query: Sequence[dict]) -> dict:
    """Macro-average each metric across queries, skipping ``None`` values.

    Also records how many queries contributed to each metric (``n`` suffix),
    so a reader can tell a true 0.0 from "no queries had ground truth here".
    """
    if not per_query:
        return {}
    keys: list = []
    for row in per_query:
        for key in row:
            if key not in keys:
                keys.append(key)
    out: dict = {}
    for key in keys:
        vals = [row[key] for row in per_query if row.get(key) is not None]
        if vals:
            out[key] = sum(vals) / len(vals)
            out[f"{key}__n"] = len(vals)
        else:
            out[key] = None
            out[f"{key}__n"] = 0
    return out
