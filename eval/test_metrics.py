"""Unit tests for the IR metrics. Runnable with no models/deps: ``pytest eval``.

Expected values are hand-computed in the comments so the math is auditable.
"""

import math

import pytest

from metrics import (
    aggregate,
    average_precision_at_k,
    evaluate_query,
    f1_at_k,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

RANKED = ["a", "b", "c", "d", "e"]
REL = {"a", "c"}  # relevant at ranks 1 and 3


def approx(x):
    return pytest.approx(x, abs=1e-4)


def test_precision_at_k():
    assert precision_at_k(RANKED, REL, 1) == approx(1.0)      # [a] -> 1/1
    assert precision_at_k(RANKED, REL, 3) == approx(2 / 3)    # [a,b,c] -> 2/3
    assert precision_at_k(RANKED, REL, 5) == approx(2 / 5)    # 2 hits / 5


def test_precision_divides_by_min_k_len():
    # only one item retrieved, k=3 -> divide by 1, not 3
    assert precision_at_k(["a"], {"a"}, 3) == approx(1.0)


def test_recall_at_k():
    assert recall_at_k(RANKED, REL, 1) == approx(0.5)   # found {a}/{a,c}
    assert recall_at_k(RANKED, REL, 3) == approx(1.0)   # found {a,c}
    assert recall_at_k(RANKED, REL, 5) == approx(1.0)


def test_recall_undefined_when_no_relevant():
    assert recall_at_k(RANKED, set(), 3) is None
    assert f1_at_k(RANKED, set(), 3) is None
    assert reciprocal_rank(RANKED, set()) is None
    assert average_precision_at_k(RANKED, set(), 3) is None
    assert ndcg_at_k(RANKED, set(), 3) is None


def test_hit_at_k():
    assert hit_at_k(RANKED, REL, 1) == 1.0
    assert hit_at_k(["b", "d"], REL, 2) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(RANKED, REL) == approx(1.0)          # a at rank 1
    assert reciprocal_rank(["b", "a", "c"], REL) == approx(0.5)  # a at rank 2
    assert reciprocal_rank(["x", "y"], REL) == approx(0.0)       # none found


def test_average_precision():
    # top3 [a,b,c]: a@1 -> 1.0 ; c@3 -> 2/3 ; sum=1.6667 ; denom=min(2,3)=2
    assert average_precision_at_k(RANKED, REL, 3) == approx((1.0 + 2 / 3) / 2)


def test_ndcg():
    # dcg = 1/log2(2) + 1/log2(4) = 1.0 + 0.5
    # idcg = 1/log2(2) + 1/log2(3)
    dcg = 1.0 + 0.5
    idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert ndcg_at_k(RANKED, REL, 3) == approx(dcg / idcg)


def test_duplicate_keys_sb_style():
    # two chunks of the same relevant chapter, then two irrelevant
    ranked = ["x", "x", "y", "z"]
    rel = {"x"}
    # precision@2: both slots hit -> 2/2 = 1.0
    assert precision_at_k(ranked, rel, 2) == approx(1.0)
    # recall@2: one distinct relevant key found / one relevant -> 1.0
    assert recall_at_k(ranked, rel, 2) == approx(1.0)
    # AP@2: credit x once at rank 1 -> 1.0 ; denom=min(1,2)=1
    assert average_precision_at_k(ranked, rel, 2) == approx(1.0)
    # nDCG@2: gain only at first occurrence
    assert ndcg_at_k(ranked, rel, 2) == approx(1.0)


def test_no_relevant_retrieved():
    ranked, rel = ["a", "b"], {"z"}
    assert precision_at_k(ranked, rel, 2) == approx(0.0)
    assert recall_at_k(ranked, rel, 2) == approx(0.0)
    assert reciprocal_rank(ranked, rel) == approx(0.0)
    assert average_precision_at_k(ranked, rel, 2) == approx(0.0)
    assert ndcg_at_k(ranked, rel, 2) == approx(0.0)


def test_k_must_be_positive():
    with pytest.raises(ValueError):
        precision_at_k(RANKED, REL, 0)


def test_evaluate_query_bundle():
    row = evaluate_query(RANKED, REL, 3)
    assert row["precision@3"] == approx(2 / 3)
    assert row["recall@3"] == approx(1.0)
    assert row["hit@3"] == 1.0


def test_aggregate_skips_none():
    rows = [{"recall@3": 1.0}, {"recall@3": None}, {"recall@3": 0.5}]
    agg = aggregate(rows)
    assert agg["recall@3"] == approx(0.75)   # mean of 1.0 and 0.5
    assert agg["recall@3__n"] == 2           # only two queries contributed


def test_aggregate_all_none():
    agg = aggregate([{"recall@3": None}, {"recall@3": None}])
    assert agg["recall@3"] is None
    assert agg["recall@3__n"] == 0
