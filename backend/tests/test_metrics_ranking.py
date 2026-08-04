"""Tests for graded relevance ranking metrics in metrics/ranking.py."""

import math

import pytest

from backend.evaluation.metrics.ranking import (
    NoLabelsError,
    average_precision,
    hit_rate_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_precision_at_k_basic():
    """Precision@k is the fraction of the top-k results that are relevant."""
    ranked = ["a", "b", "c", "d"]
    judgments = {"a": 3, "c": 2}
    assert precision_at_k(ranked, judgments, k=2) == 0.5
    assert precision_at_k(ranked, judgments, k=4) == 0.5


def test_precision_empty_ranking_returns_zero():
    """An empty ranked list yields precision 0.0 instead of dividing by zero."""
    assert precision_at_k([], {"a": 1}, k=5) == 0.0


def test_recall_at_k_basic():
    """Recall@k is the fraction of all relevant items captured in the top-k."""
    ranked = ["a", "b", "c", "d"]
    judgments = {"a": 3, "c": 2, "d": 1}
    assert recall_at_k(ranked, judgments, k=2) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, judgments, k=4) == 1.0


def test_hit_rate_at_k():
    """Hit rate is 1.0 if any relevant item appears in the top-k, else 0.0."""
    judgments = {"a": 1}
    assert hit_rate_at_k(["b", "c", "a"], judgments, k=2) == 0.0
    assert hit_rate_at_k(["b", "c", "a"], judgments, k=3) == 1.0


def test_mrr_first_hit_position():
    """MRR is the reciprocal rank of the first relevant hit."""
    judgments = {"c": 1}
    assert mrr(["a", "b", "c", "d"], judgments) == pytest.approx(1 / 3)
    assert mrr(["c", "b"], judgments) == 1.0
    assert mrr(["a", "b"], judgments) == 0.0


def test_average_precision_hand_calculated():
    """Average precision matches a manually worked-out example."""
    # relevant = {a, c}; ranked = [a, b, c, d]
    # hit at rank 1: precision 1/1 = 1.0
    # hit at rank 3: precision 2/3 = 0.667
    # AP = (1.0 + 0.667) / 2 = 0.8333
    ranked = ["a", "b", "c", "d"]
    judgments = {"a": 2, "c": 1}
    assert average_precision(ranked, judgments) == pytest.approx((1.0 + 2 / 3) / 2)


def test_ndcg_at_k_hand_calculated():
    """nDCG@k equals 1.0 when the ranking already matches the ideal grade order."""
    # 3 docs, judgments = {a: 3, b: 0, c: 2}, k=2, ranked = [a, c, b]
    # DCG@2 = (2^3-1)/log2(2) + (2^2-1)/log2(3) = 7/1 + 3/1.58496 = 7 + 1.8928 = 8.8928
    # ideal order by grade: [3, 2] (b's 0 excluded from ideal top-2 by construction, but
    # idcg here just sorts all grades desc and takes top k): [3, 2, 0][:2] = [3, 2]
    # IDCG@2 = same as DCG@2 since ranked already achieves the ideal order = 8.8928
    ranked = ["a", "c", "b"]
    judgments = {"a": 3, "b": 0, "c": 2}
    dcg = (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3)
    idcg = dcg  # ranked list already matches ideal order
    assert ndcg_at_k(ranked, judgments, k=2) == pytest.approx(dcg / idcg)


def test_ndcg_at_k_worst_order():
    """nDCG@k drops below 1.0 when the highest-graded doc is ranked outside k."""
    # same docs, worst-case order: [b, c, a]
    ranked = ["b", "c", "a"]
    judgments = {"a": 3, "b": 0, "c": 2}
    dcg = (2**2 - 1) / math.log2(3)  # only c contributes within k=2
    idcg = (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3)
    assert ndcg_at_k(ranked, judgments, k=2) == pytest.approx(dcg / idcg)


def test_ndcg_empty_ranking_returns_zero():
    """An empty ranked list yields nDCG 0.0."""
    assert ndcg_at_k([], {"a": 1}, k=5) == 0.0


def test_no_positive_labels_raises():
    """Metrics raise NoLabelsError when judgments contain no relevant (>0) doc."""
    with pytest.raises(NoLabelsError):
        precision_at_k(["a", "b"], {"a": 0, "b": 0}, k=2)
    with pytest.raises(NoLabelsError):
        ndcg_at_k(["a", "b"], {"a": 0}, k=2)
