"""Tests for score normalization, RRF, and HybridRetriever in retrieval/fusion.py."""

from backend.retrieval.base import Document, SearchResult
from backend.retrieval.fusion import (
    HybridRetriever,
    min_max_normalize,
    normalize,
    reciprocal_rank_fusion,
    z_score_normalize,
)


def _result(team_id, score, rank, retriever_name="r"):
    return SearchResult(
        team_id=team_id, score=score, rank=rank, retriever_name=retriever_name, sport="s", league="l"
    )


def test_min_max_normalize_constant_scores_do_not_fail():
    """Constant input scores normalize to a flat 0.5 instead of dividing by zero."""
    assert min_max_normalize([5.0, 5.0, 5.0]) == [0.5, 0.5, 0.5]


def test_min_max_normalize_basic():
    """min_max_normalize rescales scores linearly into [0, 1]."""
    assert min_max_normalize([0.0, 5.0, 10.0]) == [0.0, 0.5, 1.0]


def test_z_score_normalize_constant_scores_do_not_fail():
    """Constant input scores normalize to zero instead of dividing by zero stdev."""
    assert z_score_normalize([3.0, 3.0, 3.0]) == [0.0, 0.0, 0.0]


def test_normalize_empty_input():
    """normalize() returns an empty list for empty input regardless of method."""
    assert normalize([], "min_max") == []
    assert normalize([], "rank") == []


def test_normalize_unknown_method_raises():
    """An unrecognized normalization method name raises ValueError."""
    import pytest

    with pytest.raises(ValueError):
        normalize([1.0, 2.0], "bogus")


def test_rrf_single_retriever_reproduces_its_own_ranking():
    """Fusing a single retriever's results preserves its original ranking order."""
    results = {"r1": [_result("a", 0.9, 1), _result("b", 0.5, 2)]}
    fused = reciprocal_rank_fusion(results)
    assert [r.team_id for r in fused] == ["a", "b"]


def test_rrf_collapses_duplicate_team_ids():
    """A team_id appearing in multiple retrievers' results is merged into one fused entry."""
    results = {
        "r1": [_result("a", 0.9, 1), _result("b", 0.5, 2)],
        "r2": [_result("a", 0.8, 1)],
    }
    fused = reciprocal_rank_fusion(results)
    team_ids = [r.team_id for r in fused]
    assert team_ids.count("a") == 1
    # "a" appears in both retrievers -> higher fused score than "b"
    assert fused[0].team_id == "a"


def test_rrf_contributions_are_inspectable():
    """The fused result's explanation records each contributing retriever's name."""
    results = {
        "r1": [_result("a", 0.9, 1)],
        "r2": [_result("a", 0.8, 1)],
    }
    fused = reciprocal_rank_fusion(results)
    assert set(fused[0].result_explanation["contributions"].keys()) == {"r1", "r2"}


def test_rrf_weights_are_configurable():
    """A higher per-retriever weight lets that retriever's result outrank another's."""
    results = {
        "r1": [_result("a", 0.9, 1)],
        "r2": [_result("b", 0.9, 1)],
    }
    fused = reciprocal_rank_fusion(results, weights={"r1": 10.0, "r2": 1.0})
    assert fused[0].team_id == "a"


def test_rrf_empty_input_returns_empty():
    """Fusing no retrievers, or retrievers with empty results, yields an empty list."""
    assert reciprocal_rank_fusion({}) == []
    assert reciprocal_rank_fusion({"r1": []}) == []


class _FakeRetriever:
    def __init__(self, name, fixed_results):
        self.name = name
        self.config = {}
        self._fixed_results = fixed_results
        self.fit_called_with = None

    def fit(self, documents):
        self.fit_called_with = documents

    def search(self, query, top_k):
        return self._fixed_results[:top_k]

    def save(self, path):
        path.write_text(self.name)

    def load(self, path):
        pass


def test_hybrid_retriever_fits_all_components():
    """HybridRetriever.fit() calls fit() on every component retriever with the same corpus."""
    docs = [Document(team_id="a", text="t", sport="s", league="l")]
    r1 = _FakeRetriever("r1", [])
    r2 = _FakeRetriever("r2", [])
    hybrid = HybridRetriever([r1, r2])
    hybrid.fit(docs)
    assert r1.fit_called_with == docs
    assert r2.fit_called_with == docs


def test_hybrid_retriever_fuses_component_results():
    """HybridRetriever.search() RRF-fuses component results under the "hybrid" retriever name."""
    r1 = _FakeRetriever("r1", [_result("a", 0.9, 1, "r1"), _result("b", 0.5, 2, "r1")])
    r2 = _FakeRetriever("r2", [_result("a", 0.8, 1, "r2")])
    hybrid = HybridRetriever([r1, r2])
    results = hybrid.search("query", top_k=10)
    assert results[0].team_id == "a"
    assert results[0].retriever_name == "hybrid"


def test_hybrid_retriever_save_and_load_round_trip(tmp_path):
    """HybridRetriever.save()/load() delegate to each component, one file per component."""
    r1 = _FakeRetriever("r1", [_result("a", 0.9, 1, "r1")])
    hybrid = HybridRetriever([r1])
    path = tmp_path / "hybrid_index"
    hybrid.save(path)
    assert (path / "r1.json").exists()

    reloaded_r1 = _FakeRetriever("r1", [])
    reloaded_hybrid = HybridRetriever([reloaded_r1])
    reloaded_hybrid.load(path)  # should not raise
