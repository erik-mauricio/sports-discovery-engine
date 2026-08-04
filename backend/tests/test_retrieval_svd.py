"""Tests for the truncated-SVD retriever in retrieval/svd.py."""

from backend.retrieval.base import Document
from backend.retrieval.svd import SvdRetriever


def _docs():
    return [
        Document(team_id="a", text="red team plays possession soccer style", sport="soccer", league="x"),
        Document(team_id="b", text="blue team plays basketball fast break style", sport="basketball", league="y"),
        Document(team_id="c", text="red basketball team defense style", sport="basketball", league="y"),
        Document(team_id="d", text="green soccer team possession style history", sport="soccer", league="x"),
    ]


def test_search_returns_results_for_matching_query():
    """A query matching indexed terms returns results led by the relevant documents."""
    retriever = SvdRetriever(n_components=2)
    retriever.fit(_docs())
    results = retriever.search("possession soccer", top_k=4)
    assert len(results) > 0
    assert results[0].team_id in {"a", "d"}


def test_empty_query_returns_empty():
    """An empty query string returns no results."""
    retriever = SvdRetriever(n_components=2)
    retriever.fit(_docs())
    assert retriever.search("", top_k=3) == []


def test_unfitted_retriever_returns_empty():
    """Searching before fit() returns no results instead of raising."""
    retriever = SvdRetriever(n_components=2)
    assert retriever.search("soccer", top_k=3) == []


def test_n_components_clamped_to_corpus_size():
    """Requesting more components than the corpus supports doesn't crash."""
    retriever = SvdRetriever(n_components=1000)
    retriever.fit(_docs())
    results = retriever.search("soccer", top_k=4)
    assert isinstance(results, list)


def test_explained_variance_between_zero_and_one():
    """The fitted retriever's explained_variance config value is a valid fraction."""
    retriever = SvdRetriever(n_components=2)
    retriever.fit(_docs())
    assert 0.0 <= retriever.config["explained_variance"] <= 1.0


def test_save_and_load_round_trip_reproduces_results(tmp_path):
    """A retriever saved to disk and reloaded produces identical search results."""
    retriever = SvdRetriever(n_components=2)
    retriever.fit(_docs())
    path = tmp_path / "index.json"
    retriever.save(path)

    reloaded = SvdRetriever(n_components=2)
    reloaded.load(path)

    original = retriever.search("possession soccer", top_k=4)
    restored = reloaded.search("possession soccer", top_k=4)
    assert [r.team_id for r in original] == [r.team_id for r in restored]


def test_config_reports_n_components_and_variance():
    """The retriever's config dict exposes n_components and explained_variance."""
    retriever = SvdRetriever(n_components=2)
    retriever.fit(_docs())
    assert retriever.config["n_components"] == 2
    assert "explained_variance" in retriever.config
