"""Tests for the TF-IDF retriever in retrieval/tfidf.py."""

from backend.retrieval.base import Document
from backend.retrieval.tfidf import TfidfRetriever


def _docs():
    return [
        Document(team_id="a", text="red team plays possession soccer", sport="soccer", league="x"),
        Document(team_id="b", text="blue team plays basketball fast break", sport="basketball", league="y"),
        Document(team_id="c", text="red basketball team defense", sport="basketball", league="y"),
    ]


def test_exact_term_ranks_matching_doc_first():
    """A query matching a document's exact terms ranks that document first."""
    retriever = TfidfRetriever()
    retriever.fit(_docs())
    results = retriever.search("possession soccer", top_k=3)
    assert results[0].team_id == "a"


def test_empty_query_returns_empty():
    """An empty query string returns no results."""
    retriever = TfidfRetriever()
    retriever.fit(_docs())
    assert retriever.search("", top_k=3) == []


def test_no_matching_terms_returns_empty():
    """A query with no vocabulary overlap returns no results."""
    retriever = TfidfRetriever()
    retriever.fit(_docs())
    assert retriever.search("zzzznonexistentzzzz", top_k=3) == []


def test_top_k_respected():
    """search() returns at most top_k results."""
    retriever = TfidfRetriever()
    retriever.fit(_docs())
    results = retriever.search("team", top_k=1)
    assert len(results) == 1


def test_ranks_are_sequential_from_one():
    """Returned results are numbered with sequential ranks starting at 1."""
    retriever = TfidfRetriever()
    retriever.fit(_docs())
    results = retriever.search("basketball team", top_k=3)
    assert [r.rank for r in results] == list(range(1, len(results) + 1))


def test_save_and_load_round_trip(tmp_path):
    """A retriever saved to disk and reloaded produces the same search results."""
    retriever = TfidfRetriever()
    retriever.fit(_docs())
    path = tmp_path / "index.json"
    retriever.save(path)

    reloaded = TfidfRetriever()
    reloaded.load(path)
    assert reloaded.search("possession soccer", top_k=1)[0].team_id == "a"
