"""Tests for the Okapi BM25 retriever in retrieval/bm25.py."""

from backend.retrieval.base import Document
from backend.retrieval.bm25 import Bm25Retriever
from backend.retrieval.tfidf import TfidfRetriever


def _docs():
    return [
        Document(team_id="a", text="red team plays possession soccer", sport="soccer", league="x"),
        Document(team_id="b", text="blue team plays basketball fast break", sport="basketball", league="y"),
        Document(team_id="c", text="red basketball team defense", sport="basketball", league="y"),
    ]


def test_exact_term_ranks_matching_doc_first():
    """A query matching a document's exact terms ranks that document first."""
    retriever = Bm25Retriever()
    retriever.fit(_docs())
    results = retriever.search("possession soccer", top_k=3)
    assert results[0].team_id == "a"


def test_empty_query_returns_empty():
    """An empty query string returns no results."""
    retriever = Bm25Retriever()
    retriever.fit(_docs())
    assert retriever.search("", top_k=3) == []


def test_unfitted_retriever_returns_empty():
    """Searching before fit() returns no results instead of raising."""
    retriever = Bm25Retriever()
    assert retriever.search("soccer", top_k=3) == []


def test_k1_and_b_affect_scoring():
    """A higher k1 rewards repeated term occurrences more before saturating."""
    docs = [
        Document(team_id="low_tf", text="soccer team", sport="soccer", league="x"),
        Document(
            team_id="high_tf",
            text="soccer soccer soccer soccer team",
            sport="soccer",
            league="x",
        ),
    ]
    low_k1 = Bm25Retriever(k1=0.1, b=0.0)
    low_k1.fit(docs)
    high_k1 = Bm25Retriever(k1=100.0, b=0.0)
    high_k1.fit(docs)

    low_k1_scores = {r.team_id: r.score for r in low_k1.search("soccer", top_k=2)}
    high_k1_scores = {r.team_id: r.score for r in high_k1.search("soccer", top_k=2)}

    # With near-zero k1, extra term frequency barely matters -> scores converge.
    assert abs(low_k1_scores["high_tf"] - low_k1_scores["low_tf"]) < abs(
        high_k1_scores["high_tf"] - high_k1_scores["low_tf"]
    )


def test_results_compared_against_tfidf_same_corpus():
    """BM25 and TF-IDF agree on the top match for an unambiguous exact-term query."""
    bm25 = Bm25Retriever()
    bm25.fit(_docs())
    tfidf = TfidfRetriever()
    tfidf.fit(_docs())

    bm25_top = bm25.search("possession soccer", top_k=1)[0].team_id
    tfidf_top = tfidf.search("possession soccer", top_k=1)[0].team_id
    assert bm25_top == tfidf_top == "a"


def test_save_and_load_round_trip(tmp_path):
    """A retriever saved to disk and reloaded restores its params and search results."""
    retriever = Bm25Retriever(k1=1.2, b=0.5)
    retriever.fit(_docs())
    path = tmp_path / "index.json"
    retriever.save(path)

    reloaded = Bm25Retriever()
    reloaded.load(path)
    assert reloaded.k1 == 1.2
    assert reloaded.b == 0.5
    assert reloaded.search("possession soccer", top_k=1)[0].team_id == "a"


def test_config_records_parameters():
    """The retriever's config dict exposes its k1/b parameters."""
    retriever = Bm25Retriever(k1=2.0, b=0.3)
    assert retriever.config == {"k1": 2.0, "b": 0.3}
