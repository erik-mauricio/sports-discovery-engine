"""Tests for the fuzzy alias/nickname retriever in retrieval/fuzzy.py."""

import json

from backend.retrieval.base import Document
from backend.retrieval.fuzzy import FuzzyAliasRetriever


def _docs():
    return [
        Document(team_id="FC Barcelona", text="", sport="soccer", league="La Liga"),
        Document(team_id="Arsenal F.C.", text="", sport="soccer", league="Premier League"),
        Document(team_id="Real Madrid CF", text="", sport="soccer", league="La Liga"),
    ]


def _aliases_path(tmp_path):
    path = tmp_path / "team_aliases.json"
    path.write_text(json.dumps({"aliases": {"PSG": "FC Barcelona"}}))  # placeholder mapping for test isolation
    return path


def test_exact_alias_resolves_with_score_one(tmp_path):
    """A query matching an alias table entry exactly resolves to its canonical team at score 1.0."""
    retriever = FuzzyAliasRetriever(aliases_path=_aliases_path(tmp_path))
    retriever.fit(_docs())
    results = retriever.search("PSG", top_k=5)
    assert len(results) == 1
    assert results[0].team_id == "FC Barcelona"
    assert results[0].score == 1.0


def test_exact_team_id_resolves_with_score_one(tmp_path):
    """A query exactly matching a team's canonical ID resolves at score 1.0."""
    retriever = FuzzyAliasRetriever(aliases_path=_aliases_path(tmp_path))
    retriever.fit(_docs())
    results = retriever.search("Arsenal F.C.", top_k=5)
    assert len(results) == 1
    assert results[0].team_id == "Arsenal F.C."
    assert results[0].score == 1.0


def test_accented_input_matches_unaccented_team_name(tmp_path):
    """An accented query resolves to a team ID that differs only by accent, at score 1.0."""
    docs = [Document(team_id="Atletico Madrid", text="", sport="soccer", league="La Liga")]
    retriever = FuzzyAliasRetriever(aliases_path=_aliases_path(tmp_path))
    retriever.fit(docs)
    results = retriever.search("Atlético Madrid", top_k=1)
    assert results[0].team_id == "Atletico Madrid"
    assert results[0].score == 1.0


def test_misspelled_name_resolves_above_cutoff(tmp_path):
    """A misspelled team name still resolves via fuzzy matching above the score cutoff."""
    retriever = FuzzyAliasRetriever(aliases_path=_aliases_path(tmp_path))
    retriever.fit(_docs())
    results = retriever.search("Arsenl", top_k=5)
    assert any(r.team_id == "Arsenal F.C." for r in results)


def test_partial_nickname_matches_official_name(tmp_path):
    """A partial/shortened team nickname fuzzy-matches its full official name."""
    retriever = FuzzyAliasRetriever(aliases_path=_aliases_path(tmp_path))
    retriever.fit(_docs())
    results = retriever.search("Barca", top_k=5)
    assert any(r.team_id == "FC Barcelona" for r in results)


def test_unrelated_query_returns_empty(tmp_path):
    """A query with no fuzzy match above the cutoff returns no results."""
    retriever = FuzzyAliasRetriever(aliases_path=_aliases_path(tmp_path))
    retriever.fit(_docs())
    assert retriever.search("zzznonexistentzzz", top_k=5) == []


def test_empty_query_returns_empty(tmp_path):
    """An empty query string returns no results."""
    retriever = FuzzyAliasRetriever(aliases_path=_aliases_path(tmp_path))
    retriever.fit(_docs())
    assert retriever.search("", top_k=5) == []


def test_save_and_load_round_trip(tmp_path):
    """A retriever saved to disk and reloaded reproduces the same alias resolution."""
    aliases_path = _aliases_path(tmp_path)
    retriever = FuzzyAliasRetriever(aliases_path=aliases_path)
    retriever.fit(_docs())
    index_path = tmp_path / "index.json"
    retriever.save(index_path)

    reloaded = FuzzyAliasRetriever()
    reloaded.load(index_path)
    results = reloaded.search("PSG", top_k=1)
    assert results[0].team_id == "FC Barcelona"
