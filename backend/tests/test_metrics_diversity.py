"""Tests for diversity and coverage metrics in metrics/diversity.py."""

from backend.evaluation.metrics.diversity import (
    catalog_coverage,
    intra_list_diversity,
    league_coverage,
    long_tail_coverage,
    sport_coverage,
)


def _team(team_id, sport, league):
    return {"team_id": team_id, "sport": sport, "league": league}


def test_identical_results_have_zero_diversity():
    """Two results sharing sport and league score zero diversity."""
    results = [_team("a", "soccer", "prem"), _team("b", "soccer", "prem")]
    assert intra_list_diversity(results) == 0.0


def test_mixed_results_have_higher_diversity():
    """Results differing in sport/league score higher diversity than identical ones."""
    identical = [_team("a", "soccer", "prem"), _team("b", "soccer", "prem")]
    mixed = [_team("a", "soccer", "prem"), _team("b", "basketball", "nba")]
    assert intra_list_diversity(mixed) > intra_list_diversity(identical)


def test_single_item_diversity_is_zero():
    """A single-item list has no pairs to compare, so diversity is zero."""
    assert intra_list_diversity([_team("a", "soccer", "prem")]) == 0.0


def test_league_coverage():
    """League coverage is the fraction of all known leagues seen in the results."""
    results = [_team("a", "soccer", "prem"), _team("b", "soccer", "liga")]
    assert league_coverage(results, {"prem", "liga", "serie_a"}) == 2 / 3


def test_sport_coverage():
    """Sport coverage is the fraction of all known sports seen in the results."""
    results = [_team("a", "soccer", "prem"), _team("b", "basketball", "nba")]
    assert sport_coverage(results, {"soccer", "basketball", "football"}) == 2 / 3


def test_catalog_coverage():
    """Catalog coverage is the fraction of the full catalog seen across all query runs."""
    runs = [["a", "b"], ["b", "c"]]
    assert catalog_coverage(runs, catalog_size=10) == 0.3


def test_long_tail_coverage():
    """Long-tail coverage is the fraction of results below the popularity threshold."""
    results = [_team("a", "soccer", "prem"), _team("b", "soccer", "prem")]
    popularity_rank = {"a": 1, "b": 500}
    assert long_tail_coverage(results, popularity_rank, tail_threshold=100) == 0.5
