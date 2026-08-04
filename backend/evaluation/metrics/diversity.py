"""Diversity and coverage metrics over ranked result lists.

`results` entries are dicts with at least: team_id, sport, league.
"""


def intra_list_diversity(results: list[dict], k: int = 10) -> float:
    """1 - mean pairwise similarity among the top-k results.

    Similarity between two results is the fraction of {sport, league} fields
    they share (0.0, 0.5, or 1.0). A single-item or empty list has no pairs
    to compare, so diversity is defined as 0.0.
    """
    top_k = results[:k]
    if len(top_k) < 2:
        return 0.0

    similarities = []
    for i in range(len(top_k)):
        for j in range(i + 1, len(top_k)):
            a, b = top_k[i], top_k[j]
            shared = sum(
                1
                for field in ("sport", "league")
                if a.get(field) is not None and a.get(field) == b.get(field)
            )
            similarities.append(shared / 2)

    mean_similarity = sum(similarities) / len(similarities)
    return 1.0 - mean_similarity


def _coverage(results: list[dict], field: str, all_values: set[str], k: int = 10) -> float:
    """Fraction of all_values represented by distinct `field` values in the top-k."""
    if not all_values:
        return 0.0
    top_k = results[:k]
    present = {r.get(field) for r in top_k if r.get(field) is not None}
    return len(present) / len(all_values)


def league_coverage(results: list[dict], all_leagues: set[str], k: int = 10) -> float:
    """Fraction of all known leagues represented in the top-k results."""
    return _coverage(results, "league", all_leagues, k)


def sport_coverage(results: list[dict], all_sports: set[str], k: int = 10) -> float:
    """Fraction of all known sports represented in the top-k results."""
    return _coverage(results, "sport", all_sports, k)


def catalog_coverage(all_ranked_ids_across_queries: list[list[str]], catalog_size: int) -> float:
    """Fraction of the full catalog that appears in at least one query's results."""
    if catalog_size == 0:
        return 0.0
    seen: set[str] = set()
    for ranked_ids in all_ranked_ids_across_queries:
        seen.update(ranked_ids)
    return len(seen) / catalog_size


def long_tail_coverage(
    results: list[dict], popularity_rank: dict[str, int], tail_threshold: int, k: int = 10
) -> float:
    """Fraction of the top-k results whose popularity rank is beyond tail_threshold
    (higher rank number = less popular)."""
    top_k = results[:k]
    if not top_k:
        return 0.0
    tail_hits = sum(
        1
        for r in top_k
        if popularity_rank.get(r.get("team_id"), 0) > tail_threshold
    )
    return tail_hits / len(top_k)
