"""Hand-rolled ranking metrics evaluated against graded relevance judgments (0-3)."""

import math


class NoLabelsError(Exception):
    """Raised when a judgment dict has no positively-labeled documents."""


def _relevant_ids(judgments: dict[str, int], relevant_threshold: int) -> set[str]:
    """Returns doc IDs graded at or above relevant_threshold; raises NoLabelsError if none exist."""
    relevant = {doc_id for doc_id, grade in judgments.items() if grade >= relevant_threshold}
    if not relevant:
        raise NoLabelsError("judgments contain no documents at or above relevant_threshold")
    return relevant


def precision_at_k(
    ranked_ids: list[str], judgments: dict[str, int], k: int = 5, relevant_threshold: int = 1
) -> float:
    """Fraction of the top-k results that are relevant."""
    relevant = _relevant_ids(judgments, relevant_threshold)
    if not ranked_ids:
        return 0.0
    top_k = ranked_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / len(top_k)


def recall_at_k(
    ranked_ids: list[str], judgments: dict[str, int], k: int = 10, relevant_threshold: int = 1
) -> float:
    """Fraction of all relevant results captured within the top-k."""
    relevant = _relevant_ids(judgments, relevant_threshold)
    if not ranked_ids:
        return 0.0
    top_k = ranked_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / len(relevant)


def hit_rate_at_k(
    ranked_ids: list[str], judgments: dict[str, int], k: int = 10, relevant_threshold: int = 1
) -> float:
    """1.0 if at least one relevant result appears in the top-k, else 0.0."""
    relevant = _relevant_ids(judgments, relevant_threshold)
    if not ranked_ids:
        return 0.0
    top_k = ranked_ids[:k]
    return 1.0 if any(doc_id in relevant for doc_id in top_k) else 0.0


def mrr(ranked_ids: list[str], judgments: dict[str, int], relevant_threshold: int = 1) -> float:
    """Reciprocal rank (1/rank) of the first relevant result."""
    relevant = _relevant_ids(judgments, relevant_threshold)
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def average_precision(
    ranked_ids: list[str], judgments: dict[str, int], relevant_threshold: int = 1
) -> float:
    """Mean of precision-at-k evaluated at each rank where a relevant result occurs."""
    relevant = _relevant_ids(judgments, relevant_threshold)
    if not ranked_ids:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(relevant)


def ndcg_at_k(ranked_ids: list[str], judgments: dict[str, int], k: int = 10) -> float:
    """Normalized discounted cumulative gain over graded relevance in the top-k."""
    # Raises NoLabelsError for consistency with the other metrics even though
    # DCG itself would be well-defined with no positive labels.
    _relevant_ids(judgments, relevant_threshold=1)
    if not ranked_ids:
        return 0.0

    top_k = ranked_ids[:k]
    dcg = 0.0
    for rank, doc_id in enumerate(top_k, start=1):
        grade = judgments.get(doc_id, 0)
        if grade:
            dcg += (2**grade - 1) / math.log2(rank + 1)

    ideal_grades = sorted(judgments.values(), reverse=True)[:k]
    idcg = sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(ideal_grades, start=1)
        if grade
    )
    if idcg == 0.0:
        return 0.0
    return dcg / idcg
