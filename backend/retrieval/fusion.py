"""Score normalization and reciprocal rank fusion for combining retrievers."""

from __future__ import annotations

import math
from pathlib import Path

from backend.retrieval.base import Document, Retriever, SearchResult


def min_max_normalize(scores: list[float]) -> list[float]:
    """Rescales `scores` to [0, 1] via min-max normalization.

    Parameters:
        scores: Raw scores; may be empty.

    Returns:
        `(score - min) / (max - min)` per score. If `scores` is empty,
        returns `[]`. If every score is equal (zero variance), returns a
        list of `0.5`s the same length as `scores`, instead of dividing by
        zero.
    """
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return [0.5] * len(scores)
    return [(s - lo) / (hi - lo) for s in scores]


def z_score_normalize(scores: list[float]) -> list[float]:
    """Standardizes `scores` to zero mean, unit variance.

    Parameters:
        scores: Raw scores; may be empty.

    Returns:
        `(score - mean) / stdev` per score. If `scores` is empty, returns
        `[]`. If every score is equal (zero variance), returns a list of
        `0.0`s the same length as `scores`, instead of dividing by zero.
    """
    if not scores:
        return []
    mean = sum(scores) / len(scores)
    variance = sum((s - mean) ** 2 for s in scores) / len(scores)
    stdev = math.sqrt(variance)
    if stdev == 0.0:
        return [0.0] * len(scores)
    return [(s - mean) / stdev for s in scores]


def rank_normalize(scores: list[float]) -> list[float]:
    """Converts `scores` to `1 / (1 + rank)`, ranked by descending score.

    Parameters:
        scores: Raw scores; may be empty.

    Returns:
        For each score, `1 / (1 + rank)` where `rank` is its 0-indexed
        position in descending sorted order (ties broken by original
        index). Returns `[]` if `scores` is empty. Never fails on constant
        input — rank is well-defined regardless of score variance.
    """
    if not scores:
        return []
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    rank_of = {original_index: rank for rank, original_index in enumerate(order)}
    return [1.0 / (1 + rank_of[i]) for i in range(len(scores))]


_NORMALIZERS = {
    "min_max": min_max_normalize,
    "z_score": z_score_normalize,
    "rank": rank_normalize,
    "none": lambda scores: list(scores),
}


def normalize(scores: list[float], method: str) -> list[float]:
    """Dispatches to the requested normalization strategy.

    Parameters:
        scores: Raw scores; may be empty.
        method: One of `"min_max"`, `"z_score"`, `"rank"`, `"none"`.

    Returns:
        The normalized scores per the chosen method. `method="none"`
        returns a copy of `scores` unchanged.

    Raises:
        `ValueError` if `method` is not one of the four supported strategies.
    """
    if method not in _NORMALIZERS:
        raise ValueError(f"unknown normalization method {method!r}; choices: {sorted(_NORMALIZERS)}")
    return _NORMALIZERS[method](scores)


def reciprocal_rank_fusion(
    results_by_retriever: dict[str, list[SearchResult]],
    weights: dict[str, float] | None = None,
    k: int = 60,
) -> list[SearchResult]:
    """Merges multiple retrievers' ranked results via weighted reciprocal rank fusion.

    Preconditions:
        `results_by_retriever` maps retriever name -> its own `search()`
        output (already ranked, 1-indexed `rank`); may be empty or contain
        empty lists. `weights`, if given, should cover the same keys as
        `results_by_retriever`; missing keys default to weight `1.0`.

    Parameters:
        results_by_retriever: One ranked result list per component retriever.
        weights: Optional per-retriever weight multiplier. Defaults to
            equal weighting (`1.0`) for every retriever.
        k: RRF's rank-offset constant (`RRF(d) = sum(weight / (k + rank))`).

    Returns:
        A single merged list of `SearchResult`, one per distinct `team_id`
        across all input lists (duplicates collapsed), ordered by
        descending fused score, ties broken by ascending `team_id`,
        1-indexed contiguous `rank`. `retriever_name` is `"hybrid"`.
        `result_explanation["contributions"]` holds the per-retriever RRF contribution
        for that `team_id`, only for retrievers that returned it. Returns
        `[]` if every input list is empty.
    """
    weights = weights or {}
    fused_scores: dict[str, float] = {}
    contributions: dict[str, dict[str, float]] = {}
    representative: dict[str, SearchResult] = {}

    for retriever_name, results in results_by_retriever.items():
        weight = weights.get(retriever_name, 1.0)
        for result in results:
            contribution = weight / (k + result.rank)
            fused_scores[result.team_id] = fused_scores.get(result.team_id, 0.0) + contribution
            contributions.setdefault(result.team_id, {})[retriever_name] = contribution
            representative.setdefault(result.team_id, result)

    ordered = sorted(fused_scores.items(), key=lambda pair: (-pair[1], pair[0]))

    return [
        SearchResult(
            team_id=team_id,
            score=score,
            rank=rank,
            retriever_name="hybrid",
            sport=representative[team_id].sport,
            league=representative[team_id].league,
            result_explanation={"contributions": contributions[team_id]},
        )
        for rank, (team_id, score) in enumerate(ordered, start=1)
    ]


class HybridRetriever:
    """Combines multiple component retrievers via reciprocal rank fusion."""

    def __init__(
        self,
        components: list[Retriever],
        weights: dict[str, float] | None = None,
        k: int = 60,
        name: str = "hybrid_v1",
    ) -> None:
        """Constructs a HybridRetriever wrapping `components`.

        Parameters:
            components: Component retrievers to fuse, each already
                constructed (unfitted). Must be non-empty for `fit()`/
                `search()` to do anything useful.
            weights: Optional per-component-retriever-name weight
                multiplier for RRF. Defaults to equal weighting.
            k: RRF's rank-offset constant, passed through to
                `reciprocal_rank_fusion`.
            name: Retriever name recorded on the fused `SearchResult`s'
                (via `reciprocal_rank_fusion`, which always uses
                `"hybrid"`) and used as this retriever's own
                `MODEL_REGISTRY` key.

        """
        self.components = components
        self.weights = weights
        self.k = k
        self.name = name
        self.config = {
            "components": [c.name for c in components],
            "weights": weights or {},
            "k": k,
        }

    def fit(self, documents: list[Document]) -> None:
        """Fits every component retriever on `documents`.

        Parameters:
            documents: The full corpus to index.

        Side effects:
            Calls `fit(documents)` on each retriever in `self.components`,
            in order.

        Raises:
            Propagates whatever the first failing component's `fit()` raises.
        """
        for component in self.components:
            component.fit(documents)

    def search(self, query: str, top_k: int) -> list[SearchResult]:
        """Searches every component retriever and RRF-fuses their results.

        Parameters:
            query: Free-text query string.
            top_k: Maximum number of fused results to return.

        Returns:
            The top `top_k` entries of `reciprocal_rank_fusion`'s merged
            output across all components. Returns `[]` if every component
            returns `[]` (or `self.components` is empty).
        """
        results_by_retriever = {
            component.name: component.search(query, top_k) for component in self.components
        }
        fused = reciprocal_rank_fusion(results_by_retriever, weights=self.weights, k=self.k)
        return fused[:top_k]

    def save(self, path: Path) -> None:
        """Delegates to each component's own `save()`, into `path`'s directory.

        Parameters:
            path: Directory to save each component's index into (created if
                absent). Each component is saved as `<path>/<component.name>.json`.

        Side effects:
            Creates `path` if it doesn't exist, and writes one file per
            component.

        Raises:
            Propagates whatever the first failing component's `save()` raises.
        """
        path.mkdir(parents=True, exist_ok=True)
        for component in self.components:
            component.save(path / f"{component.name}.json")

    def load(self, path: Path) -> None:
        """Delegates to each component's own `load()`, from `path`'s directory.

        Parameters:
            path: Directory previously written by `save()`.
        Side effects:
            Calls `load(path / f"{component.name}.json")` on each component.

        Raises:
            `FileNotFoundError` if a component's expected file is missing.
            Propagates whatever the first failing component's `load()` raises.
        """
        for component in self.components:
            component.load(path / f"{component.name}.json")
