"""Retriever interface implemented by every retrieval backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Document:
    """A single indexable team record`.

    Fields:
        team_id: team identifier (matches keys in
            `data/team_summaries.json` and the `judgments` keys in the
            query benchmark). Used as the join key across retrieval,
            evaluation, and reporting.
        text: The full indexable text for this team (name, sport, league,
            summary, extended text, curated Wikipedia sections. This is what
            retrievers tokenize/vectorize.
        sport: The team's sport (e.g. `"soccer"`), used for diversity/coverage
            metrics and result display, not for indexing.
        league: The team's league (e.g. `"Premier League (England)"`), same
            role as `sport`.
    """

    team_id: str
    text: str
    sport: str
    league: str


@dataclass(frozen=True)
class SearchResult:
    """One ranked hit returned by a retriever's `search()`.

    Fields:
        team_id: The matched team's canonical identifier.
        score: The retriever's own relevance score for this result. Scale
            and meaning are retriever-specific (e.g. cosine similarity for
            TF-IDF/SVD, BM25 score, RRF-fused score for `HybridRetriever`)
            — not comparable across different retrievers without normalization.
        rank: 1-indexed position of this result within the list `search()`
            returned it in.
        retriever_name: The name of the retriever that produced this
            result (its `Retriever.name`). For `HybridRetriever`'s fused
            output this is always `"hybrid"`.
        sport: Copied from the matched `Document.sport`, so downstream
            diversity/coverage metrics don't need a second lookup.
        league: Copied from the matched `Document.league`, same reason as `sport`.
        result_explanation: Optional retriever-specific diagnostic payload
            explaining how this result was scored; `None` unless populated.
            Currently only set by `reciprocal_rank_fusion()`, as
            `{"contributions": {retriever_name: rrf_contribution, ...}}`,
            so a fused hybrid score can be traced back to which component
            retriever(s) actually found this result and how much each
            contributed.
    """

    team_id: str
    score: float
    rank: int
    retriever_name: str
    sport: str
    league: str
    result_explanation: dict | None = field(default=None)


class Retriever(Protocol):
    """Structural interface every retrieval backend implements.

    This is a `Protocol` class.
    Any object with these attributes/methods satisfies it, which is what
    lets `MODEL_REGISTRY` and the evaluation runner treat every retriever
    (`TfidfRetriever`, `Bm25Retriever`, `SvdRetriever`, `FuzzyAliasRetriever`,
    `HybridRetriever`, ...) identically without knowing the concrete type.

    Attributes:
        name: The retriever's identifying name, recorded on every
            `SearchResult.retriever_name` it produces and used as its
            `MODEL_REGISTRY` key.
        config: Retriever-specific configuration surfaced for experiment
            reports (e.g. BM25's `k1`/`b`, SVD's `n_components` and
            explained variance) — lets the runner record tunable parameters
            generically, without special-casing each retriever type.

    Methods:
        fit: Builds the retriever's index from the full document corpus.
            Replaces any previously fitted state.
        search: Ranks indexed documents against `query`, returning at most
            `top_k` `SearchResult`s ordered by descending relevance.
        save: Serializes the fitted index to `path`, for later `load()`
            (see `backend/retrieval/cache.py`'s presence-based caching).
        load: Restores index state previously written by `save()`,
            replacing any currently fitted state.
    """

    name: str
    config: dict

    def fit(self, documents: list[Document]) -> None: ...
    def search(self, query: str, top_k: int) -> list[SearchResult]: ...
    def save(self, path: Path) -> None: ...
    def load(self, path: Path) -> None: ...
