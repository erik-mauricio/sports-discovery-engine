"""Presence-based fitted-index caching, mirroring the class project's
`load_wiki_cache()`/`save_wiki_cache()` pattern in `backend/class/text_preprocess.py`:
check if a cache file exists, load it if so, otherwise build and save it.
No automatic invalidation — staleness is handled manually via `data_version`.
"""

from __future__ import annotations

from pathlib import Path

from backend.retrieval.base import Document, Retriever

ARTIFACTS_DIR = Path(__file__).parents[2] / "artifacts"


def cache_path(model_name: str, data_version: str) -> Path:
    """Returns the cache file/directory path for a given model and data version.

    Parameters:
        model_name: The retriever's `MODEL_REGISTRY` key (e.g. `"bm25_v1"`).
        data_version: The manually-bumped version string for the underlying
            team data (e.g. `documents.TEAM_DATA_VERSION`).

    Returns:
        `artifacts/<model_name>/<data_version>/index.json` under the repo
        root. For `HybridRetriever`, this path is treated as a directory
        (per `HybridRetriever.save()`/`load()`); for other retrievers, a
        single JSON file.
    """
    return ARTIFACTS_DIR / model_name / data_version / "index.json"


def load_or_fit(
    retriever: Retriever, documents: list[Document], model_name: str, data_version: str
) -> Retriever:
    """Loads `retriever`'s index from cache if present, otherwise fits and caches it.

    Preconditions:
        `retriever` is unfitted. `documents` is the corpus that would be
        passed to `fit()` if no cache hit occurs.

    Parameters:
        retriever: The retriever instance to populate (mutated in place).
        documents: The corpus to fit on if no cached index exists.
        model_name: The retriever's `MODEL_REGISTRY` key, used to compute
            the cache path.
        data_version: The manually-bumped data version, used to compute the
            cache path.

    Returns:
        `retriever`, now either loaded from cache or freshly fitted (and
        the fresh fit has been written to cache for next time).

    Side effects:
        Mutates `retriever`'s internal state via `load()` or `fit()`.

    Raises:
        Propagates whatever `retriever.load()`, `retriever.fit()`, or
        `retriever.save()` raise.
    """
    path = cache_path(model_name, data_version)
    if path.exists():
        retriever.load(path)
        return retriever

    retriever.fit(documents)
    path.parent.mkdir(parents=True, exist_ok=True)
    retriever.save(path)
    return retriever
