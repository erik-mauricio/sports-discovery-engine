"""Tests for presence-based caching in retrieval/cache.py."""

from backend.retrieval import cache as cache_module
from backend.retrieval.cache import cache_path, load_or_fit


class _SpyRetriever:
    def __init__(self):
        self.fit_calls = 0
        self.load_calls = 0
        self.save_calls = 0
        self._fitted_marker = None

    def fit(self, documents):
        self.fit_calls += 1
        self._fitted_marker = "fit"

    def search(self, query, top_k):
        return []

    def save(self, path):
        self.save_calls += 1
        path.write_text("cached")

    def load(self, path):
        self.load_calls += 1
        self._fitted_marker = "loaded"


def test_cache_path_format(tmp_path, monkeypatch):
    """cache_path builds artifacts/<model_name>/<data_version>/index.json."""
    monkeypatch.setattr(cache_module, "ARTIFACTS_DIR", tmp_path)
    path = cache_path("bm25_v1", "v1")
    assert path == tmp_path / "bm25_v1" / "v1" / "index.json"


def test_first_call_fits_and_writes_cache(tmp_path, monkeypatch):
    """A cache miss fits the retriever and writes its index to the cache path."""
    monkeypatch.setattr(cache_module, "ARTIFACTS_DIR", tmp_path)
    retriever = _SpyRetriever()
    load_or_fit(retriever, documents=[], model_name="bm25_v1", data_version="v1")
    assert retriever.fit_calls == 1
    assert retriever.save_calls == 1
    assert retriever.load_calls == 0
    assert cache_path("bm25_v1", "v1").exists()


def test_second_call_with_same_key_loads_instead_of_fitting(tmp_path, monkeypatch):
    """A second call with the same model/data version loads the cached index instead of refitting."""
    monkeypatch.setattr(cache_module, "ARTIFACTS_DIR", tmp_path)
    first = _SpyRetriever()
    load_or_fit(first, documents=[], model_name="bm25_v1", data_version="v1")

    second = _SpyRetriever()
    load_or_fit(second, documents=[], model_name="bm25_v1", data_version="v1")
    assert second.fit_calls == 0
    assert second.load_calls == 1


def test_different_data_version_misses_cache(tmp_path, monkeypatch):
    """Changing data_version misses the cache and triggers a fresh fit."""
    monkeypatch.setattr(cache_module, "ARTIFACTS_DIR", tmp_path)
    first = _SpyRetriever()
    load_or_fit(first, documents=[], model_name="bm25_v1", data_version="v1")

    second = _SpyRetriever()
    load_or_fit(second, documents=[], model_name="bm25_v1", data_version="v2")
    assert second.fit_calls == 1
    assert second.load_calls == 0
