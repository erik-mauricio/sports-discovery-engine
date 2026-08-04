"""Truncated-SVD (LSA) retriever built on a hand-computed TF-IDF matrix.

Uses numpy's `linalg.svd` rather than scikit-learn's `TruncatedSVD`, since
only numpy is an available dependency (see Phase 2 design discussion).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from backend.retrieval.base import Document, SearchResult
from backend.retrieval.tfidf import tokenize


class SvdRetriever:
    """Cosine similarity in a truncated-SVD latent space over TF-IDF vectors."""

    def __init__(self, n_components: int = 200, name: str | None = None) -> None:
        """Constructs an unfitted SvdRetriever.

        Parameters:
            n_components: Number of latent dimensions to retain from the
                truncated SVD. Clamped to at most `min(num_docs, vocab_size)`
                during `fit()` if the corpus is smaller than requested.
            name: Retriever name recorded on `SearchResult.retriever_name`
                and used as the `MODEL_REGISTRY` key. Defaults to
                `f"svd_{n_components}_v1"`.

        Side effects:
            Initializes all fitted state to empty/zero.


        """
        self.n_components = n_components
        self.name = name or f"svd_{n_components}_v1"
        self._documents: list[Document] = []
        self._vocab: list[str] = []
        self._idf: dict[str, float] = {}
        self._doc_vectors: np.ndarray = np.zeros((0, 0))  # (num_docs, n_components)
        self._term_to_latent: np.ndarray = np.zeros((0, 0))  # (vocab_size, n_components)
        self._singular_values: np.ndarray = np.zeros(0)
        self._explained_variance: float = 0.0

    @property
    def config(self) -> dict:
        """Retriever configuration surfaced for experiment reports.

        Returns:
            `{"n_components": self.n_components, "explained_variance": self._explained_variance}`.
        """
        return {
            "n_components": self.n_components,
            "explained_variance": self._explained_variance,
        }

    def fit(self, documents: list[Document]) -> None:
        """Builds a TF-IDF matrix from `documents`, then a truncated SVD of it.

        Preconditions:
            `documents` is a list of `Document` instances; may be empty
            (yields an empty index and every `search()` call returns `[]`).

        Parameters:
            documents: The full corpus to index, one `Document` per team.

        Side effects:
            Overwrites all fitted state in place, including
            `self._explained_variance` (surfaced via `self.config`).
        """
        self._documents = documents
        if not documents:
            return

        doc_term_counts = [Counter(tokenize(doc.text)) for doc in documents]
        doc_freq: Counter[str] = Counter()
        for counts in doc_term_counts:
            doc_freq.update(counts.keys())

        num_docs = len(documents)
        self._vocab = sorted(doc_freq.keys())
        vocab_index = {term: i for i, term in enumerate(self._vocab)}
        self._idf = {
            term: math.log((1 + num_docs) / (1 + df)) + 1.0 for term, df in doc_freq.items()
        }

        matrix = np.zeros((num_docs, len(self._vocab)))
        for doc_idx, counts in enumerate(doc_term_counts):
            for term, tf in counts.items():
                matrix[doc_idx, vocab_index[term]] = tf * self._idf[term]

        n_components = min(self.n_components, *matrix.shape) if matrix.size else 0
        if n_components == 0:
            return

        u, s, vt = np.linalg.svd(matrix, full_matrices=False)
        self._singular_values = s[:n_components]
        self._doc_vectors = u[:, :n_components] * self._singular_values
        self._term_to_latent = vt[:n_components, :].T  # (vocab_size, n_components)
        self._explained_variance = float(
            np.sum(s[:n_components] ** 2) / np.sum(s**2)
        ) if np.sum(s**2) > 0 else 0.0

    def search(self, query: str, top_k: int) -> list[SearchResult]:
        """Ranks indexed documents by cosine similarity to `query` in latent space.

        Preconditions:
            `fit()` or `load()` should have been called first; otherwise
            returns `[]`.

        Parameters:
            query: Free-text query string.
            top_k: Maximum number of results to return.

        Returns:
            A list of `SearchResult`, ordered by descending cosine
            similarity in latent space, ties broken by ascending `team_id`,
            truncated to `top_k`, 1-indexed contiguous `rank`. Returns `[]`
            if the index is empty, `query` tokenizes to nothing, none of
            its terms are in the fitted vocabulary, or the query vector
            projects to the zero vector.
        """
        if not self._documents or self._doc_vectors.size == 0:
            return []

        query_terms = tokenize(query)
        if not query_terms:
            return []

        query_counts = Counter(query_terms)
        query_tfidf = np.zeros(len(self._vocab))
        vocab_index = {term: i for i, term in enumerate(self._vocab)}
        matched_any = False
        for term, tf in query_counts.items():
            if term in vocab_index and term in self._idf:
                query_tfidf[vocab_index[term]] = tf * self._idf[term]
                matched_any = True
        if not matched_any:
            return []

        query_latent = query_tfidf @ self._term_to_latent  # (n_components,)
        query_norm = np.linalg.norm(query_latent)
        if query_norm == 0.0:
            return []

        doc_norms = np.linalg.norm(self._doc_vectors, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            similarities = (self._doc_vectors @ query_latent) / (doc_norms * query_norm)
        similarities = np.nan_to_num(similarities, nan=0.0)

        scored = [
            (doc, float(similarities[i]))
            for i, doc in enumerate(self._documents)
            if similarities[i] > 0.0
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0].team_id))
        top = scored[:top_k]

        return [
            SearchResult(
                team_id=doc.team_id,
                score=score,
                rank=rank,
                retriever_name=self.name,
                sport=doc.sport,
                league=doc.league,
            )
            for rank, (doc, score) in enumerate(top, start=1)
        ]

    def save(self, path: Path) -> None:
        """Serializes the fitted latent-space index to `path` as JSON.

        Parameters:
            path: Destination file path.

        Side effects:
            Writes (creates or overwrites) the file at `path`.

        Raises:
            `OSError` if `path` cannot be written; not caught here.
        """
        path.write_text(
            json.dumps(
                {
                    "n_components": self.n_components,
                    "explained_variance": self._explained_variance,
                    "vocab": self._vocab,
                    "idf": self._idf,
                    "doc_vectors": self._doc_vectors.tolist(),
                    "term_to_latent": self._term_to_latent.tolist(),
                    "documents": [
                        {
                            "team_id": d.team_id,
                            "text": d.text,
                            "sport": d.sport,
                            "league": d.league,
                        }
                        for d in self._documents
                    ],
                }
            )
        )

    def load(self, path: Path) -> None:
        """Restores index state previously written by `save()`.

        Parameters:
            path: Source file path to read.

        Side effects:
            Overwrites all fitted state, including `self.n_components` and
            `self._explained_variance`, in place.

        Raises:
            `FileNotFoundError` if `path` does not exist. `json.JSONDecodeError`
            if its contents are not valid JSON. `KeyError` if a required key
            is missing.
        """
        data = json.loads(path.read_text())
        self.n_components = data["n_components"]
        self._explained_variance = data["explained_variance"]
        self._vocab = data["vocab"]
        self._idf = data["idf"]
        self._doc_vectors = np.array(data["doc_vectors"])
        self._term_to_latent = np.array(data["term_to_latent"])
        self._documents = [Document(**d) for d in data["documents"]]
