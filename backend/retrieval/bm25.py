"""Okapi BM25 retriever, using the same tokenizer as TfidfRetriever."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from backend.retrieval.base import Document, SearchResult
from backend.retrieval.tfidf import tokenize


class Bm25Retriever:
    """Okapi BM25 ranking over team summary text."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, name: str | None = None) -> None:
        """Constructs an unfitted Bm25Retriever.

        Parameters:
            k1: Term-frequency saturation parameter (higher rewards repeated
                term occurrences more before saturating).
            b: Document-length normalization strength, in [0, 1] (0 disables
                length normalization, 1 fully normalizes by document length).
            name: Retriever name recorded on `SearchResult.retriever_name`
                and used as the `MODEL_REGISTRY` key. Defaults to `"bm25_v1"`.

        Side effects:
            Initializes `self._documents`, `self._doc_term_counts`,
            `self._doc_lengths`, `self._idf`, and `self._avg_doc_length` to
            empty/zero.

        """
        self.k1 = k1
        self.b = b
        self.name = name or "bm25_v1"
        self.config = {"k1": k1, "b": b}
        self._documents: list[Document] = []
        self._doc_term_counts: list[Counter] = []
        self._doc_lengths: list[int] = []
        self._idf: dict[str, float] = {}
        self._avg_doc_length: float = 0.0

    def fit(self, documents: list[Document]) -> None:
        """Builds the BM25 index (per-document term counts, lengths, and IDF
        table) from `documents`, replacing any previously fitted state.

        Preconditions:
            `documents` is a list of `Document` instances; may be empty.

        Parameters:
            documents: The full corpus to index, one `Document` per team.

        Side effects:
            Overwrites `self._documents`, `self._doc_term_counts`,
            `self._doc_lengths`, `self._idf`, and `self._avg_doc_length` in
            place. Does not read or write any file.
        """
        self._documents = documents
        self._doc_term_counts = [Counter(tokenize(doc.text)) for doc in documents]
        self._doc_lengths = [sum(counts.values()) for counts in self._doc_term_counts]
        self._avg_doc_length = (
            sum(self._doc_lengths) / len(self._doc_lengths) if self._doc_lengths else 0.0
        )

        num_docs = len(documents)
        doc_freq: Counter[str] = Counter()
        for counts in self._doc_term_counts:
            doc_freq.update(counts.keys())
        self._idf = {
            term: math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in doc_freq.items()
        }

    def search(self, query: str, top_k: int) -> list[SearchResult]:
        """Ranks indexed documents by BM25 score against `query`.

        Preconditions:
            `fit()` or `load()` should have been called first; otherwise
            `self._documents` is empty and this returns `[]`.

        Parameters:
            query: Free-text query string. May be empty or contain only
                terms absent from the fitted vocabulary.
            top_k: Maximum number of results to return.

        Returns:
            A list of `SearchResult`, ordered by descending BM25 score,
            ties broken by ascending `team_id`, truncated to at most
            `top_k` entries, 1-indexed contiguous `rank`. Returns `[]` if
            the index is empty, `query` tokenizes to nothing, or no
            document has a positive score.
        """
        if not self._documents:
            return []

        query_terms = tokenize(query)
        if not query_terms:
            return []

        scores = []
        for i, doc in enumerate(self._documents):
            counts = self._doc_term_counts[i]
            doc_length = self._doc_lengths[i]
            score = 0.0
            for term in query_terms:
                if term not in counts:
                    continue
                idf = self._idf.get(term, 0.0)
                tf = counts[term]
                denom = tf + self.k1 * (
                    1 - self.b + self.b * doc_length / (self._avg_doc_length or 1.0)
                )
                score += idf * (tf * (self.k1 + 1)) / denom
            if score > 0.0:
                scores.append((doc, score))

        scores.sort(key=lambda pair: (-pair[1], pair[0].team_id))
        top = scores[:top_k]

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
        """Serializes the fitted index to `path` as JSON.

        Parameters:
            path: Destination file path. Overwritten unconditionally if it
                already exists.

        Side effects:
            Writes (creates or overwrites) the file at `path`.

        Raises:
            `OSError` if `path` cannot be written; not caught here.
        """
        path.write_text(
            json.dumps(
                {
                    "k1": self.k1,
                    "b": self.b,
                    "idf": self._idf,
                    "avg_doc_length": self._avg_doc_length,
                    "doc_lengths": self._doc_lengths,
                    "doc_term_counts": [dict(c) for c in self._doc_term_counts],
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
            Overwrites `self.k1`, `self.b`, `self._idf`,
            `self._avg_doc_length`, `self._doc_lengths`,
            `self._doc_term_counts`, and `self._documents` in place.

        Raises:
            `FileNotFoundError` if `path` does not exist. `json.JSONDecodeError`
            if its contents are not valid JSON. `KeyError` if a required key
            is missing. None are caught here.
        """
        data = json.loads(path.read_text())
        self.k1 = data["k1"]
        self.b = data["b"]
        self.config = {"k1": self.k1, "b": self.b}
        self._idf = data["idf"]
        self._avg_doc_length = data["avg_doc_length"]
        self._doc_lengths = data["doc_lengths"]
        self._doc_term_counts = [Counter(c) for c in data["doc_term_counts"]]
        self._documents = [Document(**d) for d in data["documents"]]
