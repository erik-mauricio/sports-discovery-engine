"""A simple, original TF-IDF retriever used as the Phase 1 evaluation baseline."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from backend.retrieval.base import Document, SearchResult

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Tokenizes `text` and splits it into alphanumeric tokens.

    Preconditions:
        `text` may be any string, including empty.

    Parameters:
        text: Raw input text (document or query).

    Returns:
        A list of lowercase alphanumeric substrings, in order of appearance.
        Runs of non-alphanumeric characters act as separators and are dropped
        (e.g. punctuation, accents that don't fall in [a-z0-9]). Returns an
        empty list if `text` contains no alphanumeric characters.
    """
    return _TOKEN_PATTERN.findall(text.lower())


def ngrams(tokens: list[str], ngram_range: tuple[int, int]) -> list[str]:
    """Expands unigram `tokens` into underscore-joined n-grams within `ngram_range`.

    Preconditions:
        `ngram_range` is `(min_n, max_n)` with `1 <= min_n <= max_n`.

    Parameters:
        tokens: Unigram tokens, as returned by `tokenize()`.
        ngram_range: Inclusive range of n-gram sizes to produce.

    Returns:
        All contiguous n-grams of `tokens` for each `n` in `ngram_range`,
        each joined with `_` (e.g. `("real", "madrid")` -> `"real_madrid"`),
        concatenated in order of increasing `n`. `ngram_range=(1, 1)`
        returns `tokens` unchanged. Returns `[]` if `tokens` is shorter than
        `ngram_range`'s minimum.
    """
    min_n, max_n = ngram_range
    result = []
    for n in range(min_n, max_n + 1):
        if n > len(tokens):
            continue
        result.extend("_".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
    return result


class TfidfRetriever:
    """Cosine similarity over TF-IDF vectors built from team summary text."""

    def __init__(self, ngram_range: tuple[int, int] = (1, 1), name: str | None = None) -> None:
        """Constructs an unfitted TfidfRetriever.

        Parameters:
            ngram_range: Inclusive `(min_n, max_n)` range of n-gram sizes to
                index and query with. `(1, 1)` (default) is unigram-only.
            name: Retriever name recorded on `SearchResult.retriever_name`
                and used as the `MODEL_REGISTRY` key. Defaults to
                `"tfidf_v1"` for unigram, `"tfidf_ngram_v1"` otherwise.

        Side effects:
            Initializes `self._documents`, `self._doc_term_weights`,
            `self._doc_norms`, and `self._idf` to empty containers.

        Raises:
            None.
        """
        self.ngram_range = ngram_range
        self.name = name or ("tfidf_v1" if ngram_range == (1, 1) else "tfidf_ngram_v1")
        self.config = {"ngram_range": list(ngram_range)}
        self._documents: list[Document] = []
        self._doc_term_weights: list[dict[str, float]] = []
        self._doc_norms: list[float] = []
        self._idf: dict[str, float] = {}

    def _tokens(self, text: str) -> list[str]:
        return ngrams(tokenize(text), self.ngram_range)

    def fit(self, documents: list[Document]) -> None:
        """Builds the TF-IDF index (IDF table, per-document term weights and
        norms) from `documents`, replacing any previously fitted state.

        Preconditions:
            `documents` is a list of `Document` instances (may be empty where an
            empty list yields an empty index and every subsequent `search()`
            call returns `[]`). Each `Document.text` should be a string;
            duplicate `team_id`s are not rejected here — `search()` will
            simply return duplicate `team_id`s in its results.

        Parameters:
            documents: The full corpus to index, one `Document` per team.

        Side effects:
            Overwrites `self._documents`, `self._doc_term_weights`,
            `self._doc_norms`, and `self._idf` in place. Any index
            previously built by `fit()` or `load()` is discarded. Does not
            read or write any file.
        """
        self._documents = documents
        doc_term_counts = [Counter(self._tokens(doc.text)) for doc in documents]

        doc_freq: Counter[str] = Counter()
        for counts in doc_term_counts:
            doc_freq.update(counts.keys())

        num_docs = len(documents)
        self._idf = {
            term: math.log((1 + num_docs) / (1 + df)) + 1.0 for term, df in doc_freq.items()
        }

        self._doc_term_weights = []
        self._doc_norms = []
        for counts in doc_term_counts:
            weights = {term: tf * self._idf[term] for term, tf in counts.items()}
            norm = math.sqrt(sum(w * w for w in weights.values()))
            self._doc_term_weights.append(weights)
            self._doc_norms.append(norm)

    def search(self, query: str, top_k: int) -> list[SearchResult]:
        """Ranks indexed documents by cosine similarity to `query` in TF-IDF space.

        Preconditions:
            `fit()` or `load()` should have been called first to populate
            the index; if neither has been called, `self._documents` is
            empty and this method returns `[]`. `top_k`
            should be a non-negative integer; `top_k <= 0` returns `[]` .

        Parameters:
            query: Free-text query string. May be empty or contain only
                terms absent from the fitted vocabulary.
            top_k: Maximum number of results to return.

        Returns:
            A list of `SearchResult`, ordered by descending cosine
            similarity score, ties broken by ascending `team_id`, truncated
            to at most `top_k` entries. `rank` is 1-indexed and contiguous
            within the returned list. Returns
            `[]` if: the index is empty, `query` tokenizes to nothing, none
            of the query's terms appear in the fitted vocabulary, or every
            document with a matching term has zero norm.
        """
        if not self._documents:
            return []

        query_counts = Counter(self._tokens(query))
        if not query_counts:
            return []

        query_weights = {
            term: tf * self._idf[term] for term, tf in query_counts.items() if term in self._idf
        }
        query_norm = math.sqrt(sum(w * w for w in query_weights.values()))
        if query_norm == 0.0:
            return []

        scores = []
        for i, doc in enumerate(self._documents):
            doc_weights = self._doc_term_weights[i]
            doc_norm = self._doc_norms[i]
            if doc_norm == 0.0:
                continue
            dot = sum(
                weight * doc_weights[term]
                for term, weight in query_weights.items()
                if term in doc_weights
            )
            if dot == 0.0:
                continue
            scores.append((doc, dot / (query_norm * doc_norm)))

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
        """Serializes the fitted index (IDF table, per-document term weights
        and norms, and source documents) to `path` as JSON.

        Preconditions:
            `path`'s parent directory must already exist. The retriever need
            not be fitted — an unfitted retriever serializes its empty
            state, and `load()` will later reproduce an equally-empty
            retriever from that file.

        Parameters:
            path: Destination file path. Overwritten unconditionally if it
                already exists.

        Side effects:
            Writes (creates or overwrites) the file at `path`. Does not
            modify any in-memory state of `self`.

        Raises:
            `OSError` (e.g. `FileNotFoundError`, `PermissionError`) if
            `path` cannot be written — not caught here, propagates to the
            caller. `TypeError` if internal state contains a
            non-JSON-serializable value (not expected under normal use).
        """
        path.write_text(
            json.dumps(
                {
                    "idf": self._idf,
                    "doc_term_weights": self._doc_term_weights,
                    "doc_norms": self._doc_norms,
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
        """Restores index state previously written by `save()`, replacing
        any currently fitted state.

        Preconditions:
            `path` must exist and contain a JSON object previously produced
            by `save()` (with `idf`, `doc_term_weights`, `doc_norms`, and
            `documents` keys, the last a list of objects with `team_id`,
            `text`, `sport`, `league`). Loading a file not produced by
            `save()` is undefined behavior.

        Parameters:
            path: Source file path to read.

        Side effects:
            Overwrites `self._idf`, `self._doc_term_weights`,
            `self._doc_norms`, and `self._documents` in place. Any index
            previously built by `fit()` or `load()` is discarded.

        Raises:
            `FileNotFoundError` if `path` does not exist. `json.JSONDecodeError`
            if `path`'s contents are not valid JSON. `KeyError` if the
            decoded JSON is missing one of the four expected top-level keys,
            or a document entry is missing `team_id`/`text`/`sport`/`league`.
            None of these are caught here — they propagate to the caller.
        """
        data = json.loads(path.read_text())
        self._idf = data["idf"]
        self._doc_term_weights = data["doc_term_weights"]
        self._doc_norms = data["doc_norms"]
        self._documents = [Document(**d) for d in data["documents"]]
