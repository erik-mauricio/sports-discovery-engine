"""Fuzzy alias/nickname retriever: exact alias lookup, then fuzzy name matching.

Layered per Phase 2 design discussion: a small hand-authored table
(`backend/evaluation/datasets/team_aliases.json`) covers acronyms/nicknames
with no character overlap with the official name (e.g. "PSG"), while
rapidfuzz handles typos and partial-name matches that share real overlap
(e.g. "Barca" -> "FC Barcelona", "Arsenl" -> "Arsenal F.C.").
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

from rapidfuzz import fuzz, process

from backend.retrieval.base import Document, SearchResult

_DEFAULT_ALIASES_PATH = (
    Path(__file__).parents[1] / "evaluation" / "datasets" / "team_aliases.json"
)


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return normalized.encode("ascii", "ignore").decode("ascii")


def load_aliases(path: Path = _DEFAULT_ALIASES_PATH) -> dict[str, str]:
    """Loads the manually written alias table.

    Parameters:
        path: Path to a JSON file with an `"aliases"` object mapping
            nickname -> canonical team ID.

    Returns:
        The `"aliases"` dict, unmodified.

    Raises:
        `FileNotFoundError` if `path` does not exist. `json.JSONDecodeError`
        if its contents are not valid JSON. `KeyError` if the `"aliases"`
        key is missing.
    """
    with open(path) as f:
        return json.load(f)["aliases"]


class FuzzyAliasRetriever:
    """Resolves a query to team IDs via exact alias lookup, then fuzzy name matching."""

    def __init__(
        self,
        score_cutoff: int = 75,
        aliases_path: Path = _DEFAULT_ALIASES_PATH,
        name: str | None = None,
    ) -> None:
        """Constructs an unfitted FuzzyAliasRetriever.

        Parameters:
            score_cutoff: Minimum rapidfuzz `WRatio` score (0-100) for a
                fuzzy match to be included. Matches below this threshold are treated
                as unrelated and dropped.
            aliases_path: Path to the alias table.
            name: Retriever name recorded on `SearchResult.retriever_name`
                and used as the `MODEL_REGISTRY` key. Defaults to `"fuzzy_v1"`.

        Side effects:
            Initializes fitted state to empty.

        """
        self.score_cutoff = score_cutoff
        self.aliases_path = aliases_path
        self.name = name or "fuzzy_v1"
        self.config = {"score_cutoff": score_cutoff}
        self._documents: list[Document] = []
        self._aliases: dict[str, str] = {}
        self._team_ids: list[str] = []
        self._normalized_team_ids: dict[str, str] = {}  # normalized -> canonical

    def fit(self, documents: list[Document]) -> None:
        """Indexes team IDs and loads the alias table.

        Parameters:
            documents: The full corpus; may be empty.

        Side effects:
            Overwrites `self._documents`, `self._team_ids`,
            `self._normalized_team_ids`, and `self._aliases` (loaded from
            `self.aliases_path`).

        Raises:
            `FileNotFoundError`/`json.JSONDecodeError`/`KeyError` if
            `self.aliases_path` is missing or malformed; not caught here.
        """
        self._documents = documents
        self._team_ids = [doc.team_id for doc in documents]
        self._normalized_team_ids = {
            _strip_accents(team_id).lower(): team_id for team_id in self._team_ids
        }
        self._aliases = load_aliases(self.aliases_path) if documents else {}

    def search(self, query: str, top_k: int) -> list[SearchResult]:
        """Resolves `query` to team IDs: exact alias/team-ID match first, then
        fuzzy name matching for typos and partial-name overlap.

        Preconditions:
            `fit()` or `load()` should have been called first; otherwise
            returns `[]`.

        Parameters:
            query: Free-text query string.
            top_k: Maximum number of results to return.

        Returns:
            A list of `SearchResult`. An exact alias or team-ID match (after
            accent-stripping and case-folding) returns a single result with
            `score=1.0`. Otherwise, up to `top_k` fuzzy matches with
            `score = WRatio / 100`, restricted to those at or above
            `self.score_cutoff`, ordered by descending score. Returns `[]`
            if `query` is empty, too short to fuzzy match meaningfully, or
            no match clears `self.score_cutoff`.
        """
        if not self._documents or not query.strip():
            return []

        team_by_id = {doc.team_id: doc for doc in self._documents}
        normalized_query = _strip_accents(query).lower().strip()

        if query in self._aliases:
            canonical = self._aliases[query]
            doc = team_by_id.get(canonical)
            if doc:
                return [self._result(doc, 1.0, rank=1)]

        if normalized_query in self._normalized_team_ids:
            canonical = self._normalized_team_ids[normalized_query]
            doc = team_by_id[canonical]
            return [self._result(doc, 1.0, rank=1)]

        if len(normalized_query) < 3:
            return []

        # process.extract scores against a mapping's *values*; invert so the
        # returned key is the canonical team_id (see rapidfuzz semantics).
        choices = {canonical: normalized for normalized, canonical in self._normalized_team_ids.items()}
        matches = process.extract(
            normalized_query,
            choices,
            scorer=fuzz.WRatio,
            score_cutoff=self.score_cutoff,
            limit=top_k,
        )
        results = []
        for _, score, canonical in matches:
            doc = team_by_id[canonical]
            results.append((doc, score / 100.0))

        results.sort(key=lambda pair: (-pair[1], pair[0].team_id))
        return [self._result(doc, score, rank) for rank, (doc, score) in enumerate(results, start=1)]

    def _result(self, doc: Document, score: float, rank: int) -> SearchResult:
        return SearchResult(
            team_id=doc.team_id,
            score=score,
            rank=rank,
            retriever_name=self.name,
            sport=doc.sport,
            league=doc.league,
        )

    def save(self, path: Path) -> None:
        """Serializes the fitted team-ID index to `path` as JSON.

        Parameters:
            path: Destination file path.

        Side effects:
            Writes (creates or overwrites) the file at `path`. Does not
            serialize the alias table itself, since it is re-read from
            `self.aliases_path` on `load()`.

        Raises:
            `OSError` if `path` cannot be written; not caught here.
        """
        path.write_text(
            json.dumps(
                {
                    "aliases_path": str(self.aliases_path),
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

        Returns:
            None.

        Side effects:
            Overwrites `self._documents`, `self._team_ids`,
            `self._normalized_team_ids`, `self.aliases_path`, and
            `self._aliases` (re-loaded from the restored `aliases_path`).

        Raises:
            `FileNotFoundError` if `path` or the restored `aliases_path`
            does not exist. `json.JSONDecodeError`/`KeyError` on malformed
            content. None are caught here.
        """
        data = json.loads(path.read_text())
        self.aliases_path = Path(data["aliases_path"])
        self._documents = [Document(**d) for d in data["documents"]]
        self._team_ids = [doc.team_id for doc in self._documents]
        self._normalized_team_ids = {
            _strip_accents(team_id).lower(): team_id for team_id in self._team_ids
        }
        self._aliases = load_aliases(self.aliases_path) if self._documents else {}
