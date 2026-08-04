"""Retriever interface implemented by every retrieval backend."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Document:
    team_id: str
    text: str
    sport: str
    league: str


@dataclass(frozen=True)
class SearchResult:
    team_id: str
    score: float
    rank: int
    retriever_name: str
    sport: str
    league: str


class Retriever(Protocol):
    def fit(self, documents: list[Document]) -> None: ...
    def search(self, query: str, top_k: int) -> list[SearchResult]: ...
    def save(self, path: Path) -> None: ...
    def load(self, path: Path) -> None: ...
