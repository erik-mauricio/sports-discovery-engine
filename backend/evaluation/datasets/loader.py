"""Loads and validates the query/judgment benchmark file."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from backend.evaluation.datasets.schema import validate_queries

TEAM_SUMMARIES_PATH = Path(__file__).parents[3] / "data" / "team_summaries.json"


@dataclass(frozen=True)
class QueryJudgment:
    query_id: str
    query: str
    category: str
    judgments: dict[str, int]
    notes: str
    split: str


def _load_known_team_ids() -> set[str]:
    """Returns the set of valid team IDs from team_summaries.json."""
    with open(TEAM_SUMMARIES_PATH) as f:
        return set(json.load(f).keys())


def load_queries(path: str | Path, split: str | None = None) -> list[QueryJudgment]:
    """Loads and validates a queries_v*.json file.

    If `split` is given ("train" or "held_out"), only matching queries are
    returned used to keep held-out queries out of weight-tuning runs.
    """
    with open(path) as f:
        data = json.load(f)

    known_team_ids = _load_known_team_ids()
    validate_queries(data, known_team_ids)

    records = [
        QueryJudgment(
            query_id=record["query_id"],
            query=record["query"],
            category=record["category"],
            judgments=record["judgments"],
            notes=record.get("notes", ""),
            split=record.get("split", "train"),
        )
        for record in data["queries"]
    ]

    if split is not None:
        records = [r for r in records if r.split == split]

    return records


def dataset_version(path: str | Path) -> str:
    """Returns the 'version' field of a queries_v*.json file."""
    with open(path) as f:
        data = json.load(f)
    return data["version"]
