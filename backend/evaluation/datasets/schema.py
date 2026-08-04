"""Validation for the query/judgment benchmark file format."""

import json
import re
from pathlib import Path

_QUERY_ID_PATTERN = re.compile(r"^Q\d{3}$")
_VALID_GRADES = {0, 1, 2, 3}

_CATEGORIES_PATH = Path(__file__).parent / "categories.json"


class QuerySchemaError(Exception):
    """Raised when a query/judgment file fails validation."""


def _load_category_slugs() -> set[str]:
    """Returns the set of valid category slugs from categories.json."""
    with open(_CATEGORIES_PATH) as f:
        data = json.load(f)
    return {c["slug"] for c in data["categories"]}


def validate_queries(data: dict, known_team_ids: set[str]) -> None:
    """Validates the parsed contents of a queries_v*.json file.

    Raises QuerySchemaError on the first violation found.
    """
    if "version" not in data or "queries" not in data:
        raise QuerySchemaError("file must contain 'version' and 'queries' keys")

    category_slugs = _load_category_slugs()
    seen_ids: set[str] = set()

    for record in data["queries"]:
        query_id = record.get("query_id")
        if not query_id or not _QUERY_ID_PATTERN.match(query_id):
            raise QuerySchemaError(f"invalid query_id: {query_id!r}")
        if query_id in seen_ids:
            raise QuerySchemaError(f"duplicate query_id: {query_id}")
        seen_ids.add(query_id)

        if not record.get("query"):
            raise QuerySchemaError(f"{query_id}: missing 'query' text")

        category = record.get("category")
        if category not in category_slugs:
            raise QuerySchemaError(f"{query_id}: unknown category {category!r}")

        judgments = record.get("judgments")
        if not judgments:
            raise QuerySchemaError(f"{query_id}: 'judgments' must be non-empty")

        has_positive = False
        for team_id, grade in judgments.items():
            if grade not in _VALID_GRADES:
                raise QuerySchemaError(f"{query_id}: invalid grade {grade!r} for {team_id!r}")
            if grade > 0:
                has_positive = True
            if team_id not in known_team_ids:
                raise QuerySchemaError(f"{query_id}: unknown team_id {team_id!r}")
        if not has_positive:
            raise QuerySchemaError(f"{query_id}: judgments contain no relevant (>0) team")

        split = record.get("split", "train")
        if split not in ("train", "held_out"):
            raise QuerySchemaError(f"{query_id}: invalid split {split!r}")
