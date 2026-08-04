"""Tests for query/judgment benchmark file validation in datasets/schema.py."""

import pytest

from backend.evaluation.datasets.schema import QuerySchemaError, validate_queries

KNOWN_TEAMS = {"Arsenal F.C.", "FC Barcelona"}


def _valid_data():
    return {
        "version": "v1",
        "queries": [
            {
                "query_id": "Q001",
                "query": "historic club",
                "category": "historical_identity",
                "judgments": {"Arsenal F.C.": 3, "FC Barcelona": 2},
                "notes": "",
            }
        ],
    }


def test_valid_data_passes():
    """A well-formed dataset passes validation without raising."""
    validate_queries(_valid_data(), KNOWN_TEAMS)


def test_missing_top_level_keys():
    """A dataset missing 'version' raises QuerySchemaError."""
    with pytest.raises(QuerySchemaError):
        validate_queries({"queries": []}, KNOWN_TEAMS)


def test_bad_query_id_format():
    """A query_id not matching the Q### pattern raises QuerySchemaError."""
    data = _valid_data()
    data["queries"][0]["query_id"] = "1"
    with pytest.raises(QuerySchemaError):
        validate_queries(data, KNOWN_TEAMS)


def test_duplicate_query_id():
    """Two records sharing the same query_id raise QuerySchemaError."""
    data = _valid_data()
    data["queries"].append(dict(data["queries"][0]))
    with pytest.raises(QuerySchemaError):
        validate_queries(data, KNOWN_TEAMS)


def test_unknown_category():
    """A category not present in categories.json raises QuerySchemaError."""
    data = _valid_data()
    data["queries"][0]["category"] = "not_a_category"
    with pytest.raises(QuerySchemaError):
        validate_queries(data, KNOWN_TEAMS)


def test_invalid_grade():
    """A judgment grade outside 0-3 raises QuerySchemaError."""
    data = _valid_data()
    data["queries"][0]["judgments"]["Arsenal F.C."] = 5
    with pytest.raises(QuerySchemaError):
        validate_queries(data, KNOWN_TEAMS)


def test_no_positive_judgments():
    """A query whose judgments are all grade 0 raises QuerySchemaError."""
    data = _valid_data()
    data["queries"][0]["judgments"] = {"Arsenal F.C.": 0}
    with pytest.raises(QuerySchemaError):
        validate_queries(data, KNOWN_TEAMS)


def test_unknown_team_id():
    """A judgment referencing a team_id outside the known set raises QuerySchemaError."""
    data = _valid_data()
    data["queries"][0]["judgments"]["Unknown Team"] = 1
    with pytest.raises(QuerySchemaError):
        validate_queries(data, KNOWN_TEAMS)


def test_invalid_split():
    """A split value other than 'train'/'held_out' raises QuerySchemaError."""
    data = _valid_data()
    data["queries"][0]["split"] = "test"
    with pytest.raises(QuerySchemaError):
        validate_queries(data, KNOWN_TEAMS)
