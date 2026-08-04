"""Tests for the shared document builder in retrieval/documents.py."""

import json

from backend.retrieval.documents import build_documents


def _write_summaries(tmp_path, data):
    path = tmp_path / "team_summaries.json"
    path.write_text(json.dumps(data))
    return path


def test_missing_fields_do_not_break_generation(tmp_path):
    """A team entry missing every optional field still produces a Document."""
    path = _write_summaries(tmp_path, {"Some FC": {}})
    docs = build_documents(path)
    assert len(docs) == 1
    assert docs[0].team_id == "Some FC"
    assert docs[0].text == "Some FC"
    assert docs[0].sport == ""
    assert docs[0].league == ""


def test_deterministic_field_ordering(tmp_path):
    """Document text always orders fields: id, sport, league, summary, extended, sections."""
    path = _write_summaries(
        tmp_path,
        {
            "Some FC": {
                "sport": "soccer",
                "league": "Test League",
                "summary": "short summary",
                "extended": "long extended text",
            }
        },
    )
    docs = build_documents(path)
    assert docs[0].text == "Some FC soccer Test League short summary long extended text"


def test_only_target_sections_are_included(tmp_path):
    """Sections outside TARGET_SECTIONS are excluded; matching ones are included."""
    path = _write_summaries(
        tmp_path,
        {
            "Some FC": {
                "sections": {
                    "Rivalries": "rivalry text",
                    "Random Trivia": "irrelevant trivia",
                    "History": "history text",
                }
            }
        },
    )
    docs = build_documents(path)
    assert "rivalry text" in docs[0].text
    assert "history text" in docs[0].text
    assert "irrelevant trivia" not in docs[0].text


def test_empty_catalog_returns_empty_list(tmp_path):
    """An empty team summaries object yields no documents."""
    path = _write_summaries(tmp_path, {})
    assert build_documents(path) == []
