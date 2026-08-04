"""Shared document builder used by every retriever.

Builds richer `Document.text` than early Phase 1 by including curated
Wikipedia sections (fan culture, playing style, history, rivalries) in
addition to `summary`/`extended`. `TARGET_SECTIONS` is copied from the
user's own `backend/class/text_preprocess.py` (their own curation, not the
teammate-authored core of `ir_engine.py`), which the class project used to
select which Wikipedia sections carry team-identity signal.
"""

from __future__ import annotations

import json
from pathlib import Path

from backend.retrieval.base import Document

# Manually bumped when the underlying data/team_summaries.json content changes.
# Mirrors the `version` field in backend/evaluation/datasets/queries_v1.json.
TEAM_DATA_VERSION = "v1"

TARGET_SECTIONS = {
    "overview", "background", "history", "founding", "origins",
    "style of play", "playing style", "tactics", "kit", "colors", "colours",
    "culture", "fan culture", "supporters", "ultras", "identity",
    "nickname", "nicknames", "motto", "badge", "crest",
    "support", "supporter culture", "fanbase", "fan base",
    "rivalries", "rivalry", "derby", "derbies", "notable rivalries",
    "honours", "achievements", "trophies", "titles",
    "championships", "championship history",
    "accolades", "records", "notable records",
    "stadium", "ground", "home ground",
    "arena", "home arena",
    "academy", "youth academy", "youth system", "youth team",
    "development", "reserve team", "reserves",
    "notable players", "notable alumni", "famous players",
    "coaches", "managers", "notable managers", "notable coaches",
    "ownership", "management",
    "kit and colors", "kit and colours", "club culture",
    "supporters and rivalries", "badge and colours",
    "showtime", "players", "draft history",
    "spring training", "farm system",
    "general managers",
    "draft", "cheerleaders",
}


def _matching_section_texts(sections: dict) -> list[str]:
    """Returns section texts whose header is in TARGET_SECTIONS"""
    return [
        text
        for header, text in sections.items()
        if header.lower() in TARGET_SECTIONS and text
    ]


def build_documents(team_summaries_path: Path) -> list[Document]:
    """Reads a `team_summaries.json` file and converts each team entry
    into a `Document` combining team ID, sport, league, summary, extended,
    and curated Wikipedia section text.

    Preconditions:
        `team_summaries_path` must exist and contain a JSON object mapping
        team ID strings to objects with optional `sport`, `league`,
        `summary`, `extended` string fields and an optional `sections`
        object (section header -> text). All fields are optional as missing
        ones are treated as empty/absent.

    Parameters:
        team_summaries_path: Path to the team summaries JSON file.

    Returns:
        A list of `Document`, one per key in the input JSON object
        Each `Document.text` is the team ID, `sport`, `league`, `summary`, `extended`, 
        and any section texts matching `TARGET_SECTIONS` 
        joined with single spaces, skipping empty/absent fields. Returns
        `[]` if the input JSON object is empty.

    Raises:
        `FileNotFoundError` if `team_summaries_path` does not exist.
        `json.JSONDecodeError` if its contents are not valid JSON. Both propagate to the caller.
    """
    with open(team_summaries_path) as f:
        team_summaries = json.load(f)

    documents = []
    for team_id, info in team_summaries.items():
        fields = [
            team_id,
            info.get("sport", ""),
            info.get("league", ""),
            info.get("summary", ""),
            info.get("extended", ""),
            *_matching_section_texts(info.get("sections") or {}),
        ]
        text = " ".join(filter(None, fields))
        documents.append(
            Document(
                team_id=team_id,
                text=text,
                sport=info.get("sport", ""),
                league=info.get("league", ""),
            )
        )
    return documents
