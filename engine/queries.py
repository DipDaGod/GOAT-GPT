"""
queries.py

Deterministic data access layer.

Loads the cleaned match JSON and applies structured filters
(opponent, team, competition, season, round, venue, result).

This module knows nothing about natural language, commands, or intents.
It only knows how to load match records and filter them.
"""

import json
from pathlib import Path
from functools import lru_cache

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

PLAYER_FILES = {
    "Messi": DATA_DIR / "Messi-Matches.json",
    "Ronaldo": DATA_DIR / "Ronaldo-Matches.json",
}


class DataLoadError(Exception):
    pass


@lru_cache(maxsize=None)
def _load_player_matches(player: str):
    """
    Loads and caches a player's match list.
    Data files are sorted most-recent-first already (verified against
    the real source data), so no re-sorting is done here.
    """
    path = PLAYER_FILES.get(player)
    if path is None:
        raise DataLoadError(f"No data file configured for player '{player}'.")
    if not path.exists():
        raise DataLoadError(f"Data file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        matches = json.load(f)

    return matches


def get_player_matches(player: str):
    """Returns the full (unfiltered) match list for a player."""
    return _load_player_matches(player)


def known_values(player_or_both, field: str):
    """
    Returns the set of distinct non-null values for a given field,
    across one player or both. Used by commands.py to validate/resolve
    filter values (e.g. confirming an opponent name actually exists).
    """
    if player_or_both == "both":
        players = PLAYER_FILES.keys()
    else:
        players = [player_or_both]

    values = set()
    for p in players:
        for m in _load_player_matches(p):
            v = m.get(field)
            if v is not None:
                values.add(v)
    return values


# Filter keys and the match-record field each one applies to.
FILTER_FIELD_MAP = {
    "opponent": "opponent",
    "team": "team",
    "competition": "competition",
    "season": "season",
    "round": "round",
    "venue": "venue",
    "result": "result",
}


def apply_filters(matches, filters: dict):
    """
    Applies a dict of already-normalized filter values
    (see commands.py for normalization/alias resolution) to a match list.

    filters values must already be canonical (e.g. "Champions League",
    not "ucl") — this function does exact matching only, on purpose,
    so any ambiguity/alias resolution bugs surface in commands.py
    where they belong, not silently here.
    """
    if not filters:
        return list(matches)

    result = matches
    for filter_key, filter_value in filters.items():
        if filter_value is None:
            continue
        field = FILTER_FIELD_MAP.get(filter_key)
        if field is None:
            raise ValueError(f"Unknown filter key: '{filter_key}'")
        result = [m for m in result if m.get(field) == filter_value]

    return result


def last_n_matches(matches, n: int):
    """
    Returns the first N matches from an already-filtered, already
    most-recent-first-sorted list.
    """
    if n < 1:
        raise ValueError("count must be >= 1")
    return matches[:n]
