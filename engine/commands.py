"""
commands.py

Command schema + validation + alias resolution.

This is where incoming structured commands (eventually produced by the
AI layer, but just as easily handed in by hand for testing) get checked
and normalized *before* anything touches the data. The engine never
trusts a command at face value — an unresolvable opponent name, an
unknown stat, or a malformed filter should raise a clear error here
rather than silently producing a wrong (e.g. empty) result downstream.
"""

import json
import re
from pathlib import Path

from . import queries
from .calculations import STAT_REGISTRY

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "commands.json"

with CONFIG_PATH.open("r", encoding="utf-8") as f:
    _CONFIG = json.load(f)

COMPETITION_ALIASES = {k.lower(): v for k, v in _CONFIG["competitions"]["aliases"].items()}
COMPETITION_CANONICAL = set(_CONFIG["competitions"]["canonical"])

ROUND_ALIASES = {k.lower(): v for k, v in _CONFIG["rounds"]["aliases"].items()}
ROUND_CANONICAL = set(_CONFIG["rounds"]["canonical"])

PLAYER_ALIASES = {
    "messi": "Messi",
    "leo messi": "Messi",
    "lionel messi": "Messi",
    "leo": "Messi",
    "ronaldo": "Ronaldo",
    "cristiano": "Ronaldo",
    "cristiano ronaldo": "Ronaldo",
    "cr7": "Ronaldo",
}

# Small set of common nicknames for opponent/team names. Anything not
# in here still resolves fine via case-insensitive exact match against
# the real values in the data.
OPPONENT_TEAM_ALIASES = {
    "barca": "Barcelona",
    "fc barcelona": "Barcelona",
    "real": "Real Madrid",
    "real madrid cf": "Real Madrid",
    "man utd": "Manchester United",
    "man united": "Manchester United",
    "manu": "Manchester United",
    "man city": "Manchester City",
    "psg": "Paris Saint-Germain",
    "juve": "Juventus",
    "inter": "Inter Milan",
    "bayern": "Bayern Munich",
    "atleti": "Atletico Madrid",
    "atletico": "Atletico Madrid",
    "spurs": "Tottenham Hotspur",
    "athletic club": "Athletic Bilbao",
}

VALID_INTENTS = {
    "GET_STAT",
    "GET_MATCHES",
    "GET_LAST_MATCHES",
    "GET_SEASON_STATS",
    "GET_COMPETITION_STATS",
    "GET_OPPONENT_STATS",
    "COMPARE_PLAYERS",
}

ALLOWED_FILTER_KEYS = {"opponent", "team", "competition", "season", "round", "venue", "result"}

VENUE_CANONICAL = {"Home", "Away", "Neutral"}
RESULT_CANONICAL = {"Win", "Loss", "Draw"}

_SEASON_FULL = re.compile(r"^(\d{4})[-/](\d{4})$")
_SEASON_SHORT = re.compile(r"^(\d{4})[-/](\d{2})$")
_SEASON_SHORT_SHORT = re.compile(r"^(\d{2})[-/](\d{2})$")


class CommandValidationError(Exception):
    pass


def normalize_player(value: str) -> str:
    if value is None:
        raise CommandValidationError("Missing required field: player")
    key = value.strip().lower()
    if key in PLAYER_ALIASES:
        return PLAYER_ALIASES[key]
    raise CommandValidationError(
        f"Unrecognized player '{value}'. Expected Messi or Ronaldo."
    )


def normalize_stat(value: str) -> str:
    if value is None:
        raise CommandValidationError("Missing required field: stat")
    key = value.strip()
    if key in STAT_REGISTRY:
        return key
    # allow case/space-insensitive convenience matching too
    lowered = key.lower().replace(" ", "_")
    for candidate in STAT_REGISTRY:
        if candidate.lower() == lowered:
            return candidate
    raise CommandValidationError(
        f"Unknown stat '{value}'. Valid stats: {', '.join(sorted(STAT_REGISTRY.keys()))}"
    )


def normalize_season(value: str) -> str:
    if value is None:
        raise CommandValidationError("Missing season value")
    v = value.strip()

    m = _SEASON_FULL.match(v)
    if m:
        return f"{m.group(1)}-{m.group(2)}"

    m = _SEASON_SHORT.match(v)
    if m:
        start = m.group(1)
        end = start[:2] + m.group(2)
        return f"{start}-{end}"

    m = _SEASON_SHORT_SHORT.match(v)
    if m:
        start = "20" + m.group(1)
        end = "20" + m.group(2)
        return f"{start}-{end}"

    raise CommandValidationError(
        f"Could not parse season '{value}'. Expected a format like '2017-2018'."
    )


def normalize_competition(value: str) -> str:
    if value is None:
        return None
    if value in COMPETITION_CANONICAL:
        return value
    key = value.strip().lower()
    if key in COMPETITION_ALIASES:
        return COMPETITION_ALIASES[key]
    raise CommandValidationError(
        f"Unrecognized competition '{value}'. If this is a real "
        f"competition not yet in config/commands.json, it needs to be "
        f"added there rather than fuzzy-matched."
    )


def normalize_round(value: str) -> str:
    if value is None:
        return None
    if value in ROUND_CANONICAL:
        return value
    key = value.strip().lower()
    if key in ROUND_ALIASES:
        return ROUND_ALIASES[key]
    raise CommandValidationError(f"Unrecognized round '{value}'.")


def normalize_venue(value: str) -> str:
    if value is None:
        return None
    key = value.strip().capitalize()
    if key in VENUE_CANONICAL:
        return key
    raise CommandValidationError(
        f"Unrecognized venue '{value}'. Expected Home, Away, or Neutral."
    )


def normalize_result(value: str) -> str:
    if value is None:
        return None
    key = value.strip().capitalize()
    if key in RESULT_CANONICAL:
        return key
    raise CommandValidationError(
        f"Unrecognized result '{value}'. Expected Win, Loss, or Draw."
    )


def normalize_opponent_or_team(value: str, field: str, player: str = None) -> str:
    """
    field is 'opponent' or 'team' — used to pick which known-value set
    to validate against. If player is given, restricts the known-value
    check to that player's own data (a bit stricter/faster); otherwise
    checks against both players' data combined.
    """
    if value is None:
        return None

    scope = player if player else "both"
    known = queries.known_values(scope, field)

    # exact case-insensitive match against real data first
    lowered = value.strip().lower()
    for known_value in known:
        if known_value.lower() == lowered:
            return known_value

    # fall back to nickname table
    if lowered in OPPONENT_TEAM_ALIASES:
        canonical = OPPONENT_TEAM_ALIASES[lowered]
        if canonical in known:
            return canonical

    raise CommandValidationError(
        f"Unrecognized {field} '{value}' for player scope '{scope}'. "
        f"It may be misspelled, or this player may never have "
        f"played that opponent/team in the data."
    )


def normalize_filters(filters: dict, player: str = None) -> dict:
    if not filters:
        return {}

    unknown_keys = set(filters.keys()) - ALLOWED_FILTER_KEYS
    if unknown_keys:
        raise CommandValidationError(f"Unknown filter key(s): {', '.join(unknown_keys)}")

    normalized = {}
    if "opponent" in filters:
        normalized["opponent"] = normalize_opponent_or_team(filters["opponent"], "opponent", player)
    if "team" in filters:
        normalized["team"] = normalize_opponent_or_team(filters["team"], "team", player)
    if "competition" in filters:
        normalized["competition"] = normalize_competition(filters["competition"])
    if "season" in filters:
        normalized["season"] = normalize_season(filters["season"]) if filters["season"] else None
    if "round" in filters:
        normalized["round"] = normalize_round(filters["round"])
    if "venue" in filters:
        normalized["venue"] = normalize_venue(filters["venue"])
    if "result" in filters:
        normalized["result"] = normalize_result(filters["result"])

    return normalized


def validate_command(command: dict) -> dict:
    """
    Validates and normalizes a structured command. Returns a new dict
    with all values resolved to canonical form. Raises
    CommandValidationError on anything malformed or unresolvable.
    """
    if not isinstance(command, dict):
        raise CommandValidationError("Command must be a JSON object.")

    intent = command.get("command")
    if intent not in VALID_INTENTS:
        raise CommandValidationError(
            f"Unknown command '{intent}'. Valid commands: {', '.join(sorted(VALID_INTENTS))}"
        )

    if intent == "COMPARE_PLAYERS":
        players_raw = command.get("players")
        if not players_raw or not isinstance(players_raw, list) or len(players_raw) != 2:
            raise CommandValidationError("COMPARE_PLAYERS requires exactly 2 players.")
        players = [normalize_player(p) for p in players_raw]
        if players[0] == players[1]:
            raise CommandValidationError("COMPARE_PLAYERS requires two different players.")

        stat = normalize_stat(command["stat"]) if command.get("stat") else None
        filters = normalize_filters(command.get("filters", {}))

        return {"command": intent, "players": players, "stat": stat, "filters": filters}

    # all other intents require a single player
    player = normalize_player(command.get("player"))
    filters = normalize_filters(command.get("filters", {}), player=player)

    if intent == "GET_STAT":
        stat = normalize_stat(command.get("stat"))
        return {"command": intent, "player": player, "stat": stat, "filters": filters}

    if intent == "GET_MATCHES":
        return {"command": intent, "player": player, "filters": filters}

    if intent == "GET_LAST_MATCHES":
        count = command.get("count", 10)
        if not isinstance(count, int) or count < 1:
            raise CommandValidationError("count must be a positive integer.")
        return {"command": intent, "player": player, "count": count, "filters": filters}

    if intent == "GET_SEASON_STATS":
        if "season" not in command or not command["season"]:
            raise CommandValidationError("GET_SEASON_STATS requires a season.")
        season = normalize_season(command["season"])
        stat = normalize_stat(command["stat"]) if command.get("stat") else None
        merged_filters = dict(filters)
        merged_filters["season"] = season
        return {"command": intent, "player": player, "stat": stat, "filters": merged_filters}

    if intent == "GET_COMPETITION_STATS":
        if "competition" not in command or not command["competition"]:
            raise CommandValidationError("GET_COMPETITION_STATS requires a competition.")
        competition = normalize_competition(command["competition"])
        stat = normalize_stat(command["stat"]) if command.get("stat") else None
        merged_filters = dict(filters)
        merged_filters["competition"] = competition
        return {"command": intent, "player": player, "stat": stat, "filters": merged_filters}

    if intent == "GET_OPPONENT_STATS":
        if "opponent" not in command or not command["opponent"]:
            raise CommandValidationError("GET_OPPONENT_STATS requires an opponent.")
        opponent = normalize_opponent_or_team(command["opponent"], "opponent", player)
        stat = normalize_stat(command["stat"]) if command.get("stat") else None
        merged_filters = dict(filters)
        merged_filters["opponent"] = opponent
        return {"command": intent, "player": player, "stat": stat, "filters": merged_filters}

    raise CommandValidationError(f"No handler implemented for '{intent}'")
