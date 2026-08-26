"""
engine.py

The single entry point for the command engine. This is the only module
the AI layer (Program 1) ever talks to.

handle_command(command: dict) -> result: dict

Never raises to the caller. Any problem (bad command shape, unresolvable
filter value, unknown stat) comes back as {"error": "..."} so the AI
layer can turn it into a clarification question rather than crashing.

This module contains no natural-language handling and no statistics
knowledge of its own — it only orchestrates commands.py (validation),
queries.py (data + filtering), and calculations.py (math).
"""

from . import commands
from . import queries
from . import calculations


def handle_command(command: dict) -> dict:
    try:
        validated = commands.validate_command(command)
    except commands.CommandValidationError as e:
        return {"error": str(e)}

    intent = validated["command"]

    try:
        if intent == "GET_STAT":
            return _handle_get_stat(validated)
        if intent == "GET_MATCHES":
            return _handle_get_matches(validated)
        if intent == "GET_LAST_MATCHES":
            return _handle_get_last_matches(validated)
        if intent in ("GET_SEASON_STATS", "GET_COMPETITION_STATS", "GET_OPPONENT_STATS"):
            return _handle_stat_bundle(validated)
        if intent == "COMPARE_PLAYERS":
            return _handle_compare_players(validated)

        return {"error": f"No handler implemented for '{intent}'"}

    except (queries.DataLoadError, calculations.UnknownStatError, ValueError) as e:
        return {"error": str(e)}


def _handle_get_stat(cmd):
    matches = queries.get_player_matches(cmd["player"])
    filtered = queries.apply_filters(matches, cmd["filters"])
    result = calculations.compute_stat(filtered, cmd["stat"])
    return {
        "command": cmd["command"],
        "player": cmd["player"],
        "filters": cmd["filters"],
        "result": result,
    }


def _handle_get_matches(cmd):
    matches = queries.get_player_matches(cmd["player"])
    filtered = queries.apply_filters(matches, cmd["filters"])
    return {
        "command": cmd["command"],
        "player": cmd["player"],
        "filters": cmd["filters"],
        "match_count": len(filtered),
        "matches": filtered,
    }


def _handle_get_last_matches(cmd):
    matches = queries.get_player_matches(cmd["player"])
    filtered = queries.apply_filters(matches, cmd["filters"])
    last_n = queries.last_n_matches(filtered, cmd["count"])
    return {
        "command": cmd["command"],
        "player": cmd["player"],
        "filters": cmd["filters"],
        "requested_count": cmd["count"],
        "returned_count": len(last_n),
        "matches": last_n,
    }


def _handle_stat_bundle(cmd):
    matches = queries.get_player_matches(cmd["player"])
    filtered = queries.apply_filters(matches, cmd["filters"])

    if cmd["stat"]:
        results = [calculations.compute_stat(filtered, cmd["stat"])]
    else:
        results = calculations.compute_stat_bundle(filtered)

    return {
        "command": cmd["command"],
        "player": cmd["player"],
        "filters": cmd["filters"],
        "match_count": len(filtered),
        "results": results,
    }


def _handle_compare_players(cmd):
    output = {}
    for player in cmd["players"]:
        matches = queries.get_player_matches(player)
        filtered = queries.apply_filters(matches, cmd["filters"])

        if cmd["stat"]:
            results = [calculations.compute_stat(filtered, cmd["stat"])]
        else:
            results = calculations.compute_stat_bundle(filtered)

        output[player] = {
            "match_count": len(filtered),
            "results": results,
        }

    return {
        "command": cmd["command"],
        "players": cmd["players"],
        "filters": cmd["filters"],
        "comparison": output,
    }
