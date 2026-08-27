"""
ai/inference.py

Ties classifier.py (intent) + entity_extractor.py (spans) together into
a structured command dict in the shape engine.commands.validate_command()
expects. This module owns the mapping from "recognized spans" to
"which field of which intent's command dict they belong in" -- that
mapping is intent-specific (an OPPONENT span means something different
for GET_OPPONENT_STATS vs. GET_MATCHES's filters) and doesn't belong in
entity_extractor.py, which only knows about text, not commands.

Deliberately does NOT do alias/canonical-value resolution itself
(beyond what entity_extractor already attached for STAT/COUNT) --
that's commands.validate_command()'s job, and duplicating it here would
create two sources of truth for aliasing. If validate_command() rejects
the assembled command, that error is returned as-is: it's a genuine
"couldn't understand/resolve that" signal, not a bug in this layer.
"""
from . import classifier
from . import entity_extractor
from engine import commands as cmd_module


CONFIDENCE_FLOOR = 0.4  # below this, don't guess -- ask for clarification


class InferenceError(Exception):
    pass


def _spans_by_type(spans, span_type):
    return [s for s in spans if s["type"] == span_type]


def _first_text(spans, span_type, use_canonical=True):
    matches = _spans_by_type(spans, span_type)
    if not matches:
        return None
    span = matches[0]
    if use_canonical and "canonical" in span:
        return span["canonical"]
    return span["text"]


def _resolve_player_alias(text):
    """Best-effort alias->canonical lookup, used only to compare a
    freshly-extracted player mention against memory.players (e.g. so
    "leo" and a remembered "Messi" are recognized as the same person).
    Falls back to the raw text if it's not a known alias -- validation
    downstream will catch anything genuinely unresolvable."""
    if not text:
        return text
    return cmd_module.PLAYER_ALIASES.get(text.strip().lower(), text)


def parse(text: str, memory=None) -> dict:
    """
    Runs both models and assembles a structured command dict. Does NOT
    validate/normalize -- pass the result to engine.commands.validate_command()
    (or just engine.engine.handle_command(), which does that internally)
    before trusting it.

    `memory`, if given (an ai.memory.ConversationMemory), fills in
    player/stat/filters that THIS message doesn't mention but an
    earlier turn established -- e.g. "what about assists?" after "how
    many goals does messi have in la liga" reuses player=Messi and
    filters={competition: La Liga}. Memory only fills gaps; anything
    this message DOES specify always wins.

    Returns {"error": "..."} directly (rather than raising) for cases
    this layer itself can't recover from -- no intent signal, or a
    COMPARE_PLAYERS question that didn't yield two player mentions --
    since those aren't "malformed field" errors commands.py would catch,
    they're "the model didn't understand the question" errors that
    belong here.
    """
    intent, confidence, tokens = classifier.classify(text)
    if intent is None:
        return {"error": "Could not understand that question (empty input)."}
    if confidence < CONFIDENCE_FLOOR:
        return {
            "error": f"Not confident enough to answer (intent='{intent}', "
                     f"confidence={confidence:.2f}). Try rephrasing."
        }

    spans = entity_extractor.extract(text)

    opponent = _first_text(spans, "OPPONENT")
    competition = _first_text(spans, "COMPETITION")
    round_ = _first_text(spans, "ROUND")
    season = _first_text(spans, "SEASON")
    stat = _first_text(spans, "STAT")
    player = _first_text(spans, "PLAYER")
    players = [s["text"] for s in _spans_by_type(spans, "PLAYER")]

    if memory is not None:
        opponent = opponent or memory.filters.get("opponent")
        competition = competition or memory.filters.get("competition")
        round_ = round_ or memory.filters.get("round")
        season = season or memory.filters.get("season")
        stat = stat or memory.stat
        player = player or memory.player

        if memory.players:
            if len(players) == 0:
                players = memory.players
            elif len(players) == 1:
                mentioned = _resolve_player_alias(players[0])
                other = [p for p in memory.players if p != mentioned]
                players = [mentioned, other[0]] if other else memory.players

    filters = {}
    if opponent:
        filters["opponent"] = opponent
    if competition:
        filters["competition"] = competition
    if round_:
        filters["round"] = round_
    if season:
        filters["season"] = season

    if intent == "COMPARE_PLAYERS":
        if len(players) < 2:
            return {
                "error": "COMPARE_PLAYERS needs two players mentioned; "
                         f"only found {len(players)}: {players}"
            }
        return {
            "command": intent,
            "players": players[:2],
            "stat": stat,
            "filters": filters,
        }

    if not player:
        return {"error": "Could not identify which player this question is about."}

    if intent == "GET_STAT":
        if not stat:
            return {"error": "Could not identify which stat was asked about."}
        return {"command": intent, "player": player, "stat": stat, "filters": filters}

    if intent == "GET_MATCHES":
        return {"command": intent, "player": player, "filters": filters}

    if intent == "GET_LAST_MATCHES":
        count_str = _first_text(spans, "COUNT")
        count = int(count_str) if count_str and count_str.isdigit() else 10
        return {"command": intent, "player": player, "count": count, "filters": filters}

    if intent == "GET_SEASON_STATS":
        if not season:
            return {"error": "Could not identify which season was asked about."}
        remaining_filters = {k: v for k, v in filters.items() if k != "season"}
        return {
            "command": intent, "player": player, "season": season,
            "stat": stat, "filters": remaining_filters,
        }

    if intent == "GET_COMPETITION_STATS":
        if not competition:
            return {"error": "Could not identify which competition was asked about."}
        remaining_filters = {k: v for k, v in filters.items() if k != "competition"}
        return {
            "command": intent, "player": player, "competition": competition,
            "stat": stat, "filters": remaining_filters,
        }

    if intent == "GET_OPPONENT_STATS":
        if not opponent:
            return {"error": "Could not identify which opponent was asked about."}
        remaining_filters = {k: v for k, v in filters.items() if k != "opponent"}
        return {
            "command": intent, "player": player, "opponent": opponent,
            "stat": stat, "filters": remaining_filters,
        }

    return {"error": f"No handling implemented in ai/inference.py for intent '{intent}'"}