import pytest
from engine.engine import handle_command


def test_get_stat_end_to_end():
    result = handle_command({
        "command": "GET_STAT", "player": "ronaldo", "stat": "goals",
        "filters": {"opponent": "barca"}
    })
    assert "error" not in result
    assert result["result"]["stat"] == "goals"
    assert result["result"]["value"] == 20


def test_get_stat_opponent_alias_and_canonical_agree():
    a = handle_command({
        "command": "GET_STAT", "player": "Ronaldo", "stat": "goals",
        "filters": {"opponent": "barca"}
    })
    b = handle_command({
        "command": "GET_STAT", "player": "Ronaldo", "stat": "goals",
        "filters": {"opponent": "Barcelona"}
    })
    assert a["result"]["value"] == b["result"]["value"]


def test_champions_league_does_not_include_afc_variant():
    uefa = handle_command({
        "command": "GET_STAT", "player": "Ronaldo", "stat": "matches",
        "filters": {"competition": "champions league"}
    })
    afc = handle_command({
        "command": "GET_STAT", "player": "Ronaldo", "stat": "matches",
        "filters": {"competition": "AFC Champions League"}
    })
    assert uefa["filters"]["competition"] == "Champions League"
    assert afc["filters"]["competition"] == "AFC Champions League"
    assert uefa["result"]["value"] != afc["result"]["value"]
    assert uefa["result"]["value"] > afc["result"]["value"]


def test_get_last_matches_returns_requested_count_most_recent_first():
    result = handle_command({"command": "GET_LAST_MATCHES", "player": "Messi", "count": 5})
    assert result["returned_count"] == 5
    dates = [m["date"] for m in result["matches"]]
    assert dates == sorted(dates, reverse=True)


def test_get_season_stats_no_stat_returns_bundle():
    result = handle_command({
        "command": "GET_SEASON_STATS", "player": "messi", "season": "2011-12"
    })
    assert "error" not in result
    stat_names = {r["stat"] for r in result["results"]}
    from engine.calculations import DEFAULT_STAT_BUNDLE
    assert stat_names == set(DEFAULT_STAT_BUNDLE)


def test_compare_players_champions_league_finals():
    result = handle_command({
        "command": "COMPARE_PLAYERS", "players": ["Messi", "Ronaldo"], "stat": "goals",
        "filters": {"competition": "Champions League", "round": "Final"}
    })
    assert "error" not in result
    messi_goals = result["comparison"]["Messi"]["results"][0]["value"]
    ronaldo_goals = result["comparison"]["Ronaldo"]["results"][0]["value"]
    assert isinstance(messi_goals, int)
    assert isinstance(ronaldo_goals, int)


def test_unknown_opponent_returns_structured_error_not_exception():
    result = handle_command({
        "command": "GET_STAT", "player": "Messi", "stat": "goals",
        "filters": {"opponent": "Real Madrid FC Nonexistent"}
    })
    assert "error" in result
    assert "result" not in result


def test_unknown_stat_returns_structured_error_not_exception():
    result = handle_command({
        "command": "GET_STAT", "player": "Messi", "stat": "trophies_won", "filters": {}
    })
    assert "error" in result


def test_malformed_command_returns_structured_error_not_exception():
    result = handle_command({"command": "NOT_A_REAL_COMMAND"})
    assert "error" in result


def test_get_matches_filters_and_reports_count_consistently():
    result = handle_command({
        "command": "GET_MATCHES", "player": "Messi",
        "filters": {"competition": "La Liga", "opponent": "Real Madrid"}
    })
    assert result["match_count"] == len(result["matches"])
    assert all(m["competition"] == "La Liga" for m in result["matches"])
    assert all(m["opponent"] == "Real Madrid" for m in result["matches"])
