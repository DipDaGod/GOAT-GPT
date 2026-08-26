import pytest
from engine import commands


# --- normalize_player ---

def test_normalize_player_aliases():
    assert commands.normalize_player("messi") == "Messi"
    assert commands.normalize_player("CR7") == "Ronaldo"
    assert commands.normalize_player("Lionel Messi") == "Messi"
    assert commands.normalize_player("cristiano") == "Ronaldo"


def test_normalize_player_unknown_raises():
    with pytest.raises(commands.CommandValidationError):
        commands.normalize_player("Neymar")


def test_normalize_player_missing_raises():
    with pytest.raises(commands.CommandValidationError):
        commands.normalize_player(None)


# --- normalize_season ---

@pytest.mark.parametrize("raw,expected", [
    ("2017-2018", "2017-2018"),
    ("2017/2018", "2017-2018"),
    ("2017-18", "2017-2018"),
    ("2017/18", "2017-2018"),
    ("17-18", "2017-2018"),
])
def test_normalize_season_formats(raw, expected):
    assert commands.normalize_season(raw) == expected


def test_normalize_season_garbage_raises():
    with pytest.raises(commands.CommandValidationError):
        commands.normalize_season("not a season")


# --- normalize_competition ---

def test_normalize_competition_canonical_passthrough():
    assert commands.normalize_competition("Champions League") == "Champions League"


def test_normalize_competition_alias():
    assert commands.normalize_competition("ucl") == "Champions League"
    assert commands.normalize_competition("UCL") == "Champions League"


def test_normalize_competition_does_not_collide_with_substrings():
    # Regression test: "champions league" must resolve to the UEFA
    # competition, not accidentally match AFC variants via containment.
    assert commands.normalize_competition("champions league") == "Champions League"
    assert commands.normalize_competition("afc champions league") == "AFC Champions League"
    assert commands.normalize_competition("world cup") == "World Cup"
    assert commands.normalize_competition("world cup qualifier") == "World Cup Qualifier"


def test_normalize_competition_unknown_raises():
    with pytest.raises(commands.CommandValidationError):
        commands.normalize_competition("Intergalactic Cup")


def test_normalize_competition_none_passthrough():
    assert commands.normalize_competition(None) is None


# --- normalize_round ---

def test_normalize_round_alias():
    assert commands.normalize_round("qf") == "Quarter-final"
    assert commands.normalize_round("r96") == "Round of 96"


def test_normalize_round_unknown_raises():
    with pytest.raises(commands.CommandValidationError):
        commands.normalize_round("Round of 9999")


# --- normalize_opponent_or_team ---

def test_normalize_opponent_alias_resolves_to_real_value():
    result = commands.normalize_opponent_or_team("barca", "opponent", player="Ronaldo")
    assert result == "Barcelona"


def test_normalize_opponent_case_insensitive_exact_match():
    result = commands.normalize_opponent_or_team("real madrid", "opponent", player="Messi")
    assert result == "Real Madrid"


def test_normalize_opponent_unknown_raises():
    with pytest.raises(commands.CommandValidationError):
        commands.normalize_opponent_or_team("Definitely Not A Team FC", "opponent", player="Messi")


# --- validate_command: shape checks per intent ---

def test_validate_get_stat_minimal():
    result = commands.validate_command({
        "command": "GET_STAT", "player": "ronaldo", "stat": "goals",
        "filters": {"opponent": "barca"}
    })
    assert result == {
        "command": "GET_STAT", "player": "Ronaldo", "stat": "goals",
        "filters": {"opponent": "Barcelona"}
    }


def test_validate_get_stat_missing_stat_raises():
    with pytest.raises(commands.CommandValidationError):
        commands.validate_command({"command": "GET_STAT", "player": "Messi", "filters": {}})


def test_validate_get_last_matches_defaults_count():
    result = commands.validate_command({
        "command": "GET_LAST_MATCHES", "player": "Ronaldo"
    })
    assert result["count"] == 10


def test_validate_get_last_matches_rejects_bad_count():
    with pytest.raises(commands.CommandValidationError):
        commands.validate_command({
            "command": "GET_LAST_MATCHES", "player": "Ronaldo", "count": -5
        })


def test_validate_get_season_stats_requires_season():
    with pytest.raises(commands.CommandValidationError):
        commands.validate_command({
            "command": "GET_SEASON_STATS", "player": "Messi", "stat": "goals"
        })


def test_validate_get_season_stats_merges_season_into_filters():
    result = commands.validate_command({
        "command": "GET_SEASON_STATS", "player": "Messi",
        "season": "2011-12", "stat": "goals"
    })
    assert result["filters"]["season"] == "2011-2012"


def test_validate_compare_players_requires_two_distinct_players():
    with pytest.raises(commands.CommandValidationError):
        commands.validate_command({
            "command": "COMPARE_PLAYERS", "players": ["Messi", "Messi"], "stat": "goals"
        })

    with pytest.raises(commands.CommandValidationError):
        commands.validate_command({
            "command": "COMPARE_PLAYERS", "players": ["Messi"], "stat": "goals"
        })


def test_validate_compare_players_ok():
    result = commands.validate_command({
        "command": "COMPARE_PLAYERS", "players": ["messi", "ronaldo"], "stat": "goals"
    })
    assert result["players"] == ["Messi", "Ronaldo"]


def test_validate_unknown_command_raises():
    with pytest.raises(commands.CommandValidationError):
        commands.validate_command({"command": "DELETE_EVERYTHING"})


def test_validate_filters_rejects_unknown_key():
    with pytest.raises(commands.CommandValidationError):
        commands.validate_command({
            "command": "GET_STAT", "player": "Messi", "stat": "goals",
            "filters": {"favorite_color": "blue"}
        })
