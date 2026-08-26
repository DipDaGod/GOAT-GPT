import pytest
from engine import queries


FIXTURE_MATCHES = [
    {"date": "2024-05-01", "opponent": "Real Madrid", "competition": "La Liga",
     "season": "2023-2024", "round": None, "venue": "Home", "result": "Win",
     "team": "Barcelona", "goals": 2, "minutesPlayed": 90},
    {"date": "2024-04-01", "opponent": "Sevilla", "competition": "La Liga",
     "season": "2023-2024", "round": None, "venue": "Away", "result": "Draw",
     "team": "Barcelona", "goals": 0, "minutesPlayed": 90},
    {"date": "2024-03-01", "opponent": "Real Madrid", "competition": "Champions League",
     "season": "2023-2024", "round": "Semi-final", "venue": "Away", "result": "Loss",
     "team": "Barcelona", "goals": 1, "minutesPlayed": 75},
]


def test_apply_filters_single_key():
    result = queries.apply_filters(FIXTURE_MATCHES, {"opponent": "Real Madrid"})
    assert len(result) == 2
    assert all(m["opponent"] == "Real Madrid" for m in result)


def test_apply_filters_multiple_keys_are_and_ed():
    result = queries.apply_filters(
        FIXTURE_MATCHES, {"opponent": "Real Madrid", "competition": "Champions League"}
    )
    assert len(result) == 1
    assert result[0]["round"] == "Semi-final"


def test_apply_filters_empty_dict_returns_all():
    result = queries.apply_filters(FIXTURE_MATCHES, {})
    assert len(result) == 3


def test_apply_filters_none_value_is_ignored():
    result = queries.apply_filters(FIXTURE_MATCHES, {"opponent": None})
    assert len(result) == 3


def test_apply_filters_no_matches_returns_empty_list():
    result = queries.apply_filters(FIXTURE_MATCHES, {"opponent": "Nonexistent FC"})
    assert result == []


def test_apply_filters_unknown_key_raises():
    with pytest.raises(ValueError):
        queries.apply_filters(FIXTURE_MATCHES, {"not_a_real_filter": "x"})


def test_last_n_matches_returns_first_n():
    result = queries.last_n_matches(FIXTURE_MATCHES, 2)
    assert result == FIXTURE_MATCHES[:2]


def test_last_n_matches_n_larger_than_list_returns_all():
    result = queries.last_n_matches(FIXTURE_MATCHES, 100)
    assert result == FIXTURE_MATCHES


def test_last_n_matches_rejects_non_positive_count():
    with pytest.raises(ValueError):
        queries.last_n_matches(FIXTURE_MATCHES, 0)


# --- Tests against the real data files, sanity-checking assumptions
#     the rest of the engine relies on (Stage 1 findings, pinned down
#     so a future re-fetch that breaks them fails loudly here). ---

class TestRealData:
    def test_messi_and_ronaldo_load(self):
        messi = queries.get_player_matches("Messi")
        ronaldo = queries.get_player_matches("Ronaldo")
        assert len(messi) > 1000
        assert len(ronaldo) > 1000

    def test_data_is_sorted_most_recent_first(self):
        for player in ("Messi", "Ronaldo"):
            matches = queries.get_player_matches(player)
            dates = [m["date"] for m in matches]
            assert dates == sorted(dates, reverse=True), (
                f"{player} data is not sorted most-recent-first; "
                f"GET_LAST_MATCHES relies on this."
            )

    def test_no_rating_sentinel_zeros_remain(self):
        # Regression test for the Stage 1 bug: source data used rating=0
        # to mean "not recorded". clean_rating() should have nulled all
        # of these out during fetch.py's cleaning step.
        for player in ("Messi", "Ronaldo"):
            matches = queries.get_player_matches(player)
            zero_ratings = [m for m in matches if m.get("rating") == 0.0]
            assert zero_ratings == [], (
                f"{player} data has {len(zero_ratings)} rating==0.0 "
                f"records — sentinel values should be null, not 0."
            )

    def test_known_values_opponent_field_nonempty(self):
        opponents = queries.known_values("Messi", "opponent")
        assert "Real Madrid" in opponents
        assert "Barcelona" in queries.known_values("Ronaldo", "opponent")
