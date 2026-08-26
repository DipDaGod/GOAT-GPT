import pytest
from engine import calculations


def test_sum_basic():
    matches = [{"goals": 1}, {"goals": 2}, {"goals": 0}]
    result = calculations.compute_stat(matches, "goals")
    assert result["value"] == 3
    assert result["matches_considered"] == 3
    assert result["matches_with_data"] == 3


def test_sum_skips_nulls_but_counts_them_separately():
    matches = [{"shots": 3}, {"shots": None}, {"shots": 5}]
    result = calculations.compute_stat(matches, "shots")
    assert result["value"] == 8
    assert result["matches_considered"] == 3
    assert result["matches_with_data"] == 2


def test_sum_all_null_field_returns_none_not_zero():
    # Critical: a field that's missing from every match must not
    # silently report 0 — that's indistinguishable from "really did
    # score 0" which is a different, true statement.
    matches = [{"shots": None}, {"shots": None}]
    result = calculations.compute_stat(matches, "shots")
    assert result["value"] is None
    assert result["matches_with_data"] == 0


def test_sum_empty_match_list_returns_zero_not_none():
    # Zero matches considered at all -> the honest answer for a sum
    # is 0 (e.g. "0 goals" against an opponent never played, though in
    # practice the engine would usually surface 0 matches upstream).
    result = calculations.compute_stat([], "goals")
    assert result["value"] == 0
    assert result["matches_considered"] == 0


def test_average_skips_nulls():
    matches = [{"rating": 8.0}, {"rating": None}, {"rating": 6.0}]
    result = calculations.compute_stat(matches, "rating")
    assert result["value"] == 7.0
    assert result["matches_with_data"] == 2


def test_average_all_null_returns_none():
    matches = [{"rating": None}, {"rating": None}]
    result = calculations.compute_stat(matches, "rating")
    assert result["value"] is None


def test_count_matches():
    matches = [{}, {}, {}]
    result = calculations.compute_stat(matches, "matches")
    assert result["value"] == 3


def test_count_true_field():
    matches = [{"hatTrick": True}, {"hatTrick": False}, {"hatTrick": None}, {"hatTrick": True}]
    result = calculations.compute_stat(matches, "hatTricks")
    assert result["value"] == 2
    # matches_with_data excludes the None (unrecorded), not the False
    assert result["matches_with_data"] == 3


def test_count_value_field():
    matches = [{"result": "Win"}, {"result": "Loss"}, {"result": "Win"}]
    result = calculations.compute_stat(matches, "wins")
    assert result["value"] == 2


def test_ratio_per_90_basic():
    matches = [
        {"goals": 1, "minutesPlayed": 90},
        {"goals": 1, "minutesPlayed": 45},
    ]
    result = calculations.compute_stat(matches, "goals_per_90")
    # 2 goals over 135 minutes -> (2/135)*90 = 1.333...
    assert result["value"] == pytest.approx(1.3333, rel=1e-3)


def test_ratio_excludes_matches_missing_either_field():
    # A match with goals but no recorded shots must not be counted in
    # the denominator OR numerator of shot_conversion — including it in
    # neither keeps the ratio consistent (not partial/misleading).
    matches = [
        {"goals": 1, "shots": 2},
        {"goals": 1, "shots": None},   # excluded entirely
        {"goals": 0, "shots": 3},
    ]
    result = calculations.compute_stat(matches, "shot_conversion")
    # only first and third matches count: 1 goal / 5 shots * 100 = 20.0
    assert result["value"] == pytest.approx(20.0)
    assert result["matches_with_data"] == 2


def test_ratio_zero_denominator_returns_none():
    matches = [{"goals": 0, "shots": 0}]
    result = calculations.compute_stat(matches, "shot_conversion")
    assert result["value"] is None


def test_ratio_no_data_at_all_returns_none():
    matches = [{"goals": None, "shots": None}]
    result = calculations.compute_stat(matches, "shot_conversion")
    assert result["value"] is None


def test_per_match_ratio_uses_match_count_as_denominator():
    matches = [{"goals": 1}, {"goals": 2}, {"goals": 0}]
    result = calculations.compute_stat(matches, "goals_per_match")
    assert result["value"] == pytest.approx(1.0)


def test_unknown_stat_raises():
    with pytest.raises(calculations.UnknownStatError):
        calculations.compute_stat([{"goals": 1}], "trophies_won")


def test_compute_stat_bundle_default_keys():
    matches = [{"goals": 1, "assists": 0, "minutesPlayed": 90, "rating": 7.5}]
    results = calculations.compute_stat_bundle(matches)
    stat_names = {r["stat"] for r in results}
    assert stat_names == set(calculations.DEFAULT_STAT_BUNDLE)


def test_compute_stat_bundle_custom_keys():
    matches = [{"goals": 2}]
    results = calculations.compute_stat_bundle(matches, stat_keys=["goals", "matches"])
    assert [r["stat"] for r in results] == ["goals", "matches"]
