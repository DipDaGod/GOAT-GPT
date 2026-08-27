"""
calculations.py

All statistical aggregation logic. Pure functions over a list of match
dicts — no data loading, no filtering, no AI.

Key principle (per project spec): never silently treat a missing value
as zero, and be explicit about denominators. Ratio stats (per-90,
shot conversion, etc.) only use matches where BOTH the numerator and
denominator fields are present, so a match missing 'shots' data doesn't
distort shot_conversion, etc.
"""


class UnknownStatError(Exception):
    pass


def _non_null_values(matches, field):
    return [m[field] for m in matches if m.get(field) is not None]


def _sum_field(matches, field):
    vals = _non_null_values(matches, field)
    return sum(vals), len(vals)


def _average_field(matches, field):
    vals = _non_null_values(matches, field)
    if not vals:
        return None, 0
    return sum(vals) / len(vals), len(vals)


def _count_true(matches, field):
    used = [m for m in matches if m.get(field) is not None]
    count = sum(1 for m in used if m[field] is True)
    return count, len(used)


def _count_value(matches, field, value):
    used = [m for m in matches if m.get(field) is not None]
    count = sum(1 for m in used if m[field] == value)
    return count, len(used)


def _ratio(matches, num_field, den_field, multiplier=1):
    """
    Only includes matches where both fields are present, so the ratio
    is computed over a consistent subset rather than mixing totals from
    differently-sized populations.
    """
    if den_field == "__count__":
        pairs = [
            (m[num_field], 1)
            for m in matches
            if m.get(num_field) is not None
        ]
    else:
        pairs = [
            (m[num_field], m[den_field])
            for m in matches
            if m.get(num_field) is not None and m.get(den_field) is not None
        ]

    if not pairs:
        return None, 0

    num_total = sum(p[0] for p in pairs)
    den_total = sum(p[1] for p in pairs)

    if den_total == 0:
        return None, len(pairs)

    return (num_total / den_total) * multiplier, len(pairs)


# stat_key -> spec describing how to compute it
STAT_REGISTRY = {
    "goals":               {"type": "sum", "field": "goals"},
    "assists":              {"type": "sum", "field": "assists"},
    "allAssists":           {"type": "sum", "field": "allAssists"},
    "minutes":              {"type": "sum", "field": "minutesPlayed"},
    "shots":                {"type": "sum", "field": "shots"},
    "shotsOnTarget":        {"type": "sum", "field": "shotsOnTarget"},
    "keyPasses":            {"type": "sum", "field": "keyPasses"},
    "successfulDribbles":   {"type": "sum", "field": "successfulDribbles"},
    "penalties":            {"type": "sum", "field": "penalties"},
    "penaltiesMissed":      {"type": "sum", "field": "penaltiesMissed"},
    "freeKickGoals":        {"type": "sum", "field": "freeKickGoals"},
    "insideBoxGoals":       {"type": "sum", "field": "insideBoxGoals"},
    "outsideBoxGoals":      {"type": "sum", "field": "outsideBoxGoals"},
    "leftFootGoals":        {"type": "sum", "field": "leftFootGoals"},
    "rightFootGoals":       {"type": "sum", "field": "rightFootGoals"},
    "headerGoals":          {"type": "sum", "field": "headerGoals"},
    "xG":                   {"type": "sum", "field": "xG"},
    "xA":                   {"type": "sum", "field": "xA"},

    "matches":              {"type": "count"},
    "hatTricks":            {"type": "count_true", "field": "hatTrick"},
    "motm":                 {"type": "count_true", "field": "manOfTheMatch"},
    "wins":                 {"type": "count_value", "field": "result", "value": "Win"},
    "losses":               {"type": "count_value", "field": "result", "value": "Loss"},
    "draws":                {"type": "count_value", "field": "result", "value": "Draw"},

    "rating":               {"type": "average", "field": "rating"},

    "goals_per_90":         {"type": "ratio", "num": "goals", "den": "minutesPlayed", "multiplier": 90},
    "assists_per_90":       {"type": "ratio", "num": "assists", "den": "minutesPlayed", "multiplier": 90},
    "goals_per_match":      {"type": "ratio", "num": "goals", "den": "__count__", "multiplier": 1},
    "assists_per_match":    {"type": "ratio", "num": "assists", "den": "__count__", "multiplier": 1},
    "shot_conversion":      {"type": "ratio", "num": "goals", "den": "shots", "multiplier": 100},
    "shots_on_target_pct":  {"type": "ratio", "num": "shotsOnTarget", "den": "shots", "multiplier": 100},
}


def compute_stat(matches, stat_key: str):
    """
    Computes a single stat over a list of (already filtered) matches.

    Returns a dict:
      {
        "stat": stat_key,
        "value": <number or None>,
        "matches_considered": <int>,   # size of the filtered match list
        "matches_with_data": <int>,    # how many of those had the needed field(s)
      }

    value is None when there is genuinely no data to compute from
    (e.g. filters matched zero matches, or every match is missing the
    relevant field) — this is never silently turned into 0.
    """
    if stat_key not in STAT_REGISTRY:
        raise UnknownStatError(
            f"Unknown stat '{stat_key}'. Valid stats: "
            f"{', '.join(sorted(STAT_REGISTRY.keys()))}"
        )

    spec = STAT_REGISTRY[stat_key]
    total = len(matches)

    if spec["type"] == "sum":
        value, used = _sum_field(matches, spec["field"])
        # sum([]) == 0, which would be a fake answer here: it's
        # indistinguishable from a real "0 goals in these matches".
        # used == 0 covers BOTH cases that actually mean "no data" —
        # zero matches were considered at all, or the field was
        # missing from every one of the matches that were.
        if used == 0:
            value = None

    elif spec["type"] == "average":
        value, used = _average_field(matches, spec["field"])

    elif spec["type"] == "count":
        value, used = total, total

    elif spec["type"] == "count_true":
        value, used = _count_true(matches, spec["field"])
        if used == 0:
            value = None

    elif spec["type"] == "count_value":
        value, used = _count_value(matches, spec["field"], spec["value"])
        if used == 0:
            value = None

    elif spec["type"] == "ratio":
        value, used = _ratio(
            matches, spec["num"], spec["den"], spec.get("multiplier", 1)
        )

    else:
        raise UnknownStatError(f"Unhandled stat type for '{stat_key}'")

    return {
        "stat": stat_key,
        "value": value,
        "matches_considered": total,
        "matches_with_data": used,
    }


# A small default bundle used for "give me an overview" style requests
# (GET_SEASON_STATS / GET_COMPETITION_STATS / GET_OPPONENT_STATS with
# no specific stat named).
DEFAULT_STAT_BUNDLE = [
    "matches", "goals", "assists", "minutes",
    "rating", "goals_per_90", "assists_per_90",
]


def compute_stat_bundle(matches, stat_keys=None):
    keys = stat_keys or DEFAULT_STAT_BUNDLE
    return [compute_stat(matches, k) for k in keys]
