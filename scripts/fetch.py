import json
import re
from pathlib import Path
import requests

BASE_URL = "https://www.messivsronaldo.app/page-data/match-histories"

PLAYERS = {
    "Messi": "messi-match-history",
    "Ronaldo": "ronaldo-match-history"
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data"
RAW_DIR = OUTPUT_DIR / "raw"
OUTPUT_DIR.mkdir(exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0"
}


def to_int(value):
    if value is None or value == "-":
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def to_float(value):
    if value is None or value == "-":
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def to_bool(value):
    if value in (1, "1", True):
        return True
    if value in (0, "0", False):
        return False
    return None


def clean_round(value):
    rounds = {
        "R64": "Round of 64",
        "R32": "Round of 32",
        "R16": "Round of 16",
        "QF": "Quarter-final",
        "SF": "Semi-final",
        "F": "Final",
        "Group": "Group Stage",
        "group": "Group Stage",
        "3rd Place Play-off": "Third-place Play-off"
    }
    if value in rounds:
        return rounds[value]

    # Fallback for any "R<number>" code not in the explicit map above
    # (e.g. "R96" seen in real Ronaldo data, possibly "R128" etc. elsewhere)
    if isinstance(value, str) and re.fullmatch(r"R\d+", value):
        return f"Round of {value[1:]}"

    return value


def clean_venue(value):
    return {
        "H": "Home",
        "A": "Away",
        "N": "Neutral"
    }.get(value, value)


def clean_rating(value):
    # The source represents "no rating recorded" as a literal 0 rather
    # than "-" or null (confirmed: no real ratings exist between 0 and 3
    # in the dataset, and 0-rating records also have shots/xG/etc all
    # null). Treat 0.0 as missing so it doesn't corrupt average-rating
    # calculations downstream.
    rating = to_float(value)
    if rating == 0.0:
        return None
    return rating


def get_outcome(team_score, opponent_score):
    if team_score is None or opponent_score is None:
        return None
    if team_score > opponent_score:
        return "Win"
    if team_score < opponent_score:
        return "Loss"
    return "Draw"


def clean_date(date, year):
    if not date or not year:
        return date

    try:
        day, month = date.split("-")
        return f"{year}-{month.zfill(2)}-{day.zfill(2)}"
    except ValueError:
        return date


def clean_match(match, player):
    team_score = to_int(match.get("scoreTeam"))
    opponent_score = to_int(match.get("scoreOpponent"))

    return {
        "player": player,

        "date": clean_date(
            match.get("date"),
            match.get("year")
        ),
        "season": match.get("season"),
        "competition": match.get("competition"),
        "round": clean_round(match.get("round")),
        "venue": clean_venue(match.get("homeAway")),

        "team": match.get("team"),
        "opponent": match.get("opponent"),

        "teamScore": team_score,
        "opponentScore": opponent_score,
        "result": get_outcome(team_score, opponent_score),

        "started": to_bool(match.get("started")),
        "minutesPlayed": to_int(match.get("minsPlayed")),

        "goals": to_int(match.get("goals")),
        "assists": to_int(match.get("assists")),
        "allAssists": to_int(match.get("allAssists")),

        "shots": to_int(match.get("shots")),
        "shotsOnTarget": to_int(match.get("shotsOnTarget")),
        "keyPasses": to_int(match.get("keyPasses")),
        "successfulDribbles": to_int(match.get("successfulDribbles")),
        "throughballs": to_int(match.get("throughballs")),
        "aerialDuels": to_int(match.get("aerialDuels")),
        "bigChancesCreated": to_int(match.get("bigChancesCreated")),

        "xG": to_float(match.get("xg")),
        "xA": to_float(match.get("xa")),
        "rating": clean_rating(match.get("rating")),

        "manOfTheMatch": to_bool(match.get("motm")),
        "hatTrick": to_bool(match.get("hatTricks")),

        "penalties": to_int(match.get("pens")),
        "penaltiesMissed": to_int(match.get("pensMissed")),
        "freeKickGoals": to_int(match.get("freeKicks")),
        "freeKickAttempts": to_int(match.get("freeKickAttempts")),

        "insideBoxGoals": to_int(match.get("insideBox")),
        "outsideBoxGoals": to_int(match.get("outsideBox")),
        "leftFootGoals": to_int(match.get("left")),
        "rightFootGoals": to_int(match.get("right")),
        "headerGoals": to_int(match.get("head")),
        "otherGoals": to_int(match.get("other")),

        "reboundGoalkeeperAssists": to_int(match.get("reboundGkAssist")),
        "reboundPostAssists": to_int(match.get("reboundPostAssist")),
        "deflectedAssists": to_int(match.get("deflectedAssist")),
        "penaltyWonAssists": to_int(match.get("penWonAssist")),
        "ownGoalAssists": to_int(match.get("ownGoalAssist")),

        "fullTimeScore": match.get("ftScore"),
        "penaltyScore": match.get("penScore"),
        "shootout": match.get("shootout"),
        "headToHead": match.get("h2H"),
        "opponentLeaguePosition": to_int(
            match.get("opponentLeaguePosition")
        ),

        "source": match.get("notes")
    }


def fetch_player(player, page):
    url = f"{BASE_URL}/{page}/page-data.json"

    print(f"Fetching {player}...")
    response = requests.get(
        url,
        headers=HEADERS,
        timeout=30
    )
    response.raise_for_status()

    data = response.json()

    # Gatsby page-data structure:
    # result -> data -> allSheet{Player}MatchHistory -> edges
    history_key = f"allSheet{player}MatchHistory"

    try:
        edges = data["result"]["data"][history_key]["edges"]
    except KeyError:
        raise RuntimeError(
            f"Could not find {history_key} in the response."
        )

    raw_nodes = [edge["node"] for edge in edges if "node" in edge]

    # --- Preserve raw, untouched source data separately ---
    raw_path = RAW_DIR / f"{player}-Matches.raw.json"
    with raw_path.open("w", encoding="utf-8") as f:
        json.dump(raw_nodes, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(raw_nodes)} raw records → {raw_path}")

    # --- Cleaned, machine-readable version for the bot ---
    matches = [clean_match(node, player) for node in raw_nodes]

    output_path = OUTPUT_DIR / f"{player}-Matches.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(matches, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(matches)} cleaned matches → {output_path}")


def main():
    for player, page in PLAYERS.items():
        try:
            fetch_player(player, page)
        except requests.RequestException as e:
            print(f"ERROR fetching {player}: {e}")
        except Exception as e:
            print(f"ERROR processing {player}: {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()