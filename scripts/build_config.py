"""
scripts/build_config.py

Builds config/commands.json's canonical competition/round lists directly
from the real data files (single source of truth -- every value that
actually appears in data/*.json must be in "canonical" or a filter on it
will incorrectly fail, per commands.normalize_competition/normalize_round's
"add it to config rather than fuzzy-match" rule). Aliases are hand-authored
below since they're not derivable from the data itself.

Re-run this whenever data/*.json changes (new competitions/rounds appearing
in freshly scraped matches) to keep config/commands.json in sync.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CONFIG_PATH = ROOT / "config" / "commands.json"

# Hand-authored shorthand -> canonical. Only covers common phrasings a
# user would actually type; anything not listed still resolves fine via
# case-insensitive exact match against the canonical values themselves.
COMPETITION_ALIASES = {
    "ucl": "Champions League",
    "cl": "Champions League",
    "champions league": "Champions League",
    "afc champions league": "AFC Champions League",
    "acl": "AFC Champions League",
    "cl qualifying": "Champions League Qualifying",
    "champions league qualifiers": "Champions League Qualifying",
    "la liga": "La Liga",
    "laliga": "La Liga",
    "serie a": "Serie A",
    "premier league": "Premier League",
    "epl": "Premier League",
    "ligue 1": "Ligue 1",
    "copa del rey": "Copa del Rey",
    "coppa italia": "Coppa Italia",
    "fa cup": "FA Cup",
    "europa league": "Europa League",
    "uel": "Europa League",
    "world cup": "World Cup",
    "wc": "World Cup",
    "world cup qualifier": "World Cup Qualifier",
    "wc qualifiers": "World Cup Qualifier",
    "wcq": "World Cup Qualifier",
    "copa america": "Copa America",
    "euros": "UEFA European Championships",
    "euro": "UEFA European Championships",
    "euros qualifier": "Euros Qualifier",
    "nations league": "UEFA Nations League",
    "uefa nations league": "UEFA Nations League",
    "club world cup": "Club World Cup",
    "cwc": "Club World Cup",
    "mls": "MLS",
    "mls cup": "MLS Cup",
    "leagues cup": "Leagues Cup",
    "saudi pro league": "Saudi Pro League",
    "supercopa": "Supercopa de Espana",
    "supercopa de espana": "Supercopa de Espana",
    "confederations cup": "Confederations Cup",
    "international friendly": "International Friendly",
    "friendly": "International Friendly",
}

ROUND_ALIASES = {
    "final": "Final",
    "group stage": "Group Stage",
    "groups": "Group Stage",
    "playoff": "Play-off",
    "play off": "Play-off",
    "quarterfinal": "Quarter-final",
    "quarter final": "Quarter-final",
    "qf": "Quarter-final",
    "semifinal": "Semi-final",
    "semi final": "Semi-final",
    "sf": "Semi-final",
    "round of 16": "Round of 16",
    "ro16": "Round of 16",
    "last 16": "Round of 16",
    "round of 32": "Round of 32",
    "ro32": "Round of 32",
    "round of 64": "Round of 64",
    "round of 96": "Round of 96",
    "third place playoff": "Third-place Play-off",
    "third-place play-off": "Third-place Play-off",
}


def main():
    messi = json.loads((DATA_DIR / "Messi-Matches.json").read_text(encoding="utf-8"))
    ronaldo = json.loads((DATA_DIR / "Ronaldo-Matches.json").read_text(encoding="utf-8"))
    all_matches = messi + ronaldo

    competitions = sorted({m["competition"] for m in all_matches if m.get("competition")})
    rounds = sorted({m["round"] for m in all_matches if m.get("round")})

    # Sanity check: every alias must point at a real canonical value, or
    # it's a typo that would silently never match anything.
    for alias, canonical in COMPETITION_ALIASES.items():
        assert canonical in competitions, f"competition alias '{alias}' -> unknown canonical '{canonical}'"
    for alias, canonical in ROUND_ALIASES.items():
        assert canonical in rounds, f"round alias '{alias}' -> unknown canonical '{canonical}'"

    config = {
        "competitions": {"canonical": competitions, "aliases": COMPETITION_ALIASES},
        "rounds": {"canonical": rounds, "aliases": ROUND_ALIASES},
    }

    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(competitions)} competitions, {len(rounds)} rounds -> {CONFIG_PATH}")


if __name__ == "__main__":
    main()
