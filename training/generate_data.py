"""
training/generate_data.py

Produces labeled training examples for BOTH models:
  - intent classification: text -> one of commands.VALID_INTENTS
  - entity extraction (NER): text -> BIO tags over
    {PLAYER, OPPONENT, COMPETITION, SEASON, ROUND, STAT, COUNT}

Entity *values* are pulled from the real alias tables in engine/commands.py
and the real stat keys in engine/calculations.py -- not hardcoded here --
so regenerating after you edit config/commands.json or add a stat picks
up the changes automatically. Templates are hand-written since sentence
phrasing isn't derivable from the data.

Output: training/{train,validation,test}.json, each a list of:
  {"text": ..., "tokens": [...], "tags": [...], "intent": "..."}
"""
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import commands as cmd_module  # noqa: E402
from engine import queries as queries_module  # noqa: E402
from engine.calculations import STAT_REGISTRY  # noqa: E402
from ai.tokenizer import tokenize  # noqa: E402 -- SAME tokenizer used at inference.
# Using anything else here (e.g. a naive .split()) silently trains the
# model on a different token vocabulary than it sees at inference time
# for any entity phrase with punctuation the two disagree on (this bit
# us for hyphenated seasons: "2019-2020" was one token here vs. two
# ["2019","2020"] from the real tokenizer -- the model never learned to
# tag the split form because it never saw it during training).

random.seed(13)
OUT_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------
# Natural-language phrases for each stat key. This is the ai layer's
# OWN vocabulary (separate from commands.py's stricter matching) --
# entity_extractor.py canonicalizes a recognized span back to the exact
# STAT_REGISTRY key using this same table, so whatever gets handed to
# commands.normalize_stat() is always an exact hit.
# ---------------------------------------------------------------------
STAT_PHRASES = {
    "goals": ["goals"],
    "assists": ["assists"],
    "allAssists": ["all assists", "total assists"],
    "minutes": ["minutes", "minutes played"],
    "shots": ["shots"],
    "shotsOnTarget": ["shots on target"],
    "keyPasses": ["key passes"],
    "successfulDribbles": ["successful dribbles", "dribbles"],
    "penalties": ["penalties", "penalty goals"],
    "penaltiesMissed": ["penalties missed", "missed penalties"],
    "freeKickGoals": ["free kick goals", "free kicks"],
    "insideBoxGoals": ["inside the box goals", "goals inside the box"],
    "outsideBoxGoals": ["outside the box goals", "goals outside the box"],
    "leftFootGoals": ["left foot goals", "goals with his left foot"],
    "rightFootGoals": ["right foot goals", "goals with his right foot"],
    "headerGoals": ["header goals", "headed goals"],
    "xG": ["expected goals", "xg"],
    "xA": ["expected assists", "xa"],
    "matches": ["matches", "games", "appearances"],
    "hatTricks": ["hat tricks", "hattricks"],
    "motm": ["man of the match awards", "motm awards"],
    "wins": ["wins"],
    "losses": ["losses"],
    "draws": ["draws"],
    "rating": ["average rating", "rating"],
    "goals_per_90": ["goals per 90", "goals per 90 minutes"],
    "assists_per_90": ["assists per 90", "assists per 90 minutes"],
    "goals_per_match": ["goals per match", "goals per game"],
    "assists_per_match": ["assists per match", "assists per game"],
    "shot_conversion": ["shot conversion", "shot conversion rate"],
    "shots_on_target_pct": ["shot accuracy", "shots on target percentage"],
}
assert set(STAT_PHRASES.keys()) == set(STAT_REGISTRY.keys()), "STAT_PHRASES out of sync with STAT_REGISTRY"

PLAYER_PHRASES = list(cmd_module.PLAYER_ALIASES.keys())  # messi, leo, cr7, ronaldo, ...

# Opponent phrases: nicknames from commands.py's alias table, PLUS a
# sample of real opponent names straight from the data (386 distinct
# opponents in the real dataset -- too many to use all of them without
# blowing up dataset size/vocab, so sample a fixed, reproducible subset
# for coverage of "plain" proper-noun opponents that have no nickname).
_real_opponents = sorted(queries_module.known_values("both", "opponent"))
random.Random(13).shuffle(_real_opponents)
OPPONENT_PHRASES = list(dict.fromkeys(
    list(cmd_module.OPPONENT_TEAM_ALIASES.keys())
    + [o.lower() for o in _real_opponents[:50]]
))

COMPETITION_PHRASES = list(cmd_module.COMPETITION_ALIASES.keys())
ROUND_PHRASES = list(cmd_module.ROUND_ALIASES.keys())

# Season phrases: sample real seasons from the data (2002-2003 through
# whatever the most recent scrape covers) in all three formats
# commands.normalize_season() accepts, so the model sees the actual
# range rather than a handful of made-up years.
_real_seasons = sorted(queries_module.known_values("both", "season"))
_season_sample = _real_seasons[::max(1, len(_real_seasons) // 10)]  # ~10 spread across the range
SEASON_PHRASES = []
for s in _season_sample:
    y1, y2 = s.split("-")
    SEASON_PHRASES.extend([s, f"{y1}-{y2[2:]}", f"{y1[2:]}-{y2[2:]}"])

COUNT_WORDS = {
    "3": "3", "5": "5", "10": "10", "last five": "5", "last ten": "10",
    "last three": "3", "20": "20", "last twenty": "20",
}

ENTITY_VALUE_SOURCES = {
    "PLAYER": PLAYER_PHRASES,
    "OPPONENT": OPPONENT_PHRASES,
    "COMPETITION": COMPETITION_PHRASES,
    "ROUND": ROUND_PHRASES,
    "SEASON": SEASON_PHRASES,
    "STAT": [p for phrases in STAT_PHRASES.values() for p in phrases],
    "COUNT": list(COUNT_WORDS.keys()),
}

ENTITY_TYPES = list(ENTITY_VALUE_SOURCES.keys())
TAG_SET = ["O"] + [f"{p}-{t}" for t in ENTITY_TYPES for p in ("B", "I")]

# ---------------------------------------------------------------------
# Templates. {SLOT} markers get replaced with a sampled phrase for that
# entity type; everything else is plain filler tokenized as "O".
# ---------------------------------------------------------------------
TEMPLATES = {
    "GET_STAT": [
        "how many {STAT} does {PLAYER} have",
        "what is {PLAYER}'s {STAT}",
        "{PLAYER} {STAT} total",
        "show me {PLAYER}'s {STAT} against {OPPONENT}",
        "how many {STAT} has {PLAYER} scored against {OPPONENT}",
        "what's {PLAYER}'s {STAT} in the {ROUND}",
        "{PLAYER} {STAT} in {COMPETITION}",
        "tell me {PLAYER}'s {STAT}",
        "what's {PLAYER}'s {STAT} like",
        "give me {PLAYER}'s {STAT} count",
        "how many {STAT} did {PLAYER} get against {OPPONENT}",
        "{PLAYER}'s {STAT} versus {OPPONENT} in the {ROUND}",
        "what's the {STAT} total for {PLAYER}",
        "how good is {PLAYER}'s {STAT}",
        "{PLAYER}'s {STAT} in the {COMPETITION} {ROUND}",
        "how many {STAT} for {PLAYER}",
        "how many {STAT} has {PLAYER} scored",
        "{PLAYER}'s total {STAT}",
        "what's {PLAYER}'s {STAT} count",
        "hey what's {PLAYER}'s {STAT}",
        "yo how many {STAT} does {PLAYER} have",
        "{PLAYER} has how many {STAT}",
        "can you tell me {PLAYER}'s {STAT}",
        "i want to know {PLAYER}'s {STAT}",
        "what are {PLAYER}'s {STAT} numbers",
        "{PLAYER}'s {STAT} stats",
        "how many {STAT} in total for {PLAYER}",
        "{PLAYER}'s {STAT} against {OPPONENT} in {COMPETITION}",
        "what's the {STAT} number for {PLAYER} in the {ROUND}",
        "how many {STAT} does {PLAYER} have in the {COMPETITION} {ROUND}",
        # Short follow-up phrasings (no {PLAYER}) -- memory.py fills the
        # player in from context, but the entity tagger still needs to
        # have SEEN this bare sentence shape to correctly tag the stat
        # word instead of guessing it's something else (it guessed
        # OPPONENT for a bare "what about assists" before these were added).
        "what about {STAT}",
        "what about his {STAT}",
        "and {STAT}",
        "how about {STAT}",
        "what's the {STAT}",
        "what about {STAT} against {OPPONENT}",
        "what about in {COMPETITION}",
        "what about {STAT} in {SEASON}",
        "and in the {ROUND}",
        "how about {PLAYER}",
        "what about {PLAYER}",
        "and {PLAYER}",
    ],
    "GET_MATCHES": [
        "show me {PLAYER}'s matches against {OPPONENT}",
        "list {PLAYER}'s games in {COMPETITION}",
        "what matches did {PLAYER} play in the {SEASON} season",
        "{PLAYER} matches in the {ROUND}",
        "get {PLAYER}'s matches at {VENUE_PLACEHOLDER}",
        "show {PLAYER}'s games against {OPPONENT} in {COMPETITION}",
        "which matches did {PLAYER} play against {OPPONENT}",
        "pull up {PLAYER}'s {COMPETITION} matches",
        "{PLAYER}'s matches in {SEASON}",
        "list every match {PLAYER} played in the {ROUND}",
        "matches {PLAYER} played at {VENUE_PLACEHOLDER} in {COMPETITION}",
        "show me all of {PLAYER}'s games versus {OPPONENT}",
        "what games did {PLAYER} play in {COMPETITION} in {SEASON}",
        "give me {PLAYER}'s match list for {COMPETITION}",
        "show {PLAYER}'s matches",
        "can you list {PLAYER}'s matches against {OPPONENT}",
        "i want to see {PLAYER}'s matches in {COMPETITION}",
        "what games has {PLAYER} played against {OPPONENT}",
        "pull {PLAYER}'s matches from {SEASON}",
        "{PLAYER}'s {SEASON} matches",
        "show every match {PLAYER} played against {OPPONENT}",
        "list {PLAYER}'s {ROUND} matches",
        "{PLAYER} games versus {OPPONENT}",
        "get me {PLAYER}'s {COMPETITION} games",
        "show {PLAYER}'s matches from the {SEASON} season in {COMPETITION}",
        "matches {PLAYER} played in {COMPETITION} at {VENUE_PLACEHOLDER}",
        "what matches has {PLAYER} played against {OPPONENT} in {COMPETITION}",
        "can you show {PLAYER}'s matches in {SEASON}",
    ],
    "GET_LAST_MATCHES": [
        "show me {PLAYER}'s last {COUNT} matches",
        "what were {PLAYER}'s last {COUNT} games",
        "{PLAYER}'s most recent {COUNT} matches",
        "last {COUNT} matches for {PLAYER} against {OPPONENT}",
        "{PLAYER}'s last {COUNT} games in {COMPETITION}",
        "give me {PLAYER}'s last {COUNT} appearances",
        "how did {PLAYER} do in his last {COUNT} matches",
        "{PLAYER}'s recent {COUNT} games",
        "show {PLAYER}'s last {COUNT} matches in the {ROUND}",
        "pull up {PLAYER}'s last {COUNT} games against {OPPONENT}",
        "what happened in {PLAYER}'s last {COUNT} matches",
        "recap {PLAYER}'s last {COUNT} games",
        "{PLAYER} last {COUNT} matches",
        "show me the last {COUNT} games {PLAYER} played",
        "{PLAYER}'s previous {COUNT} matches",
        "show {PLAYER}'s past {COUNT} games",
        "what are {PLAYER}'s last {COUNT} results",
        "give me the last {COUNT} matches {PLAYER} played",
        "how has {PLAYER} done in his last {COUNT} matches",
        "{PLAYER}'s form over the last {COUNT} matches",
        "show me {PLAYER}'s last {COUNT} matches against {OPPONENT}",
        "what did {PLAYER} do in his last {COUNT} games",
        "recent form for {PLAYER}, last {COUNT} matches",
        "{PLAYER}'s last {COUNT} appearances in {COMPETITION}",
        "can you show {PLAYER}'s last {COUNT} matches",
        "last {COUNT} games {PLAYER} played in the {ROUND}",
        "{PLAYER} last {COUNT} games against {OPPONENT}",
        "give me {PLAYER}'s last {COUNT} matches in {SEASON}",
    ],
    "GET_SEASON_STATS": [
        "how did {PLAYER} do in the {SEASON} season",
        "{PLAYER}'s {STAT} in {SEASON}",
        "show me {PLAYER}'s stats for {SEASON}",
        "what was {PLAYER}'s {STAT} during {SEASON}",
        "give me {PLAYER}'s {SEASON} season stats",
        "how was {PLAYER}'s {SEASON} season",
        "{PLAYER}'s numbers in {SEASON}",
        "what did {PLAYER} do in {SEASON}",
        "recap {PLAYER}'s {SEASON} campaign",
        "{PLAYER} stats for the {SEASON} season",
        "how many {STAT} did {PLAYER} get in {SEASON}",
        "show me {PLAYER}'s {SEASON} performance",
        "what was {PLAYER} like in {SEASON}",
        "give me a breakdown of {PLAYER}'s {SEASON} season",
        "{PLAYER}'s {SEASON} stats",
        "how many {STAT} did {PLAYER} have in {SEASON}",
        "give me a summary of {PLAYER}'s {SEASON}",
        "{PLAYER}'s form in {SEASON}",
        "how was {PLAYER} in the {SEASON} campaign",
        "show {PLAYER}'s numbers for {SEASON}",
        "what kind of season did {PLAYER} have in {SEASON}",
        "{PLAYER}'s {SEASON} campaign stats",
        "can you break down {PLAYER}'s {SEASON} season",
        "{PLAYER} {SEASON} season summary",
        "how productive was {PLAYER} in {SEASON}",
        "{PLAYER}'s {STAT} for the {SEASON} season",
        "what did {PLAYER}'s {SEASON} season look like",
        "give me {PLAYER}'s {STAT} in the {SEASON} season",
    ],
    "GET_COMPETITION_STATS": [
        "how many {STAT} does {PLAYER} have in {COMPETITION}",
        "{PLAYER}'s record in the {COMPETITION}",
        "show me {PLAYER}'s {COMPETITION} stats",
        "what is {PLAYER}'s {STAT} in {COMPETITION} in the {ROUND}",
        "how does {PLAYER} do in {COMPETITION}",
        "give me {PLAYER}'s {COMPETITION} numbers",
        "{PLAYER}'s {STAT} in the {COMPETITION}",
        "what's {PLAYER}'s record in {COMPETITION}",
        "how good is {PLAYER} in {COMPETITION}",
        "{PLAYER}'s {COMPETITION} {STAT}",
        "show {PLAYER}'s {COMPETITION} {ROUND} stats",
        "what has {PLAYER} done in {COMPETITION}",
        "give me {PLAYER}'s stats in the {COMPETITION} {ROUND}",
        "{PLAYER}'s {COMPETITION} record",
        "how has {PLAYER} performed in {COMPETITION}",
        "give me {PLAYER}'s {STAT} for {COMPETITION}",
        "what's {PLAYER}'s {COMPETITION} {STAT}",
        "show {PLAYER}'s numbers in {COMPETITION}",
        "how many {STAT} in {COMPETITION} for {PLAYER}",
        "{PLAYER}'s performance in {COMPETITION}",
        "can you show me {PLAYER}'s {COMPETITION} stats",
        "what's {PLAYER} done in the {COMPETITION} {ROUND}",
        "{PLAYER}'s {COMPETITION} {ROUND} record",
        "give me a summary of {PLAYER} in {COMPETITION}",
        "how good has {PLAYER} been in {COMPETITION}",
        "{PLAYER} in the {COMPETITION}, how's he done",
        "what's {PLAYER}'s {STAT} like in {COMPETITION}",
    ],
    "GET_OPPONENT_STATS": [
        "how does {PLAYER} do against {OPPONENT}",
        "{PLAYER}'s {STAT} against {OPPONENT}",
        "show me {PLAYER}'s record vs {OPPONENT}",
        "what is {PLAYER}'s {STAT} versus {OPPONENT} in {COMPETITION}",
        "how many {STAT} does {PLAYER} have against {OPPONENT}",
        "{PLAYER} vs {OPPONENT} stats",
        "give me {PLAYER}'s numbers against {OPPONENT}",
        "what's {PLAYER}'s record against {OPPONENT} in {COMPETITION}",
        "how has {PLAYER} done against {OPPONENT}",
        "{PLAYER}'s history against {OPPONENT}",
        "show {PLAYER}'s {STAT} vs {OPPONENT}",
        "what's {PLAYER} like against {OPPONENT}",
        "{PLAYER}'s {COMPETITION} record against {OPPONENT}",
        "{PLAYER}'s numbers versus {OPPONENT}",
        "how many {STAT} has {PLAYER} scored against {OPPONENT}",
        "give me {PLAYER}'s record vs {OPPONENT}",
        "what's {PLAYER}'s history vs {OPPONENT}",
        "how does {PLAYER} perform against {OPPONENT}",
        "{PLAYER}'s {STAT} record against {OPPONENT}",
        "can you show {PLAYER}'s stats against {OPPONENT}",
        "what's {PLAYER}'s {STAT} against {OPPONENT} in the {ROUND}",
        "{PLAYER} against {OPPONENT}, what's the record",
        "how many {STAT} does {PLAYER} usually get against {OPPONENT}",
        "{PLAYER}'s {COMPETITION} stats against {OPPONENT}",
        "give me the head to head for {PLAYER} against {OPPONENT}",
        "how well does {PLAYER} play against {OPPONENT}",
        "{PLAYER}'s form against {OPPONENT}",
    ],
    "COMPARE_PLAYERS": [
        "compare {PLAYER} and {PLAYER2} {STAT}",
        "who has more {STAT}, {PLAYER} or {PLAYER2}",
        "{PLAYER} vs {PLAYER2} {STAT} in {COMPETITION}",
        "compare {PLAYER} and {PLAYER2} in the {SEASON} season",
        "who's better, {PLAYER} or {PLAYER2}",
        "{PLAYER} versus {PLAYER2} in {COMPETITION}",
        "how does {PLAYER} compare to {PLAYER2}",
        "who scored more {STAT}, {PLAYER} or {PLAYER2}",
        "{PLAYER} or {PLAYER2}, who has better {STAT}",
        "compare {PLAYER} to {PLAYER2}",
        "show me {PLAYER} versus {PLAYER2}",
        "{PLAYER} and {PLAYER2} {STAT} comparison",
        "put {PLAYER} and {PLAYER2} side by side in {STAT}",
        "{PLAYER} and {PLAYER2}, who's got more {STAT}",
        "how do {PLAYER} and {PLAYER2} compare in {STAT}",
        "give me a comparison of {PLAYER} and {PLAYER2}",
        "{PLAYER} or {PLAYER2}, who's better at {STAT}",
        "compare {PLAYER}'s {STAT} with {PLAYER2}'s",
        "who wins in {STAT}, {PLAYER} or {PLAYER2}",
        "{PLAYER} versus {PLAYER2}",
        "put {PLAYER} against {PLAYER2} in {STAT}",
        "how do {PLAYER} and {PLAYER2} stack up",
        "{PLAYER} compared to {PLAYER2} in {COMPETITION}",
        "who's the better {STAT} scorer, {PLAYER} or {PLAYER2}",
        "give me {PLAYER} vs {PLAYER2} in {SEASON}",
        "how did {PLAYER} and {PLAYER2} compare in {SEASON}",
        "{PLAYER} versus {PLAYER2} head to head",
        "what about {PLAYER2} instead",
        "how about {PLAYER2} instead",
    ],
}


_SLOT_RE = re.compile(r"\{([A-Z0-9_]+)\}")


def render_example(intent, template):
    """
    Fills slot markers with a sampled phrase, builds the final raw text,
    then tokenizes the WHOLE text with the real runtime tokenizer (not a
    hand-rolled split) so training tokens are guaranteed identical to
    what the model sees at inference. Tags are assigned by locating each
    filled phrase's own tokenization as a contiguous subsequence within
    the full token list, walking a cursor forward so repeated phrases
    (e.g. two PLAYER mentions) don't collide with each other.

    Slots are found with a regex over the raw template string rather
    than a whitespace .split() -- a marker immediately followed by
    punctuation with no space, e.g. "{PLAYER}'s", is NOT its own
    whitespace token, so a split()-based matcher misses it (it did, in
    an earlier version of this file: the literal text "{PLAYER}'s" fell
    through unresolved and got tokenized into a fake "player" word
    instead of the actual sampled name).
    """
    used_player = None
    fill_order = []  # (phrase_text, entity_type_or_None) in emission order
    pieces = []
    cursor_in_template = 0

    for m in _SLOT_RE.finditer(template):
        pieces.append(template[cursor_in_template:m.start()])
        slot = m.group(1)
        entity_type = "PLAYER" if slot in ("PLAYER", "PLAYER2") else slot
        if slot == "PLAYER2":
            # Exclude by CANONICAL identity, not literal alias string --
            # "cr7" and "cristiano ronaldo" are different phrases but the
            # same player, and generating "compare cr7 and cristiano
            # ronaldo" trains the model on a nonsense example that
            # commands.py correctly rejects at inference ("requires two
            # different players"). Bug caught by seeing that rejection
            # show up on real held-out test examples.
            # Guard: some templates (e.g. "what about {PLAYER2} instead")
            # use PLAYER2 with no preceding PLAYER in the same template --
            # used_player is None then, so there's nothing to exclude.
            if used_player is not None:
                used_player_canonical = cmd_module.PLAYER_ALIASES[used_player]
                choices = [
                    p for p in PLAYER_PHRASES
                    if cmd_module.PLAYER_ALIASES[p] != used_player_canonical
                ]
            else:
                choices = PLAYER_PHRASES
            phrase = random.choice(choices)
        elif slot == "PLAYER":
            phrase = random.choice(PLAYER_PHRASES)
            used_player = phrase
        elif slot == "VENUE_PLACEHOLDER":
            phrase = random.choice(["home", "away"])
            entity_type = None
        else:
            phrase = random.choice(ENTITY_VALUE_SOURCES[slot])
        pieces.append(phrase)
        fill_order.append((phrase, entity_type))
        cursor_in_template = m.end()
    pieces.append(template[cursor_in_template:])

    text = "".join(pieces)
    tokens = tokenize(text)
    tags = ["O"] * len(tokens)

    cursor = 0
    for phrase, entity_type in fill_order:
        phrase_tokens = tokenize(phrase)
        if not phrase_tokens:
            continue
        found_at = None
        for i in range(cursor, len(tokens) - len(phrase_tokens) + 1):
            if tokens[i:i + len(phrase_tokens)] == phrase_tokens:
                found_at = i
                break
        if found_at is None:  # shouldn't happen, but don't silently mis-tag if it does
            continue
        if entity_type:
            for j in range(len(phrase_tokens)):
                tags[found_at + j] = f"{'B' if j == 0 else 'I'}-{entity_type}"
        cursor = found_at + len(phrase_tokens)

    return {"text": text, "tokens": tokens, "tags": tags, "intent": intent}


def generate_split_by_template(n_per_template=16, test_fraction=0.2, val_fraction=0.15, seed=13):
    """
    Two different splits serving two different purposes:

    - train / validation: an INSTANCE-level split (same templates in
      both, different sampled entity values) built from every template
      NOT reserved for the test holdout. This is what the model
      actually trains on and what early stopping watches -- with only
      4-7 hand-written templates per intent, reserving whole templates
      for a "validation" set used during training would starve training
      of template diversity for no benefit, since this split was never
      meant to answer "does it generalize to new phrasing" -- that's
      what test is for.

    - test: a TEMPLATE-level holdout -- a fraction of each intent's
      templates that never appear in train/validation at all, in any
      rendered form. This is the honest "does it generalize to a
      sentence structure it's never seen" number. It's the number to actually
      trust; validation accuracy during training is a training-stability
      signal, not a generalization claim (see NOTES.md -- an earlier
      version of this generator conflated the two by splitting instances
      only, which inflated apparent accuracy from ~90% to a real ~29%
      once measured honestly).
    """
    rng = random.Random(seed)
    train, val, test = [], [], []

    for intent, templates in TEMPLATES.items():
        shuffled = templates[:]
        rng.shuffle(shuffled)
        n_test = max(1, round(len(shuffled) * test_fraction))
        n_test = min(n_test, len(shuffled) - 2)  # always leave >=2 templates to train on
        test_templates = shuffled[:n_test]
        trainval_templates = shuffled[n_test:]

        for template in test_templates:
            for _ in range(n_per_template):
                test.append(render_example(intent, template))

        instances = []
        for template in trainval_templates:
            for _ in range(n_per_template):
                instances.append(render_example(intent, template))
        rng.shuffle(instances)
        n_val = max(1, int(len(instances) * val_fraction))
        val.extend(instances[:n_val])
        train.extend(instances[n_val:])

    for bucket in (train, val, test):
        rng.shuffle(bucket)
    return train, val, test


def _write_entity_lexicon():
    """
    Dumps the phrase -> canonical-value lookup tables entity_extractor.py
    needs to canonicalize recognized spans (e.g. "shots on target" ->
    "shotsOnTarget", "last five" -> "5"). Written to ai/weights/ as a
    plain data artifact so ai/entity_extractor.py never has to import
    training/ code at inference time -- same boundary rule the project
    already applies to engine/ vs ai/.
    """
    stat_phrase_to_key = {
        phrase: key for key, phrases in STAT_PHRASES.items() for phrase in phrases
    }
    lexicon = {
        "stat_phrase_to_key": stat_phrase_to_key,
        "count_words_to_digits": COUNT_WORDS,
    }
    weights_dir = OUT_DIR.parent / "ai" / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    with (weights_dir / "entity_lexicon.json").open("w", encoding="utf-8") as f:
        json.dump(lexicon, f, indent=2)
    return weights_dir / "entity_lexicon.json"


if __name__ == "__main__":
    train, val, test = generate_split_by_template()

    for name, data in (("train", train), ("validation", val), ("test", test)):
        with (OUT_DIR / f"{name}.json").open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"{name}: {len(data)} examples")

    lexicon_path = _write_entity_lexicon()
    print(f"Entity lexicon: {lexicon_path}")
    print(f"\nIntents: {sorted(TEMPLATES.keys())}")
    print(f"Tag set ({len(TAG_SET)}): {TAG_SET}")