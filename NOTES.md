# Project status & what to do next

## Data
`data/Messi-Matches.json` (1,170 matches) and `data/Ronaldo-Matches.json`
(1,332 matches) are your REAL uploaded data. `config/commands.json` is
built directly from them by `scripts/build_config.py` (41 real
competitions, 10 real rounds, hand-authored shorthand aliases on top).
Verified against the real data: no `rating == 0` sentinels, and the
Champions League / AFC Champions League / World Cup / World Cup
Qualifier substring-collision case resolves correctly (163 vs 0 vs 27
vs 52 matches respectively). `scripts/make_placeholder_data.py` is
deleted.

## The AI model -- current honest state
`training/auto_train.py` is a driver program that automates: regenerate
data -> train -> check the honest (template-holdout) score -> escalate
model size/epochs and retry if short -> report PASS/FAIL. Run it with:

    python training/auto_train.py --target 0.70

**Current result: PASS on attempt 1.** Honest intent accuracy (on whole
sentence structures never seen in training) = **73.8%**. Entity tagger
token accuracy = **99.2%**.

This jumped from an earlier honest measurement of **16.1%** (barely
above the 1-in-7 random baseline) purely by expanding
`training/generate_data.py`'s `TEMPLATES` from ~35 total hand-written
templates to 97 (13-16 per intent, more varied phrasing/word order).
That confirms the earlier diagnosis: the bottleneck was template
diversity, not model architecture or training procedure -- retraining
harder alone (more epochs, bigger model) could not have fixed it, and
`auto_train.py` is explicit about that distinction: it escalates
epochs/model size automatically (a real, if modest, lever) but prints a
clear warning rather than silently grinding through attempts if the
average templates-per-intent is too low to begin with.

Manual spot-checks on fresh (non-template) phrasing confirm this in
practice -- 6/8 worked correctly; the 2 misses were (a) one genuine
model misclassification (expected at ~74% accuracy) and (b) one CORRECT
rejection, not a bug: asking for Ronaldo's matches "against Real
Madrid" fails because he played FOR Real Madrid for 9 years and never
faced them as an opponent in the real data -- the engine's "don't
guess" design is working as intended there.

### `training/auto_train.py` usage
```
python training/auto_train.py                       # target 0.70, up to 3 escalating attempts
python training/auto_train.py --target 0.80          # stricter target
python training/auto_train.py --max-attempts 1       # single attempt, no escalation
```
Always saves the BEST checkpoint found across attempts (by honest
intent accuracy) to `ai/weights/` -- never the last attempt by default,
unless it happened to also be the best.

## Bugs fixed this session (condensed; see prior turns for full detail)
1. `calculations.py` sum/count stats returned fake `0` instead of `None`
   when zero matches were considered, or a field was entirely absent.
2. Training-time vs. runtime tokenization mismatch on punctuation
   (hyphenated seasons like "2019-2020" split differently) -- generator
   now tokenizes with the exact same `ai.tokenizer.tokenize()`.
3. Slot markers glued to punctuation (`"{PLAYER}'s"`) leaked a literal
   "player" token past a whitespace-based matcher -- fixed with a
   regex-based slot finder.
4. Entity extractor rejoined SEASON spans with a space instead of the
   hyphen the engine's season parser requires.
5. `COMPARE_PLAYERS` templates deduped the 2nd player by literal alias
   string, not canonical identity -- generated nonsense like "compare
   cr7 and cristiano ronaldo" (same person).
6. Instance-level train/val split shared templates between train and
   val, inflating apparent accuracy (~90%) far above real generalization
   (~16%) -- replaced with a template-level holdout split.

## Recommended next steps
1. If you want higher than 73.8%, add more templates to `TEMPLATES` in
   `training/generate_data.py` and re-run `auto_train.py` -- diminishing
   returns are likely already setting in around here for a
   template-based (non-paraphrase-augmented) approach; a bigger jump
   would need either more templates or a fundamentally different data
   source (e.g. real user query logs, once you have any).
2. Move to Stage 8: `ai/memory.py` (conversation memory / follow-up
   filter inheritance) -- not started.
3. `tests/` is empty -- no automated tests for `ai/` yet, only manual
   smoke tests. Worth adding before this goes further.

## How to run it
```
python scripts/build_config.py     # only if data/*.json changes
python training/auto_train.py      # regenerate + train + validate, one command
python main.py                     # chat REPL against the trained model
```
