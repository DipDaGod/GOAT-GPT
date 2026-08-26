# Messi vs Ronaldo AI

A custom Python chatbot for comparing Lionel Messi and Cristiano Ronaldo using real match-by-match data.

The project is split into two main systems:

- **AI** — understands natural-language questions and converts them into structured commands.
- **Command Engine** — queries the match data and performs the actual calculations.

The AI does not act as the source of truth. The data and command engine do.

# !!! THIS IS A WORK IN PROGRESS !!!
## PLANNED LAYOUT 
```
root/
│
├── main.py                          ⬜ entry point — wires ai/ + engine/ together, runs chat loop
│
├── ai/                              PROGRAM 1 — natural language layer (Stage 4-7)
│   ├── __init__.py                  ⬜
│   ├── model.py                     ⬜ PyTorch intent classifier architecture
│   ├── tokenizer.py                 ⬜ text -> tokens for the classifier
│   ├── classifier.py                ⬜ loads trained weights, runs inference -> intent
│   ├── entity_extractor.py          ⬜ gazetteer/regex-based entity extraction (player, opponent,
│   │                                    competition, season, round, stat, count).
│   │                                    NOTE: proposed as rule-based, not a PyTorch component —
│   │                                    all entity values are closed-vocabulary and already live in
│   │                                    config/commands.json + the real data. Not yet confirmed.
│   ├── inference.py                 ⬜ ties classifier + entity_extractor together -> structured command
│   ├── memory.py                    ⬜ (Stage 8) conversation memory / follow-up filter inheritance
│   └── weights/
│       └── model.pth                ⬜ trained weights (produced by training/train.py)
│
├── engine/                          PROGRAM 2 — command engine (Stage 2)
│   ├── __init__.py                  ✅ empty, marks engine/ as a package
│   ├── engine.py                    ✅ handle_command() — the only module ai/ will ever call
│   ├── commands.py                  ✅ validation + alias resolution (player/opponent/competition/season/round)
│   ├── queries.py                   ✅ data loading + exact-match filtering
│   └── calculations.py              ✅ stat registry (29 stats) + null-aware math
│
├── data/                            Stage 1
│   ├── Messi-Matches.json           ✅ cleaned, 1,170 matches
│   ├── Ronaldo-Matches.json         ✅ cleaned, 1,332 matches
│   └── raw/
│       ├── Messi-Matches.raw.json   ✅ untouched source, preserved separately per spec
│       └── Ronaldo-Matches.raw.json ✅ untouched source, preserved separately per spec
│
├── training/                        Stage 4-5
│   ├── train.json                   ⬜ ~80% of labeled examples
│   ├── validation.json              ⬜ ~10%
│   ├── test.json                    ⬜ ~10%, genuinely unseen wording
│   ├── generate_data.py             ⬜ produces train/val/test from templates + real entity values
│   └── train.py                     ⬜ trains the PyTorch classifier, saves to ai/weights/model.pth
│
├── config/
│   └── commands.json                ✅ canonical competitions/rounds + alias tables
│
├── scripts/                         tooling, not part of the shipped app
│   ├── fetch.py                     ✅ scrapes + cleans source data, preserves raw, nulls rating sentinels
│   └── inspect_values.py            ✅ dumps unique categorical values for schema/QA work
│
├── tests/                           Stage 3
│   ├── __init__.py                  ✅ empty, marks tests/ as a package
│   ├── test_queries.py              ✅ filter logic + regression checks against real data files
│   ├── test_calculations.py         ✅ stat math + null-handling edge cases
│   ├── test_commands.py             ✅ validation + alias/normalization, incl. competition-collision regression
│   └── test_engine.py               ✅ end-to-end integration through handle_command()
│                                        (69 tests total, all passing)
│
└── requirements.txt                 ✅ requests, pytest (torch to be added at Stage 5)
```