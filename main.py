"""
main.py

Entry point. Wires ai/ (natural language -> structured command) to
engine/ (structured command -> structured result) and runs a REPL with
conversation memory (Stage 8) so follow-up questions work. This file is
the only place that talks to both programs; ai/ never imports engine/
directly except through commands.validate_command() (used here to get
canonical values for memory), and engine/ never imports ai/ at all.
"""
from ai import inference
from ai.memory import ConversationMemory
from engine import engine, commands


def ask(text: str, memory: ConversationMemory = None) -> dict:
    """One question in, one result dict out. Memory is optional -- pass
    None for a stateless one-shot call (e.g. tests, a future API)."""
    if memory is not None and memory.maybe_reset(text):
        return {"reset": True}

    parsed = inference.parse(text, memory=memory)
    if "error" in parsed:
        return parsed

    if memory is not None:
        try:
            validated = commands.validate_command(parsed)
        except commands.CommandValidationError as e:
            # Don't update memory on a failed turn -- a misunderstood
            # question shouldn't wipe out good context from an earlier one.
            return {"error": str(e)}
        memory.update(validated)

    return engine.handle_command(parsed)  # re-validates internally; that's fine


def format_result(result: dict) -> str:
    if "reset" in result:
        return "Okay, starting fresh."

    if "error" in result:
        return f"Sorry -- {result['error']}"

    if "result" in result:  # GET_STAT
        r = result["result"]
        if r["value"] is None:
            return f"No data available for '{r['stat']}' with those filters."
        return f"{result['player']}: {r['stat']} = {r['value']} ({r['matches_with_data']} matches)"

    if "results" in result:  # bundle-style
        lines = [f"{result['player']} -- {result['match_count']} matches considered:"]
        for r in result["results"]:
            val = "no data" if r["value"] is None else r["value"]
            lines.append(f"  {r['stat']}: {val}")
        return "\n".join(lines)

    if "comparison" in result:  # COMPARE_PLAYERS
        lines = []
        for player, data in result["comparison"].items():
            lines.append(f"{player} -- {data['match_count']} matches:")
            for r in data["results"]:
                val = "no data" if r["value"] is None else r["value"]
                lines.append(f"  {r['stat']}: {val}")
        return "\n".join(lines)

    if "matches" in result:  # GET_MATCHES / GET_LAST_MATCHES
        n = result.get("match_count", result.get("returned_count", len(result["matches"])))
        return f"{result['player']}: {n} matches found."

    return str(result)


HELP_TEXT = """\
Ask about Messi/Ronaldo stats, matches, or comparisons. Examples:
  how many goals does messi have
  what about assists                 (follow-up: reuses the last player/filters)
  how about ronaldo                  (follow-up: swaps player, keeps the rest)
  compare messi and ronaldo goals per 90
  show me ronaldo's last 5 matches against real madrid

Commands:
  :remember   show what context is currently being carried into follow-ups
  :reset      forget all context and start fresh (same as saying "start over")
  :help       show this message
  :quit       exit
"""


def repl():
    memory = ConversationMemory()
    print("MessiRonaldoBot -- type :help for examples, :quit to exit\n")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not text:
            continue
        if text in (":quit", ":exit"):
            break
        if text == ":help":
            print(HELP_TEXT)
            continue
        if text == ":remember":
            print(f"Remembering: {memory.describe()}\n")
            continue
        if text == ":reset":
            memory = ConversationMemory()
            print("Okay, starting fresh.\n")
            continue

        result = ask(text, memory=memory)
        print(format_result(result))
        print()


if __name__ == "__main__":
    repl()