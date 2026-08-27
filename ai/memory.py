"""
ai/memory.py

Stage 8: conversation memory / follow-up slot inheritance.

Holds the player(s), stat, and filters (opponent/competition/season/round)
established so far in the conversation, so a short follow-up like
"what about assists?" or "how about ronaldo?" doesn't need to repeat
everything the previous question already established:

    > how many goals does messi have in la liga
    > what about assists          <- reuses player=Messi, filters={competition: La Liga}, swaps stat
    > how about ronaldo            <- reuses stat=assists, filters={competition: La Liga}, swaps player

This is a heuristic UX layer only, and knows nothing about engine/ or
its trust model. It only decides what a follow-up's command dict LOOKS
LIKE before validation -- every merged command still goes through the
exact same engine.commands.validate_command() / engine.handle_command()
path as a first-turn question. A stale carried-over filter (e.g. a
competition from three questions ago that no longer makes sense) is
just handled the same way a wrong filter typed fresh would be: the
engine returns zero matches or a clear validation error, it never
crashes or silently fabricates a result.
"""

RESET_PHRASES = {
    "overall", "in general", "any competition", "all competitions",
    "clear filters", "start over", "new question", "forget that",
    "never mind", "reset", "forget it", "clear that",
}


class ConversationMemory:
    def __init__(self):
        self.player = None
        self.players = None  # [p1, p2] canonical names, for COMPARE_PLAYERS follow-ups
        self.stat = None
        self.filters = {}   # opponent/competition/round/season -> canonical value

    def maybe_reset(self, text: str) -> bool:
        """If the message is a reset cue, clears all memory and returns
        True. Doesn't try to be clever about partial matches -- a
        false-positive reset (wiping context the user still wanted) is
        a worse failure than occasionally requiring the user to be
        explicit, so this only fires on a near-exact phrase match."""
        cleaned = text.strip().lower().rstrip(".!")
        if cleaned in RESET_PHRASES:
            self.__init__()
            return True
        return False

    def update(self, validated_command: dict):
        """Call after a command has successfully validated (i.e. after
        engine.commands.validate_command() succeeds) so memory only ever
        stores canonical, alias-resolved values -- never raw typed text
        like "barca" or "cr7". Don't call this on an error turn; a
        failed/misunderstood question shouldn't overwrite good context
        from an earlier turn."""
        intent = validated_command["command"]
        if intent == "COMPARE_PLAYERS":
            self.players = validated_command["players"]
        else:
            self.player = validated_command["player"]

        if validated_command.get("stat"):
            self.stat = validated_command["stat"]

        for key, value in (validated_command.get("filters") or {}).items():
            if value is not None:
                self.filters[key] = value

    def describe(self) -> str:
        """Human-readable summary of current context, for a "what do you
        remember" / debugging command in the REPL."""
        parts = []
        if self.players:
            parts.append(f"comparing {self.players[0]} vs {self.players[1]}")
        elif self.player:
            parts.append(f"player={self.player}")
        if self.stat:
            parts.append(f"stat={self.stat}")
        for key, value in self.filters.items():
            parts.append(f"{key}={value}")
        return ", ".join(parts) if parts else "(nothing remembered yet)"