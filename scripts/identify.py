import json
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_FILE = PROJECT_ROOT / "identifier-report.txt"

FILES = {
    "Messi": DATA_DIR / "Messi-Matches.json",
    "Ronaldo": DATA_DIR / "Ronaldo-Matches.json"
}

# Fields whose unique values we care about for command-engine design
FIELDS = [
    "competition",
    "round",
    "venue",
    "result",
    "team",
    "opponent",
    "season"
]


def load_matches(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def report_field(matches, field, output):
    counter = Counter(m.get(field) for m in matches)

    output.append(
        f"\n--- {field} ({len(counter)} unique values) ---"
    )

    for value, count in sorted(
        counter.items(),
        key=lambda kv: (kv[0] is None, str(kv[0]))
    ):
        output.append(f"  {value!r}: {count}")


def main():
    all_matches = []
    output = []

    for player, path in FILES.items():

        if not path.exists():
            message = f"WARNING: {path} not found, skipping {player}."
            print(message)
            output.append(message)
            continue

        matches = load_matches(path)

        header = [
            "",
            "============================",
            f"{player}: {len(matches)} matches",
            "============================"
        ]

        output.extend(header)

        for line in header:
            print(line)

        for field in FIELDS:
            report_field(matches, field, output)

        all_matches.extend(matches)

    if all_matches:
        header = [
            "",
            "",
            "############################",
            f"COMBINED (both players): {len(all_matches)} matches",
            "############################"
        ]

        output.extend(header)

        for line in header:
            print(line)

        for field in FIELDS:
            report_field(all_matches, field, output)

    # Save complete report to project root
    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        f.write("\n".join(output))

    print(f"\nReport saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()