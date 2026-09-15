"""Extends data/manifest.csv with demo files that are not listed yet.

Existing rows are copied through byte-for-byte: match_id and game_id already
live inside saved model artifacts and in every published Phase 2-4 number, so
renumbering them would silently invalidate those results.
"""

import csv
import re

FIELDS = ["demo_file", "match_id", "game_id", "event", "team_a", "team_b", "map"]
PATTERN = re.compile(r"^(.+?)-vs-(.+?)-m(\d+)-([a-z0-9]+)(?:-p(\d+))?\.dem$")


def parse_demo_name(filename):
    match = PATTERN.match(filename)
    if match is None:
        raise ValueError(
            f"Demo filename does not match the expected pattern: {filename}"
        )
    team_a, team_b, game_no, map_name, part = match.groups()
    return {
        "team_a": team_a,
        "team_b": team_b,
        "game_no": int(game_no),
        "map": map_name,
        "part": int(part) if part else None,
    }


def read_manifest(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=";"))


def build_manifest(manifest_path, demos_dir, event):
    existing = read_manifest(manifest_path)
    known = {row["demo_file"] for row in existing}

    on_disk = sorted(path.name for path in demos_dir.glob("*.dem"))
    missing = sorted(known - set(on_disk))
    new_files = [name for name in on_disk if name not in known]

    series_to_match = {}
    max_match = 0
    max_game = 0
    for row in existing:
        max_match = max(max_match, int(row["match_id"]))
        max_game = max(max_game, int(row["game_id"]))
        series_to_match[(row["team_a"], row["team_b"])] = int(row["match_id"])

    added = []
    for name in new_files:
        parsed = parse_demo_name(name)
        series = (parsed["team_a"], parsed["team_b"])
        if series not in series_to_match:
            max_match += 1
            series_to_match[series] = max_match
        max_game += 1
        added.append(
            {
                "demo_file": name,
                "match_id": series_to_match[series],
                "game_id": max_game,
                "event": event,
                "team_a": parsed["team_a"],
                "team_b": parsed["team_b"],
                "map": parsed["map"],
            }
        )

    rows = existing + added

    with manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)

    return rows, added, missing
