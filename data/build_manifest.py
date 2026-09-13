"""Extends data/manifest.csv with demo files that are not listed yet.

Existing rows are copied through byte-for-byte: match_id and game_id already
live inside saved model artifacts and in every published Phase 2-4 number, so
renumbering them would silently invalidate those results.
"""

import argparse
import csv
import re
from pathlib import Path

from winprob.paths import DATA_DIR, DEMO_DIR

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


def main():
    parser = argparse.ArgumentParser(
        description="Add unlisted demo files to the CS2 manifest, keeping existing ids."
    )
    parser.add_argument("--manifest", default=DATA_DIR / "manifest.csv", type=Path)
    parser.add_argument("--demos", default=DEMO_DIR, type=Path)
    parser.add_argument(
        "--event",
        default="",
        help="Event name written into the new rows. Left blank if not given.",
    )
    args = parser.parse_args()

    rows, added, missing = build_manifest(args.manifest, args.demos, args.event)

    print(f"rows in manifest: {len(rows)} (added {len(added)})")
    print(f"match_id: {len({r['match_id'] for r in rows})} | game_id: {len(rows)}")
    if missing:
        print(f"\nWARNING: listed in the manifest but absent from {args.demos}:")
        for name in missing:
            print(f"  {name}")

    blank_event = [r["demo_file"] for r in rows if not r["event"]]
    if blank_event:
        print(
            f"\n{len(blank_event)} rows have an empty 'event' column - fill it by hand."
        )

    parts = [r["demo_file"] for r in rows if parse_demo_name(r["demo_file"])["part"]]
    if parts:
        print(
            f"\n{len(parts)} files are split halves (-p1/-p2) and got separate game_id:"
        )
        for name in parts:
            print(f"  {name}")


if __name__ == "__main__":
    main()
