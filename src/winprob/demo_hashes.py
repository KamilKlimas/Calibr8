import csv
import hashlib
from collections.abc import Iterable
from pathlib import Path

from winprob.corpus import ManifestEntry
from winprob.errors import ArtifactError

FIELDS = ("sha256", "match_id", "game_id")
REBUILD_HINT = "Run `winprob build-demo-hashes`."


class DemoHashesInvalid(ArtifactError):
    pass


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_demo_hashes(entries: Iterable[ManifestEntry], path: Path) -> int:
    rows = [(file_sha256(e.source), e.match_id, e.game_id) for e in entries]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)
    return len(rows)


def read_demo_hashes(path: Path, entries: Iterable[ManifestEntry]) -> dict[str, int]:
    """Maps a file hash to its match; a gap here would silently score in-sample."""
    if not path.is_file():
        raise DemoHashesInvalid(f"Missing {path}. {REBUILD_HINT}")
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    expected = {(e.game_id, e.match_id) for e in entries}
    found = {(int(row["game_id"]), int(row["match_id"])) for row in rows}
    if found != expected or len(rows) != len(expected):
        raise DemoHashesInvalid(f"{path} does not match the manifest. {REBUILD_HINT}")

    table = {row["sha256"]: int(row["match_id"]) for row in rows}
    if len(table) != len(rows):
        raise DemoHashesInvalid(f"{path} repeats a file hash. {REBUILD_HINT}")
    return table
