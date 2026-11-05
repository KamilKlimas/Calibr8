import hashlib
from pathlib import Path

import pytest

from winprob.cli.app import main
from winprob.corpus import ManifestEntry
from winprob.demo_hashes import (
    DemoHashesInvalid,
    file_sha256,
    read_demo_hashes,
    write_demo_hashes,
)
from winprob.errors import ArtifactError
from winprob.games import GAMES


def demo(directory: Path, name: str, content: bytes) -> str:
    path = directory / name
    path.write_bytes(content)
    return str(path)


def entries_for(directory: Path) -> list[ManifestEntry]:
    return [
        ManifestEntry(demo(directory, "a.dem", b"first"), match_id=1, game_id=1),
        ManifestEntry(demo(directory, "b.dem", b"second"), match_id=1, game_id=2),
        ManifestEntry(demo(directory, "c.dem", b"third"), match_id=2, game_id=3),
    ]


def test_file_hash_is_the_sha256_of_its_bytes(tmp_path):
    path = demo(tmp_path, "a.dem", b"first")

    assert file_sha256(path) == hashlib.sha256(b"first").hexdigest()


def test_table_maps_each_file_hash_to_its_match(tmp_path):
    entries = entries_for(tmp_path)
    path = tmp_path / "hashes.csv"

    assert write_demo_hashes(entries, path) == 3

    assert read_demo_hashes(path, entries) == {
        hashlib.sha256(b"first").hexdigest(): 1,
        hashlib.sha256(b"second").hexdigest(): 1,
        hashlib.sha256(b"third").hexdigest(): 2,
    }


def test_table_uses_unix_line_endings(tmp_path):
    path = tmp_path / "hashes.csv"

    write_demo_hashes(entries_for(tmp_path), path)

    assert b"\r\n" not in path.read_bytes()


def test_missing_table_is_an_artifact_error(tmp_path):
    with pytest.raises(DemoHashesInvalid, match="build-demo-hashes"):
        read_demo_hashes(tmp_path / "hashes.csv", entries_for(tmp_path))

    assert issubclass(DemoHashesInvalid, ArtifactError)


def test_table_without_a_manifest_game_is_rejected(tmp_path):
    entries = entries_for(tmp_path)
    path = tmp_path / "hashes.csv"
    write_demo_hashes(entries[:-1], path)

    with pytest.raises(DemoHashesInvalid):
        read_demo_hashes(path, entries)


def test_table_with_a_game_outside_the_manifest_is_rejected(tmp_path):
    entries = entries_for(tmp_path)
    path = tmp_path / "hashes.csv"
    write_demo_hashes(entries, path)

    with pytest.raises(DemoHashesInvalid):
        read_demo_hashes(path, entries[:-1])


def test_table_assigning_a_game_to_another_match_is_rejected(tmp_path):
    entries = entries_for(tmp_path)
    path = tmp_path / "hashes.csv"
    write_demo_hashes(entries, path)
    moved = [*entries[:-1], ManifestEntry(entries[-1].source, match_id=9, game_id=3)]

    with pytest.raises(DemoHashesInvalid):
        read_demo_hashes(path, moved)


def test_identical_files_under_two_games_are_rejected(tmp_path):
    entries = [
        ManifestEntry(demo(tmp_path, "a.dem", b"same"), match_id=1, game_id=1),
        ManifestEntry(demo(tmp_path, "b.dem", b"same"), match_id=2, game_id=2),
    ]
    path = tmp_path / "hashes.csv"
    write_demo_hashes(entries, path)

    with pytest.raises(DemoHashesInvalid, match="repeats"):
        read_demo_hashes(path, entries)


def test_missing_demo_stops_the_build(tmp_path):
    entries = [ManifestEntry(str(tmp_path / "gone.dem"), match_id=1, game_id=1)]

    with pytest.raises(FileNotFoundError):
        write_demo_hashes(entries, tmp_path / "hashes.csv")


def test_only_cs2_identifies_a_corpus_game_by_its_file():
    assert GAMES["cs2"].demo_hashes is not None
    assert GAMES["valorant"].demo_hashes is None


def test_cli_builds_a_table_the_server_can_read(tmp_path):
    demo(tmp_path, "a.dem", b"first")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("demo_file;match_id;game_id\na.dem;7;70\n", encoding="utf-8")
    output = tmp_path / "hashes.csv"

    main(
        [
            "build-demo-hashes",
            "--manifest",
            str(manifest),
            "--demos",
            str(tmp_path),
            "--output",
            str(output),
        ]
    )

    entries = [ManifestEntry(str(tmp_path / "a.dem"), match_id=7, game_id=70)]
    assert read_demo_hashes(output, entries) == {
        hashlib.sha256(b"first").hexdigest(): 7
    }
